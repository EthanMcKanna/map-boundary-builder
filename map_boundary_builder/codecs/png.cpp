// A restricted, exact path for large 8-bit RGB(A) maps. Metadata that could
// affect compositing or orientation belongs to the general-purpose decoder.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <libdeflate.h>
#include <memory>
#include <pybind11/numpy.h>
#include <string_view>
#include <vector>
namespace py = pybind11;
namespace {
using Byte = std::uint8_t;
using Word = std::uint32_t;
using View = std::string_view;

Word big(const char* p) {
    auto bytes = reinterpret_cast<const Byte*>(p);
    return Word(bytes[0]) << 24 | Word(bytes[1]) << 16 | Word(bytes[2]) << 8 | bytes[3];
}

bool compressed(View data, int w, int h, int channels, std::vector<Byte>& bytes) {
    if (!data.starts_with("\211PNG\r\n\032\n"))
        return false;
    data.remove_prefix(8);
    bool header = false;
    while (data.size() >= 12) {
        size_t n = big(data.data());
        if (n > data.size() - 12)
            return false;
        View type = data.substr(4, 4);
        View chunk = data.substr(8, n);
        if (libdeflate_crc32(0, data.data() + 4, n + 4) != big(data.data() + 8 + n))
            return false;
        data.remove_prefix(n + 12);
        if (!header) {
            if (type != "IHDR" || n != 13 || big(chunk.data()) != Word(w) ||
                big(chunk.data() + 4) != Word(h) || chunk[8] != 8 ||
                chunk[9] != (channels == 4 ? 6 : 2) || chunk[10] || chunk[11] || chunk[12])
                return false;
            header = true;
        } else if (type == "IDAT") {
            bytes.insert(bytes.end(), chunk.begin(), chunk.end());
        } else if (type == "IEND") {
            return data.empty() && !bytes.empty() && !n;
        } else if (!bytes.empty() ||
                   (type != "sRGB" && type != "gAMA" && type != "pHYs" && type != "sBIT" &&
                    type != "cHRM" && !(type == "tEXt" && chunk.starts_with(View{"Software\0", 9})))) {
            return false;
        }
    }
    return false;
}

inline int paeth(int left, int up, int corner) {
    int a = up - corner, b = left - corner;
    int pl = std::abs(a), pu = std::abs(b), pc = std::abs(a + b);
    return pl <= pu && pl <= pc ? left : pu <= pc ? up : corner;
}

template <int C> bool restore(Byte* cur, const Byte* prev, int n, int filter) {
    if (filter == 0)
        return true;
    if (filter == 1) {
        for (int i = C; i < n; ++i)
            cur[i] += cur[i - C];
    } else if (filter == 2) {
        for (int i = 0; i < n; ++i)
            cur[i] += prev[i];
    } else if (filter == 3) {
        for (int i = 0; i < n; ++i)
            cur[i] += ((i < C ? 0 : cur[i - C]) + prev[i]) >> 1;
    } else if (filter == 4) {
        for (int i = 0; i < C; ++i)
            cur[i] += prev[i];
        // A zero residual following a pixel equal to the one above it
        // copies the previous row. Skip whole runs on flat backgrounds.
        for (int i = C; i < n;) {
            constexpr int run = C * 4;
            constexpr Byte zero[run] = {};
            if (i + run <= n && !std::memcmp(cur + i - C, prev + i - C, C) &&
                !std::memcmp(cur + i, zero, run)) {
                std::memcpy(cur + i, prev + i, run);
                i += run;
            } else {
                for (int j = 0; j < C; ++j)
                    cur[i + j] += paeth(cur[i + j - C], prev[i + j], prev[i + j - C]);
                i += C;
            }
        }
    } else
        return false;
    return true;
}

bool expand(View file, int w, int h, int channels, Byte* out) {
    std::vector<Byte> bytes;
    if (!compressed(file, w, h, channels, bytes))
        return false;
    auto release = libdeflate_free_decompressor;
    std::unique_ptr<libdeflate_decompressor, decltype(release)> engine(libdeflate_alloc_decompressor(),
                                                                       release);
    if (!engine)
        throw std::bad_alloc();
    const int n = channels * w;
    const size_t stride = n + 1;
    const size_t size = stride * h;
    auto rows = std::make_unique_for_overwrite<Byte[]>(size + stride);
    std::memset(rows.get(), 0, stride);
    size_t consumed = 0, produced = 0;
    if (libdeflate_zlib_decompress_ex(engine.get(), bytes.data(), bytes.size(), rows.get() + stride,
                                      size, &consumed, &produced) != LIBDEFLATE_SUCCESS ||
        consumed != bytes.size() || produced != size)
        return false;
    for (int y = 0; y < h; ++y) {
        auto row = rows.get() + (y + 1) * stride + 1;
        if (channels == 4) {
            if (!restore<4>(row, row - stride, n, row[-1]))
                return false;
            for (int x = 0; x < w; ++x) {
                int alpha = row[4 * x + 3];
                for (int c = 0; c < 3; ++c)
                    out[3 * x + c] = 255 - ((255 - row[4 * x + c]) * alpha + 127) / 255;
            }
        } else {
            if (!restore<3>(row, row - stride, n, row[-1]))
                return false;
            std::memcpy(out, row, n);
        }
        out += 3 * w;
    }
    return true;
}
py::object decode(py::bytes source) {
    char* buffer;
    Py_ssize_t length;
    if (PyBytes_AsStringAndSize(source.ptr(), &buffer, &length) < 0)
        throw py::error_already_set();
    View data(buffer, length);
    if (data.size() < 33 || data.size() > 32 * 1024 * 1024 || !data.starts_with("\211PNG\r\n\032\n"))
        return py::none();
    Word width = big(data.data() + 16), height = big(data.data() + 20);
    if (!width || !height || width > 65536 || height > 65536 || std::uint64_t(width) * height > 8000000)
        return py::none();
    int w = width, h = height;
    int channels = data[25] == 6 ? 4 : 3;
    py::array_t<Byte> result({h, w, 3});
    auto out = result.mutable_data();
    bool ok;
    {
        py::gil_scoped_release unlock;
        ok = expand(data, w, h, channels, out);
    }
    if (!ok)
        return py::none();
    return result;
}

// The shipped name tables each have one gzip member. Its trailer lets
// us inflate directly into a Python buffer of the exact required size.
py::bytes inflate(py::bytes source) {
    char* input;
    Py_ssize_t length;
    if (PyBytes_AsStringAndSize(source.ptr(), &input, &length) < 0)
        throw py::error_already_set();
    if (length < 18 || length > 32 * 1024 * 1024)
        throw std::invalid_argument("Invalid compressed table");
    size_t size = 0;
    for (int i = 0; i < 4; ++i)
        size |= size_t(Byte(input[length - 4 + i])) << (8 * i);
    if (!size || size > 64 * 1024 * 1024)
        throw std::invalid_argument("Invalid name table size");
    auto buffer = PyBytes_FromStringAndSize(nullptr, Py_ssize_t(size));
    if (!buffer)
        throw py::error_already_set();
    auto bytes = py::reinterpret_steal<py::bytes>(buffer);
    auto output = PyBytes_AS_STRING(buffer);
    {
        py::gil_scoped_release unlock;
        auto release = libdeflate_free_decompressor;
        std::unique_ptr<libdeflate_decompressor, decltype(release)> engine(
            libdeflate_alloc_decompressor(), release);
        size_t used = 0;
        if (!engine ||
            libdeflate_gzip_decompress_ex(engine.get(), input, length, output, size, &used, nullptr) !=
                LIBDEFLATE_SUCCESS ||
            used != size_t(length))
            throw std::invalid_argument("Invalid compressed name table");
    }
    return bytes;
}
} // namespace
PYBIND11_MODULE(_boundary_png, m) {
    m.def("decode", &decode);
    m.def("inflate", &inflate);
}
