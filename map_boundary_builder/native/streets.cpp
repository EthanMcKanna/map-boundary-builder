#include "pixels.hpp"

#include "parallel.hpp"

#include <pybind11/stl.h>

#include <numbers>
#include <numeric>

namespace boundary {
namespace {

// In a traffic layer the map, street names and imagery can change but
// the colours of the roads still encode speed. Measure the thin green
// ribbons first. Red markers or a filled park alone are not a network.
py::object traffic(const Bytes& image) {
    RGB src(image);
    int w = src.w, h = src.h, n = w * h;
    if (w > 1600 || h > 1600)
        throw std::invalid_argument("Traffic raster exceeds limits");
    auto free_flow = [](const Byte* p) {
        return p[1] > 134 && p[1] - p[0] > 38 && p[1] - p[2] > 23 && p[2] > 62;
    };
    int step = std::max(1, std::max(w,h) / 256);
    int radius = std::clamp(std::min(w,h) / 55, 5, 18);
    int samples = 0, green = 0, thin = 0;
    for (int y=radius; y<h-radius; y+=step)
        for (int x=radius+(y/step)%step; x<w-radius; x+=step) {
            ++samples;
            if (!free_flow(src.at(x,y))) continue;
            ++green;
            bool across = !free_flow(src.at(x-radius,y)) && !free_flow(src.at(x+radius,y));
            bool along = !free_flow(src.at(x,y-radius)) && !free_flow(src.at(x,y+radius));
            thin += across || along;
        }
    // In a dense network one of the two probes often lands on a
    // neighbouring street. Scale the required two-sided support by
    // the chance that both probes would fall on open map.
    double clear = 1.0 - double(green) / std::max(1,samples);
    if (thin < 24 || green < .003*samples || thin < std::max(.08, .24*clear*clear)*green)
        return py::none();
    Floats out({h,w});
    int pixels=0;
    {
        py::gil_scoped_release release;
        float* dst=out.mutable_data();
        for (int i=0;i<n;++i) {
            auto p=src.data+3*i;
            bool slow=p[0]>200 && p[1]>125 && p[2]<125 && p[0]-p[1]>10;
            bool stopped=p[0]>131 && p[0]-p[1]>71 && p[0]-p[2]>71;
            bool active=free_flow(p) || slow || stopped;
            dst[i] = active ? 255.f : 0.f;
            pixels += active;
        }
    }
    if (pixels > .72*n) return py::none();
    return out;
}

// Matched two-sided contrast. A step from the overlay only has one edge,
// while a road is a ridge (or a valley) relative to *both* sides. Keep the
// largest response across orientations. Limit the impact of labels and pins.
Floats streets(const Bytes& image, int mode) {
    RGB src(image);
    int w = src.w, h = src.h;
    Floats out({h, w});
    auto dst = out.mutable_data();
    {
        py::gil_scoped_release release;
        std::vector<int> gray(w * h);
        for (int i = 0; i < w * h; ++i)
            gray[i] = luma(src.data + 3 * i);
        std::fill(dst, dst + w * h, 0.f);
        // A broad background average has no useful spatial information.
        // Include both polarities because an overlay can invert road contrast.
        int radius = mode == 1 ? 9 : 7;
        for (int y = 1; y < h - 1; ++y)
            for (int x = 1; x < w - 1; ++x) {
                int i = y * w + x;
                int c = gray[i];
                int best = 0;
                auto examine = [&](int d) {
                    int a = gray[i - d] - c, b = gray[i + d] - c;
                    int value = std::max(std::min(a, b), std::min(-a, -b));
                    if (value > best)
                        best = value;
                };
                if (x >= 3 && x < w - 3)
                    examine(3);
                if (y >= 3 && y < h - 3)
                    examine(w * 3);
                if (x >= 2 && x < w - 2 && y >= 2 && y < h - 2) {
                    examine(2 * w + 2);
                    examine(2 * w - 2);
                }
                if (x >= radius && x < w - radius)
                    examine(radius);
                if (y >= radius && y < h - radius)
                    examine(radius * w);
                if (best <= 1)
                    continue;
                int edge = std::max({std::abs(c - gray[i + 1]), std::abs(c - gray[i - 1]),
                                     std::abs(c - gray[i + w]), std::abs(c - gray[i - w])});
                float value = std::min(20, best - 1);
                if (mode == 0) {
                    if (best > 61)
                        value *= std::max(.04f, 1.f - (best - 61) * .03f);
                    if (edge > 52)
                        value *= .15f;
                }
                dst[i] = value;
            }
    }
    return out;
}

Floats spectrum_input(const Floats& image, int n) {
    if (image.ndim() != 2 || n < 8 || n > 512 || image.shape(0) > n || image.shape(1) > n ||
        image.shape(0) < 1 || image.shape(1) < 1)
        throw std::invalid_argument("Invalid template dimensions");
    int w = int(image.shape(1)), h = int(image.shape(0));
    Floats query({n, n});
    auto src = image.data();
    auto out = query.mutable_data();
    double mean = std::accumulate(src, src + w * h, 0.) / (w * h);
    double sum = 0;
    std::fill(out, out + n * n, 0);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float v = src[y * w + x] - mean;
            sum += v * v;
            out[y * n + x] = v;
        }
    float norm = 1 / std::sqrt(std::max(sum, .0001));
    for (int i = 0; i < n * n; ++i)
        out[i] *= norm;
    return query;
}

struct Integral {
    double sum = 0, square = 0;
    Integral operator+(const Integral& v) const { return {sum + v.sum, square + v.square}; }
    Integral operator-(const Integral& v) const { return {sum - v.sum, square - v.square}; }
};

using Response = std::tuple<float, int, int, int>;

// Compute two real correlations with one complex inverse transform.
// The spectra of (A + iB) times conj(Q) yield the A response in the
// real plane and the B response in the imaginary plane. Split planes
// keep a row contiguous and vectorizable on both ARM and x86.
struct Transform {
    int side;
    std::vector<int> permutation;
    std::vector<float> cosine, sine;

    explicit Transform(int n) : side(n), permutation(n), cosine(n), sine(n) {
        for (int i = 0; i < n; ++i) {
            int r = 0;
            for (int d = 1; d < n; d *= 2)
                r = 2 * r + ((i & d) != 0);
            permutation[i] = r;
            cosine[i] = std::cos(2 * std::numbers::pi * i / n);
            sine[i] = std::sin(2 * std::numbers::pi * i / n);
        }
    }

    void columns(float* real, float* imag, int end) const {
        int n = side;
        for (int m = 1; m < n; m *= 2)
            for (int y = 0; y < n; y += 2 * m)
                for (int j = 0; j < m; ++j) {
                    int phase = j * (n / (2 * m));
                    float c = cosine[phase], s = sine[phase];
                    int p = (y + j) * n, q = p + m * n;
                    for (int x = 0; x < end; ++x) {
                        float r = real[p + x], i = imag[p + x];
                        float a = c * real[q + x] - s * imag[q + x],
                              b = c * imag[q + x] + s * real[q + x];
                        real[p + x] = r + a;
                        imag[p + x] = i + b;
                        real[q + x] = r - a;
                        imag[q + x] = i - b;
                    }
                }
    }

    void correlate(const float* tiles, const float* query, float* workspace, int rows) const {
        int n = side;
        auto r = workspace, i = r + n * n;
        auto u = i + n * n, v = u + n * n;
        for (int y = 0; y < n; ++y) {
            auto p = query + 2 * n * y, a = tiles + n * y, b = a + n * n;
            int j = permutation[y] * n;
            for (int x = 0; x < n; ++x) {
                r[j + x] = a[x] * p[2 * x] + b[x] * p[2 * x + 1];
                i[j + x] = b[x] * p[2 * x] - a[x] * p[2 * x + 1];
            }
        }
        columns(r, i, n);
        // Circular wraparound is outside the valid region. Skip those
        // rows entirely in the second dimension.
        for (int y = 0; y < n; ++y) {
            int j = permutation[y] * n;
            for (int x = 0; x < rows; ++x) {
                u[j + x] = r[x * n + y];
                v[j + x] = i[x * n + y];
            }
        }
        columns(u, v, rows);
    }
};

class SearchGrid {
    int n = 0, count = 0;
    std::vector<Integral> integrals;
    std::vector<float> pairs;

    void peaks(const float* raw, int w, int h, int k, float threshold, float* surface,
               std::vector<Response>& result) const {
        int stride = n + 1;
        int exclusion = std::max(3, std::max(w, h) / 9);
        float inverse = 1.f / (w * h);
        const auto* p = integrals.data() + k * stride * stride;
        float best = threshold;
        int x0 = 0, y0 = 0;
        for (int x = 0; x <= n - w; ++x) {
            auto row = p + x * stride;
            for (int y = 0; y <= n - h; ++y) {
                auto top = row + y, bottom = top + w * stride;
                Integral a = bottom[h] - bottom[0] - top[h] + top[0];
                float energy = float(a.square - a.sum * a.sum * inverse);
                float value = energy > 1e-4f ? raw[x * n + y] / std::sqrt(energy) : -1;
                surface[x * n + y] = value;
                if (value > best) {
                    best = value;
                    x0 = x;
                    y0 = y;
                }
            }
        }
        if (best <= threshold)
            return;
        result.emplace_back(best, k, x0, y0);
        float second = std::max(threshold, best - .09f);
        int x1 = 0, y1 = 0;
        for (int x = 0; x <= n - w; ++x)
            for (int y = 0; y <= n - h; ++y) {
                if (std::abs(y - y0) < exclusion && std::abs(x - x0) < exclusion)
                    continue;
                if (surface[x * n + y] > second) {
                    second = surface[x * n + y];
                    x1 = x;
                    y1 = y;
                }
            }
        if (second > std::max(threshold, best - .09f))
            result.emplace_back(second, k, x1, y1);
    }

  public:
    SearchGrid(const Floats& tiles, const Floats& spectra) {
        if (tiles.ndim() != 3 || tiles.shape(1) != tiles.shape(2) || tiles.shape(0) < 1 ||
            tiles.shape(0) > 512 || (tiles.shape(1) != 64 && tiles.shape(1) != 128) ||
            spectra.ndim() != 4 || spectra.shape(0) != tiles.shape(0) ||
            spectra.shape(1) != tiles.shape(1) || spectra.shape(2) != tiles.shape(2) ||
            spectra.shape(3) != 2)
            throw std::invalid_argument("Invalid search tiles");
        count = int(tiles.shape(0));
        n = int(tiles.shape(1));
        auto src = tiles.data(), freq = spectra.data();
        int stride = n + 1;
        py::gil_scoped_release release;
        integrals.resize(count * stride * stride);
        pairs.resize(((count + 1) & ~1) * n * n);
        float scale = 1.f / (n * n);
        for (int k = 0; k < count; ++k) {
            auto p = integrals.data() + stride * stride * k;
            auto r = pairs.data() + (k & ~1) * n * n, i = r + n * n;
            for (int x = 0; x < n; ++x) {
                Integral acc;
                for (int y = 0; y < n; ++y) {
                    int t = y * n + x;
                    double v = src[t];
                    acc.sum += v;
                    acc.square += v * v;
                    p[(x + 1) * stride + y + 1] = p[x * stride + y + 1] + acc;
                    if (k & 1) {
                        r[t] -= freq[2 * t + 1] * scale;
                        i[t] += freq[2 * t] * scale;
                    } else {
                        r[t] = freq[2 * t] * scale;
                        i[t] = freq[2 * t + 1] * scale;
                    }
                }
            }
            src += n * n;
            freq += 2 * n * n;
        }
    }

    using Window = std::tuple<int, int, float>;
    std::vector<std::vector<Response>> search(const Floats& spectra, const std::vector<Window>& windows,
                                              std::vector<int> layers, int threads) const {
        if (spectra.ndim() != 4 || spectra.shape(0) != int(windows.size()) || windows.size() > 160 ||
            spectra.shape(1) != n || spectra.shape(2) != n || spectra.shape(3) != 2 || threads < 1 ||
            threads > 16 || layers.size() > size_t(count))
            throw std::invalid_argument("Correlation grid mismatch");
        for (auto [w, h, t] : windows)
            if (w < 1 || w > n || h < 1 || h > n || !std::isfinite(t))
                throw std::invalid_argument("Invalid correlation window");
        auto q = spectra.data();
        std::vector<std::vector<Response>> results(windows.size());
        if (layers.empty() || windows.empty())
            return results;
        py::gil_scoped_release release;
        std::vector<bool> allowed(count + 1);
        for (int k : layers) {
            if (k < 0 || k >= count)
                throw std::invalid_argument("Invalid search layer");
            allowed[k] = true;
        }
        // Each thread owns a workspace and writes only its own query.
        // Returning the responses in query order keeps ties deterministic.
        Transform transform(n);
        int total = int(windows.size());
        threads = std::min(threads, total);
        std::vector<std::vector<float>> buffers(threads, std::vector<float>(5 * n * n));
        for (auto& r : results)
            r.reserve(2 * count);
        parallel_for(total, threads, [&](int j, int id) {
            float* tmp = buffers[id].data();
            auto [w, h, t] = windows[j];
            for (int k = 0; k < count; k += 2) {
                if (!allowed[k] && !allowed[k + 1])
                    continue;
                transform.correlate(pairs.data() + k * n * n, q + 2 * j * n * n, tmp, n - h + 1);
                for (int b = 0; b < 2; ++b)
                    if (allowed[k + b])
                        peaks(tmp + (2 + b) * n * n, w, h, k + b, t, tmp + 4 * n * n, results[j]);
            }
        });
        return results;
    }
};
} // namespace
void bind_streets(py::module_& m) {
    m.def("streets", &streets);
    m.def("traffic", &traffic);
    m.def("spectrum_input", &spectrum_input);
    py::class_<SearchGrid>(m, "SearchGrid")
        .def(py::init<const Floats&, const Floats&>())
        .def("search", &SearchGrid::search);
}
} // namespace boundary
