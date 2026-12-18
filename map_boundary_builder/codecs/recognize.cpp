// Fixed PP-OCRv6 tiny inference for Apple Silicon. The ONNX graph remains
// the source of truth. Its exact digest selects this plan, which uses
// channels-last tensors and a single scratch arena for each reader thread.
#if __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ >= 130300
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>

namespace py = pybind11;
namespace {
using Array = py::array_t<float, py::array::c_style>;

struct Mapping {
    int node, outputs, inputs, kernel;
    size_t offset;
    std::array<size_t, 4> params;
};
#include "tiny_weights.hpp"

struct Tensor {
    int h, w, c;
    float* p;
    int size() const { return h * w * c; }
    float* row(int y) const { return p + y * w * c; }
};
struct Layer {
    int in = 0, out = 0;
    std::vector<float> w;
    const float* bias() const { return w.data() + in * out; }
};

// TensorProto.raw_data is little endian and not necessarily float-aligned.
// Verify the entire file before using the generated index. Fold normalization
// into each kernel and transpose OIHW to HWIO once, off the inference path.
Layer prepare(const Mapping& m, const char* data) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    auto load = [&](size_t offset, int index) {
        float value;
        std::memcpy(&value, data + offset + sizeof(float) * index, sizeof(float));
        return value;
    };
    int n = m.outputs, k = m.inputs * std::max(1, m.kernel);
    Layer result{k, n, {}};
    result.w.resize((k + 1) * n);
    if (m.kernel == 0) {
        std::memcpy(result.w.data(), data + m.offset, k * n * sizeof(float));
        std::memcpy(result.w.data() + k * n, data + m.params[0], n * sizeof(float));
        return result;
    }
    auto [a, b, mu, var] = m.params;
    for (int j = 0; j < n; ++j) {
        float scale = 1, bias = load(a, j);
        if (var) {
            scale = bias / std::sqrt(load(var, j) + 1e-5f);
            bias = load(b, j) - scale * load(mu, j);
        }
        for (int i = 0; i < m.inputs; ++i)
            for (int t = 0; t < m.kernel; ++t) {
                result.w[(t * m.inputs + i) * n + j] =
                    scale * load(m.offset, (j * m.inputs + i) * m.kernel + t);
            }
        result.w[k * n + j] = bias;
    }
    return result;
}

// GELU(x) = max(x,0) - |x| erfc(|x| / sqrt(2)) / 2. Fit the eighth
// root of erfc on [0, 5.8] then square three times. This keeps the tail
// nonnegative, vectorizes with the bias pass and avoids a temporary plane.
inline float gelu(float x) {
    constexpr float coeff[] = {1.f,
                               -0.0997352847f,
                               -0.0348167086f,
                               -0.000734840232f,
                               0.00164251996f,
                               3.63442004e-05f,
                               -6.54127888e-05f,
                               8.11531364e-06f,
                               -3.20630055e-07f};
    float z = std::min(5.8f, std::abs(x));
    float u = coeff[8];
    for (int i = 7; i >= 0; --i)
        u = u * z + coeff[i];
    u *= u;
    u *= u;
    u *= u;
    return std::max(0.f, x) - .5f * z * u;
}
inline float hard_sigmoid(float x) {
    return std::clamp(x * (1.f / 6) + .5f, 0.f, 1.f);
}
enum class Act { None, Residual, Gelu, HardSwish };
template <Act activation>
void add(float* __restrict dst, const float* __restrict b, const float* __restrict skip, int r, int c) {
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < c; ++j) {
            float x = dst[j] + b[j];
            if constexpr (activation == Act::Residual)
                x += skip[j];
            if constexpr (activation == Act::Gelu)
                x = gelu(x);
            if constexpr (activation == Act::HardSwish)
                x *= hard_sigmoid(x);
            dst[j] = x;
        }
        dst += c;
        if constexpr (activation == Act::Residual)
            skip += c;
    }
}
template <Act act = Act::None>
Tensor gemm(const Layer& l, Tensor input, float* output, const float* skip = nullptr) {
    int m = input.h * input.w, n = l.out, k = input.c;
    if (k != l.in)
        throw std::logic_error("Unexpected projection dimensions");
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1, input.p, k, l.w.data(), n, 0.f,
                output, n);
    add<act>(output, l.bias(), skip, m, n);
    return {input.h, input.w, n, output};
}
// The first two layers have a 3x3 kernel and stride 2. An even-sized
// input needs one zero row/column before it and none after it.
Tensor unroll(const Tensor& t, float* dst) {
    int oh = t.h / 2, ow = t.w / 2, oc = t.c * 9;
    for (int y = 0; y < oh; ++y) {
        for (int r = 0; r < 3; ++r) {
            int row = 2 * y + r - 1;
            if (row < 0) {
                for (int x = 0; x < ow; ++x)
                    std::fill_n(dst + (y * ow + x) * oc + r * 3 * t.c, 3 * t.c, 0.f);
                continue;
            }
            const float* q = t.row(row);
            float* first = dst + y * ow * oc + r * 3 * t.c;
            std::fill_n(first, t.c, 0.f);
            std::copy_n(q, 2 * t.c, first + t.c);
            for (int x = 1; x < ow; ++x)
                std::copy_n(q + (2 * x - 1) * t.c, 3 * t.c, first + x * oc);
        }
    }
    return {oh, ow, oc, dst};
}
// Depthwise convolution. Resolve padding once per pixel, then accumulate
// every tap in registers in a single contiguous pass across channels.
template <int C, int K = 3, int H = 3>
Tensor depth(const Layer& l, const Tensor& t, float* __restrict dst, int stride = 1) {
    float* start = dst;
    int ow = t.w, oh = t.h / stride;
    if (l.in != K * H || l.out != C || t.c != C)
        throw std::logic_error("Unexpected depthwise dimensions");
    alignas(64) const float zero[C] = {};
    const float* weights = l.w.data();
    for (int y = 0; y < oh; ++y) {
        for (int x = 0; x < ow; ++x) {
            const float* taps[K * H];
            for (int k = 0; k < H; ++k) {
                int iy = y * stride + k - H / 2;
                for (int r = 0; r < K; ++r) {
                    int ix = x + r - K / 2;
                    taps[k * K + r] =
                        iy >= 0 && iy < t.h && ix >= 0 && ix < ow ? t.row(iy) + ix * C : zero;
                }
            }
            for (int j = 0; j < C; ++j) {
                float v = weights[C * K * H + j];
                for (int i = 0; i < K * H; ++i)
                    v += taps[i][j] * weights[i * C + j];
                dst[j] = v;
            }
            dst += C;
        }
    }
    return {oh, ow, C, start};
}
// Channel attention uses the mean feature vector of the whole line.
void squeeze(Tensor t, const Layer& a, const Layer& b) {
    int c = t.c, size = t.w * t.h;
    if (c > 160 || a.out > 40 || b.out != c)
        throw std::logic_error("Unexpected attention dimensions");
    float pool[160] = {}, tmp[40];
    for (int i = 0; i < size; ++i)
        for (int k = 0; k < c; ++k)
            pool[k] += t.p[i * c + k];
    for (int k = 0; k < c; ++k)
        pool[k] /= size;
    auto mid = gemm(a, {1, 1, c, pool}, tmp);
    for (int k = 0; k < mid.c; ++k)
        tmp[k] = std::max(tmp[k], 0.f);
    gemm(b, mid, pool);
    for (int k = 0; k < c; ++k)
        pool[k] = hard_sigmoid(pool[k]);
    for (int i = 0; i < size; ++i)
        for (int k = 0; k < c; ++k)
            t.p[i * c + k] *= pool[k];
}
Tensor average(Tensor t, float* dst) {
    if (t.c != 160 || t.h != 3)
        throw std::logic_error("Unexpected pooling dimensions");
    int w = t.w / 2;
    for (int x = 0; x < w; ++x) {
        float* q = dst + x * 160;
        for (int k = 0; k < 160; ++k) {
            float s = 0;
            for (int y = 0; y < 3; ++y)
                s += t.row(y)[2 * x * 160 + k] + t.row(y)[(2 * x + 1) * 160 + k];
            q[k] = s / 6;
        }
    }
    return {1, w, 160, dst};
}
class Reader {
    std::vector<std::string> alphabet;
    std::array<Layer, 216> L;

  public:
    explicit Reader(const py::bytes& model) {
        if (PyBytes_GET_SIZE(model.ptr()) != MODEL_BYTES || py::module_::import("hashlib")
                                                                    .attr("sha256")(model)
                                                                    .attr("hexdigest")()
                                                                    .cast<std::string>() != MODEL_DIGEST)
            throw std::invalid_argument("Unrecognized PP-OCRv6 tiny model");
        const char* data = PyBytes_AS_STRING(model.ptr());
        py::str vocab(data + VOCAB_START, VOCAB_BYTES);
        alphabet = vocab.attr("splitlines")().cast<std::vector<std::string>>();
        alphabet.insert(alphabet.begin(), "");
        alphabet.push_back(" ");
        if (alphabet.size() != 6906)
            throw std::invalid_argument("Unexpected vocabulary");
        for (const auto& m : GRAPH)
            L.at(m.node) = prepare(m, data);
    }
    std::pair<std::string, float> read(const Array& image) const {
        if (image.ndim() != 4 || image.shape(0) != 1 || image.shape(1) != 3 || image.shape(2) != 48)
            throw std::invalid_argument("Expected a 1 x 3 x 48 x width line");
        auto width = image.shape(3);
        if (width % 8 || width < 32 || width > 576)
            throw std::invalid_argument("Expected a multiple of 8 in [32,576]");
        int w = static_cast<int>(width);
        const float* p = image.data();
        py::gil_scoped_release release;
        thread_local std::vector<float> space;
        // The largest intermediate is the second unfolded convolution,
        // 12 x (width/4) x 3 x 3 x 24. Reserve three disjoint planes and a
        // separate (width/8) x vocabulary matrix for the final projection.
        int span = w * 648;
        if (space.size() < size_t(span * 3 + w / 8 * 6906))
            space.resize(span * 3 + w / 8 * 6906);
        float* a = space.data();
        float* b = a + span;
        float* c = b + span;
        float* result = c + span;
        for (int i = 0; i < 48 * w; ++i)
            for (int j = 0; j < 3; ++j)
                a[3 * i + j] = p[j * (48 * w) + i];
        Tensor t = gemm<Act::Gelu>(L[0], unroll({48, w, 3, a}, b), a);
        t = gemm(L[8], unroll(t, b), a);
        // Node numbers refer directly to the ONNX graph. Each inverted
        // bottleneck projects nine nodes after expansion. Skip the residual
        // where a stride changes the channel count.
        auto block = [&](int i, bool residual = true) {
            auto expanded = gemm<Act::Gelu>(L[i], t, c);
            t = residual ? gemm<Act::Residual>(L[i + 9], expanded, a, t.p) : gemm(L[i + 9], expanded, a);
        };
        t = depth<48>(L[10], t, b);
        squeeze(t, L[15], L[19]);
        block(25);
        t = depth<48>(L[39], t, b);
        block(42);
        t = depth<48>(L[56], t, b, 2);
        block(59, false);
        t = depth<96>(L[71], t, b);
        squeeze(t, L[76], L[80]);
        block(86);
        t = depth<96>(L[100], t, b);
        block(103);
        t = depth<96>(L[117], t, b, 2);
        block(120, false);
        t = depth<160>(L[132], t, b);
        squeeze(t, L[137], L[141]);
        block(147);
        t = depth<160>(L[161], t, b);
        block(164);
        t = depth<160>(L[178], t, b);
        block(181);
        t = average(t, b);
        t = depth<160, 5, 1>(L[200], t, a);
        for (int i = 0; i < t.size(); ++i)
            a[i] *= hard_sigmoid(a[i]);
        t = gemm<Act::HardSwish>(L[206], t, b);
        t = gemm(L[212], t, a);
        t = gemm(L[215], t, result);
        return decode(result, w / 8);
    }

    // CTC only needs probabilities on emitted characters. A blank or a
    // repeated token can skip the softmax across the entire vocabulary.
    std::pair<std::string, float> decode(float* result, int steps) const {
        int count = 0, last = -1;
        std::string text;
        float score = 0;
        for (int k = 0; k < steps; ++k) {
            float* scores = result + 6906 * k;
            float v;
            int index;
            vDSP_Length best = 0;
            vDSP_maxvi(scores, 1, &v, &best, 6906);
            index = int(best);
            if (index && index != last) {
                text += alphabet.at(index);
                float sum = 0;
                float delta = -v;
                const int cols = 6906;
                vDSP_vsadd(scores, 1, &delta, scores, 1, cols);
                vvexpf(scores, scores, &cols);
                vDSP_sve(scores, 1, &sum, cols);
                if (!(sum > 0.f))
                    throw std::invalid_argument("Unusable glyph distribution");
                score += 1.f / sum;
                ++count;
            }
            last = index;
        }
        return {text, count ? 100 * score / count : 0.f};
    }
};
} // namespace

PYBIND11_MODULE(_boundary_reader, m) {
    py::class_<Reader>(m, "Reader").def(py::init<const py::bytes&>()).def("read", &Reader::read);
}
