// Fixed-graph execution of the packaged PP-OCR detector on ARM64 and x86-64.
// No precision reduction or additional model file. Reuse channels-last
// feature planes and expand only a few patches at a time for convolution.
#include "../native/pixels.hpp"
#include "blas.hpp"
#include "simd.hpp"
#include <algorithm>
#include <bit>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>
namespace py = pybind11;
namespace {
using namespace boundary;
struct Spec {
    int node, out, in, k, stride;
    size_t weights, bias, gamma, beta, mean, var;
    float pre, offset, post, shift;
};
#include "detector_weights.hpp"

struct Plane {
    int h, w, c;
    float* p;
    int size() const { return h * w * c; }
    float* row(int y) const { return p + y * w * c; }
};

struct Layer {
    int out = 0, k = 0, stride = 0, in = 0;
    std::vector<float> w, b;
    float post = 0, shift = 0;
};

Layer prepare(const Spec& s, const char* data) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    auto load = [&](size_t address, int i) {
        if (!address)
            return 0.f;
        float x;
        std::memcpy(&x, data + address + sizeof(float) * i, sizeof(float));
        return x;
    };
    // 2x2 transposed kernels with stride two have no overlapping writes.
    // Treat their four subpixels as output channels in subpixel order.
    bool up = s.k == 2;
    int area = s.k * s.k;
    int n = s.out * (up ? 4 : 1);
    Layer l{s.out, s.k, s.stride, s.in, {}, {}};
    l.post = s.post;
    l.shift = s.shift;
    l.w.resize(s.out * s.in * area);
    l.b.resize(n);
    for (int j = 0; j < s.out; ++j) {
        float scale = s.pre, bias = load(s.bias, j);
        if (s.gamma) {
            scale = load(s.gamma, j) / std::sqrt(load(s.var, j) + 1.e-5f);
            bias = load(s.beta, j) + (bias - load(s.mean, j)) * scale;
        } else
            bias = bias * scale + s.offset;
        for (int t = 0; t < area; ++t) {
            l.b[(up ? t * s.out : 0) + j] = bias;
            for (int i = 0; i < s.in; ++i) {
                int from = (up ? i * s.out + j : j * s.in + i) * area + t;
                int to = up ? i * n + t * s.out + j : (t * s.in + i) * s.out + j;
                l.w[to] = load(s.weights, from) * scale;
            }
        }
    }
    return l;
}

template <bool SWISH, bool RELU>
void finish(float* __restrict dst, int count, int n, const float* __restrict bias, float post,
            float shift) {
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < n; ++j) {
            float x = dst[j] + bias[j];
            if constexpr (SWISH)
                x = (x * std::clamp(x + 3.f, 0.f, 6.f)) * (post / 6) + shift;
            if constexpr (RELU)
                x = std::max(0.f, x);
            dst[j] = x;
        }
        dst += n;
    }
}

void dense(const Layer& l, const float* src, float* dst, int count, bool relu = false) {
    int n = l.out * (l.k == 2 ? 4 : 1), k = l.in;
    multiply(src, l.w.data(), dst, count, n, k);
    if (l.post)
        finish<true, false>(dst, count, n, l.b.data(), l.post, l.shift);
    else if (relu)
        finish<false, true>(dst, count, n, l.b.data(), 0, 0);
    else
        finish<false, false>(dst, count, n, l.b.data(), 0, 0);
}

template <int K, int C> void depth_rows(const Layer& l, Plane input, Plane output, int begin, int end) {
    const int stride = l.stride;
    for (int y = begin; y < end; ++y) {
        float* dst = output.row(y);
        for (int x = 0; x < output.w; ++x) {
            // Keep the whole 3x3 product in registers for interior pixels. The
            // edge path also handles the 5x5 kernels at the coarsest levels.
            if constexpr (K == 3) {
                if (x * stride > 0 && y * stride > 0 && x * stride + 1 < input.w &&
                    y * stride + 1 < input.h) {
                    const float* r0 = input.row(y * stride - 1) + (x * stride - 1) * C;
                    const float *r1 = r0 + input.w * C, *r2 = r1 + input.w * C;
                    const float* weight = l.w.data();
                    for (int j = 0; j < C; j += 4) {
                        auto z = vld1q_f32(l.b.data() + j);
                        z = vfmaq_f32(z, vld1q_f32(r0 + j), vld1q_f32(weight + j));
                        z = vfmaq_f32(z, vld1q_f32(r0 + C + j), vld1q_f32(weight + C + j));
                        z = vfmaq_f32(z, vld1q_f32(r0 + 2 * C + j), vld1q_f32(weight + 2 * C + j));
                        z = vfmaq_f32(z, vld1q_f32(r1 + j), vld1q_f32(weight + 3 * C + j));
                        z = vfmaq_f32(z, vld1q_f32(r1 + C + j), vld1q_f32(weight + 4 * C + j));
                        z = vfmaq_f32(z, vld1q_f32(r1 + 2 * C + j), vld1q_f32(weight + 5 * C + j));
                        z = vfmaq_f32(z, vld1q_f32(r2 + j), vld1q_f32(weight + 6 * C + j));
                        z = vfmaq_f32(z, vld1q_f32(r2 + C + j), vld1q_f32(weight + 7 * C + j));
                        z = vfmaq_f32(z, vld1q_f32(r2 + 2 * C + j), vld1q_f32(weight + 8 * C + j));
                        if (l.post) {
                            auto u =
                                vminq_f32(vdupq_n_f32(6.f),
                                          vmaxq_f32(vdupq_n_f32(0.f), vaddq_f32(z, vdupq_n_f32(3.f))));
                            z = vfmaq_n_f32(vdupq_n_f32(l.shift), vmulq_f32(z, u), l.post / 6);
                        }
                        vst1q_f32(dst + j, z);
                    }
                    dst += C;
                    continue;
                }
            }
            float acc[C];
            std::memcpy(acc, l.b.data(), sizeof(acc));
            int top = y * stride - K / 2, left = x * stride - K / 2;
            for (int r = std::max(0, -top); r < std::min(K, input.h - top); ++r) {
                const float* row = input.row(top + r);
                for (int k = std::max(0, -left); k < std::min(K, input.w - left); ++k) {
                    const float* data = row + (k + left) * C;
                    const float* filter = l.w.data() + (r * K + k) * C;
                    for (int j = 0; j < C; ++j)
                        acc[j] += data[j] * filter[j];
                }
            }
            if (l.post) {
                float post = l.post / 6, shift = l.shift;
                for (int j = 0; j < C; ++j)
                    dst[j] = acc[j] * std::clamp(acc[j] + 3.f, 0.f, 6.f) * post + shift;
            } else
                std::memcpy(dst, acc, sizeof(acc));
            dst += C;
        }
    }
}

// Each convolution strip owns enough scratch for a fixed number of
// patches. A full 1536² input never creates an image-sized patch matrix.
constexpr int BATCH = 256;
constexpr int SCRATCH = BATCH * 96 * 9;
template <int C, int S>
void spatial_rows(const Layer& l, Plane src, Plane dst, int begin, int end, float* scratch, bool relu) {
    int count = 0;
    float* out = dst.row(begin);
    for (int y = begin; y < end; ++y) {
        for (int x = 0; x < dst.w; ++x) {
            float* where = scratch + count * 9 * C;
            int left = x * S - 1, top = y * S - 1;
            for (int j = 0; j < 3; ++j, where += 3 * C) {
                if (top + j < 0 || top + j >= src.h) {
                    std::fill_n(where, C * 3, 0.f);
                    continue;
                }
                const float* row = src.row(top + j);
                if (left >= 0 && left + 2 < src.w)
                    std::memcpy(where, row + left * C, 3 * C * sizeof(float));
                else {
                    std::fill_n(where, 3 * C, 0.f);
                    int a = std::max(0, left), b = std::min(src.w, left + 3);
                    std::memcpy(where + (a - left) * C, row + a * C, (b - a) * C * sizeof(float));
                }
            }
            if (++count == BATCH || (y + 1 == end && x + 1 == dst.w)) {
                multiply(scratch, l.w.data(), out, count, l.out, C * 9);
                if (relu)
                    finish<false, true>(out, count, l.out, l.b.data(), 0, 0);
                else if (C == 3)
                    finish<false, false>(out, count, l.out, l.b.data(), 0, 0);
                out += count * l.out;
                count = 0;
            }
        }
    }
}

void squeeze(Plane t, const Layer& a, const Layer& b, bool skip, int threads) {
    float channel[384] = {}, temp[96], gain[384];
    for (int i = 0; i < t.size(); i += t.c)
        for (int j = 0; j < t.c; ++j)
            channel[j] += t.p[i + j];
    for (int j = 0; j < t.c; ++j)
        channel[j] /= t.h * t.w;
    dense(a, channel, temp, 1, true);
    dense(b, temp, gain, 1);
    float alpha = skip ? .2f : .16666670143604279f;
    for (int j = 0; j < t.c; ++j)
        gain[j] = std::clamp(gain[j] * alpha + .5f, 0.f, 1.f) + int(skip);
    strips(t.h, threads, [&](int begin, int end, int) {
        for (int i = begin * t.w * t.c; i < end * t.w * t.c; i += t.c)
            for (int j = 0; j < t.c; ++j)
                t.p[i + j] *= gain[j];
    });
}
class Detector {
    std::array<Layer, 670> layer;
    std::mutex lock;
    std::unique_ptr<float[]> storage;

  public:
    explicit Detector(const py::bytes& model) {
        if (PyBytes_GET_SIZE(model.ptr()) != LINE_MODEL_SIZE ||
            py::module_::import("hashlib")
                    .attr("sha256")(model)
                    .attr("hexdigest")()
                    .cast<std::string>() != LINE_DIGEST)
            throw std::invalid_argument("Unexpected line detector model");
        for (const auto& s : FILTERS)
            layer[s.node] = prepare(s, PyBytes_AS_STRING(model.ptr()));
    }
    Floats run(const Bytes& image, int w, int h, int threads) {
        RGB input(image);
        if (w <= 0 || h <= 0 || w > 1536 || h > 1536 || w % 32 || h % 32 || threads < 1 || threads > 16)
            throw std::invalid_argument("Invalid detector shape or parallelism");
        Floats probability({h, w});
        float* result = probability.mutable_data();
        py::gil_scoped_release release;
        int n = w * h;
        std::lock_guard guard(lock);
        // One lazily backed allocation per model. Only the pages for this image
        // are touched. The mutex also covers concurrent direct calls from Python.
        // The two largest intermediate maps require 32 channels at half size
        // and 96 at quarter size. Four skip connections fit in another 3 planes.
        constexpr int maxPixels = 1536 * 1536, maxThreads = 16;
        if (!storage)
            storage.reset(new float[17 * maxPixels + maxThreads * SCRATCH]);
        float *p = storage.get(), *q = p + 8 * n, *maps = q + 6 * n, *scratch = maps + 3 * n;
        auto spatial = [&](int index, Plane src, float* data) {
            auto& l = layer[index];
            Plane out{src.h / l.stride, src.w / l.stride, l.out, data};
            strips(out.h, threads, [&](int a, int b, int id) {
                if (l.in == 3)
                    spatial_rows<3, 2>(l, src, out, a, b, scratch + id * SCRATCH, false);
                else
                    spatial_rows<96, 1>(l, src, out, a, b, scratch + id * SCRATCH, index == 662);
            });
            return out;
        };
        auto linear = [&](int index, Plane src, float* data) {
            const auto& l = layer[index];
            Plane out{src.h, src.w, l.out, data};
            strips(out.h, threads,
                   [&](int a, int b, int) { dense(l, src.row(a), out.row(a), (b - a) * src.w); });
            return out;
        };
        auto depth = [&](int index, Plane src, float* data) {
            const auto& l = layer[index];
            Plane out{src.h / l.stride, src.w / l.stride, l.out, data};
            strips(out.h, threads, [&](int a, int b, int) {
                switch (src.c) {
                case 16:
                    depth_rows<3, 16>(l, src, out, a, b);
                    break;
                case 32:
                    depth_rows<3, 32>(l, src, out, a, b);
                    break;
                case 48:
                    depth_rows<3, 48>(l, src, out, a, b);
                    break;
                case 96:
                    depth_rows<3, 96>(l, src, out, a, b);
                    break;
                case 192:
                    depth_rows<5, 192>(l, src, out, a, b);
                    break;
                case 384:
                    depth_rows<5, 384>(l, src, out, a, b);
                    break;
                }
            });
            return out;
        };
        strips(h, threads, [&](int a, int b, int) {
            float sx = float(input.w) / w, sy = float(input.h) / h;
            for (int y = a; y < b; ++y)
                for (int x = 0; x < w; ++x) {
                    auto v = input.bilinear((x + .5f) * sx - .5f, (y + .5f) * sy - .5f);
                    for (int j = 0; j < 3; ++j)
                        q[3 * (y * w + x) + j] = v[2 - j] * (2.f / 255) - 1;
                }
        });
        // The graph node numbers below correspond to the original ONNX file.
        // Alternate the pointwise and depthwise feature planes. Save just the
        // projected pyramid levels at strides 4, 8, 16 and 32.
        Plane t = spatial(234, {h, w, 3, q}, p);
        Plane saved[4];
        int next = 0;
        for (auto [i, j] : {std::pair{236, 249},
                            {262, 265},
                            {278, 291},
                            {304, 307},
                            {320, 333},
                            {346, 349},
                            {362, 375},
                            {388, 401},
                            {414, 427},
                            {440, 453},
                            {466, 475},
                            {488, 507},
                            {520, 533},
                            {546, 559}}) {
            t = depth(i, t, q);
            if (i == 466)
                squeeze(t, layer[470], layer[472], false, threads);
            if (i == 488)
                squeeze(t, layer[502], layer[504], false, threads);
            t = linear(j, t, p);
            if (j == 291 || j == 333 || j == 453 || j == 559) {
                saved[next] = linear(572 + next, t, maps);
                maps += t.h * t.w * std::max(24, saved[next].c);
                ++next;
            }
        }
        // Fuse from coarse to fine. Each saved plane is consumed before
        // reusing its storage for the corresponding 24-channel output.
        Plane coarse{};
        for (int i = 3; i >= 0; --i) {
            int index = 576 + 8 * (3 - i);
            auto f = linear(index, saved[i], i % 2 ? p : q);
            squeeze(f, layer[index + 2], layer[index + 4], true, threads);
            if (i < 3) {
                strips(f.h, threads, [&](int a, int b, int) {
                    for (int y = a; y < b; ++y) {
                        auto dst = f.row(y);
                        auto s = coarse.row(y / 2);
                        for (int x = 0; x < f.w; ++x)
                            for (int j = 0; j < 96; ++j)
                                dst[x * 96 + j] += s[(x / 2) * 96 + j];
                    }
                });
            }
            coarse = f;
            index = 620 + 8 * (3 - i);
            saved[i] = spatial(index, f, saved[i].p);
            squeeze(saved[i], layer[index + 2], layer[index + 4], true, threads);
        }
        // The final branch joins four independently gated feature scales.
        Plane merged{h / 4, w / 4, 96, p};
        strips(merged.h, threads, [&](int a, int b, int) {
            for (int y = a; y < b; ++y)
                for (int x = 0; x < merged.w; ++x) {
                    float* pos = merged.row(y) + x * 96;
                    for (int i = 3; i >= 0; --i)
                        std::memcpy(pos + 24 * (3 - i), saved[i].row(y >> i) + 24 * (x >> i),
                                    24 * sizeof(float));
                }
        });
        // Both transposed convolutions can keep their 2x2 neighborhoods
        // packed. Only the final probabilities need spatial reordering.
        Plane head = spatial(662, merged, q);
        strips(head.h, threads, [&](int a, int b, int) {
            int count = (b - a) * head.w;
            auto tmp = p + a * head.w * 96;
            dense(layer[665], head.row(a), tmp, count, true);
            float* packed = head.row(a);
            dense(layer[669], tmp, packed, count * 4);
            for (int y = a; y < b; ++y)
                for (int x = 0; x < head.w; ++x) {
                    for (int u = 0; u < 2; ++u)
                        for (int v = 0; v < 2; ++v)
                            for (int j = 0; j < 2; ++j)
                                for (int k = 0; k < 2; ++k) {
                                    int at = (y * 4 + u * 2 + j) * w + (x * 4 + v * 2 + k);
                                    result[at] = -*packed++;
                                }
                }
            int len = (b - a) * 4 * w;
            float* dst = result + a * w * 4;
#if defined(__APPLE__)
            vvexpf(dst, dst, &len);
#else
   for(int i=0;i<len;++i)dst[i]=std::exp(dst[i]);
#endif
            for (int i = 0; i < len; ++i)
                dst[i] = 1.f / (1.f + dst[i]);
        });
        return probability;
    }
};
} // namespace
PYBIND11_MODULE(_boundary_detector, m) {
    py::class_<Detector>(m, "Detector").def(py::init<const py::bytes&>()).def("run", &Detector::run);
}
