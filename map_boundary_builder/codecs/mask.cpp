// Residual U-Net for the packaged 416px mask. Winograd F(4x4,3x3)
// replaces 144 products per output tile and channel pair with 36.
// All activation, bias, interpolation and matrix arithmetic uses FP32.
#include "../native/pixels.hpp"
#include "blas.hpp"
#include "simd.hpp"
#include <bit>
#include <cstring>
#include <memory>
#include <mutex>
namespace py = pybind11;
namespace {
using namespace boundary;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
struct Spec {
    int out, in, kernel;
    size_t addr, bias;
};
#include "mask_weights.hpp"

// The decoder consumes its own encoder skip in place. These dimensions
// also establish the bounds of the matrix scratch space and residuals.
constexpr int side = 416, pixels = side * side;
constexpr std::array<int, 5> channels{40, 80, 160, 240, 320};
static_assert([] {
    int last = 3;
    for (int j = 0; j < 9; ++j) {
        int c = channels[std::min(j, 8 - j)], in = j <= 4 ? last : last + c;
        auto check = [](Spec t, int k, int i, int o) {
            return t.kernel == k && t.in == i && t.out == o && t.addr > 0 &&
                   t.addr + sizeof(float) * k * k * i * o <= MODEL_SIZE &&
                   t.bias + sizeof(float) * o <= MODEL_SIZE;
        };
        if (!check(weights[3 * j], 3, in, c) || !check(weights[3 * j + 1], 3, c, c) ||
            !check(weights[3 * j + 2], 1, in, c) || weights[3 * j + 2].bias)
            return false;
        last = c;
    }
    auto head = weights.back();
    return head.in == 40 && head.out == 1 && head.kernel == 1 &&
           head.addr + 40 * sizeof(float) <= MODEL_SIZE && head.bias + sizeof(float) <= MODEL_SIZE;
}());
struct Conv {
    int in, out;
    std::unique_ptr<float[]> w;
    std::vector<float> b;
};
using V = float32x4_t;
// Transform filters once using G g G^T, then pack by transform coordinate.
constexpr double G[6][3] = {{.25, 0, 0},
                            {-1. / 6, -1. / 6, -1. / 6},
                            {-1. / 6, 1. / 6, -1. / 6},
                            {1. / 24, 1. / 12, 1. / 6},
                            {1. / 24, -1. / 12, 1. / 6},
                            {0, 0, 1}};
void allocate(Conv& t, Spec spec, const char* bytes) {
    t.in = std::max(4, spec.in);
    t.out = spec.out;
    t.w = std::make_unique_for_overwrite<float[]>(t.out * t.in * (spec.kernel == 3 ? 36 : 1));
    t.b.resize(t.out);
    if (spec.bias)
        std::memcpy(t.b.data(), bytes + spec.bias, t.out * sizeof(float));
}
void prepare(Conv& t, Spec spec, const char* bytes, int id, int chunks) {
    int in = t.in, out = t.out;
    for (int b = in * id / chunks; b < in * (id + 1) / chunks; ++b)
        for (int a = 0; a < out; ++a) {
            if (b >= spec.in) {
                if (spec.kernel == 1)
                    t.w[b * out + a] = 0;
                else
                    for (int r = 0; r < 36; ++r)
                        t.w[(r * in + b) * out + a] = 0;
                continue;
            }
            int i = spec.in * a + b;
            if (spec.kernel == 1) {
                std::memcpy(&t.w[b * out + a], bytes + spec.addr + sizeof(float) * i, sizeof(float));
                continue;
            }
            float q[9];
            std::memcpy(q, bytes + spec.addr + 9 * sizeof(float) * i, sizeof(q));
            double z[6][3];
            for (int u = 0; u < 6; ++u)
                for (int j = 0; j < 3; ++j)
                    z[u][j] = G[u][0] * q[j] + G[u][1] * q[j + 3] + G[u][2] * q[j + 6];
            for (int u = 0; u < 6; ++u)
                for (int v = 0; v < 6; ++v)
                    t.w[((u * 6 + v) * in + b) * out + a] =
                        float(G[v][0] * z[u][0] + G[v][1] * z[u][1] + G[v][2] * z[u][2]);
        }
}
// Evaluate exp(-x) on a reduced interval [-log(2)/2, log(2)/2]
// and restore the power of two in the exponent bits.
inline V silu(V x) {
    V t = vmaxq_f32(vdupq_n_f32(-80), vminq_f32(vdupq_n_f32(80), -x));
    V q = vrndnq_f32(t * 1.44269504089f);
    V u = vfmsq_n_f32(t, q, .69314575195f);
    u = vfmsq_n_f32(u, q, 1.42860677e-6f);
    V a = vdupq_n_f32(1.f / 120) + u * (1.f / 720);
    a = vfmaq_f32(vdupq_n_f32(1.f / 24), u, a);
    a = vfmaq_f32(vdupq_n_f32(1.f / 6), u, a);
    a = vfmaq_f32(vdupq_n_f32(.5f), u, a);
    a = vfmaq_f32(vdupq_n_f32(1.f), u, a);
    a = vfmaq_f32(vdupq_n_f32(1.f), u, a);
    V scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(q), vdupq_n_s32(127)), 23));
    return vdivq_f32(x, vfmaq_f32(vdupq_n_f32(1.f), a, scale));
}

// Separable input (B^T) and output (A^T) transforms. Each lane
// is a channel from one pixel of a channels-last plane.
inline void bt(const V* d, V* y) {
    V a = vfmsq_n_f32(d[4], d[2], 4.f), b = vfmsq_n_f32(d[3], d[1], 4.f);
    V c = d[4] - d[2], e = (d[3] - d[1]) * 2.f;
    y[0] = vfmsq_n_f32(vfmaq_n_f32(d[4], d[0], 4.f), d[2], 5.f);
    y[1] = a + b;
    y[2] = a - b;
    y[3] = c + e;
    y[4] = c - e;
    y[5] = vfmsq_n_f32(vfmaq_n_f32(d[5], d[1], 4.f), d[3], 5.f);
}
inline void at(const V* d, V* y) {
    V a = d[1] + d[2], b = d[1] - d[2], c = d[3] + d[4], e = d[3] - d[4];
    y[0] = d[0] + a + c;
    y[1] = vfmaq_n_f32(b, e, 2.f);
    y[2] = vfmaq_n_f32(a, c, 4.f);
    y[3] = vfmaq_n_f32(b, e, 8.f) + d[5];
}
constexpr int batch = 96;
struct Work {
    std::unique_ptr<float[]> a = std::make_unique_for_overwrite<float[]>(36 * batch * 560);
    std::unique_ptr<float[]> b = std::make_unique_for_overwrite<float[]>(36 * batch * 320);
};

template <bool pad>
inline void transform(const float* p, int n, int c, int y, int x, float* dst, int stride) {
    for (int i = 0; i < c; i += 4) {
        V t[6][6];
        for (int u = 0; u < 6; ++u) {
            V a[6], b[6];
            for (int v = 0; v < 6; ++v)
                a[v] = (!pad || (unsigned(y + u) < unsigned(n) && unsigned(x + v) < unsigned(n)))
                           ? vld1q_f32(p + ((y + u) * n + x + v) * c + i)
                           : vdupq_n_f32(0);
            bt(a, b);
            for (int j = 0; j < 6; ++j)
                t[j][u] = b[j];
        }
        for (int j = 0; j < 6; ++j) {
            V d[6];
            bt(t[j], d);
            for (int k = 0; k < 6; ++k)
                vst1q_f32(dst + (k * 6 + j) * stride + i, d[k]);
        }
    }
}
template <bool resid>
inline void inverse(const float* p, int stride, int n, int c, int y, int x, const float* bias,
                    float* dst) {
    for (int i = 0; i < c; i += 4) {
        V t[4][6];
        for (int u = 0; u < 6; ++u) {
            V a[6], b[4];
            for (int j = 0; j < 6; ++j)
                a[j] = vld1q_f32(p + (u * 6 + j) * stride + i);
            at(a, b);
            for (int j = 0; j < 4; ++j)
                t[j][u] = b[j];
        }
        V bv = vld1q_f32(bias + i);
        for (int j = 0; j < 4 && x + j < n; ++j) {
            V d[4];
            at(t[j], d);
            for (int k = 0; k < 4 && y + k < n; ++k) {
                float* v = dst + ((y + k) * n + x + j) * c + i;
                V z = d[k] + bv;
                if constexpr (resid)
                    z += vld1q_f32(v);
                vst1q_f32(v, silu(z));
            }
        }
    }
}

// 2x bilinear sampling with half-pixel centers. Six samples of a
// Winograd tile need just four coarse samples along each axis. Clamp
// at the edge of the coarse image, then zero-pad the *upsampled* one.
inline void lift(const V* d, V* out, bool first, bool last) {
    V z[6];
    for (int j = 0; j < 3; ++j) {
        z[2 * j] = vfmaq_n_f32(d[j + 1], d[j], 3.f) * .25f;
        z[2 * j + 1] = vfmaq_n_f32(d[j], d[j + 1], 3.f) * .25f;
    }
    if (first)
        z[0] = vdupq_n_f32(0);
    if (last)
        z[5] = vdupq_n_f32(0);
    bt(z, out);
}
template <bool pad>
inline void transform_lift(const float* p, int n, int c, int y, int x, float* dst, int stride) {
    int w = n / 2, r = (y - 1) / 2, l = (x - 1) / 2;
    const float* patch[4][4];
    for (int u = 0; u < 4; ++u)
        for (int v = 0; v < 4; ++v) {
            int a = pad ? std::clamp(r + u, 0, w - 1) : r + u;
            int b = pad ? std::clamp(l + v, 0, w - 1) : l + v;
            patch[u][v] = p + (a * w + b) * c;
        }
    for (int i = 0; i < c; i += 4) {
        V t[6][4];
        for (int u = 0; u < 4; ++u) {
            V a[4], b[6];
            for (int v = 0; v < 4; ++v)
                a[v] = vld1q_f32(patch[u][v] + i);
            lift(a, b, pad && x < 0, pad && x + 6 > n);
            for (int j = 0; j < 6; ++j)
                t[j][u] = b[j];
        }
        for (int j = 0; j < 6; ++j) {
            V d[6];
            lift(t[j], d, pad && y < 0, pad && y + 6 > n);
            for (int k = 0; k < 6; ++k)
                vst1q_f32(dst + (k * 6 + j) * stride + i, d[k]);
        }
    }
}

template <bool pad>
inline void input_tile(const float* p, const float* skip, int n, int k, int c, int y, int x, float* dst,
                       int stride) {
    if (skip) {
        transform_lift<pad>(p, n, k - c, y, x, dst, stride);
        transform<pad>(skip, n, c, y, x, dst + k - c, stride);
    } else
        transform<pad>(p, n, k, y, x, dst, stride);
}

template <bool resid>
void conv(const Conv& t, const float* p, float* dst, int n, int threads, Work* workspace,
          const float* skip = nullptr) {
    int tiles = (n + 3) / 4;
    strips(tiles * tiles, threads, [&](int begin, int end, int id) {
        int k = t.in, c = t.out;
        float* a = workspace[id].a.get();
        float* b = workspace[id].b.get();
        for (int start = begin; start < end; start += batch) {
            int m = std::min(end - start, batch);
            for (int j = 0; j < m; ++j) {
                int y = ((start + j) / tiles) * 4 - 1, x = ((start + j) % tiles) * 4 - 1;
                if (y >= 0 && x >= 0 && y + 6 <= n && x + 6 <= n)
                    input_tile<false>(p, skip, n, k, c, y, x, a + j * k, m * k);
                else
                    input_tile<true>(p, skip, n, k, c, y, x, a + j * k, m * k);
            }
            for (int r = 0; r < 36; ++r)
                multiply(a + r * m * k, t.w.get() + r * k * c, b + r * m * c, m, c, k);
            for (int j = 0; j < m; ++j)
                inverse<resid>(b + j * c, m * c, n, c, (start + j) / tiles * 4, (start + j) % tiles * 4,
                               t.b.data(), dst);
        }
    });
}
void down(const float* src, float* dst, int n, int c, int threads) {
    strips(n, threads, [&](int lo, int hi, int) {
        for (int y = lo; y < hi; ++y)
            for (int x = 0; x < n; ++x) {
                auto a = src + (4 * y * n + 2 * x) * c;
                auto b = a + n * 2 * c;
                for (int k = 0; k < c; k += 4)
                    vst1q_f32(dst + (y * n + x) * c + k,
                              vmaxq_f32(vmaxq_f32(vld1q_f32(a + k), vld1q_f32(a + c + k)),
                                        vmaxq_f32(vld1q_f32(b + k), vld1q_f32(b + c + k))));
            }
    });
}
// Projection and linear interpolation commute. Project the coarse
// plane before upsampling, add the skip projection directly into its
// old storage and avoid materializing a 416x416x120 concatenation.
void project(const Conv& params, const float* prev, float* dst, float* coarse, int n, int threads,
             Work* workspace) {
    int c = params.out, in = params.in - c, w = n / 2;
    strips(w * w, threads, [&](int lo, int hi, int) {
        multiply(prev + lo * in, params.w.get(), coarse + lo * c, hi - lo, c, in);
    });
    strips(n, threads, [&](int lo, int hi, int id) {
        for (int y = lo; y < hi; ++y) {
            auto a = coarse + y / 2 * w * c;
            auto b = coarse + std::clamp(y / 2 + (y % 2 ? 1 : -1), 0, w - 1) * w * c;
            auto skip = workspace[id].b.get();
            multiply(dst + y * n * c, params.w.get() + in * c, skip, n, c, c);
            for (int x = 0; x < n; ++x) {
                auto out = dst + (y * n + x) * c;
                auto i = x / 2 * c, j = std::clamp(x / 2 + (x % 2 ? 1 : -1), 0, w - 1) * c;
                for (int k = 0; k < c; k += 4) {
                    V z = vfmaq_n_f32(vld1q_f32(b + i + k), vld1q_f32(a + i + k), 3);
                    V v = vfmaq_n_f32(vld1q_f32(b + j + k), vld1q_f32(a + j + k), 3);
                    vst1q_f32(out + k,
                              vfmaq_n_f32(vld1q_f32(skip + x * c + k), vfmaq_n_f32(v, z, 3), .0625f));
                }
            }
        }
    });
}
class Net {
    std::array<Conv, 28> params;
    std::vector<Work> work;
    std::mutex lock;

    std::unique_ptr<float[]> scratch;

  public:
    explicit Net(const py::bytes& model, int threads) {
        if (threads < 1 || threads > 8)
            throw std::invalid_argument("Invalid mask thread count");
        if (PyBytes_GET_SIZE(model.ptr()) != MODEL_SIZE || py::module_::import("hashlib")
                                                                   .attr("sha256")(model)
                                                                   .attr("hexdigest")()
                                                                   .cast<std::string>() != MODEL_SHA)
            throw std::invalid_argument("Unexpected mask model");
        auto data = PyBytes_AS_STRING(model.ptr());
        py::gil_scoped_release release;
        for (int j = 0; j < 28; ++j)
            allocate(params[j], weights[j], data);
        strips(threads, threads, [&](int, int, int id) {
            for (int j = 0; j < 28; ++j)
                prepare(params[j], weights[j], data, id, threads);
        });
    }
    Floats run(Floats image, int threads) {
        if (image.ndim() != 4 || image.shape(0) != 1 || image.shape(1) != 3 || image.shape(2) != side ||
            image.shape(3) != side || threads < 1 || threads > 8 ||
            reinterpret_cast<uintptr_t>(image.data()) % alignof(float))
            throw std::invalid_argument(
                "Expected a 1x3x416x416 float image and one to eight mask threads");
        Floats logits({1, 1, side, side});
        auto src = image.data();
        auto output = logits.mutable_data();
        py::gil_scoped_release release;
        std::lock_guard guard(lock);
        if (work.size() < size_t(threads))
            work.resize(threads);
        // in pixels: pooled input or projected coarse plane <=10,
        // intermediate <=40, encoder pyramid 40+20+10+3.75+1.25.
        if (!scratch)
            scratch = std::make_unique_for_overwrite<float[]>(pixels * 128);
        float *input = scratch.get(), *tmp = input + pixels * 10, *base = tmp + pixels * 40;
        strips(pixels, threads, [&](int lo, int hi, int) {
            for (int i = lo; i < hi; ++i) {
                input[i * 4] = src[i];
                input[i * 4 + 1] = src[pixels + i];
                input[i * 4 + 2] = src[2 * pixels + i];
                input[i * 4 + 3] = 0;
            }
        });
        float *prev = nullptr, *stage[9];
        int lastc = 0;
        for (int j = 0; j < 9; ++j) {
            auto &a = params[3 * j], &b = params[3 * j + 1], &c = params[3 * j + 2];
            int n = side >> std::min(j, 8 - j);
            float* dst;
            if (j > 4) {
                dst = stage[8 - j];
                conv<false>(a, prev, tmp, n, threads, work.data(), dst);
                project(c, prev, dst, input, n, threads, work.data());
            } else {
                stage[j] = dst = base;
                base += n * n * a.out;
                if (j)
                    down(prev, input, n, lastc, threads);
                strips(n * n, threads, [&](int lo, int hi, int) {
                    multiply(input + lo * c.in, c.w.get(), dst + lo * c.out, hi - lo, c.out, c.in);
                });
                conv<false>(a, input, tmp, n, threads, work.data());
            }
            conv<true>(b, tmp, dst, n, threads, work.data());
            prev = dst;
            lastc = a.out;
        }
        auto& head = params[27];
        strips(pixels, threads, [&](int lo, int hi, int) {
            for (int u = lo; u < hi; ++u) {
                V v = vdupq_n_f32(0);
                for (int k = 0; k < 40; k += 4)
                    v = vfmaq_f32(v, vld1q_f32(prev + 40 * u + k), vld1q_f32(head.w.get() + k));
                output[u] = vaddvq_f32(v) + head.b[0];
            }
        });
        return logits;
    }
};
} // namespace
PYBIND11_MODULE(_boundary_mask, m) {
    m.attr("MODEL_SHA") = MODEL_SHA;
    py::class_<Net>(m, "Net").def(py::init<const py::bytes&, int>()).def("run", &Net::run);
}
