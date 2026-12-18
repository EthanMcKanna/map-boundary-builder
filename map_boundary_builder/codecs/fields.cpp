// Small fully convolutional maps and caption readers. Weight addresses,
// skip connections and operator shapes are for exact packaged ONNX bytes.
// Keep the image channels contiguous. Only pack a strip of patches before
// each matrix multiply, including on the upsampled side of a skip.
#include "../native/pixels.hpp"
#include "blas.hpp"
#include <bit>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>

namespace {
using namespace boundary;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);

struct Layer {
    int in, out, h, w, sy, sx, py, px, skip;
    size_t weights, bias;
};
struct Graph {
    std::string_view hash, name;
    size_t size;
    float center, scale;
    bool reading;
    std::span<const Layer> layers;
};
#include "field_weights.hpp"

constexpr int patches = 192;
static_assert([] {
    for (auto& graph : graphs) {
        auto net = graph.layers;
        int channels = net.front().in;
        for (int i = 0; i < int(net.size()); ++i) {
            auto l = net[i];
            if (l.skip >= 0) {
                if (l.skip >= i || l.h != 1 || l.w != 1 || l.sy != 1 || l.sx != 1)
                    return false;
                channels += net[l.skip].out;
            }
            if (l.in != channels || l.h <= 0 || l.w <= 0 || l.sy <= 0 || l.sx <= 0 ||
                l.weights + sizeof(float) * l.in * l.h * l.w * l.out > graph.size ||
                l.bias + sizeof(float) * l.out > graph.size)
                return false;
            channels = l.out;
        }
        if (!graph.reading && channels % 4)
            return false;
    }
    return true;
}());

struct Kernel {
    Layer spec;
    std::vector<float> weights, bias;

    Kernel(const Layer& s, const char* data) : spec(s) {
        weights.resize(s.h * s.w * s.in * s.out);
        bias.resize(s.out);
        std::memcpy(bias.data(), data + s.bias, sizeof(float) * s.out);
        for (int tap = 0; tap < s.h * s.w; ++tap)
            for (int a = 0; a < s.in; ++a)
                for (int b = 0; b < s.out; ++b) {
                    auto source = (b * s.in + a) * s.h * s.w + tap;
                    auto dest = (tap * s.in + a) * s.out + b;
                    std::memcpy(&weights[dest], data + s.weights + sizeof(float) * source,
                                sizeof(float));
                }
    }
};

struct Shape {
    int h, w, c;
    size_t start = 0;
    size_t size() const { return size_t(h) * w * c; }
    size_t end() const { return start + size(); }
};

// Reuse a plane as soon as its last consumer has finished. Encoder
// activations live until the corresponding decoder stage reads them.
struct Layout {
    std::vector<Shape> planes;
    size_t capacity = 0;
    int scratch = 0;

    Layout(std::span<const Layer> net, int h, int w) {
        std::vector<int> last(net.size() + 1);
        for (int i = 0; i < int(net.size()); ++i)
            last[i] = i;
        for (int i = 0; i < int(net.size()); ++i)
            if (net[i].skip >= 0)
                last[net[i].skip + 1] = i;
        planes.push_back({h, w, net.front().in});
        capacity = planes[0].size();
        for (int i = 0; i < int(net.size()); ++i) {
            auto s = net[i];
            if (s.skip >= 0) {
                h *= 2;
                w *= 2;
                auto& skip = planes[s.skip + 1];
                if (h != skip.h || w != skip.w)
                    throw std::invalid_argument("Image dimensions must match the encoder stride");
            } else {
                h = (h + 2 * s.py - s.h) / s.sy + 1;
                w = (w + 2 * s.px - s.w) / s.sx + 1;
            }
            if (h <= 0 || w <= 0)
                throw std::invalid_argument("Tensor is too small");
            Shape dst{h, w, s.out};
            for (int j = 0; j <= i; ++j) {
                const auto& src = planes[j];
                if (last[j] >= i && dst.start < src.end() && dst.end() > src.start) {
                    dst.start = src.end();
                    j = -1;
                }
            }
            planes.push_back(dst);
            capacity = std::max(capacity, dst.end());
            scratch = std::max(scratch, patches * s.in * s.w * s.h);
        }
    }
};

template <int fixed = 0>
void pack(const float* x, const Shape& src, float* row, int y, int u, int count, const Layer& s) {
    int top = y * s.sy - s.py;
    int left = u * s.sx - s.px;
    int step = fixed ? fixed : s.w * src.c;
    for (int k = 0; k < s.h; ++k) {
        int v = top + k;
        float* dst = row + k * step;
        if (v < 0 || v >= src.h) {
            for (int j = 0; j < count; ++j)
                std::fill_n(dst + j * step * s.h, step, 0.f);
            continue;
        }
        const float* pixels = x + v * src.w * src.c;
        for (int j = 0, a = left; j < count; ++j, a += s.sx) {
            auto p = dst + j * step * s.h;
            if (a >= 0 && a + s.w <= src.w) {
                std::memcpy(p, pixels + a * src.c, sizeof(float) * step);
            } else {
                std::fill_n(p, step, 0.f);
                int begin = std::max(0, a), end = std::min(a + s.w, src.w);
                if (end > begin)
                    std::memcpy(p + (begin - a) * src.c, pixels + begin * src.c,
                                sizeof(float) * (end - begin) * src.c);
            }
        }
    }
}

void apply(const Kernel& k, const Layout& layout, int i, float* planes, float* work, int threads) {
    auto s = k.spec;
    auto src = layout.planes[i], dst = layout.planes[i + 1];
    const float* x = planes + src.start;
    float* out = planes + dst.start;
    bool last = i + 2 == int(layout.planes.size());
    int depth = s.h * s.w * s.in;
    bool direct = s.skip < 0 && s.h == 1 && s.w == 1 && s.sx == 1 && s.sy == 1;
    int blocks = (dst.h * dst.w + patches - 1) / patches;
    strips(blocks, threads, [&](int lo, int hi, int slot) {
        float* block = work + slot * layout.scratch;
        for (int t = lo; t < hi; ++t) {
            int offset = t * patches, length = std::min(patches, dst.w * dst.h - offset);
            if (!direct) {
                // Pack across row boundaries to amortize small matrix calls.
                for (int done = 0; done < length;) {
                    int y = (offset + done) / dst.w, u = (offset + done) % dst.w;
                    int len = std::min(length - done, dst.w - u);
                    float* a = block + done * depth;
                    if (s.skip >= 0) {
                        auto side = layout.planes[s.skip + 1];
                        auto skip = planes + side.start + (offset + done) * side.c;
                        auto z = x + y / 2 * src.w * src.c;
                        for (int j = 0; j < len; ++j) {
                            std::memcpy(a + j * s.in, skip + j * side.c, sizeof(float) * side.c);
                            std::memcpy(a + j * s.in + side.c, z + (u + j) / 2 * src.c,
                                        sizeof(float) * src.c);
                        }
                    } else {
                        // Constant row lengths let the compiler vectorize typical patches.
                        switch (s.w * src.c) {
                        case 12:
                            pack<12>(x, src, a, y, u, len, s);
                            break;
                        case 48:
                            pack<48>(x, src, a, y, u, len, s);
                            break;
                        case 60:
                            pack<60>(x, src, a, y, u, len, s);
                            break;
                        case 72:
                            pack<72>(x, src, a, y, u, len, s);
                            break;
                        case 96:
                            pack<96>(x, src, a, y, u, len, s);
                            break;
                        default:
                            pack(x, src, a, y, u, len, s);
                        }
                    }
                    done += len;
                }
            }
            auto result = out + offset * s.out;
            multiply(direct ? x + offset * depth : block, k.weights.data(), result, length, s.out,
                     depth);
            for (int j = 0; j < length; ++j) {
                float* r = result + j * s.out;
                for (int c = 0; c < s.out; ++c) {
                    float v = r[c] + k.bias[c];
                    r[c] = last ? v : std::max(0.f, v);
                }
            }
        }
    });
}

class FieldNetwork {
    const Graph* graph = nullptr;
    std::vector<Kernel> kernels;
    // One shared buffer for a model regardless of concurrent callers.
    // Wait without the GIL. Independent models can run in parallel.
    std::mutex mutex;
    size_t capacity = 0;
    std::unique_ptr<float[]> memory;

  public:
    explicit FieldNetwork(const py::bytes& file) {
        auto digest =
            py::module_::import("hashlib").attr("sha256")(file).attr("hexdigest")().cast<std::string>();
        for (const auto& g : graphs) {
            if (g.size == size_t(PyBytes_GET_SIZE(file.ptr())) && g.hash == digest) {
                graph = &g;
                break;
            }
        }
        if (!graph)
            throw std::invalid_argument("Unknown field model");
        for (const auto& spec : graph->layers)
            kernels.emplace_back(spec, PyBytes_AS_STRING(file.ptr()));
    }

    std::string name() const { return std::string(graph->name); }

    Floats run(const Floats& input, int threads) {
        if (threads < 1 || threads > 32)
            throw std::invalid_argument("Expected 1 to 32 field workers");
        int c = graph->layers.front().in;
        if (input.ndim() != 4 || input.shape(1) != c || input.shape(0) < 1 || input.shape(0) > 256 ||
            input.size() > 32000000)
            throw std::invalid_argument("Expected a batch of channels-first tensors");
        check_size(input.shape(3), input.shape(2));
        int h = input.shape(2), w = input.shape(3), n = input.shape(0);
        // Every reduction before the first skip must divide both axes.
        // The number of convolutions at a given resolution can vary.
        int stride = 1;
        for (const auto& layer : graph->layers) {
            if (layer.skip >= 0)
                break;
            stride *= layer.sy;
        }
        if (h * w > 4194304 || (graph->reading ? h != 32 : h % stride || w % stride) ||
            (graph->name == "corner" && w != 40))
            throw std::invalid_argument("Unexpected input size for field model");
        Layout layout(graph->layers, h, w);
        auto last = layout.planes.back();
        std::vector<py::ssize_t> shape;
        if (graph->reading) {
            if (last.h != 1)
                throw std::invalid_argument("Expected one output row");
            shape = {n, last.w, last.c};
        } else {
            if (last.w * 2 != w || last.h * 2 != h)
                throw std::invalid_argument("Unexpected output resolution");
            shape = {n, last.c / 4, h, w};
        }
        Floats result(shape);
        auto out = result.mutable_data();
        auto x = input.data();
        py::gil_scoped_release release;
        std::lock_guard lock(mutex);
        size_t needed = layout.capacity + threads * layout.scratch;
        if (needed > capacity) {
            memory = std::make_unique_for_overwrite<float[]>(needed);
            capacity = needed;
        }
        auto p = memory.get();
        auto work = p + layout.capacity;
        for (int b = 0; b < n; ++b) {
            for (int j = 0; j < c; ++j)
                for (int i = 0; i < h * w; ++i)
                    p[i * c + j] = (x[(b * c + j) * h * w + i] - graph->center) / graph->scale;
            for (int i = 0; i < int(kernels.size()); ++i)
                apply(kernels[i], layout, i, p, work, threads);
            auto y = p + last.start;
            if (graph->reading) {
                std::memcpy(out, y, sizeof(float) * last.size());
            } else {
                // DepthToSpace (CRD), block size two.
                for (int channel = 0; channel < last.c / 4; ++channel)
                    for (int v = 0; v < last.h; ++v)
                        for (int u = 0; u < last.w; ++u) {
                            auto block = y + (v * last.w + u) * last.c + 4 * channel;
                            auto dst = out + (channel * h + v * 2) * w + u * 2;
                            dst[0] = block[0];
                            dst[1] = block[1];
                            dst[w] = block[2];
                            dst[w + 1] = block[3];
                        }
            }
            out += last.size();
        }
        return result;
    }
};
} // namespace

PYBIND11_MODULE(_boundary_fields, m) {
    pybind11::class_<FieldNetwork>(m, "Net", pybind11::module_local())
        .def(pybind11::init<const pybind11::bytes&>())
        .def_property_readonly("name", &FieldNetwork::name)
        .def("run", &FieldNetwork::run);
}
