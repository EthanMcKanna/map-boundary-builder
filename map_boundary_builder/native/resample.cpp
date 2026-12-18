#include "pixels.hpp"

// Keep the horizontal and vertical sums in the same order on every
// architecture. Fusing a multiply with the next add changes rounding
// at half intensities, which can change a thresholded mask.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace boundary {
namespace {

// Map each output cell back to its source interval. Most intervals in
// a screen capture touch only two or three pixels. Only their endpoints
// need individual weights. Match INTER_AREA's cutoff for tiny overlaps.
struct AxisWeights {
    struct Span {
        int first, last;
        float left, right;
    };
    std::vector<Span> spans;
    float whole;

    AxisWeights(int size, int count) {
        spans.reserve(count);
        const double scale = 1.0 / (double(count) / size);
        whole = float(1.0 / scale);
        for (int i = 0; i < count; ++i) {
            double a = i * scale, b = a + scale;
            double width = std::min(size - a, scale);
            int first = int(a), last = std::min(size - 1, int(b));
            if (first + 1 - a <= .001)
                ++first;
            if (b - last <= .001)
                --last;
            float left = float(std::min(1., first + 1 - a) / width);
            float right = float(std::min(1., b - last) / width);
            spans.push_back({first, last, left, right});
        }
    }
};

// A fractional row is shared by at most two output rows. Retaining the
// most recent horizontal result avoids rereading it or storing a pyramid.
template <int channels>
void integrate(const Byte* data, int w, int h, int width, int height, Byte* dest) {
    const AxisWeights x(w, width), y(h, height);
    int cols = channels * width;
    std::vector<float> cache(cols), totals(cols);
    int previous = -1;
    for (auto band : y.spans) {
        for (int j = band.first; j <= band.last; ++j) {
            if (j != previous) {
                auto row = data + channels * w * j;
                float* p = cache.data();
                for (auto span : x.spans) {
                    for (int c = 0; c < channels; ++c) {
                        float value = row[channels * span.first + c] * span.left;
                        for (int i = span.first + 1; i < span.last; ++i)
                            value += row[channels * i + c] * x.whole;
                        if (span.last > span.first)
                            value += row[channels * span.last + c] * span.right;
                        *p++ = value;
                    }
                }
                previous = j;
            }
            if (j == band.first) {
                for (int i = 0; i < cols; ++i)
                    totals[i] = cache[i] * band.left;
            } else {
                float gain = j == band.last ? band.right : y.whole;
                for (int i = 0; i < cols; ++i)
                    totals[i] += cache[i] * gain;
            }
        }
        for (int i = 0; i < cols; ++i)
            dest[i] = Byte(std::nearbyint(std::min(255.f, totals[i])));
        dest += cols;
    }
}

Bytes shrink(const Bytes& input, int width, int height) {
    if (input.ndim() != 2 && !(input.ndim() == 3 && input.shape(2) == 3))
        throw std::invalid_argument("Expected a grayscale or RGB image");
    check_size(input.shape(1), input.shape(0));
    int w = input.shape(1), h = input.shape(0);
    if (width < 1 || height < 1 || width > w || height > h)
        throw std::invalid_argument("Invalid reduction size");
    bool rgb = input.ndim() == 3;
    Bytes out = rgb ? Bytes({height, width, 3}) : Bytes({height, width});
    auto dst = out.mutable_data();
    auto src = input.data();
    {
        py::gil_scoped_release unlock;
        if (rgb)
            integrate<3>(src, w, h, width, height, dst);
        else
            integrate<1>(src, w, h, width, height, dst);
    }
    return out;
}
} // namespace

void bind_resample(py::module_& m) {
    m.def("shrink", &shrink);
}
} // namespace boundary
