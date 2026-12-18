#include "pixels.hpp"

#include <pybind11/stl.h>

#include <functional>
#include <numbers>
#include <string>

namespace boundary {
namespace {

// The detector returns the inner part of each line. Recover a rotated
// rectangle directly on the probability grid and expand it by its stroke
// scale. Sample the actual glyphs from the original image, never this grid.
using Box = std::array<float, 6>; // cx, cy, width, height, angle, score

// A second SVG render assigns each text node its own encoded colour.
// Only a change at visible glyphs counts. The original image may already
// contain any of the encoded colours, or have text the colour of its paper.
std::vector<std::array<int, 5>> text_extents(const Bytes& image, const Bytes& marked, int count) {
    RGB src(image), keys(marked);
    if (src.w != keys.w || src.h != keys.h || count < 0 || count > 1024)
        throw std::invalid_argument("Invalid labelled rendering");
    py::gil_scoped_release release;
    struct Ink {
        int left = 65536, top = 65536, right = -1, bottom = -1;
        int hits = 0, edges = 0;
    };
    std::vector<Ink> boxes(count);
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x) {
            const Byte* p = keys.at(x, y);
            if (p[0] != 211 || (p[1] & 7) != 4 || (p[2] & 7) != 4)
                continue;
            int id = (p[1] >> 3) * 32 + (p[2] >> 3);
            if (id >= count)
                continue;
            const Byte* a = src.at(x, y);
            if (std::equal(p, p + 3, a))
                continue;
            auto& box = boxes[id];
            ++box.hits;
            box.left = std::min(box.left, x);
            box.right = std::max(box.right, x);
            box.top = std::min(box.top, y);
            box.bottom = std::max(box.bottom, y);
            int v = luma(a);
            if ((x >= 2 && std::abs(luma(a - 6) - v) >= 18) ||
                (x + 2 < src.w && std::abs(luma(a + 6) - v) >= 18) ||
                (y >= 2 && std::abs(luma(src.at(x, y - 2)) - v) >= 18) ||
                (y + 2 < src.h && std::abs(luma(src.at(x, y + 2)) - v) >= 18))
                ++box.edges;
        }
    std::vector<std::array<int, 5>> result;
    for (int id = 0; id < count; ++id) {
        const auto& b = boxes[id];
        int w = b.right - b.left + 1, h = b.bottom - b.top + 1;
        if (w >= 4 && h >= 3 && b.edges >= 3 && 10 * b.edges >= b.hits &&
            b.hits >= std::max(4, (w + h) / 12) && int64_t(b.hits) * 100 >= w * h)
            result.push_back({id, b.left, b.top, w, h});
    }
    return result;
}

Box measure(const std::vector<int>& pixels, const float* prob, int stride, float sx, float sy) {
    double x = 0, y = 0, xx = 0, xy = 0, yy = 0, total = 0;
    for (int pos : pixels) {
        double u = pos % stride, v = pos / stride, p = prob ? prob[pos] : 1.;
        total += p;
        x += p * u;
        y += p * v;
        xx += p * u * u;
        xy += p * u * v;
        yy += p * v * v;
    }
    x /= total;
    y /= total;
    xx = xx / total - x * x;
    yy = yy / total - y * y;
    xy = xy / total - x * y;
    double angle = .5 * std::atan2(2 * xy, xx - yy);
    if (std::abs(angle) < .06 || std::hypot(xx - yy, 2 * xy) < .42 * (xx + yy))
        angle = 0;
    if (angle > 1.48)
        angle -= std::numbers::pi;
    double c = std::cos(angle), s = std::sin(angle);
    double left = 0, right = 0, top = 0, bottom = 0;
    for (int pos : pixels) {
        double dx = pos % stride - x, dy = pos / stride - y;
        double u = c * dx + s * dy, v = c * dy - s * dx;
        left = std::min(left, u);
        right = std::max(right, u);
        top = std::min(top, v);
        bottom = std::max(bottom, v);
    }
    double w = right - left + 1, h = bottom - top + 1;
    double cx = x + .5 + .5 * ((left + right) * c - (top + bottom) * s);
    double cy = y + .5 + .5 * ((top + bottom) * c + (left + right) * s);
    double margin = .75 * w * h / (w + h);
    float score = float(total / pixels.size());
    if (total < .26 * w * h || h < 2 || w < 4)
        score = 0;
    return {float(cx * sx - .5),
            float(cy * sy - .5),
            float((w + 2 * margin) * std::hypot(c * sx, s * sy)),
            float((h + 2 * margin) * std::hypot(s * sx, c * sy)),
            float(std::atan2(s * sy, c * sx)),
            score};
}

std::vector<Box> collect(Mask& active, const float* p, int w, int h, int width, int height) {
    std::vector<int> queue;
    std::vector<Box> boxes;
    for (int i = 0; i < w * h; ++i) {
        if (!active[i])
            continue;
        queue.clear();
        queue.push_back(i);
        active[i] = 0;
        for (size_t k = 0; k < queue.size(); ++k) {
            int x = queue[k] % w, y = queue[k] / w;
            for (int r = std::max(y - 1, 0); r <= std::min(y + 1, h - 1); ++r) {
                int stop = r * w + std::min(w - 1, x + 1);
                for (int j = r * w + std::max(0, x - 1); j <= stop; ++j)
                    if (active[j]) {
                        active[j] = 0;
                        queue.push_back(j);
                    }
            }
        }
        if (queue.size() < 12 || queue.size() > size_t(w * h) / 6)
            continue;
        auto box = measure(queue, p, w, float(width) / w, float(height) / h);
        if (box[5] >= .48f && box[2] > .7f * box[3])
            boxes.push_back(box);
    }
    return boxes;
}

void prioritize(std::vector<Box>& boxes, int budget) {
    auto rank = [](const Box& b) {
        return b[5] * std::sqrt(b[3] * std::min(b[2], 5 * b[3])) * (b[2] < b[3] * 1.5f ? .5f : 1.f);
    };
    std::stable_sort(boxes.begin(), boxes.end(),
                     [&](const Box& a, const Box& b) { return rank(a) > rank(b); });
    if (int(boxes.size()) > budget)
        boxes.resize(budget);
}

std::vector<Box> lines(const Floats& map, int width, int height, int budget) {
    if (map.ndim() != 2 || budget < 1 || budget > 512)
        throw std::invalid_argument("Invalid detector output or box budget");
    check_size(map.shape(1), map.shape(0));
    check_size(width, height);
    int w = int(map.shape(1)), h = int(map.shape(0));
    auto p = map.data();
    py::gil_scoped_release release;
    Mask active(w * h);
    for (int i = 0; i < w * h; ++i)
        active[i] = p[i] > .29f && p[i] <= 1.001f;
    auto boxes = collect(active, p, w, h, width, height);
    prioritize(boxes, budget);
    return boxes;
}

// A row of repeated edges measured by a horizontal window is taller
// than the actual word when the whole map is tilted. Long words give
// the best estimate of that shared baseline. Isolated angled roads
// must not change the sampling of horizontal labels elsewhere.
void shared_direction(std::vector<Box>& boxes) {
    std::vector<std::pair<float, float>> angles;
    for (auto& b : boxes)
        if (std::abs(b[4]) >= .24f)
            angles.emplace_back(b[2], b[4]);
    float common = 0;
    if (angles.size() >= 4) {
        std::partial_sort(angles.begin(), angles.begin() + 4, angles.end(), std::greater<>());
        std::array<float, 4> strongest{};
        for (int i = 0; i < 4; ++i)
            strongest[i] = angles[i].second;
        std::sort(strongest.begin(), strongest.end());
        const float direction = (strongest[1] + strongest[2]) * .5f;
        if (std::abs(direction) > .23f &&
            std::count_if(angles.begin(), angles.end(),
                          [&](const auto& a) { return std::abs(a.second - direction) < .12f; }) >= 4) {
            common = direction;
        }
    }
    auto agrees = [&](const Box& b) { return common != 0 && std::abs(b[4] - common) < .21f; };
    std::erase_if(boxes, [&](const Box& b) { return std::abs(b[4]) > .28f && !agrees(b); });
    for (auto& b : boxes)
        if (agrees(b)) {
            b[4] = common;
            b[2] *= .91f;
            b[3] *= .63f;
        }
}

// A wide, anti-aliased road can fill the edge-count window on its own.
// Require three actual strokes on two rows. Count changes of direction
// above the noise floor, so a gradient still has only one transition.
bool has_strokes(const Box& b, const Byte* gray, int w, int h, float sx, float sy) {
    if (std::abs(b[4]) > .23f)
        return true; // Diagonal words do not share a horizontal scanline.
    int left = std::max(0, int(std::round((b[0] - b[2] * .5f) * sx)));
    int right = std::min(w, int(std::round((b[0] + b[2] * .5f) * sx)));
    if (right - left < 7)
        return false;
    int top = std::max(0, int(std::round((b[1] - b[3] * .45f) * sy)));
    int bottom = std::min(h, int(std::round((b[1] + b[3] * .45f) * sy)));
    int rows = 0;
    for (int y = top; y < bottom; ++y) {
        const Byte* row = gray + w * y;
        int anchor = row[left], direction = 0, edges = 0;
        for (int x = left + 1; x < right; ++x) {
            int d = row[x] - anchor;
            if (std::abs(d) >= 14) {
                if (d * direction <= 0 && ++edges == 6) {
                    if (++rows >= 2)
                        return true;
                    break;
                }
                direction = d;
                anchor = row[x];
            } else if (d * direction > 0) {
                anchor = row[x];
            }
        }
    }
    return false;
}

// Tiny labels often vanish between samples of the neural detector. At
// a finer scale than that detector, a row of glyphs contains several
// light/dark transitions on most scanlines. A road edge, however strong,
// contributes only one transition per row. Both polarities work equally.
template <bool Faint> std::vector<Box> glyphs(const Bytes& gray, int width, int height, int budget) {
    if (gray.ndim() != 2 || budget < 1 || budget > 256)
        throw std::invalid_argument("Expected a gray text search plane and a positive line budget");
    check_size(gray.shape(1), gray.shape(0));
    check_size(width, height);
    int w = gray.shape(1), h = gray.shape(0);
    if (w * h > 4000000)
        throw std::invalid_argument("Excessive glyph search plane");
    if (w < 18 || h < 5)
        return {};
    const Byte* src = gray.data();
    py::gil_scoped_release release;
    // A rolling 17 x 5 window spans several adjacent characters without
    // merging the two lines of a stacked name. Close short gaps by row.
    // A wider derivative sees the contrast across a thin, faint stroke.
    // It counts more pixels on a road as well, so require more edges.
    constexpr int step = Faint ? 2 : 1;
    constexpr int contrast = Faint ? 15 : 25;
    constexpr int required = Faint ? 35 : 29;
    Mask columns(w), active(w * h);
    for (int y = 0; y < h; ++y) {
        const Byte* row = src + y * w;
        for (int x = step; x < w; ++x)
            columns[x] += std::abs(row[x] - row[x - step]) > contrast;
        if (y >= 5) {
            const Byte* prev = row - 5 * w;
            for (int x = step; x < w; ++x)
                columns[x] -= std::abs(prev[x] - prev[x - step]) > contrast;
        }
        if (y < 4)
            continue;
        int count = 0, last = -10;
        int offset = (y - 2) * w;
        for (int x = 0; x < w; ++x) {
            count += columns[x];
            if (x >= 17)
                count -= columns[x - 17];
            if (x >= 16 && count >= required) {
                int pos = x - 8;
                if (pos - last <= 5)
                    for (int j = last + 1; j < pos; ++j)
                        active[offset + j] = 1;
                active[offset + pos] = 1;
                last = pos;
            }
        }
    }
    auto boxes = collect(active, nullptr, w, h, width, height);
    std::erase_if(boxes, [&](const Box& b) {
        return b[2] < 1.37 * b[3] || std::abs(b[4]) > .78f || b[3] * h / height > 76;
    });
    shared_direction(boxes);
    prioritize(boxes, budget);
    std::erase_if(boxes, [&](const Box& b) {
        return !has_strokes(b, src, w, h, float(w) / width, float(h) / height);
    });
    return boxes;
}

// Estimate the part of each stroke that stands out against local paper.
// On a shaded overlay the street grid often has the opposite polarity.
// Keep a gentle contrast boost for edge counting and a stronger, uniform
// dark-on-light representation for the recognizer.
std::pair<Bytes, Bytes> letter_ink(const Bytes& image, const Bytes& paper) {
    const bool rgb_input = image.ndim() == 3;
    if ((image.ndim() != 2 && !rgb_input) || image.ndim() != paper.ndim() ||
        (rgb_input && (image.shape(2) != 3 || paper.shape(2) != 3)) ||
        image.shape(0) != paper.shape(0) || image.shape(1) != paper.shape(1) ||
        image.size() > (rgb_input ? 12000000 : 4000000))
        throw std::invalid_argument("Invalid text or background plane");
    check_size(image.shape(1), image.shape(0));
    int w = image.shape(1), h = image.shape(0);
    Bytes edges({h, w}), rgb({h, w, 3});
    const Byte *src = image.data(), *base = paper.data();
    Byte *dst = edges.mutable_data(), *text = rgb.mutable_data();
    {
        py::gil_scoped_release release;
        auto store = [=](int i, int d) {
            dst[i] = Byte(std::min(255, 2 * d));
            Byte value = Byte(255 - std::min(255, 6 * d));
            text[i * 3] = text[i * 3 + 1] = text[i * 3 + 2] = value;
        };
        if (rgb_input) {
            // A faint caption and the overlay beneath it can have almost
            // identical luminance. Preserve the strongest channel, tempered
            // by the mean so that chromatic noise alone has less influence.
            for (int i = 0; i < h * w; ++i) {
                auto p = base + 3 * i;
                auto q = src + 3 * i;
                int polarity = 77 * p[0] + 150 * p[1] + 29 * p[2] < 130 * 256 ? 1 : -1;
                int r = (q[0] - p[0]) * polarity, g = (q[1] - p[1]) * polarity,
                    b = (q[2] - p[2]) * polarity;
                store(i, (std::max({0, r, g, b}) + std::max(0, r + g + b) / 3) / 2);
            }
        } else {
            for (int i = 0; i < h * w; ++i)
                store(i, std::max(0, base[i] < 130 ? src[i] - base[i] : base[i] - src[i]));
        }
    }
    return {edges, rgb};
}

Floats tensor(const Bytes& image, int width, int height, bool bgr) {
    RGB src(image);
    check_size(width, height);
    if (width * height > 4096 * 4096)
        throw std::invalid_argument("Tensor too large");
    Floats result({1, 3, height, width});
    float* p = result.mutable_data();
    {
        py::gil_scoped_release release;
        float sx = float(src.w) / width, sy = float(src.h) / height;
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                auto rgb = src.bilinear((x + .5f) * sx - .5f, (y + .5f) * sy - .5f);
                for (int ch = 0; ch < 3; ++ch) {
                    p[(ch * height + y) * width + x] =
                        bgr ? rgb[2 - ch] * (2.f / 255) - 1 : rgb[ch] * (1.f / 255);
                }
            }
    }
    return result;
}

Floats sample_line(const Bytes& image, Box b, bool enhance) {
    RGB src(image);
    for (auto v : b)
        if (!std::isfinite(v) || std::abs(v) > 200000)
            throw std::invalid_argument("Invalid text bounds");
    if (b[3] < .01 || b[2] < .01)
        throw std::invalid_argument("Empty glyph box");
    int width = std::clamp(int(std::round(48 * b[2] / b[3])), 32, 576);
    int stride = (width + 7) & ~7;
    Floats result({1, 3, 48, stride});
    float* p = result.mutable_data();
    {
        py::gil_scoped_release release;
        std::fill(p, p + 3 * 48 * stride, 0.f);
        float c = std::cos(b[4]), s = std::sin(b[4]);
        float lower = 1.f, upper = -1.f;
        for (int y = 0; y < 48; ++y) {
            float v = ((y + .5f) / 48 - .5f) * b[3];
            for (int x = 0; x < width; ++x) {
                float u = ((x + .5f) / width - .5f) * b[2];
                auto rgb = src.bilinear(b[0] + u * c - v * s, b[1] + u * s + v * c);
                for (int ch = 0; ch < 3; ++ch)
                    p[(ch * 48 + y) * stride + x] = rgb[2 - ch] * (2.f / 255) - 1.f;
                float value = (rgb[0] + rgb[1] + rgb[2]) * (2.f / 765) - 1;
                lower = std::min(value, lower);
                upper = std::max(value, upper);
            }
        }
        if (enhance || upper - lower < .55f) {
            float multiplier = std::min(5.f, 1.85f / std::max(.1f, upper - lower));
            for (int i = 0; i < 48; ++i)
                for (int j = 0; j < width; ++j) {
                    int k = i * stride + j;
                    float gray = (p[k] + p[k + 48 * stride] + p[k + 96 * stride]) / 3;
                    float value = (gray - (upper + lower) * .5f) * multiplier;
                    for (int ch = 0; ch < 3; ++ch)
                        p[k + ch * 48 * stride] = std::clamp(value, -1.f, 1.f);
                }
        }
    }
    return result;
}

// Text detectors find the strongest part of a label. Letter spacing or
// a crossing road can leave the first or last characters outside it.
// Probe columns along the line for a continuation of the glyph contrast
// and stop at the first sustained inter-word gap, on each side separately.
std::vector<Box> continuations(const Bytes& image, const std::vector<Box>& boxes, int budget) {
    RGB src(image);
    if (budget < 1 || budget > 128 || boxes.size() > 512)
        throw std::invalid_argument("Invalid crop budget");
    std::vector<std::pair<float, Box>> extended;
    py::gil_scoped_release release;
    constexpr int rate = 16;
    for (auto b : boxes) {
        for (float v : b)
            if (!std::isfinite(v) || std::abs(v) > 200000)
                throw std::invalid_argument("Invalid text bounds");
        auto [x, y, w, h, angle, score] = b;
        if (h < 5 || w < 1.5f * h || w > 11 * h)
            continue;
        float co = std::cos(angle), si = std::sin(angle);
        auto energy = [&](float u) {
            float a = x + u * co, d = y + u * si;
            int lo = 256, hi = 0;
            for (int i = -6; i <= 6; ++i) {
                float v = i * h / rate;
                int px = int(std::round(a - v * si)), py = int(std::round(d + v * co));
                if (px < 0 || py < 0 || px >= src.w || py >= src.h)
                    return 0;
                int l = luma(src.at(px, py));
                lo = std::min(lo, l);
                hi = std::max(hi, l);
            }
            return hi - lo;
        };
        int mid[29];
        for (int i = 0; i < 29; ++i)
            mid[i] = energy((i - 14) * .029f * w);
        std::nth_element(mid, mid + 19, mid + 29);
        if (mid[19] < 12)
            continue;
        int threshold = std::max(8, int(.38f * mid[19]));
        auto extra = [&](float direction) {
            int gap = 0, last = 0, active = 0;
            for (int i = -2; i <= 30; ++i) {
                if (energy(direction * (.5f * w + i * h / rate)) >= threshold) {
                    gap = 0;
                    if (i >= 0) {
                        last = i;
                        ++active;
                    }
                } else if (++gap > 3)
                    break;
            }
            if (active < 2 || last < 1)
                return 0;
            // An uninterrupted run far outside the label is usually a
            // coastline, road or unrelated patch of high contrast.
            if (last >= 29 && active >= 24)
                return 5;
            return last + 4;
        };
        int left = extra(-1), right = extra(1);
        if (!left && !right)
            continue;
        float shift = (right - left) * h / (2 * rate);
        b[0] += co * shift;
        b[1] += si * shift;
        b[2] += (right + left) * h / rate;
        b[3] *= 1.1f;
        extended.emplace_back(score * std::min(1.f, w / (4 * h)) * std::min(16, left + right), b);
    }
    std::stable_sort(extended.begin(), extended.end(),
                     [](auto& a, auto& b) { return a.first > b.first; });
    std::vector<Box> result;
    for (int i = 0; i < std::min<int>(budget, extended.size()); ++i)
        result.push_back(extended[i].second);
    return result;
}

class CTC {
    std::vector<std::string> alphabet;

  public:
    explicit CTC(std::vector<std::string> tokens) : alphabet(std::move(tokens)) {}

    std::pair<std::string, float> read(const Floats& distribution) const {
        if (distribution.ndim() != 3 || distribution.shape(0) != 1 ||
            distribution.shape(2) != py::ssize_t(alphabet.size()) || alphabet.size() < 2)
            throw std::invalid_argument("Recognizer and vocabulary disagree");
        int count = int(alphabet.size());
        auto p = distribution.data();
        int steps = int(distribution.shape(1));
        py::gil_scoped_release release;
        int last = -1, n = 0;
        float sum = 0;
        std::string text;
        for (int j = 0; j < steps; ++j, p += count) {
            int best = 0;
            for (int i = 1; i < count; ++i)
                if (p[i] > p[best])
                    best = i;
            if (best && last != best) {
                text += alphabet[best];
                sum += p[best];
                ++n;
            }
            last = best;
        }
        return {text, n ? 100 * sum / n : 0.f};
    }
};

} // namespace

void bind_text(py::module_& m) {
    m.def("text_extents", &text_extents);
    m.def("lines", &lines);
    m.def("glyphs", &glyphs<false>);
    m.def("faint_glyphs", &glyphs<true>);
    m.def("letter_ink", &letter_ink);
    m.def("continuations", &continuations);
    m.def("tensor", &tensor);
    m.def("sample_line", &sample_line);
    py::class_<CTC>(m, "CTC").def(py::init<std::vector<std::string>>()).def("read", &CTC::read);
}

} // namespace boundary
