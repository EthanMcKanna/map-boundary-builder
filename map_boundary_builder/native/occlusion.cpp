#include "regions.hpp"
#include <numbers>

namespace boundary {
namespace {

// A closed component of missing tint is not necessarily a geographic
// exclusion. Map labels put the *same* halo over a road, a park and a
// service area. Look at the frequencies inside the component, before
// simplification can turn individual letters into plausible polygons.
struct Texture {
    int edges = 0, strokes = 0, changes = 0, quiet = 0;
    double sum = 0, square = 0;
    void add(const RGB& rgb, int i, Ink paper) {
        int tone = luma(rgb.data + 3 * i);
        int lo = tone, hi = tone;
        for (int dy = -1; dy <= 1; ++dy) {
            auto p = rgb.data + 3 * (i + dy * rgb.w - 1);
            for (int j = 0; j < 3; ++j, p += 3) {
                int v = luma(p);
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
        }
        int dx = std::abs(tone - luma(rgb.data + 3 * (i + 1)));
        int dy = std::abs(tone - luma(rgb.data + 3 * (i + rgb.w)));
        edges += hi - lo > 30;
        strokes += hi - lo > 60;
        changes += (dx > 40) + (dy > 40);
        quiet += hi - lo <= 24 && Ink(rgb.data + 3 * i).delta(paper) < 15;
        sum += tone;
        square += tone * tone;
    }

    bool caption(const Region& p, int shorter) const {
        double n = p.area;
        // Repeated transitions are evidence of glyph strokes even if
        // downsampling closed their counters. A larger quiet margin is
        // evidence of a real hole with a caption printed *inside* it.
        if (std::min(p.box.width(), p.box.height()) > std::max(24., .112 * shorter) ||
            n > .024 * shorter * shorter || quiet > .065 * n)
            return false;
        double variance = square / n - (sum / n) * (sum / n);
        bool fine = edges > .60 * n && strokes > .34 * n && changes > .29 * n;
        bool word =
            std::max(p.box.width(), p.box.height()) > 1.65 * std::min(p.box.width(), p.box.height());
        bool plate = word && edges > .48 * n && strokes > .28 * n && changes > .16 * n;
        return variance > 625 && (fine || plate);
    }

    bool fragment(const Region& p, const RGB& rgb) const {
        // Some of a word can be covered by the reconstructed wash.
        // Check for glyph edges continuing beyond the remaining gap,
        // on both sides at the same height. A small isolated mark or
        // a patch of paper in a road grid is not enough.
        double n = p.area;
        if (n > .001 * rgb.w * rgb.h || edges < .68 * n || strokes < .45 * n || changes < .34 * n ||
            quiet > .26 * n)
            return false;
        int h = p.box.height();
        if (h < 4 || p.box.width() > 3 * h || p.box.y1 >= rgb.h)
            return false;
        for (int start : {p.box.x0 - h, p.box.x1}) {
            int first = std::max(1, start), end = std::min(rgb.w - 1, start + h);
            if (end - first < h / 2)
                return false;
            int hits = 0;
            for (int y = p.box.y0; y < p.box.y1; ++y)
                for (int x = first; x < end; ++x) {
                    auto c = rgb.at(x, y);
                    int v = luma(c);
                    hits += std::abs(v - luma(c + 3)) > 40 || std::abs(v - luma(c + 3 * rgb.w)) > 40;
                }
            if (hits < .17 * h * (end - first))
                return false;
        }
        return true;
    }
};

// A location marker is drawn above the map. Look for the repeated
// center/plate/rim sequence along radial cuts. A circular hole alone,
// even one with a contrasting rim, is not evidence for a marker.
bool concentric(const RGB& rgb, double cx, double cy, double size) {
    Ink center(rgb.at(int(cx), int(cy)));
    // A letter inside a real hole can happen to land on its centre.
    // Require a solid core, with the contrasting plate all around it.
    int solid = 0;
    for (int j = 0; j < 12; ++j) {
        double a = j * std::numbers::pi / 6;
        int x = std::clamp(int(std::round(cx + .068 * size * std::cos(a))), 0, rgb.w - 1);
        int y = std::clamp(int(std::round(cy + .068 * size * std::sin(a))), 0, rgb.h - 1);
        solid += center.delta(Ink(rgb.at(x, y))) < 37;
    }
    if (solid < 9)
        return false;
    // A hole often ends at the white plate or at the centre dot.
    // Search outward for the printed rim, allowing for an imperfect
    // estimate of the apparent size after resampling.
    for (double factor : {1., 1.25, 1.55, 1.9, 2.3}) {
        int uniform = 0, contrast = 0;
        auto at = [&](double a, double r) {
            double d = .5 * size * factor * r;
            int x = std::clamp(int(std::round(cx + std::cos(a) * d)), 0, rgb.w - 1);
            int y = std::clamp(int(std::round(cy + std::sin(a) * d)), 0, rgb.h - 1);
            return Ink(rgb.at(x, y));
        };
        for (int j = 0; j < 24; ++j) {
            double a = j * std::numbers::pi / 12;
            Ink face = at(a, .56);
            if (std::abs(center.value() - face.value()) < 55 || face.delta(at(a, .44)) > 36)
                continue;
            ++contrast;
            bool ring = false;
            for (double t : {.73, .84, .95, 1.06, 1.17}) {
                Ink c = at(a, t);
                if (c.chroma() > 55 && c.delta(face) > 70 && c.delta(center) > 42 &&
                    c.delta(at(a, t * 1.42)) > 28)
                    ring = true;
            }
            if (ring && face.delta(at(a + std::numbers::pi, .56)) < 30)
                ++uniform;
        }
        if (contrast >= 19 && uniform >= 15)
            return true;
    }
    return false;
}

bool marker(const RGB& rgb, Rect box) {
    double size = .5 * (box.width() + box.height());
    if (size < 9 || size > .135 * std::min(rgb.w, rgb.h) ||
        std::abs(box.width() - box.height()) > .55 * size)
        return false;
    double cx = .5 * (box.x0 + box.x1 - 1), cy = .5 * (box.y0 + box.y1 - 1);

    if (concentric(rgb, cx, cy, size))
        return true;
    // A JPEG or a nearby label can split the plate into a crescent.
    // Estimate the centre independently from the contrasting inner
    // disc; the radial tests must still verify all three colour bands.
    int x0 = std::max(0, int(cx - size * .55)), x1 = std::min(rgb.w, int(cx + size * .55) + 1);
    int y0 = std::max(0, int(cy - size * .55)), y1 = std::min(rgb.h, int(cy + size * .55) + 1);
    for (bool dark : {true, false}) {
        int hits = 0;
        double xsum = 0, ysum = 0;
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x) {
                Ink color(rgb.at(x, y));
                if (color.chroma() > 68 || (dark ? color.value() > 94 : color.value() < 170))
                    continue;
                ++hits;
                xsum += x;
                ysum += y;
            }
        if (hits < 6 || hits > .45 * size * size)
            continue;
        double x = xsum / hits, y = ysum / hits;
        if (concentric(rgb, x, y, size))
            return true;
    }
    // A bright road can join the side of a compressed marker and
    // pull the centroid off the plate. Try a small local search.
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx) {
            int x = int(std::round(cx + .089 * size * dx));
            int y = int(std::round(cy + .089 * size * dy));
            if ((dx || dy) && box.contains(x, y) && concentric(rgb, x, y, size))
                return true;
        }
    return false;
}

// A caption inside an exclusion can dominate its texture. Check for a
// repeated, contrasting perimeter on the map around the word. A few
// isolated pixels or a single road through the box are not sufficient.
bool surrounded(const RGB& rgb, Rect box) {
    int w = box.width(), h = box.height();
    if (std::min(w, h) < 12 || box.area() < .001 * rgb.w * rgb.h)
        return false;
    double cx = .5 * (box.x0 + box.x1 - 1), cy = .5 * (box.y0 + box.y1 - 1);
    int votes[6]{}, light = 0, dark = 0;
    for (int k = 0; k < 24; ++k) {
        double a = k * std::numbers::pi / 12;
        double dx = std::cos(a) * .5 * w, dy = std::sin(a) * .5 * h;
        auto at = [&](double distance) {
            int x = std::clamp(int(std::round(cx + dx * distance)), 0, rgb.w - 1);
            int y = std::clamp(int(std::round(cy + dy * distance)), 0, rgb.h - 1);
            return rgb.at(x, y);
        };
        auto beyond = at(1.54);
        int peak[6]{}, lo = 255, hi = 0;
        for (double r = .7; r < 1.37; r += 1.5 / std::max(w, h)) {
            auto c = at(r);
            int v = luma(c);
            lo = std::min(lo, v);
            hi = std::max(hi, v);
            for (int j = 0; j < 6; ++j)
                peak[j] = std::max(peak[j], int(c[j % 3]) - c[(j % 3 + 1 + j / 3) % 3]);
        }
        // A monochrome pen has the same polarity against both the
        // interior paper and the exterior wash, nearly all the way
        // around the gap. A line through a word will miss most rays.
        int outer = luma(beyond), inner = luma(at(.5));
        light += hi > std::max(outer, inner) + 55;
        dark += lo + 55 < std::min(outer, inner);
        for (int j = 0; j < 6; ++j) {
            int background = beyond[j % 3] - beyond[(j % 3 + 1 + j / 3) % 3];
            votes[j] += peak[j] > std::max(48, background + 27);
        }
    }
    return *std::max_element(votes, votes + 6) >= 15 ||
           (box.area() > .0025 * rgb.w * rgb.h && std::max(light, dark) >= 19);
}

Ink paper_color(const RGB& rgb, const Regions& gaps) {
    // Estimate the substrate only from exterior pixels. Two passes
    // prevent the color of a label or a large hole influencing the mode.
    struct Bin {
        int r = 0, g = 0, b = 0, n = 0;
    };
    std::vector<Bin> hist(4096);
    auto peak = hist.data();
    for (int i = 0; i < rgb.w * rgb.h; i += 7) {
        int k = gaps.label[i];
        if (!k || !gaps.parts[k].edge)
            continue;
        Ink v(rgb.data + 3 * i);
        auto& bin = hist[(v.r >> 4) * 256 + (v.g >> 4) * 16 + (v.b >> 4)];
        bin.r += v.r;
        bin.g += v.g;
        bin.b += v.b;
        if (++bin.n > peak->n)
            peak = &bin;
    }
    int n = std::max(1, peak->n);
    return Ink(peak->r / n, peak->g / n, peak->b / n);
}

int repair_labels(const RGB& rgb, Mask& area) {
    int w = rgb.w, h = rgb.h;
    Regions gaps(area, w, h, false);
    if (gaps.parts.size() <= 1 || gaps.parts.size() > 4096)
        return 0;
    bool enclosed = false;
    for (size_t k = 1; k < gaps.parts.size(); ++k)
        enclosed |= !gaps.parts[k].edge;
    if (!enclosed)
        return 0;
    auto paper = paper_color(rgb, gaps);
    std::vector<Texture> stats(gaps.parts.size());
    for (int y = 1; y < h - 1; ++y)
        for (int i = y * w + 1; i < y * w + w - 1; ++i) {
            int k = gaps.label[i];
            if (k && !gaps.parts[k].edge)
                stats[k].add(rgb, i, paper);
        }
    Mask fill(gaps.parts.size());
    int count = 0;
    // Along a slanted, resampled edge a chain of diagonal contacts can
    // yield one-pixel rings. Preserve exposed paper even at that scale.
    auto speck = [&](int i) {
        Ink c(rgb.data + 3 * i);
        if (c.chroma() < 24 || c.delta(paper) < 25)
            return false;
        if (area[i - w - 1] && area[i - w + 1] && area[i + w - 1] && area[i + w + 1])
            return false;
        for (int j : {i - 1, i + 1, i - w, i + w})
            if (area[j] && c.delta(Ink(rgb.data + 3 * j)) <= 24)
                return true;
        return false;
    };
    for (size_t k = 1; k < fill.size(); ++k) {
        auto& p = gaps.parts[k];
        if (!p.edge && ((p.area == 1 && speck(p.first)) ||
                        ((stats[k].caption(p, std::min(w, h)) || stats[k].fragment(p, rgb)) &&
                         !surrounded(rgb, p.box)) ||
                        (p.area > .43 * p.box.area() && marker(rgb, p.box)))) {
            ++count;
            fill[k] = 1;
        }
    }
    if (count) {
        // Keep a solid island inside a labelled exclusion. The pixel
        // immediately above the first run identifies its enclosing gap.
        Regions parts(area, w, h);
        for (size_t i = 1; i < parts.parts.size(); ++i) {
            auto& p = parts.parts[i];
            if (p.edge || p.area < 18 || p.area < .4 * p.box.area())
                continue;
            int k = gaps.label[p.first - w];
            if (fill[k] && p.area >= .025 * gaps.parts[k].area) {
                fill[k] = 0;
                --count;
            }
        }
    }
    if (count)
        for (int i = 0; i < w * h; ++i)
            area[i] |= fill[gaps.label[i]];
    return count;
}

py::object restore(const Bytes& image, const Bytes& mask) {
    RGB rgb(image);
    if (mask.ndim() != 2 || mask.shape(0) != rgb.h || mask.shape(1) != rgb.w || rgb.w * rgb.h > 2000000)
        throw std::invalid_argument("Invalid occlusion grid");
    Mask buffer(mask.data(), mask.data() + rgb.w * rgb.h);
    int count;
    {
        py::gil_scoped_release unlock;
        count = repair_labels(rgb, buffer);
    }
    if (!count)
        return py::none();
    Bytes out({rgb.h, rgb.w});
    std::copy(buffer.begin(), buffer.end(), out.mutable_data());
    return py::make_tuple(out, count);
}

// Highway shields, station dots and map pins can have exactly the same
// hue as the tint. Look for a compact patch of opaque ink surrounding
// a neutral number or centre. Mask just that printed symbol before
// looking for island fragments elsewhere in the same exclusion.
Mask printed_marks(const RGB& rgb, const Byte* inside, int threshold) {
    int w = rgb.w, h = rgb.h, n = w * h;
    Mask opaque(n);
    int total = 0;
    for (int i = 0; i < n; ++i)
        total += (opaque[i] = inside[i] && Ink(rgb.data + 3 * i).chroma() >= threshold);
    if (total < 24)
        return {};
    Regions ink(opaque, w, h);
    if (ink.parts.size() > 4096)
        return {};
    Regions counters(opaque, w, h, false);
    struct Mark {
        int tone = 0, saturated = 0, light = 0, dark = 0, center = 0, area = 0;
    };
    std::vector<Mark> marks(ink.parts.size());
    for (int i = 0; i < n; ++i) {
        int k = ink.label[i];
        Ink pixel(rgb.data + 3 * i);
        if (k) {
            marks[k].tone += pixel.value();
            marks[k].saturated += pixel.chroma() > 71;
        } else {
            auto& part = counters.parts[counters.label[i]];
            if (part.edge || part.area < 2)
                continue;
            auto& mark = marks[ink.label[part.first - w]];
            ++mark.area;
            mark.center += pixel.value();
            mark.light += pixel.value() >= 210;
            mark.dark += pixel.value() <= 40;
        }
    }
    Mask reject(marks.size());
    bool found = false;
    for (size_t k = 1; k < marks.size(); ++k) {
        auto& p = ink.parts[k];
        auto b = p.box;
        auto& m = marks[k];
        int area = p.area + m.area;
        if (p.edge || area < .002 * n || area > .39 * n || area < .49 * b.area() ||
            std::min(b.width(), b.height()) < std::max(6., .52 * std::max(b.width(), b.height())) ||
            m.saturated < .46 * p.area)
            continue;
        int evidence = std::max(m.light, m.dark);
        if (evidence >= std::max(3., .011 * area) && evidence > .58 * m.area &&
            std::abs(m.center / m.area - m.tone / p.area) > 48) {
            reject[k] = 1;
            found = true;
        }
    }
    if (!found)
        return {};
    for (int i = 0; i < n; ++i)
        opaque[i] = reject[ink.label[i]];
    return vote(opaque, w, h, 2, 1);
}

py::object marks(const Bytes& image, const Bytes& inside) {
    RGB rgb(image);
    if (inside.ndim() != 2 || inside.shape(0) != rgb.h || inside.shape(1) != rgb.w ||
        rgb.w * rgb.h > 2000000)
        throw std::invalid_argument("Invalid symbol grid");
    Mask found;
    {
        py::gil_scoped_release release;
        // JPEG chroma subsampling can dye the counter of a numeral
        // with the ink around it. Test again at the more saturated core.
        found = printed_marks(rgb, inside.data(), 52);
        if (found.empty())
            found = printed_marks(rgb, inside.data(), 78);
    }
    if (found.empty())
        return py::none();
    Bytes mask({rgb.h, rgb.w});
    std::copy(found.begin(), found.end(), mask.mutable_data());
    return std::move(mask);
}

} // namespace
void bind_occlusion(py::module_& m) {
    m.def("restore", &restore);
    m.def("printed_marks", &marks);
}
} // namespace boundary
