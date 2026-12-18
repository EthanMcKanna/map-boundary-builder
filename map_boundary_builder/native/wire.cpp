#include "wire.hpp"

#include <cmath>
#include <numeric>

namespace boundary {
namespace {

// Chamfer distance in thirds of a pixel. Saturating the transform bounds
// the memory and the longest gap we can bridge, even on a blank image.
Mask distance_to(const Mask& pixels, int w, int h, bool value) {
    Mask d(w * h);
    for (int i = 0; i < w * h; ++i)
        d[i] = (pixels[i] != 0) == value ? 0 : 240;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int i = y * w + x;
            int a = d[i];
            if (x)
                a = std::min(a, d[i - 1] + 3);
            if (y) {
                a = std::min(a, d[i - w] + 3);
                if (x)
                    a = std::min(a, d[i - w - 1] + 4);
                if (x + 1 < w)
                    a = std::min(a, d[i - w + 1] + 4);
            }
            d[i] = Byte(a);
        }
    for (int y = h - 1; y >= 0; --y)
        for (int x = w - 1; x >= 0; --x) {
            int i = y * w + x;
            int a = d[i];
            if (x + 1 < w)
                a = std::min(a, d[i + 1] + 3);
            if (y + 1 < h) {
                a = std::min(a, d[i + w] + 3);
                if (x)
                    a = std::min(a, d[i + w - 1] + 4);
                if (x + 1 < w)
                    a = std::min(a, d[i + w + 1] + 4);
            }
            d[i] = Byte(a);
        }
    return d;
}

// Follow a loop round both sides of a label. Thickening a stroke closes
// interruptions but can disconnect narrow corridors. Combine all enclosed
// faces before retreating the same distance from exterior pixels.
std::optional<Candidate> follow(const RGB& rgb, const Mask& ink, Ink color, bool freehand) {
    int w = rgb.w, h = rgb.h, n = w * h, shorter = std::min(w, h);
    int count = std::accumulate(ink.begin(), ink.end(), 0);
    if (count < .0011 * n || count > .075 * n)
        return {};
    auto distance = distance_to(ink, w, h, true);
    Mask band(n);
    int scale = std::clamp(shorter / 165, 1, 5);
    for (int width : {0, scale, 2 * scale, 4 * scale, 7 * scale, 10 * scale, 14 * scale}) {
        if (freehand && width > 2 * scale)
            break;
        for (int i = 0; i < n; ++i)
            band[i] = distance[i] <= 3 * width;
        Regions cells(band, w, h, false);
        int area = 0;
        for (const Region& p : cells.parts)
            if (!p.edge)
                area += p.area;
        if (area < .035 * n)
            continue;
        Mask face(n);
        for (int i = 0; i < n; ++i)
            face[i] = !cells.parts[cells.label[i]].edge;
        auto inset = distance_to(face, w, h, false);
        for (int i = 0; i < n; ++i)
            face[i] = inset[i] > 3 * width;
        Regions parts(face, w, h);
        if (parts.parts.size() < 2)
            continue;
        auto largest = std::max_element(parts.parts.begin() + 1, parts.parts.end(),
                                        [](auto& a, auto& b) { return a.area < b.area; });
        if (largest->area < .06 * n || largest->area > .81 * n ||
            largest->area < .19 * largest->box.area() || largest->area > .96 * largest->box.area() ||
            largest->perimeter > 18 * std::sqrt(largest->area))
            continue;
        int id = int(largest - parts.parts.begin());
        // Remove ink beyond this face. Labels and ordinary streets must
        // account for only a small fraction of the proposed trace.
        int backed = 0, perimeter = 0;
        Mask edge(n);
        for (int i = 0; i < n; ++i) {
            face[i] = parts.label[i] == id;
            if (!face[i])
                continue;
            if (i < w || i >= n - w || i % w == 0 || i % w == w - 1)
                continue;
            if (parts.label[i - 1] != id || parts.label[i + 1] != id || parts.label[i - w] != id ||
                parts.label[i + w] != id) {
                edge[i] = 1;
                ++perimeter;
                backed += distance[i] <= 3 * std::max(4, scale + 1);
            }
        }
        if (perimeter < .42 * largest->perimeter || backed < .76 * perimeter)
            continue;
        auto near = distance_to(edge, w, h, true);
        int radius = std::clamp(int(std::round(1.5 * count / perimeter)), std::max(4, scale * 2),
                                freehand ? 28 : 14);
        int used = 0;
        for (int i = 0; i < n; ++i)
            used += ink[i] && near[i] <= 3 * radius;
        if (used < .82 * count ||
            (used < .88 * count && largest->perimeter > 9 * std::sqrt(largest->area)))
            continue;
        // The outside of the thickened line still includes its original
        // width. Retreat to the centre. Leave the inferred joins alone.
        int reach = std::clamp(int(std::lround(1.5 * count / perimeter)), 1, freehand ? 24 : 10);
        for (int i = 0; i < n; ++i)
            if (face[i] && distance[i] <= 3)
                face[i] = inset[i] > 3 * width + reach;
        face = smooth(face, w, h, 1);
        float coverage = float(backed) / perimeter, precision = float(used) / count;
        return Candidate{std::move(face), *largest,  color, .70f + .14f * (coverage + precision),
                         coverage,        precision, true};
    }
    return {};
}
} // namespace

std::optional<Candidate> trace_loop(const RGB& rgb, const Mask& ink, Ink color) {
    return follow(rgb, ink, color, false);
}

std::optional<Candidate> trace_freehand(const RGB& rgb) {
    int w = rgb.w, h = rgb.h, n = w * h;
    if (std::min(w, h) < 160)
        return {};
    // A broad pen on a photograph often varies slightly in tone. Measure
    // the connected ridge rather than pooling all bright signs and text.
    int varied = 0, light = 0;
    for (int y = 2; y < h; y += 4)
        for (int x = 2; x < w; x += 4) {
            Ink p(rgb.at(x, y));
            varied += p.delta(Ink(rgb.at(x - 2, y - 2))) >= 28;
            light += std::min({p.r, p.g, p.b}) >= 235;
        }
    if (varied < .20 * n / 16 || light < .004 * n / 16 || light > .23 * n / 16)
        return {};
    Mask paint(n);
    for (int threshold : {246, 235, 222}) {
        for (int i = 0; i < n; ++i) {
            auto p = rgb.data + 3 * i;
            paint[i] = std::min({p[0], p[1], p[2]}) >= threshold;
        }
        Regions marks(paint, w, h, true, true);
        for (size_t k = 1; k < marks.parts.size(); ++k) {
            const auto& p = marks.parts[k];
            if (p.area < .003 * n || p.box.area() < .12 * n || p.area > .17 * p.box.area() ||
                p.edge > .05 * p.perimeter)
                continue;
            // A road or a grid line may also be almost white. Look
            // for a solid pen core and reject a network traversing
            // the whole viewport from one margin to the other.
            if (p.box.width() == w || p.box.height() == h)
                continue;
            int core = 0;
            for (int y = std::max(1, p.box.y0); y < std::min(h - 1, p.box.y1); ++y)
                for (int x = std::max(1, p.box.x0); x < std::min(w - 1, p.box.x1); ++x) {
                    int i = y * w + x;
                    if (marks.label[i] == int(k))
                        core += paint[i - 1] & paint[i + 1] & paint[i - w] & paint[i + w];
                }
            if (core < .21 * p.area)
                continue;
            Mask line(n);
            for (int i = 0; i < n; ++i)
                line[i] = marks.label[i] == int(k);
            if (auto result = follow(rgb, line, {threshold, threshold, threshold}, true))
                return result;
        }
    }
    return {};
}
} // namespace boundary
