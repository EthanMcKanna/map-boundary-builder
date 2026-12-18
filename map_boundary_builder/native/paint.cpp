#include "paint.hpp"

#include "parallel.hpp"

#include <numeric>
#include <optional>
#include <pybind11/stl.h>

namespace boundary {
namespace {
int radius(int size, double ratio) {
    return std::clamp(int(std::round(size * ratio)), 1, 24);
}

} // namespace

float shape_score(Region region, int w, int h) {
    Rect box = region.box;
    double area = double(region.area) / (w * h);
    double aspect = double(std::min(box.width(), box.height())) / std::max(box.width(), box.height());
    double perimeter = std::sqrt(region.area * 1.) * 4 / region.perimeter;
    double compact = double(region.area) / box.area();
    double clipped = double(region.edge) / region.perimeter;
    double dx = (box.x0 + box.x1 - w) / double(w), dy = (box.y0 + box.y1 - h) / double(h);
    double score = .28 * std::min(1., area / .08) + .24 * std::min(1., perimeter / .58) +
                   .22 * std::min(1., compact / .5) + .15 * std::min(1., aspect / .44) +
                   .11 * (1 - .5 * (dx * dx + dy * dy));
    if (compact > .955 && (aspect < .29 || area < .04 || clipped > .12))
        score -= .34;
    if (area > .64)
        score -= (area - .64) * 1.65;
    return float(score - std::min(.73, clipped * 1.3));
}

bool plausible(const Region& p, int short_side, int minimum) {
    return p.area >= minimum &&
           std::min(p.box.width(), p.box.height()) >= std::max(4., .047 * short_side) &&
           p.area > .15 * p.box.area() && p.perimeter < 35 * std::sqrt(p.area);
}

namespace {
void grow_rim(Mask& mask, const Scene& s) {
    int steps = radius(s.shorter, .0028);
    auto fringe = vote(mask, s.w, s.h, steps, 1);
    std::vector<int> pending;
    for (int i = 0; i < s.n; ++i)
        if (fringe[i] && !mask[i]) {
            Ink c(s.rgb.data + 3 * i);
            if (c.value() < 187 || c.value() >= 245)
                pending.push_back(i);
        }
    move_border(mask, pending, s.w, s.h, steps * 2);
}

void seal(Mask& mask, const Scene& s, const Mask& raw, const Paint& paint) {
    // A cutout has its own background. Thin residual seams, road shields,
    // markers and label fragments should not become exported exclusions.
    Regions gaps(mask, s.w, s.h, false);
    // Restrict both passes to enclosed faces. Use the union of their
    // bounds so nested or irregular gaps cannot cause repeated scans.
    Rect inside{s.w, s.h, 0, 0};
    for (size_t id = 1; id < gaps.parts.size(); ++id) {
        const auto& p = gaps.parts[id];
        if (p.edge)
            continue;
        inside.x0 = std::min(inside.x0, p.box.x0);
        inside.y0 = std::min(inside.y0, p.box.y0);
        inside.x1 = std::max(inside.x1, p.box.x1);
        inside.y1 = std::max(inside.y1, p.box.y1);
    }
    if (inside.x1 <= inside.x0)
        return;
    std::vector<Byte> keep(gaps.parts.size());
    keep[0] = 1;
    bool gradient = paint.gradient();
    bool neutral_layer = paint.ink.chroma() < 18 && paint.paper.chroma() > 33;
    std::vector<int> evidence(gaps.parts.size()), dark(gaps.parts.size());
    for (int y = inside.y0; y < inside.y1; ++y) {
        for (int i = y * s.w + inside.x0; i < y * s.w + inside.x1; ++i) {
            int id = gaps.label[i];
            if (!id || raw[i] || gaps.parts[id].edge)
                continue;
            Ink c(s.rgb.data + 3 * i);
            if (gradient) {
                if (c.value() >= 251 || (c.b - c.r > 8 && c.b > 225))
                    ++evidence[id];
            } else if ((c.delta(paint.paper) < 26 &&
                        (!neutral_layer || c.chroma() * 2 >= paint.paper.chroma())) ||
                       (paint.wash && c.v() > 0 && c.u() < 0))
                ++evidence[id];
            if (c.value() < 140)
                ++dark[id];
        }
    }
    for (size_t id = 1; id < keep.size(); ++id) {
        auto& p = gaps.parts[id];
        if (!p.edge && gradient &&
            (evidence[id] < .40 * p.area || p.area < .007 * s.n ||
             (p.area < .009 * s.n && dark[id] > .02 * p.area)))
            continue;
        if (!p.edge && !gradient && paint.wash && p.area < .025 * s.n &&
            (dark[id] > .009 * p.area || evidence[id] < .56 * p.area || p.area < .003 * s.n))
            continue;
        // On a continuous translucent fill, another layer (a highway
        // or text) can own most of a real cutout. A compact interior
        // patch of clean background is positive evidence of a hole.
        // Roads crossing several times can cover much of the paper.
        // Give a broad, solid face more latitude than a thin text halo.
        bool broad = p.area > .003 * s.n && p.area > .55 * p.box.area() &&
                     std::min(p.box.width(), p.box.height()) >= .04 * s.shorter;
        bool cutout = !paint.wash && paint.ink.chroma() > 26 && p.area > .0014 * s.n &&
                      p.area > .36 * p.box.area() && evidence[id] > (broad ? .055 : .095) * p.area;
        if (p.edge || cutout ||
            (p.area >= std::max(32., s.n * .00032) && p.area > .20 * p.box.area() &&
             std::min(p.box.width(), p.box.height()) >= s.shorter * .015 &&
             (evidence[id] > .38 * p.area || p.area >= s.n * .007)))
            keep[id] = 1;
    }
    for (int y = inside.y0; y < inside.y1; ++y)
        for (int i = y * s.w + inside.x0; i < y * s.w + inside.x1; ++i)
            if (!keep[gaps.label[i]])
                mask[i] = 1;
}

// A label plate touching two screen edges has two straight, perpendicular
// ends. Detect it before closing small gaps to avoid merging it into a zone.
void strip_cards(Mask& plane, const Scene& s, bool framed) {
    int w = s.w, h = s.h;
    if (s.shorter < 84)
        return;
    // A compressed inset can include a narrow remnant of the surrounding
    // panel. Only trim a near-continuous border followed immediately by
    // exposed map. Leave a clipped layer that continues into the view.
    bool trimmed = false;
    if (framed) {
        for (bool vertical : {false, true})
            for (bool reverse : {false, true}) {
                int span = vertical ? h : w;
                auto index = [&](int u, int v) {
                    int pos = reverse ? (vertical ? w : h) - 1 - v : v;
                    return vertical ? u * w + pos : pos * w + u;
                };
                auto count = [&](int v) {
                    int total = 0;
                    for (int u = 0; u < span; ++u)
                        total += plane[index(u, v)];
                    return total;
                };
                if (count(0) < .75 * span || count(6) > .42 * span)
                    continue;
                for (int v = 0; v < 5 && count(v) > .50 * span; ++v)
                    for (int u = 0; u < span; ++u)
                        plane[index(u, v)] = 0;
                trimmed = true;
            }
    }
    for (int scan : {1, 3, 6}) {
        if (scan > 1 && !trimmed)
            break;
        for (int sx : {-1, 1})
            for (int sy : {-1, 1}) {
                auto at = [&](int x, int y) {
                    return (sy > 0 ? y : h - y - 1) * w + (sx > 0 ? x : w - x - 1);
                };
                if (!plane[at(scan + 1, scan + 1)])
                    continue;
                int dx = trimmed ? scan : 0, dy = dx;
                while (dx < w / 2 && plane[at(dx, scan)])
                    ++dx;
                while (dy < h / 3 && plane[at(scan, dy)])
                    ++dy;
                // A letter can intersect every scan across the top
                // margin. The other edge of the plate is still visible.
                if (trimmed && scan > 1 && dy >= 10 && dy < h / 3 && dx < 1.65 * dy) {
                    int extent = scan;
                    while (extent < w / 2 && plane[at(extent, dy - 4)])
                        ++extent;
                    dx = std::max(dx, extent);
                }
                if (dx < w * .08 || dy < h * .035 || dx >= w / 2 || dy >= h / 3 || dx * dy > s.n * .08 ||
                    dx < 1.65 * dy)
                    continue;
                int inside = 0, outside = 0;
                for (int x = 0; x < dx; ++x) {
                    inside += plane[at(x, dy - 2)];
                    outside += plane[at(x, dy + 2)];
                }
                for (int y = 0; y < dy; ++y) {
                    inside += plane[at(dx - 2, y)];
                    outside += plane[at(dx + 2, y)];
                }
                if (inside < .84 * (dx + dy) || outside > .23 * (dx + dy))
                    continue;
                for (int y = 0; y < dy; ++y)
                    for (int x = 0; x < dx; ++x)
                        plane[at(x, y)] = 0;
            }
    }
}

// A pale overlay and a saturated road can be close in RGB yet have
// different chroma. Account for both when counting paint support.
bool same_material(Ink ink, Ink c) {
    int a = c.chroma(), b = ink.chroma();
    return c.delta(ink) < 24 && std::abs(a - b) <= std::max(18, std::min(a, b) / 2);
}

// Text printed in the same hue as a zone can join it along an edge.
// Only trim a spur if it lacks the original material AND ends freely.
// A thin corridor connects two distant points of supported material.
void trim_type(Mask& mask, const Scene& s, const Paint& paint, const Mask& raw) {
    int w = s.w, h = s.h;
    int r = std::clamp(s.shorter / 100, 2, 7);
    Mask body(s.n);
    // A change in the underlying map (e.g. a broad river) can
    // shift the material away from its modal colour. Accept flat
    // patches at those colours as well, but not high-frequency type.
    for (int y = 0; y < s.h; ++y)
        for (int x = 0; x < s.w; ++x) {
            int i = y * s.w + x;
            if (!raw[i])
                continue;
            Ink c(s.rgb.at(x, y));
            if (same_material(paint.ink, c))
                body[i] = 1;
            else if (x >= 2 && y >= 2 && x + 2 < s.w && y + 2 < s.h)
                body[i] =
                    c.delta(Ink(s.rgb.at(x - 2, y))) < 20 && c.delta(Ink(s.rgb.at(x + 2, y))) < 20 &&
                    c.delta(Ink(s.rgb.at(x, y - 2))) < 20 && c.delta(Ink(s.rgb.at(x, y + 2))) < 20;
        }
    auto near = vote(smooth(body, s.w, s.h, r, .55), s.w, s.h, r, 1);
    Mask excess(s.n);
    for (int i = 0; i < s.n; ++i) {
        near[i] &= mask[i];
        excess[i] = mask[i] && !near[i];
    }
    Regions spurs(excess, w, h), bodies(near, w, h);
    Regions gaps(mask, w, h, false);
    std::vector<int> pigment(bodies.parts.size());
    for (int i = 0; i < s.n; ++i)
        if (near[i] && Ink(s.rgb.data + 3 * i).delta(paint.ink) < 24)
            ++pigment[bodies.label[i]];
    struct Contact {
        int known = 0, first = 0;
        bool corridor = false, exterior = false;
    };
    std::vector<Contact> evidence(spurs.parts.size());
    for (int i = 0; i < s.n; ++i)
        if (excess[i]) {
            auto& data = evidence[spurs.label[i]];
            data.known += body[i];
            for (int j : {i - 1, i + 1, i - w, i + w}) {
                if (j < 0 || j >= s.n || (j == i - 1 && i % w == 0) || (j == i + 1 && i % w == w - 1))
                    continue;
                int gap = gaps.label[j];
                if (gap && gaps.parts[gap].edge)
                    data.exterior = true;
                int id = bodies.label[j];
                if (bodies.parts[id].area < s.n * .0035 && pigment[id] < s.n * .00032)
                    continue;
                if (!data.first)
                    data.first = id;
                else if (data.first != id)
                    data.corridor = true;
            }
        }
    for (int i = 0; i < s.n; ++i)
        if (excess[i]) {
            int j = spurs.label[i];
            auto& p = spurs.parts[j];
            auto& data = evidence[j];
            if (data.exterior && !data.corridor && data.known < .56 * p.area && p.area < .035 * s.n)
                mask[i] = 0;
        }
}

std::vector<Candidate> propose_fill(const Scene& s, Paint paint, bool guided, bool blocks_only) {
    auto [raw, total, contested] = classify(s, paint);
    if (total < s.n * (guided ? .001 : .006) || total > s.n * .89)
        return {};
    if (total > .036 * s.n && total < .67 * s.n && paint.ink.chroma() >= 24) {
        auto blocks = shaded_blocks(s, paint, raw, total);
        if (!blocks.empty())
            return blocks;
    }
    if (blocks_only)
        return {};
    if (!guided && paint.ink.chroma() < 18 && !paint.wash)
        strip_cards(raw, s, paint.paper.chroma() > 33);
    int fine = radius(s.shorter, paint.wash ? .0045 : .002);
    if (paint.ink.chroma() > 28 && paint.paper.chroma() < 9 && total > .24 * s.n)
        fine = radius(s.shorter, .005);
    bool neutral = paint.gray && !paint.wash && paint.ink.value() > 215 && s.background.value() > 249;
    bool sheet = paint.paper.chroma() < 12 && (paint.paper.value() > 208 || paint.paper.value() < 45);
    int bridge = radius(s.shorter, paint.wash ? .015 : neutral ? .019 : .0065);
    if (paint.paper.value() > 245 && paint.ink.chroma() > 12 && paint.ink.chroma() < 25)
        bridge = radius(s.shorter, .019);
    Mask core = smooth(raw, s.w, s.h, fine, paint.wash ? .31 : .45);
    // Chromatic compression can assign a sliver along the opposite
    // side of a neighbouring zone to a darker, similarly coloured tint.
    // A shifted sample must belong to a patch, not just a row of pixels.
    if (contested && s.palette.size() >= 3 && !s.variations.empty()) {
        int r = std::clamp(s.shorter / 88, 3, 10);
        auto broad = smooth(raw, s.w, s.h, r, .68);
        auto near = vote(broad, s.w, s.h, r, 1);
        for (int i = 0; i < s.n; ++i)
            if (core[i] && !near[i] && Ink(s.rgb.data + 3 * i).delta(paint.ink) > 8)
                core[i] = 0;
    }
    bool translucent = !contested && sheet && !paint.wash && paint.ink.chroma() > 27 &&
                       total > .28 * s.n && (paint.paper.value() < 245 || paint.paper.chroma() > 3) &&
                       paint.ink.chroma() < 180;
    bool subdued = paint.gray && paint.paper.value() < 60 && paint.ink.chroma() <= 12;
    bool lettering =
        s.paper && paint.paper.value() >= 246 && !paint.wash && !paint.gray && !translucent;
    if (subdued && !guided && s.shorter >= 300) {
        int r = std::clamp(s.shorter / 120, 3, 7);
        auto thick = smooth(raw, s.w, s.h, r, .74);
        auto shell = vote(thick, s.w, s.h, r, 1);
        for (int i = 0; i < s.n; ++i)
            core[i] &= shell[i];
    }
    if (translucent) {
        // A transparent colour over a white background only gets darker
        // above a road. The inequality reverses on a dark map. Use all
        // channels so paint is still recognized on a complementary road.
        if ((paint.paper.value() > 232 || paint.paper.value() < 33) && paint.ink.chroma() > 45) {
            int sign = paint.paper.value() > 128 ? -1 : 1;
            Ink z = paint.ink;
            for (int i = 0; i < s.n; ++i) {
                Ink c(s.rgb.data + 3 * i);
                int a = sign * (c.r - z.r), b = sign * (c.g - z.g), d = sign * (c.b - z.b);
                int low = std::min({a, b, d}), high = std::max({a, b, d});
                if (low >= -9 && high < 96 && c.chroma() > 18)
                    core[i] = 1;
                if (low < -14 && high < 10 && paint.ink.chroma() > 100 &&
                    c.chroma() < .84 * paint.ink.chroma())
                    core[i] = 0;
            }
            core = smooth(core, s.w, s.h, fine);
        }
        bool competing = false;
        for (const Mode& m : s.modes) {
            Ink c = m.color;
            int du = c.u() - paint.ink.u(), dv = c.v() - paint.ink.v();
            if (c.chroma() > paint.ink.chroma() * 1.19 &&
                std::abs(du) + std::abs(dv) < .8 * paint.ink.chroma() && m.count > .002 * s.n)
                competing = true;
        }
        int r = competing ? std::clamp(s.shorter / 98, 3, 8) : std::clamp(s.shorter / 115, 2, 7);
        auto sturdy = smooth(core, s.w, s.h, r, .91);
        for (int i = 0; i < s.n; ++i) {
            if (!sturdy[i])
                continue;
            Ink c(s.rgb.data + 3 * i);
            sturdy[i] =
                core[i] && (c.delta(paint.ink) <= 29 || (paint.paper.value() > 220 && raw[i] &&
                                                         c.chroma() >= .82 * paint.ink.chroma()));
        }
        // A saturated road can cross the tint direction. Coherent
        // patches of the base material must still support the region.
        if (paint.paper.value() < 60 && (competing || paint.ink.chroma() > 75)) {
            Mask base(s.n);
            // A lighting gradient multiplies all channels. Allow the
            // corresponding change in saturation without accepting a
            // different hue running through the foreground.
            int variation = std::max(7, paint.ink.chroma() / 9);
            for (int i = 0; i < s.n; ++i) {
                Ink c(s.rgb.data + 3 * i);
                base[i] = c.delta(paint.ink) < 31 && std::abs(c.u() - paint.ink.u()) <= variation &&
                          std::abs(c.v() - paint.ink.v()) <= variation;
            }
            base = smooth(base, s.w, s.h, r, .24);
            for (int i = 0; i < s.n; ++i)
                sturdy[i] &= base[i];
        }
        auto near = vote(sturdy, s.w, s.h, r + 1, 1);
        for (int i = 0; i < s.n; ++i)
            core[i] &= near[i];
    }
    bool gradient = paint.gradient() && s.shorter >= 145;
    auto joined = gradient ? wash_layer(s, raw) : close_gaps(core, s.w, s.h, bridge);
    if (lettering && total > .03 * s.n && s.shorter >= 160)
        trim_type(joined, s, paint, raw);
    if (sheet && !paint.gray && !paint.wash && paint.ink.chroma() > 23 && total > .06 * s.n) {
        bool narrow = translucent && (paint.paper.value() <= 165 || paint.paper.value() >= 232);
        restore_interrupted(joined, s, paint, raw, narrow || (contested && s.palette.size() >= 3));
    }
    if (translucent && (paint.paper.value() > 232 || paint.paper.value() < 50)) {
        int r = std::clamp(s.shorter / 128, 2, 6);
        auto sturdy = vote(joined, s.w, s.h, r, (2 * r + 1) * (2 * r + 1));
        auto near = vote(sturdy, s.w, s.h, r, 1);
        for (int i = 0; i < s.n; ++i)
            joined[i] &= near[i];
    }
    if ((paint.wash && !gradient) || neutral)
        joined = smooth(joined, s.w, s.h, std::max(2, bridge / 2));
    if (paint.paper.value() > 245 && paint.ink.chroma() > 12 && paint.ink.chroma() < 25)
        joined = smooth(joined, s.w, s.h, bridge / 2);
    Regions regions(joined, s.w, s.h);
    int minimum = std::max(36, int(s.n * (guided ? .001 : .008)));
    std::vector<int> order;
    for (int i = 1; i < int(regions.parts.size()); ++i)
        if (plausible(regions.parts[i], s.shorter, minimum))
            order.push_back(i);
    std::stable_sort(order.begin(), order.end(),
                     [&](int i, int j) { return regions.parts[i].area > regions.parts[j].area; });
    if (order.empty())
        return {};
    int largest = regions.parts[order.front()].area;
    std::vector<Candidate> output;
    for (int id : order) {
        auto main = regions.parts[id];
        if (main.area < largest * .22 && !guided)
            break;
        float shape = shape_score(main, s.w, s.h);
        // Several disjoint zones can share a colour. With four or five
        // comparable faces even a good match can be a small share of the ink.
        bool peers = order.size() >= 4 && order.size() <= 5 && main.area > .38 * largest &&
                     shape > .80 && paint.ink.chroma() >= 48;
        if (!guided &&
            (shape < .56 || main.area < s.n * .014 || main.area < (peers ? .09 : .15) * total))
            continue;
        Rect box = main.box;
        Mask mask(s.n);
        int inliers = 0;
        for (int y = box.y0; y < box.y1; ++y)
            for (int i = y * s.w + box.x0; i < y * s.w + box.x1; ++i)
                if (regions.label[i] == id) {
                    mask[i] = 1;
                    inliers += raw[i];
                }
        float density = float(inliers) / main.area;
        if (density < (paint.wash ? .18f : .44f))
            continue;
        seal(mask, s, raw, paint);
        bool grouped = false;
        if (!guided && id == order[0]) {
            // Keep satellites of the same material, including much smaller
            // islands inside a hole. Peer-sized patches remain pickable.
            int k = std::max(36, int(.00035 * s.n));
            std::vector<int> left(s.h, s.w), right(s.h, -1);
            for (int y = box.y0; y < box.y1; ++y) {
                for (int x = box.x0; x < box.x1; ++x)
                    if (mask[y * s.w + x]) {
                        left[y] = x;
                        break;
                    }
                for (int x = box.x1 - 1; x >= box.x0; --x)
                    if (mask[y * s.w + x]) {
                        right[y] = x;
                        break;
                    }
            }
            for (int j = 1; j < int(regions.parts.size()); ++j) {
                auto& p = regions.parts[j];
                if (j == id || p.area < k)
                    continue;
                if (gradient && (p.area < .004 * largest || p.area < .00128 * s.n))
                    continue;
                if (gradient && p.area < .010 * largest && p.area < .006 * s.n) {
                    int padding = s.shorter / 20;
                    auto b = p.box;
                    if (b.x1 + padding > box.x0 && b.x0 - padding < box.x1 && b.y1 + padding > box.y0 &&
                        b.y0 - padding < box.y1)
                        continue;
                }
                if (p.area >= .22 * largest && !paint.wash)
                    continue;
                auto b = p.box;
                // A small detached site can resemble a legend swatch.
                // Keep it if the same material actually surrounds a
                // contrasting symbol and the island is near the zone.
                if (s.paper && !paint.wash && paint.ink.chroma() > 48 && p.area > .0009 * s.n &&
                    p.area < .015 * s.n && p.area > .52 * b.area() && !p.edge &&
                    std::max(b.width(), b.height()) < 2.4 * std::min(b.width(), b.height()) &&
                    b.x0 < box.x1 && b.x1 > box.x0 && b.y0 < box.y1 && b.y1 > box.y0) {
                    int pins = 0, pigment = 0;
                    for (int y = b.y0; y < b.y1; ++y)
                        for (int x = b.x0; x < b.x1; ++x) {
                            int i = y * s.w + x;
                            Ink c(s.rgb.data + 3 * i);
                            pins += c.chroma() > 60 && c.value() < 178 && c.delta(paint.ink) > 94;
                            pigment += raw[i];
                        }
                    if (pins > .032 * b.area() && pigment > .54 * b.area()) {
                        for (int y = b.y0; y < b.y1; ++y)
                            for (int x = b.x0; x < b.x1; ++x) {
                                int i = y * s.w + x;
                                if (regions.label[i] == j)
                                    mask[i] = 1;
                            }
                        grouped = true;
                        continue;
                    }
                }
                bool nested = box.contains(b.x0, b.y0) && box.contains(b.x1 - 1, b.y1 - 1);
                int mid = (b.y0 + b.y1) / 2;
                nested = nested && left[mid] < b.x0 && right[mid] >= b.x1;
                if (!nested && paint.wash && p.area > .039 * s.n && p.area > .15 * b.area())
                    nested = true;
                if (gradient && p.area > .005 * largest && p.area > .16 * b.area())
                    nested = true;
                if (!nested && (p.area < .0018 * s.n || p.area < .006 * largest ||
                                (p.edge && (p.area < .56 * b.area() || p.edge > .28 * p.perimeter)) ||
                                p.area < .29 * b.area() || p.perimeter > 9 * std::sqrt(p.area) ||
                                (p.area > .94 * b.area() && p.area < .025 * s.n)))
                    continue;
                if (nested && !gradient && (!paint.wash || p.area < .039 * s.n) &&
                    (p.area < .32 * b.area() || p.perimeter > 9 * std::sqrt(p.area)))
                    continue;
                if (p.area < .003 * s.n && p.area > (gradient ? .89 : .81) * b.area())
                    continue;
                if (translucent && !nested && p.area < .015 * largest && p.area < .48 * b.area())
                    continue;
                if (subdued && p.area < .017 * s.n && !nested)
                    continue;
                if (paint.paper.value() > 185 && paint.paper.value() < 232 &&
                    (p.area < .007 * s.n || p.area < .024 * largest) && !nested)
                    continue;
                if (paint.wash && !gradient && p.area < .011 * s.n && !nested)
                    continue;
                if (!paint.wash && !nested) {
                    // A disconnected park may have the right hue but no
                    // pixels of the actual overlay. Keep islands with
                    // material in common, even through partial occlusion.
                    int raw_count = 0, supported = 0, core = 0;
                    for (int y = b.y0; y < b.y1; ++y)
                        for (int x = b.x0; x < b.x1; ++x) {
                            int i = y * s.w + x;
                            if (regions.label[i] != j)
                                continue;
                            raw_count += raw[i];
                            int error = Ink(s.rgb.data + 3 * i).delta(paint.ink);
                            supported += error < 25;
                            core += error < 10;
                        }
                    // Compression softens the corners of a legend. Test
                    // for the actual paint at the margins so a clipped
                    // island that shares the pigment can still survive.
                    bool margin = std::min({b.x0, b.y0, s.w - b.x1, s.h - b.y1}) < .05 * s.shorter;
                    if (margin && p.area < .006 * s.n && core < .06 * p.area &&
                        (p.edge || p.area > .65 * b.area()))
                        continue;
                    // A panel or legend can enclose a patch of road grey.
                    // Require matching paint before promoting it to an island.
                    if (paint.ink.chroma() < 25 && supported < .20 * p.area)
                        continue;
                    if (p.area < .015 * s.n && paint.ink.chroma() < 45) {
                        if (raw_count < .78 * p.area || supported < .15 * p.area)
                            continue;
                    } else if (!s.paper && supported < .055 * p.area)
                        continue;
                }
                for (int y = b.y0; y < b.y1; ++y)
                    for (int i = y * s.w + b.x0; i < y * s.w + b.x1; ++i)
                        if (regions.label[i] == j)
                            mask[i] = 1;
                grouped = true;
            }
        }
        if (grouped && paint.wash)
            seal(mask, s, raw, paint);
        if (paint.ink.chroma() > 25 && paint.paper.value() > 185 && paint.paper.value() < 232)
            grow_rim(mask, s);
        float color = std::min(1.f, std::sqrt(paint.norm) / 55.f);
        float clarity = std::min(1.f, std::abs(paint.value) / 55.f);
        float distinct = paint.wash ? .68f : .75f * color + .25f * clarity;
        float quality = .55f * shape + .21f * std::min(1.f, density * 1.25f) + .24f * distinct;
        if (translucent || (lettering && !guided) ||
            (sheet && !guided && !paint.wash && paint.ink.chroma() > 48 && total > .12 * s.n)) {
            // An accent road through the overlay can otherwise propose
            // the same region with a few extra protruding branches.
            int supported = 0;
            for (int i = 0; i < s.n; ++i)
                if (mask[i]) {
                    Ink c(s.rgb.data + 3 * i);
                    supported += lettering ? same_material(paint.ink, c) : c.delta(paint.ink) < 24;
                }
            if (supported < .22 * main.area)
                quality -= .12f;
        }
        if (neutral && main.area > .12 * s.n) {
            quality += .10f;
            auto boundary = vote(mask, s.w, s.h, radius(s.shorter, .004), 1);
            for (int i = 0; i < s.n; ++i) {
                Ink c(s.rgb.data + 3 * i);
                if (boundary[i] && (c.value() < 207 || raw[i]))
                    mask[i] = 1;
            }
        }
        if (neutral)
            seal(mask, s, raw, paint);
        if (paint.gradient() && paint.ink.chroma() <= 12)
            quality += .067f;
        if (paint.wash && grouped)
            quality += .038f;
        if (paint.wash && id != order.front())
            quality -= .13f;
        if (paint.ink.chroma() >= 28 && total < .06 * s.n && main.area > .20 * s.n)
            quality -= .1f;
        if (paint.gray && !paint.wash && std::abs(paint.value) < 14)
            quality -= .14f;
        if (paint.ink.value() < 16 || paint.ink.value() > 250)
            quality -= .13f;
        if (!neutral && !paint.wash && paint.ink.chroma() < 14 && main.area > .47 * s.n)
            quality -= .20f;
        if (s.photo && paint.ink.chroma() < 64)
            quality -= .26f;

        if (guided || quality > .60f)
            output.push_back({std::move(mask), main, paint.ink, quality, density, distinct, false,
                              false, paint.wash, grouped});
        if (output.size() >= 6)
            break;
    }
    return output;
}

} // namespace

namespace {
using Color = std::array<int, 3>;
using Seed = std::array<int, 2>;

py::tuple proposal_item(const RGB& rgb, const Candidate& c) {
    Bytes mask({rgb.h, rgb.w});
    std::copy(c.mask.begin(), c.mask.end(), mask.mutable_data());
    const char* method = c.tiled      ? "blocks"
                         : c.outline  ? (c.pale ? "outline" : "stroke")
                         : c.bordered ? "bordered"
                         : c.pale     ? "wash"
                                      : "fill";
    return py::make_tuple(mask, method, Color{c.color.r, c.color.g, c.color.b},
                          std::min(.999f, c.quality), c.density, c.evidence, c.grouped);
}

py::object line_proposal(const Bytes& image, const Bytes& source) {
    RGB grid(image), src(source);
    std::optional<Candidate> loop;
    {
        py::gil_scoped_release release;
        loop = isolated_ink(grid, src);
    }
    if (!loop)
        return py::none();
    return proposal_item(grid, *loop);
}

py::object propose(const Bytes& image, std::optional<Seed> tap, std::optional<Color> target,
                   int threads, bool include_palette) {
    if (threads < 1 || threads > 6)
        throw std::invalid_argument("Invalid proposal worker budget");
    RGB rgb(image);
    if (rgb.w * rgb.h > 2000000)
        throw std::invalid_argument("Analysis image too large");
    if (tap && (unsigned((*tap)[0]) >= unsigned(rgb.w) || unsigned((*tap)[1]) >= unsigned(rgb.h)))
        throw std::invalid_argument("Seed is outside the image");
    if (target)
        for (int v : *target)
            if (v < 0 || v > 255)
                throw std::invalid_argument("Invalid color");
    std::vector<Candidate> selected;
    std::vector<Color> palette;
    std::optional<Color> paper;
    {
        py::gil_scoped_release release;
        Scene s(rgb);
        bool guided = tap || target;
        if (include_palette && !guided) {
            paper = Color{s.background.r, s.background.g, s.background.b};
            for (const auto& m : s.palette)
                palette.push_back({m.color.r, m.color.g, m.color.b});
            // A tiny adjacent face can have a clear peak without enough
            // area to enter the competitive palette. Only ask the joint
            // decoder about a second distinct, interior pigment.
            if (s.palette.size() == 1 && s.shorter <= 320) {
                Ink main = s.palette[0].color;
                for (const auto& m : s.modes) {
                    if (m.count < .003 * s.n || m.border || m.color.chroma() < 36 ||
                        m.color.delta(s.background) < 38 || m.color.delta(main) < 36 ||
                        similar_ink(main, m.color))
                        continue;
                    palette.push_back({m.color.r, m.color.g, m.color.b});
                    break;
                }
            }
        }
        std::optional<Ink> desired;
        if (target)
            desired = Ink((*target)[0], (*target)[1], (*target)[2]);
        else if (tap)
            desired = Ink(rgb.at((*tap)[0], (*tap)[1]));
        if (desired)
            s.modes.insert(s.modes.begin(), {*desired, s.n, 0});
        std::vector<Candidate> all;
        std::vector<Mode> trials;
        for (const auto& m : s.modes) {
            Paint paint(m.color, s.background);
            if (paint.ink.delta(s.background) < 4 && !paint.wash)
                continue;
            if (!guided && !paint.wash && paint.gray &&
                (paint.ink.value() < 7 || paint.ink.value() > 252 || std::abs(paint.value) < 14))
                continue;
            trials.push_back(m);
            if (trials.size() == 6)
                break;
        }
        const int base = int(trials.size());
        if (!guided)
            for (auto& m : s.accents)
                if (std::none_of(trials.begin(), trials.end(), [&](auto& q) {
                        return q.color.delta(m.color) < 23 && similar_ink(q.color, m.color);
                    }))
                    trials.push_back(m);
        // Different paint modes share only read-only pixels. Trace them
        // independently, then apply salience and stopping rules in order.
        int count = int(trials.size());
        const bool concurrent = threads > 1 && count > 1 && s.n >= 90000;
        std::vector<std::vector<Candidate>> planes(count);
        auto fill = [&](int i, int) {
            planes[i] = propose_fill(s, Paint(trials[i].color, s.background), guided, i >= base);
        };
        if (concurrent)
            parallel_for(count, threads, fill);
        bool skip_minor = false;
        for (int i = 0; i < count; ++i) {
            if (skip_minor && i < base &&
                std::none_of(
                    s.accents.begin(), s.accents.end(),
                    [&](auto& a) { return similar_ink(a.color, trials[i].color); }) &&
                (trials[i].color.chroma() < 48 || trials[i].count < .006 * s.n))
                continue;
            if (!concurrent)
                fill(i, 0);
            for (auto& c : planes[i])
                all.emplace_back(std::move(c));
            if (i < base && !all.empty() && !guided && !all.front().tiled &&
                all.front().quality > .87 && trials[i].count < all.front().main.area * .06)
                skip_minor = true;
        }
        // A pale halo from the shared streets can span two differently
        // painted objects and outrank both. Prefer their independent cores.
        if (!guided &&
            std::any_of(all.begin(), all.end(), [](auto& c) { return c.tiled && c.quality >= .8; }))
            for (auto& c : all)
                if (c.pale && !c.outline)
                    c.quality -= .16f;
        auto best =
            std::max_element(all.begin(), all.end(), [](const Candidate& a, const Candidate& b) {
                return a.quality < b.quality;
            });
        bool diffuse = !all.empty() && best->tiled && best->quality < .86f && best->density < .60f &&
                       best->color.chroma() < 40 && s.shorter <= 384;
        if (all.empty() || diffuse || best->main.area < s.n * .052 || best->quality < .80f ||
            (!best->tiled && best->density < .73f) ||
            (best->evidence < .24f && best->quality < .825f) ||
            (best->color.chroma() < 20 && best->main.area < s.n * .12)) {
            int reference =
                all.empty() || best->quality < .76f || best->evidence < .23f ? 0 : best->main.area;
            auto loops = strokes(s);
            if (loops.size() >= 2 && !all.empty() && best->tiled && (diffuse || best->quality < .8f) &&
                std::all_of(loops.begin(), loops.end(),
                            [](auto& c) { return c.pale && c.outline && c.density > .94f; }))
                reference = 0;
            for (auto& c : loops)
                if (c.main.area > reference * .68 &&
                    (reference < s.n * .07 || c.main.area < 2.1 * reference))
                    all.emplace_back(std::move(c));
        } else if (best->color.chroma() >= 32 || guided) {
            for (auto& c : pigment_loops(s, all))
                all.emplace_back(std::move(c));
        }
        if (desired) {
            for (auto& c : all) {
                if (tap && !c.mask[(*tap)[0] + (*tap)[1] * s.w])
                    c.quality = -1;
                else
                    c.quality += .5f * (1 - c.color.delta(*desired) / 255.f);
            }
        }
        std::stable_sort(all.begin(), all.end(),
                         [](const Candidate& a, const Candidate& b) { return a.quality > b.quality; });
        for (auto& c : all) {
            if (c.quality < .58f || (!guided && c.quality < .65f))
                break;
            bool duplicate = false;
            for (auto& other : selected) {
                int overlap = 0;
                for (int j = 0; j < s.n; ++j)
                    overlap += other.mask[j] & c.mask[j];
                if (overlap > .52 * std::min(c.main.area, other.main.area)) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) {
                std::vector<Candidate> divisions;
                if (!c.tiled && !c.outline && !c.pale && c.color.chroma() > 20)
                    complete_outline(c, s, divisions);
                if (tap) {
                    int seed = (*tap)[0] + (*tap)[1] * s.w;
                    for (auto& part : divisions)
                        if (part.mask[seed]) {
                            c = std::move(part);
                            break;
                        }
                }
                if (!guided && !divisions.empty() && selected.size() + divisions.size() <= 5) {
                    for (auto& part : divisions)
                        selected.emplace_back(std::move(part));
                } else
                    selected.emplace_back(std::move(c));
            }
            if (selected.size() >= (guided ? 1 : 5))
                break;
        }
        if (selected.size() > 1)
            resolve_ownership(s, selected);
    }
    py::list result;
    for (auto& c : selected)
        result.append(proposal_item(rgb, c));
    if (include_palette)
        return py::make_tuple(result, paper, palette);
    return result;
}
} // namespace

void bind_paint(py::module_& m) {
    m.def("isolated_ink", &line_proposal);
    m.def("propose", &propose, py::arg("image"), py::arg("tap"), py::arg("target"),
          py::arg("threads") = 1, py::arg("include_palette") = false);
}
} // namespace boundary
