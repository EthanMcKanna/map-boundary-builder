#include "paint.hpp"
#include "wire.hpp"

#include <bit>
#include <numeric>
#include <optional>

namespace boundary {
namespace {

// Restore the centre of a stroke instead of following its inner edge.
// Propagate equal-cost fronts from the material on either side. Orthogonal
// and diagonal steps cost 3 and 4 respectively. Limit propagation so an
// adjacent block of text cannot grow into the boundary.
void midpoint(Mask& mask, const Mask& line, int w, int h, int reach) {
    Mask distance(w * h, 255);
    for (int i = 0; i < w * h; ++i)
        if (!line[i])
            distance[i] = 0;
    auto relax = [&](int i, int j, int cost) {
        int d = distance[j] + cost;
        if (d <= reach * 3 && (distance[i] > d || (distance[i] == d && mask[j]))) {
            mask[i] = mask[j];
            distance[i] = Byte(d);
        }
    };
    for (int i = 0; i < w * h; ++i)
        if (line[i]) {
            int x = i % w;
            if (x)
                relax(i, i - 1, 3);
            if (i >= w) {
                relax(i, i - w, 3);
                if (x)
                    relax(i, i - w - 1, 4);
                if (x < w - 1)
                    relax(i, i - w + 1, 4);
            }
        }
    for (int i = w * h - 1; i >= 0; --i)
        if (line[i]) {
            int x = i % w;
            if (x < w - 1)
                relax(i, i + 1, 3);
            if (i < w * h - w) {
                relax(i, i + w, 3);
                if (x)
                    relax(i, i + w - 1, 4);
                if (x < w - 1)
                    relax(i, i + w + 1, 4);
            }
        }
}

// Keep the thin part of a line. This separates loop strokes from large
// cards and UI chrome of the same colour, even when the two touch.
Mask barriers(const Scene& s, int sign, int contrast) {
    int w = s.w, h = s.h;
    int paper = s.background.value();
    Mask ink(s.n);
    for (int i = 0; i < s.n; ++i)
        ink[i] = sign * (Ink(s.rgb.data + 3 * i).value() - paper) >= contrast;
    int count = std::accumulate(ink.begin(), ink.end(), 0);
    if (count < .001 * s.n || count > .235 * s.n)
        return {};
    int r = std::clamp(s.shorter / 85, 4, 11);
    if (count > .022 * s.n) {
        auto blocks = vote(ink, w, h, r, (2 * r + 1) * (2 * r + 1));
        blocks = vote(blocks, w, h, r, 1);
        // A caption may hide a short run of the line. Keep its inner
        // rim only when the block touches the screen perimeter. A contour
        // entering it can then leave again at the next visible stroke.
        Regions panels(blocks, w, h);
        auto interior = vote(blocks, w, h, 1, 9);
        for (int i = 0; i < s.n; ++i)
            if (blocks[i] && (interior[i] || !panels.parts[panels.label[i]].edge))
                ink[i] = 0;
    }
    return ink;
}

// Reconnect only a pair of branches that enter the same occluder. Sample
// an annulus just outside the icon and leave junctions or free ends alone.
bool bridge_markers(const Scene& s, Mask& line) {
    int w = s.w, h = s.h;
    Mask pin(s.n);
    int count = 0;
    for (int i = 0; i < s.n; ++i)
        count += (pin[i] = Ink(s.rgb.data + 3 * i).chroma() > 69);
    if (count < .0003 * s.n || count > .08 * s.n)
        return false;
    Regions parts(pin, w, h);
    bool changed = false;
    for (size_t id = 1; id < parts.parts.size(); ++id) {
        auto p = parts.parts[id];
        Rect b = p.box;
        int dx = b.width(), dy = b.height();
        if (p.area < s.n * .00025 || p.area > s.n * .017 || p.area < .48 * b.area() ||
            std::abs(dx - dy) > .4 * dx)
            continue;
        double cx = (b.x0 + b.x1 - 1) * .5, cy = (b.y0 + b.y1 - 1) * .5;
        double radius = .43 * (dx + dy);
        int r = int(std::ceil(radius + 3)), n = 2 * r + 1;
        int x = int(cx) - r, y = int(cy) - r;
        if (x < 0 || y < 0 || x + n > w || y + n > h)
            continue;
        Mask contact(n * n);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                double d = std::hypot(x + i - cx, y + j - cy);
                contact[j * n + i] = d <= radius + 2.5 && d >= radius && line[(y + j) * w + x + i];
            }
        Regions ends(vote(contact, n, n, 1, 1), n, n);
        if (ends.parts.size() != 3)
            continue;
        auto a = ends.parts[1].box, z = ends.parts[2].box;
        int x0 = (a.x0 + a.x1 - 1) / 2, y0 = (a.y0 + a.y1 - 1) / 2;
        int x1 = (z.x0 + z.x1 - 1) / 2, y1 = (z.y0 + z.y1 - 1) / 2;
        double length = std::hypot(x1 - x0, y1 - y0);
        if (length < 1.25 * radius || std::max({a.width(), a.height(), z.width(), z.height()}) > radius)
            continue;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                if (std::hypot(x + i - cx, y + j - cy) < radius)
                    line[(y + j) * w + x + i] = 0;
        int steps = int(std::ceil(length));
        for (int k = 0; k <= steps; ++k) {
            int u = x + x0 + std::lround(double(k) * (x1 - x0) / steps);
            int v = y + y0 + std::lround(double(k) * (y1 - y0) / steps);
            for (int j = std::max(0, v - 1); j <= std::min(h - 1, v + 1); ++j)
                for (int i = std::max(0, u - 1); i <= std::min(w - 1, u + 1); ++i)
                    line[j * w + i] = 1;
        }
        changed = true;
    }
    return changed;
}

// A long open stroke can have tips separated by a caption. Euclidean
// closing rounds every corner. Instead, measure distances along the ink
// and join only the two ends of the *same* almost-complete circuit.
bool finish_arc(Mask& line, const Scene& s) {
    int w = s.w, h = s.h;
    auto connected = vote(line, w, h, 1, 1);
    Regions parts(connected, w, h);
    std::vector<int> distance, queue;
    bool changed = false;
    for (int id = 1; id < int(parts.parts.size()); ++id) {
        const auto& p = parts.parts[id];
        if (p.edge || p.box.area() < s.n * .03 || p.area > .2 * p.box.area() ||
            std::min(p.box.width(), p.box.height()) < s.shorter * .14)
            continue;
        if (distance.empty())
            distance.resize(s.n);
        auto farthest = [&](int seed) {
            queue.clear();
            queue.push_back(seed);
            distance[seed] = 1;
            for (size_t k = 0; k < queue.size(); ++k) {
                int i = queue[k];
                // Only interior components can reach this loop.
                for (int j : {i - 1, i + 1, i - w, i + w})
                    if (!distance[j] && parts.label[j] == id) {
                        distance[j] = distance[i] + 1;
                        queue.push_back(j);
                    }
            }
            int last = queue.back();
            int length = distance[last] - 1;
            for (int i : queue)
                distance[i] = 0;
            return std::pair(last, length);
        };
        int a = farthest(p.first).first;
        auto [b, length] = farthest(a);
        int dx = b % w - a % w, dy = b / w - a / w;
        double gap = std::hypot(dx, dy);
        if (gap > s.shorter * .095 || length < 14 * gap ||
            length < 1.25 * (p.box.width() + p.box.height()))
            continue;
        int steps = std::max(1, int(std::ceil(gap)));
        for (int j = 0; j <= steps; ++j) {
            int x = a % w + std::lround(double(dx) * j / steps),
                y = a / w + std::lround(double(dy) * j / steps);
            for (int v = y - 1; v <= y + 1; ++v)
                for (int u = x - 1; u <= x + 1; ++u)
                    line[v * w + u] = 1;
        }
        changed = true;
    }
    return changed;
}

// For an isolated ink the two fronts on opposite sides of a
// dilated barrier locate even diagonal and dashed strokes. With pooled
// road and boundary colours, first close gaps to avoid fusing the roads.
void closed_loops(const Scene& s, const Mask& line, int tolerance, std::vector<Candidate>& output,
                  bool isolated = false) {
    int w = s.w, h = s.h;
    auto barrier = isolated        ? vote(line, w, h, tolerance, 1)
                   : tolerance < 0 ? close_diagonal(line, w, h, -tolerance)
                                   : close_gaps(line, w, h, tolerance);
    if (!isolated && tolerance > 12 && s.background.chroma() < 12 && s.background.value() > 110) {
        // A colored marker may hide just one short arc. Keep the broad
        // closure only near the obstruction, preserving sharp tips elsewhere.
        Mask pin(s.n);
        int count = 0;
        for (int i = 0; i < s.n; ++i)
            count += (pin[i] = Ink(s.rgb.data + 3 * i).chroma() > 68);
        if (count > .0004 * s.n && count < .018 * s.n) {
            auto near = vote(pin, w, h, std::max(3, tolerance / 2), 1);
            auto thin = close_gaps(line, w, h, 2);
            for (int i = 0; i < s.n; ++i)
                if (!near[i])
                    barrier[i] = thin[i];
        }
    }
    Regions cells(barrier, w, h, false);
    for (int id = 1; id < int(cells.parts.size()); ++id) {
        Region p = cells.parts[id];
        if (p.edge || p.area < s.n * .023 || p.area > s.n * .79 || p.area < p.box.area() * .235 ||
            p.perimeter > 17 * std::sqrt(p.area) ||
            std::min(p.box.width(), p.box.height()) < s.shorter * .14)
            continue;
        if (isolated && (p.area < s.n * .046 || p.area > .952 * p.box.area()))
            continue;
        Mask mask(s.n);
        // Fill small specks and text. Preserve actual nested loops.
        for (int i = 0; i < s.n; ++i)
            mask[i] = cells.label[i] == id;
        midpoint(mask, barrier, w, h, std::max(5, tolerance + (isolated ? 6 : 3)));
        mask = smooth(mask, w, h, std::clamp(s.shorter / 225, 1, 4));
        Regions rest(mask, w, h, false);
        // The outside of a thick letter or a location dot can be as
        // large as an exclusion. Look for map surface *inside* a second
        // closed face. Do not count the rim, the counters of tiny letters
        // or a solid accent on a neutral map as evidence of a cutout.
        std::vector<int> surface(rest.parts.size());
        for (int y = p.box.y0; y < p.box.y1; ++y)
            for (int i = y * w + p.box.x0; i < y * w + p.box.x1; ++i) {
                int gap = rest.label[i];
                if (!gap || rest.parts[gap].edge || !cells.label[i] || cells.label[i] == id)
                    continue;
                auto& face = cells.parts[cells.label[i]];
                if (face.area >= s.n * .00034 &&
                    Ink(s.rgb.data + 3 * i).chroma() < std::max(64, s.background.chroma() + 45))
                    ++surface[gap];
            }
        for (int i = 0; i < s.n; ++i) {
            int gap = rest.label[i];
            auto& part = rest.parts[gap];
            if (!part.edge && (part.area < s.n * .00048 || part.area < .22 * part.box.area() ||
                               (part.area < s.n * .009 && surface[gap] < .36 * part.area)))
                mask[i] = 1;
        }
        // Counters in map lettering (O, D, etc.) are genuine closed
        // faces with map pixels inside. Compare their pen to the outside
        // line at the same offset from the two adjacent faces.
        struct Pen {
            int r = 0, g = 0, b = 0, count = 0;
            void add(Ink c) {
                r += c.r;
                g += c.g;
                b += c.b;
                ++count;
            }
            Ink mean() const { return {r / count, g / count, b / count}; }
        };
        if (rest.parts.size() > 2) {
            Pen outside;
            std::vector<Pen> pens(rest.parts.size());
            for (int i = w; i < s.n - w; ++i) {
                if (mask[i] || !(mask[i - 1] || mask[i + 1] || mask[i - w] || mask[i + w]))
                    continue;
                int gap = rest.label[i];
                Ink c(s.rgb.data + 3 * i);
                // At one pixel wide the exact centre can be on either
                // side of the quantized edge. Take the strongest sample.
                for (int d : {-1, 1, -w, w}) {
                    Ink adjacent(s.rgb.data + 3 * (i + d));
                    if (adjacent.delta(s.background) > c.delta(s.background))
                        c = adjacent;
                }
                (rest.parts[gap].edge ? outside : pens[gap]).add(c);
            }
            if (outside.count) {
                Ink pen = outside.mean();
                Mask label(pens.size());
                for (size_t j = 1; j < pens.size(); ++j)
                    label[j] = pens[j].count && rest.parts[j].area < .004 * s.n &&
                               pens[j].mean().delta(pen) > 36;
                if (std::find(label.begin(), label.end(), 1) != label.end())
                    for (int i = 0; i < s.n; ++i)
                        mask[i] |= label[rest.label[i]];
            }
        }
        int edges = 0, touched = 0, r = 0, g = 0, b = 0;
        auto near = vote(line, w, h, 2, 1);
        auto box = p.box;
        int pad = isolated ? tolerance + 6 : 5;
        for (int y = std::max(1, box.y0 - pad); y < std::min(h - 1, box.y1 + pad); ++y)
            for (int x = std::max(1, box.x0 - pad); x < std::min(w - 1, box.x1 + pad); ++x) {
                int i = x + y * w;
                if (!mask[i] || (mask[i - 1] && mask[i + 1] && mask[i - w] && mask[i + w]))
                    continue;
                ++edges;
                touched += near[i];
                Ink c(s.rgb.data + 3 * i);
                r += c.r;
                g += c.g;
                b += c.b;
            }
        if (!edges || touched < (isolated ? .69 : .79) * edges)
            continue;
        float density = float(touched) / edges;
        float quality =
            .64f + .3f * density - std::max(0.f, float(edges / std::sqrt(p.area) - 7) * .023f);
        if (p.area > .964 * p.box.area())
            quality -= .18f;
        output.push_back({std::move(mask), p, Ink(r / edges, g / edges, b / edges), quality, density,
                          density, true});
        if (output.size() >= 6)
            break;
    }
}
// A map feature such as a park can share a zone's fill. Look for a
// second material that follows the perimeter, independently of which
// side of the edge it is on. Antialiasing between fill and background
// does not constitute a second material.
std::vector<int> perimeter(const Mask& mask, int w, int h) {
    std::vector<int> edge;
    for (int y = 1; y < h - 1; ++y)
        for (int x = 1; x < w - 1; ++x) {
            int i = y * w + x;
            if (mask[i] && !(mask[i - 1] && mask[i + 1] && mask[i - w] && mask[i + w]))
                edge.push_back(i);
        }
    return edge;
}

// A thin grey line can have less contrast than a road or share the
// luminance of the paper. Look for a repeated RGB colour before the
// area filter used for the general proposals has averaged it away.
// Score the coarse print of each mode before running a full resolution
// trace. Ink on a loop has an enclosed and an exposed side. A graticule,
// a paragraph of text or an open route can have the same number of
// colored pixels but most of them fail at least one of these tests.
float loop_score(const Mask& line, int w, int h) {
    int n = w * h, count = std::accumulate(line.begin(), line.end(), 0);
    if (count < .42 * std::min(w, h) || count > .23 * n)
        return 0;
    float best = 0;
    for (int radius : {0, 1, 2, 4, 6}) {
        auto band = vote(line, w, h, radius, 1);
        Regions cells(band, w, h, false);
        int area = 0;
        for (size_t i = 1; i < cells.parts.size(); ++i) {
            auto& p = cells.parts[i];
            if (!p.edge && p.area >= .003 * n)
                area += p.area;
        }
        if (area < .022 * n || area > .82 * n)
            continue;
        Mask inside(n), outside(n);
        for (int i = 0; i < n; ++i) {
            int id = cells.label[i];
            if (id) {
                const Region& p = cells.parts[id];
                if (p.edge)
                    outside[i] = 1;
                else if (p.area >= .003 * n)
                    inside[i] = 1;
            }
            if (i < w || i >= n - w || i % w == 0 || i % w == w - 1)
                outside[i] = 1;
        }
        int depth = radius + 2;
        auto outer = vote(outside, w, h, depth, 1);
        auto inner = vote(inside, w, h, depth, 1);
        int used = 0;
        for (int i = 0; i < n; ++i)
            used += line[i] & inner[i] & outer[i];
        float score = float(used) / count - .025f * radius;
        best = std::max(best, score);
        if (best > .84f)
            break;
    }
    return best;
}

struct InkPeak {
    float loop = 0;
    std::array<uint32_t, 16> cells{};
    int word = 0, total = 0, edge = 0, thin = 0;

    Ink color() const { return Ink(word >> 16, (word >> 8) & 255, word & 255); }
};
std::vector<InkPeak> line_colors(RGB rgb) {
    int w = rgb.w, h = rgb.h, n = w * h;
    int d = std::clamp(std::min(w, h) / 80, 4, 9);
    auto bucket = [](int word) {
        // Mix all three channels before truncating. Adjacent shades
        // and flat paper are extremely common on a rendered map.
        uint32_t code = uint32_t(word) * 0x9e3779b1u;
        code ^= code >> 16;
        return (code * 0x85ebca6bu) >> 19;
    };
    std::vector<InkPeak> hist(8192);
    int stride = std::max(1, std::max(w, h) / 300);
    for (int y = 0; y < h; ++y) {
        for (int x = y % stride; x < w; x += stride) {
            int i = y * w + x;
            Ink c(rgb.data + i * 3);
            int word = (c.r << 16) | (c.g << 8) | c.b;
            // A bounded histogram with one majority counter per bucket.
            // Hash collisions can suppress a candidate, never create ink. Every
            // survivor is tested again against all the original pixels.
            auto& bin = hist[bucket(word)];
            if (bin.total && bin.word != word) {
                --bin.total;
                continue;
            }
            if (!bin.total) {
                bin = {};
                bin.word = word;
            }
            ++bin.total;
            if (x < d || y < d || x >= w - d || y >= h - d) {
                ++bin.edge;
                continue;
            }
            if (bin.total * stride > n * .06)
                continue;
            // Require contrast on opposite sides along a possible normal.
            auto diff = [&](int j) { return c.delta(Ink(rgb.data + j * 3)) >= 3; };
            auto crest = [&](int step) { return diff(i + step) && diff(i - step); };
            if (crest(d) || crest(d * w) || crest((w + 1) * (d * 3 / 4)) ||
                crest((w - 1) * (d * 3 / 4))) {
                ++bin.thin;
                bin.cells[16 * y / h] |= 1u << (x * 24 / w);
            }
        }
    }
    std::vector<InkPeak> peaks;
    for (const auto& b : hist)
        if (b.total * stride > n * .00065 && b.total * stride < n * .06 && b.edge < .31 * b.total &&
            b.thin > .60 * (b.total - b.edge)) {
            // Intersect the coarse footprint with horizontal scanlines. A
            // closed outline leaves a gap between strokes on several rows.
            int fill = 0, count = 0, rows = 0, across = 0, space = 0;
            for (auto bits : b.cells)
                if (bits) {
                    int span = 32 - std::countl_zero(bits) - std::countr_zero(bits);
                    ++rows;
                    int p = std::popcount(bits);
                    fill += span;
                    space += span - p;
                    count += p;
                    if (span - p >= 2)
                        ++across;
                }
            if (rows < 4 || fill < 34 || count > 130 || space < fill * .18 || across < 3 || b.thin < 30)
                continue;
            peaks.push_back(b);
        }
    if (peaks.empty())
        return {};
    // Keep a bounded set of modes even on images with a large palette.
    std::sort(peaks.begin(), peaks.end(), [](auto& a, auto& b) { return a.thin > b.thin; });
    if (peaks.size() > 64)
        peaks.resize(64);
    std::array<int, 8192> index{};
    for (int k = 0; k < int(peaks.size()); ++k)
        index[bucket(peaks[k].word)] = k + 1;
    int factor = std::max(1, (std::max(w, h) + 95) / 96);
    int cols = (w + factor - 1) / factor, rows = (h + factor - 1) / factor;
    std::vector<Mask> maps(peaks.size(), Mask(cols * rows));
    for (int y = 0; y < h; ++y) {
        int row = (y / factor) * cols;
        for (int x = y % 2; x < w; x += 2) {
            auto c = rgb.at(x, y);
            int word = (int(c[0]) << 16) | (int(c[1]) << 8) | c[2];
            int id = index[bucket(word)] - 1;
            if (id >= 0 && peaks[id].word == word)
                maps[id][row + x / factor] = 1;
        }
    }
    for (size_t k = 0; k < peaks.size(); ++k)
        peaks[k].loop = loop_score(maps[k], cols, rows);
    std::erase_if(peaks, [](auto& peak) { return peak.loop < .49; });
    std::sort(peaks.begin(), peaks.end(), [](auto& a, auto& b) {
        auto rank = [](auto& p) { return p.loop + .06f * std::log(float(p.thin)); };
        return rank(a) > rank(b);
    });
    return peaks;
}

std::optional<Ink> rim_ink(const Scene& s, Ink paint, const std::vector<int>& edge, int radius) {
    struct Bin {
        int count = 0, r = 0, g = 0, b = 0;
    };
    std::vector<Bin> bins(32768);
    Bin* best = &bins.front();
    Ink paper = s.background;
    for (int i : edge) {
        int x = i % s.w, y = i / s.w;
        for (auto [dx, dy] : std::array<std::pair<int, int>, 5>{
                 {{0, 0}, {radius, 0}, {-radius, 0}, {0, radius}, {0, -radius}}}) {
            if (x + dx < 0 || x + dx >= s.w || y + dy < 0 || y + dy >= s.h)
                continue;
            Ink c(s.rgb.at(x + dx, y + dy));
            if (c.chroma() < 14 || c.delta(paint) < 23 || c.delta(paper) < 24)
                continue;
            auto& bin = bins[(c.r >> 3) * 1024 + (c.g >> 3) * 32 + (c.b >> 3)];
            bin.r += c.r;
            bin.g += c.g;
            bin.b += c.b;
            if (++bin.count > best->count)
                best = &bin;
        }
    }
    if (best->count < .12 * edge.size() || best->count < 24)
        return {};
    Ink color(best->r / best->count, best->g / best->count, best->b / best->count);
    double a = paint.r - paper.r, b = paint.g - paper.g, c = paint.b - paper.b;
    double t =
        std::clamp(((color.r - paper.r) * a + (color.g - paper.g) * b + (color.b - paper.b) * c) /
                       std::max(1., a * a + b * b + c * c),
                   0., 1.);
    Ink blend(std::lround(paper.r + t * a), std::lround(paper.g + t * b), std::lround(paper.b + t * c));
    if (color.delta(blend) < 17)
        return {};
    return color;
}

// The rim describes the outside of the area. A genuine cutout in
// the fill need not have a second rim of its own. Carry through holes
// already checked against the surrounding paper in the fill pass.
void retain_cutouts(Mask& rim, const Candidate& fill, const Scene& s) {
    Regions gaps(fill.mask, s.w, s.h, false);
    if (gaps.parts.size() <= 2)
        return;
    Mask keep(gaps.parts.size());
    // Repair holes lost to the outside rim. An independently traced
    // hole may contain islands that were too small for the fill pass.
    // Replacing that entire face with empty space would erase them.
    std::vector<int> covered(gaps.parts.size()), tinted(gaps.parts.size());
    // A park below a translucent overlay may fall outside the dominant
    // paint cluster. Don't carve it out of a closed face if the pixels
    // still have both the colour and strength of the surrounding tint.
    int tolerance = std::clamp(fill.color.chroma() / 3, 12, 26);
    for (int i = 0; i < s.n; ++i)
        if (int j = gaps.label[i]; j && rim[i] && !gaps.parts[j].edge) {
            ++covered[j];
            Ink c(s.rgb.data + 3 * i);
            tinted[j] += c.delta(fill.color) <= tolerance && c.chroma() >= .75 * fill.color.chroma();
        }
    for (size_t j = 1; j < keep.size(); ++j) {
        const auto& gap = gaps.parts[j];
        if (!gap.edge && gap.area > std::max(36., .001 * s.n) && covered[j] > .75 * gap.area &&
            (fill.color.chroma() < 40 || tinted[j] < .75 * gap.area))
            keep[j] = 1;
    }
    for (int i = 0; i < s.n; ++i)
        if (keep[gaps.label[i]])
            rim[i] = 0;
}

// A street can divide a filled shape when its ink also passes the
// outline test. Look beyond the outer stroke for a continuation from
// each end of the shared boundary. Separate small flat caps and text
// from long arms reaching across the map outside the candidate.
bool through_road(const Scene& s, const Regions& cells, const Mask& line, int first, int second) {
    int r = std::clamp(s.shorter / 64, 4, 14);
    Mask body(s.n);
    for (int i = 0; i < s.n; ++i)
        body[i] = cells.label[i] == first || cells.label[i] == second;
    auto near = vote(body, s.w, s.h, r, 1);
    int count = 0, paper = s.background.value();
    bool small = s.shorter <= 384;
    auto distant = small ? vote(near, s.w, s.h, r, 1) : Mask{};
    auto continuation = [&](int i) {
        Ink c(s.rgb.data + 3 * i);
        return c.chroma() < 48 && std::abs(c.value() - paper) >= (small ? 61 : 114);
    };
    for (int i = 0; i < s.n; ++i) {
        // JPEG colour bleed can change a dark stroke at the edge
        // of the tint. Allow its neutral continuation on plain paper.
        count += (body[i] = !near[i] && (line[i] || continuation(i)));
    }
    if (count < 6 * r)
        return false;
    Regions arms(body, s.w, s.h, true, small);
    if (std::count_if(arms.parts.begin() + 1, arms.parts.end(), [&](const Region& p) {
            return std::max(p.box.width(), p.box.height()) >= 3 * r;
        }) < 2)
        return false;
    // An antialiased corner can sit just outside the inner faces.
    // A road needs to leave the boundary itself, even on a thick stroke.
    std::vector<int> exterior(arms.parts.size());
    if (small)
        for (int i = 0; i < s.n; ++i)
            if (int id = arms.label[i]; id && !distant[i])
                ++exterior[id];
    // Streets connected at an outside junction may reach the outline
    // at several separate places. Average each contact patch locally.
    struct Contact {
        double x = 0, y = 0;
        int n = 0, id = 0;
        bool shared = false;
    };
    std::vector<Contact> tips;
    for (int y = 1; y < s.h - 1; ++y)
        for (int x = 1; x < s.w - 1; ++x) {
            int i = y * s.w + x;
            int id = arms.label[i];
            if (!id || (small && exterior[id] < 2 * r) ||
                !(near[i - 1] || near[i + 1] || near[i - s.w] || near[i + s.w]))
                continue;
            auto& box = arms.parts[id].box;
            if (std::max(box.width(), box.height()) < 3 * r)
                continue;
            auto found = std::find_if(tips.begin(), tips.end(), [&](const Contact& p) {
                return p.id == id && std::abs(double(x) * p.n - p.x) <= 2 * r * p.n &&
                       std::abs(double(y) * p.n - p.y) <= 2 * r * p.n;
            });
            if (found == tips.end()) {
                // Bound the pair search on dense street grids.
                if (tips.size() >= 32)
                    return false;
                tips.push_back({double(x), double(y), 1, id});
            } else {
                found->x += x;
                found->y += y;
                ++found->n;
            }
        }
    if (tips.size() < 2)
        return false;
    // Estimate the incoming direction from the outside portion of each
    // arm. Near a sharp corner, the second face starts farther along
    // the stroke. Searching sideways would also join nearby dead ends.
    for (auto& tip : tips) {
        tip.x /= tip.n;
        tip.y /= tip.n;
        int x0 = std::round(tip.x), y0 = std::round(tip.y);
        double dx = 0, dy = 0;
        for (int y = std::max(0, y0 - 3 * r); y < std::min(s.h, y0 + 3 * r + 1); ++y)
            for (int x = std::max(0, x0 - 3 * r); x < std::min(s.w, x0 + 3 * r + 1); ++x) {
                if (arms.label[y * s.w + x] != tip.id)
                    continue;
                dx += tip.x - x;
                dy += tip.y - y;
            }
        double norm = std::hypot(dx, dy);
        if (!norm)
            continue;
        // A road can follow the outline for a while before crossing
        // the fill. Take steps of one radius, recentering on painted
        // pixels. Maintain forward progress so we cannot walk around
        // arbitrary corners of the outline to reach a nearby seam.
        double px = tip.x, py = tip.y;
        for (int k = 1; k <= 22; ++k) {
            int xx = std::round(px + r * dx / norm), yy = std::round(py + r * dy / norm);
            int sx = 0, sy = 0, support = 0;
            bool a = false, b = false;
            for (int y = std::max(0, yy - 3 * r); y < std::min(s.h, yy + 3 * r + 1); ++y)
                for (int x = std::max(0, xx - 3 * r); x < std::min(s.w, xx + 3 * r + 1); ++x) {
                    int i = y * s.w + x;
                    int id = cells.label[i];
                    if (std::abs(x - xx) + std::abs(y - yy) <= r &&
                        (line[i] || (small && continuation(i)))) {
                        ++support;
                        sx += x;
                        sy += y;
                    }
                    a |= id == first;
                    b |= id == second;
                }
            if (!support)
                break;
            px = double(sx) / support;
            py = double(sy) / support;
            if (k >= 4) {
                dx = px - tip.x;
                dy = py - tip.y;
                norm = std::hypot(dx, dy);
                if (norm < .75 * k * r)
                    break;
            }
            if (a && b) {
                tip.shared = true;
                break;
            }
        }
    }
    // Two side streets near the same end do not imply a crossing.
    double separation = 6. * r;
    if (small)
        separation =
            std::max(separation, .40 * std::sqrt(cells.parts[first].area + cells.parts[second].area));
    for (size_t i = 1; i < tips.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            if (tips[i].shared && tips[j].shared &&
                std::hypot(tips[i].x - tips[j].x, tips[i].y - tips[j].y) > separation)
                return true;
    return false;
}

// Require individually closed faces of the same material which
// together explain the original footprint.
std::vector<Candidate> enclosed_zones(const Scene& s, const Candidate& fill, const Regions& cells,
                                      const Mask& line, const std::vector<int>& foreground,
                                      bool* crossing = nullptr, bool rim = false) {
    if (fill.main.area < .10 * s.n || fill.quality < .8f || fill.color.chroma() < 42 || fill.grouped)
        return {};
    int minimum = std::max(int(.027 * s.n), int(.10 * fill.main.area));
    int covered = 0;
    std::vector<int> ids;
    for (int id = 1; id < int(cells.parts.size()); ++id) {
        const Region& cell = cells.parts[id];
        if (cell.edge || foreground[id] < .82 * cell.area || !plausible(cell, s.shorter, minimum))
            continue;
        ids.push_back(id);
        covered += cell.area;
        if (ids.size() > 5)
            return {};
    }
    // A thick pen occupies more of a very small region. Accept a
    // smaller painted core only with a verified perimeter.
    if (ids.size() < 2 || covered < (rim && s.shorter <= 192 ? .66 : .82) * fill.main.area ||
        covered > 1.08 * fill.main.area)
        return {};
    std::vector<int> tint(cells.parts.size());
    Paint paint(fill.color, s.background);
    for (int i = 0; i < s.n; ++i)
        if (int id = cells.label[i])
            tint[id] += paint(Ink(s.rgb.data + 3 * i));
    if (ids.size() == 2 && through_road(s, cells, line, ids[0], ids[1])) {
        if (crossing)
            *crossing = true;
        return {};
    }
    for (int id : ids) {
        // A park seen through a translucent layer may be missing from
        // the initial mask. Require stronger independent colour support
        // when the original overlap is weaker.
        int area = cells.parts[id].area;
        if (tint[id] < (foreground[id] < .90 * area ? .94 : .84) * area)
            return {};
    }
    std::vector<Candidate> result;
    for (int id : ids) {
        Mask mask(s.n);
        for (int i = 0; i < s.n; ++i)
            mask[i] = cells.label[i] == id;
        midpoint(mask, line, s.w, s.h, 9);
        Regions gaps(mask, s.w, s.h, false);
        for (int i = 0; i < s.n; ++i) {
            const auto& p = gaps.parts[gaps.label[i]];
            if (!p.edge && p.area < .0013 * s.n)
                mask[i] = 1;
        }
        retain_cutouts(mask, fill, s);
        const Region& region = cells.parts[id];
        result.push_back({smooth(mask, s.w, s.h, 1), region, fill.color, fill.quality,
                          float(tint[id]) / region.area, fill.evidence, false, true});
    }
    return result;
}

bool colored_rim(const Scene& s, Candidate& fill, std::vector<Candidate>& divisions) {
    if (s.paper || fill.main.area < (s.palette.size() >= 2 ? .035 : .075) * s.n || fill.quality < .8f ||
        s.shorter < 160)
        return false;
    int w = s.w, h = s.h;
    int radius = std::clamp(int(std::lround(s.shorter * .0045)), 1, 4);
    const auto& mask = fill.mask;
    auto edge = perimeter(mask, w, h);
    auto color = rim_ink(s, fill.color, edge, radius);
    // Dark neutral outlines need a luminance threshold. JPEG colour
    // bleeding from the fill can turn their outside fringe into a
    // second apparent pigment, especially around small islands.
    if (!color || (color->chroma() < 40 && std::abs(color->value() - fill.color.value()) > 60))
        return false;
    int count = 0;
    Mask stroke(s.n);
    int limit = std::clamp(std::min(color->delta(fill.color), color->delta(s.background)) / 5, 13, 30);
    for (int i = 0; i < s.n; ++i)
        count += (stroke[i] = Ink(s.rgb.data + 3 * i).delta(*color) < limit);
    if (count < .001 * s.n || count > .09 * s.n)
        return false;
    // Require agreement in both directions. A label using the same
    // ink can cover an edge but neglect most of its length, and a road
    // network can touch the whole contour but also run far beyond it.
    auto near = vote(stroke, w, h, 2 * radius + 1, 1);
    int length = int(edge.size());
    int backed = std::count_if(edge.begin(), edge.end(), [&](int i) { return near[i]; });
    if (!length || backed < .5 * length)
        return false;
    Mask band(s.n);
    for (int i : edge)
        band[i] = 1;
    band = vote(band, w, h, 2 * radius + 1, 1);
    int aligned = 0;
    for (int i = 0; i < s.n; ++i)
        aligned += band[i] & stroke[i];
    if (aligned < .5 * count)
        return false;
    for (int width : {radius, radius * 3}) {
        auto line = close_diagonal(stroke, w, h, width);
        Regions faces(line, w, h, false);
        std::vector<int> overlap(faces.parts.size());
        for (int i = 0; i < s.n; ++i)
            overlap[faces.label[i]] += mask[i];
        Mask accepted(faces.parts.size());
        int common = 0;
        Paint tint(fill.color, s.background);
        for (int j = 1; j < int(faces.parts.size()); ++j) {
            auto& p = faces.parts[j];
            if (p.edge)
                continue;
            if (overlap[j] < .60 * p.area) {
                // A small island can lose its entire core when removing
                // thin roads. Its own closed rim and the original pixels
                // inside it provide an independent measurement.
                auto b = p.box;
                if (p.area < std::max(15., .00006 * s.n) || p.area > .0015 * s.n ||
                    !fill.main.box.contains(b.x0, b.y0) ||
                    !fill.main.box.contains(b.x1 - 1, b.y1 - 1) || p.area < .4 * b.area())
                    continue;
                int matches = 0;
                for (int y = b.y0; y < b.y1; ++y)
                    for (int i = y * w + b.x0; i < y * w + b.x1; ++i)
                        if (faces.label[i] == j) {
                            Ink c(s.rgb.data + 3 * i);
                            matches += tint(c) && c.delta(fill.color) < c.delta(s.background);
                        }
                if (matches < .60 * p.area)
                    continue;
            }
            accepted[j] = 1;
            common += overlap[j];
        }
        if (common < .60 * fill.main.area)
            continue;
        Mask result(s.n);
        for (int i = 0; i < s.n; ++i)
            result[i] = accepted[faces.label[i]];
        midpoint(result, line, w, h, 2 * width + 4);
        int both = 0, either = 0;
        for (int i = 0; i < s.n; ++i) {
            both += result[i] & mask[i];
            either += result[i] | mask[i];
        }
        if (both < .79 * either)
            continue;
        auto rim = perimeter(result, w, h);
        int full = int(rim.size());
        int seen = std::count_if(rim.begin(), rim.end(), [&](int i) { return near[i]; });
        if (!full || seen < .94 * full)
            continue;
        // A light road beneath a translucent tint can resemble the outer
        // stroke in RGB. It changes brightness while retaining the two
        // opponent components of the fill. Only let a distinct second
        // pigment partition the area. A softer rim can still refine it.
        if (std::abs(color->value() - fill.color.value()) >= 48 ||
            std::max(std::abs(color->u() - fill.color.u()), std::abs(color->v() - fill.color.v())) >=
                32)
            divisions = enclosed_zones(s, fill, faces, line, overlap);
        if (!divisions.empty())
            return true;
        retain_cutouts(result, fill, s);
        fill.mask = std::move(result);
        fill.bordered = true;
        return true;
    }
    return false;
}

// On a thumbnail, a neutral pen may cover only a fraction of a pixel.
// A road under paint changes brightness while retaining the tint, whereas
// an overprinted pen moves the pixel towards neutral in colour space too.
std::vector<Candidate> fine_dividers(const Scene& s, const Candidate& fill, bool& crossing) {
    const auto c = fill.color;
    if (s.shorter > 384 || s.shorter < 120 || fill.main.area < .10 * s.n || fill.quality < .8f ||
        c.chroma() < 42 || fill.grouped)
        return {};
    int sign = s.background.value() > 128 ? -1 : 1;
    int shade = c.value();
    if (sign * (shade - s.background.value()) < 22)
        return {};
    int length = c.u() * c.u() + c.v() * c.v();
    Mask contrast(s.n), depth(s.n);
    int strong = 0;
    for (int i = 0; i < s.n; ++i) {
        Ink p(s.rgb.data + 3 * i);
        int change = sign * (p.value() - shade);
        depth[i] = Byte(std::max(0, change));
        if (change >= 9 && (p.u() * c.u() + p.v() * c.v()) * 100 < 91 * length) {
            contrast[i] = Byte(change);
            strong += change >= 23;
        }
    }
    if (strong < s.shorter || strong > .18 * s.n)
        return {};
    // Compression blends a fine rim with the paper and weakens its
    // chroma. Check its continuity next to the outer paint edge before
    // relying on luminance alone to close the faces inside it.
    auto edge = perimeter(fill.mask, s.w, s.h);
    Mask ink(s.n);
    for (int i = 0; i < s.n; ++i)
        ink[i] = depth[i] >= 24;
    auto nearby = vote(ink, s.w, s.h, 2, 1);
    int backed = std::count_if(edge.begin(), edge.end(), [&](int i) { return nearby[i]; });
    if (backed > .64 * edge.size()) {
        // Where the rim is bold, a weak line with the same chroma as the
        // paint is a feature underneath a translucent fill. Keep lines
        // with evidence of a different pigment, even at lower contrast.
        for (int i = 0; i < s.n; ++i)
            ink[i] = depth[i] >= 70;
        auto bold = vote(ink, s.w, s.h, 2, 1);
        if (std::count_if(edge.begin(), edge.end(), [&](int i) { return bold[i]; }) > .65 * edge.size())
            for (int i = 0; i < s.n; ++i)
                if (depth[i] < 42 && !contrast[i])
                    depth[i] = 0;
        auto shell = vote(fill.mask, s.w, s.h, 1, 1);
        std::vector<Candidate> best;
        for (int threshold : {28, 19, 14}) {
            for (int i = 0; i < s.n; ++i)
                ink[i] = depth[i] >= threshold;
            auto line = close_gaps(ink, s.w, s.h, 1);
            for (int i = 0; i < s.n; ++i)
                ink[i] = !shell[i] || line[i];
            Regions cells(ink, s.w, s.h, false);
            std::vector<int> foreground(cells.parts.size());
            for (int i = 0; i < s.n; ++i)
                foreground[cells.label[i]] += fill.mask[i];
            auto parts = enclosed_zones(s, fill, cells, line, foreground, &crossing, true);
            if (crossing)
                return {};
            // The lower the sampling density, the less ink a diagonal
            // stroke covers per pixel. Keep testing for a crossing even
            // if a stronger threshold already produced two closed faces.
            if (parts.size() > best.size() && (best.empty() || threshold * 12 >= s.shorter))
                best = std::move(parts);
            if (best.size() == 5)
                break;
        }
        if (!best.empty())
            return best;
    }
    for (int threshold : {32, 17, 9}) {
        for (int i = 0; i < s.n; ++i)
            ink[i] = contrast[i] >= threshold;
        auto closed = close_gaps(ink, s.w, s.h, 1);
        Regions cells(closed, s.w, s.h, false);
        int covered = 0, count = 0;
        for (size_t k = 1; k < cells.parts.size(); ++k) {
            auto& p = cells.parts[k];
            if (!p.edge && p.area > .02 * s.n) {
                covered += p.area;
                ++count;
            }
        }
        if (count < 2 || covered < .82 * fill.main.area)
            continue;
        std::vector<int> foreground(cells.parts.size());
        for (int i = 0; i < s.n; ++i)
            foreground[cells.label[i]] += fill.mask[i];
        auto parts = enclosed_zones(s, fill, cells, closed, foreground, &crossing);
        if (crossing || !parts.empty())
            return parts;
    }
    return {};
}

} // namespace

// Printed zones often have both a tint and a contrasting rim. A short,
// strong line is a better local edge measurement than an averaged tint.
void complete_outline(Candidate& candidate, const Scene& s, std::vector<Candidate>& divisions) {
    if (colored_rim(s, candidate, divisions))
        return;
    // Evidence that a line continues beyond both sides of the outline
    // must also veto weaker thresholds and the single-face fallback.
    bool crossing = false;
    divisions = fine_dividers(s, candidate, crossing);
    if (crossing || !divisions.empty())
        return;
    int paper = s.background.value();
    int sign = paper > 128 ? -1 : 1;
    int tone = candidate.color.value();
    // Demand contrast on both sides of the line, not just against paper.
    int threshold = std::max(90, sign * (tone - paper) + 58);
    if (threshold > std::max(255 - paper, paper))
        return;
    auto line = barriers(s, sign, threshold);
    if (line.empty())
        return;
    int w = s.w, h = s.h;
    auto closed = close_gaps(line, w, h, 1);
    Regions cells(closed, w, h, false);
    size_t count = cells.parts.size();
    // Test the size and overlap before measuring paint inside the faces.
    std::vector<int> foreground(count);
    for (int i = 0; i < s.n; ++i)
        if (cells.label[i])
            foreground[cells.label[i]] += candidate.mask[i];
    int main = 0;
    for (int id = 1; id < int(count); ++id)
        if (!cells.parts[id].edge && foreground[id] > foreground[main])
            main = id;
    const auto& cell = cells.parts[main];
    if (main && cell.area < .88 * candidate.main.area) {
        divisions = enclosed_zones(s, candidate, cells, closed, foreground, &crossing);
        if (crossing || !divisions.empty())
            return;
    }
    if (main && cell.area > candidate.main.area * .68 && foreground[main] > .82 * cell.area &&
        cell.area < candidate.main.area * 1.32) {
        std::vector<int> material(count), distance(count), shift(count), exact(count), sample(count);
        Paint paint(candidate.color, s.background);
        for (int i = 0; i < s.n; ++i) {
            int id = cells.label[i];
            if (!id)
                continue;
            Ink c(s.rgb.data + 3 * i);
            material[id] += paint(c);
            sample[id] = i;
            exact[id] += c.delta(candidate.color) < 24;
            int along = (c.u() - paint.paper.u()) * paint.u + (c.v() - paint.paper.v()) * paint.v;
            shift[id] += std::clamp(int(along * 100.f / std::max(paint.norm, 1.f)), 0, 100);
            distance[id] += std::min(140, c.delta(candidate.color));
        }
        // Once a closed rim independently agrees with the large face, let
        // each inner face vote. This rescues a tiny island across a wide rim.
        Mask accepted(count), restored(s.n);
        std::optional<Regions> cavities;
        for (int id = 1; id < int(count); ++id) {
            auto& p = cells.parts[id];
            bool interior =
                cell.box.contains(p.box.x0, p.box.y0) && cell.box.contains(p.box.x1 - 1, p.box.y1 - 1);
            int minimum = std::max(15, int((interior ? .00006 : .0017) * s.n));
            if (p.edge || p.area < minimum || p.area < .2 * p.box.area())
                continue;
            // The bounding box of a concave zone includes exterior map
            // labels. Only rescue a weak island in a bounded cavity.
            if (interior && foreground[id] <= .36 * p.area && id != main) {
                if (!cavities) {
                    Mask outside(s.n);
                    for (int i = 0; i < s.n; ++i)
                        outside[i] = cells.label[i] != main;
                    cavities.emplace(outside, w, h);
                }
                if (cavities->parts[cavities->label[sample[id]]].edge)
                    continue;
            }
            bool tinted = material[id] > .42 * p.area && distance[id] < p.area * 72;
            // A highway through an exclusion can match the hue but
            // much less often the actual material of the main face.
            double ratio = double(p.area) / cell.area;
            if (2 * material[id] < p.area && exact[id] < .45 * exact[main] * ratio)
                tinted = false;
            // On a small enclosed island even one label may obscure the
            // whole centre. A consistent shift in hue under the type
            // still distinguishes that fragment from unpainted paper.
            if (interior && p.area < .0015 * s.n &&
                shift[id] > (p.area < .0003 * s.n ? 15 : 27) * p.area && distance[id] < p.area * 92)
                tinted = true;
            accepted[id] = id == main || (tinted && (interior || foreground[id] > .36 * p.area));
        }
        for (int i = 0; i < s.n; ++i)
            restored[i] = accepted[cells.label[i]];
        midpoint(restored, closed, w, h, 9);
        // Collapse isolated text specks, without sealing even a small hole.
        Regions gaps(restored, w, h, false);
        for (int i = 0; i < s.n; ++i) {
            auto& p = gaps.parts[gaps.label[i]];
            if (!p.edge && p.area < std::max(36., s.n * .0013))
                restored[i] = 1;
        }
        retain_cutouts(restored, candidate, s);
        candidate.mask = smooth(restored, w, h, 1);
        candidate.bordered = true;
        return;
    }
    if (std::abs(tone - paper) < 110) {
        line = vote(line, w, h, 1, 1);
        // This is an open stroke. It can place the edge more precisely
        // but cannot establish a new cutout or detached island by itself.
        auto proposed = candidate.mask;
        midpoint(proposed, line, w, h, 6);
        std::vector<int> pending;
        for (int i = 0; i < s.n; ++i)
            if (proposed[i] != candidate.mask[i])
                pending.push_back(i);
        move_border(candidate.mask, pending, w, h, 12);
    }
}

std::optional<Candidate> isolated_ink(RGB grid, RGB src) {
    if (std::min(grid.w, grid.h) < 96 || std::min(src.w, src.h) < 96)
        return {};
    if (std::max(src.w, src.h) > 1600 || std::max(grid.w, grid.h) > 768)
        throw std::invalid_argument("Outline raster exceeds limits");
    auto peaks = line_colors(src);
    if (peaks.empty())
        return trace_freehand(grid);
    Scene s(grid);
    int tried = 0;
    for (const auto& p : peaks) {
        if (tried++ == 2)
            break;
        Ink color = p.color();
        // Project occupied pixels, preserving a one-pixel-wide ridge even
        // when different backgrounds touch it on both sides.
        Mask line(s.n);
        for (int y = 0; y < src.h; ++y) {
            int row = (y * s.h / src.h) * s.w;
            for (int x = 0; x < src.w; ++x) {
                Ink c(src.at(x, y));
                if (c.r == color.r && c.g == color.g && c.b == color.b)
                    line[row + x * s.w / src.w] = 1;
            }
        }
        int pixels = std::accumulate(line.begin(), line.end(), 0);
        if (pixels > s.n * .06 || pixels < s.n * .00095)
            continue;
        std::vector<Candidate> found;
        for (int radius : {std::clamp(s.shorter / 170, 2, 4), std::clamp(s.shorter / 60, 5, 10),
                           std::clamp(s.shorter / 32, 9, 18)}) {
            closed_loops(s, line, radius, found, true);
            if (!found.empty())
                break;
        }
        for (auto& c : found) {
            // A cell bounded by the street grid has excellent forward
            // support. The converse fails: most of those streets continue
            // elsewhere. Also require most ink to belong to the proposed rim.
            Mask m(s.n);
            for (auto i : perimeter(c.mask, s.w, s.h))
                m[i] = 1;
            auto band = vote(m, s.w, s.h, std::clamp(s.shorter / 80, 4, 8), 1);
            int count = 0;
            for (int i = 0; i < s.n; ++i)
                count += band[i] & line[i];
            if (count < .79 * pixels)
                continue;
            c.color = color;
            c.pale = color.delta(s.background) <= 40;
            c.evidence = float(count) / pixels;
            c.quality = std::min(.98f, c.quality + .04f * c.evidence);
            return std::move(c);
        }
        if (auto item = trace_loop(grid, line, color))
            return item;
    }
    return trace_freehand(grid);
}

namespace {
// Diffuse compression noise around a stroke can also suggest a weak
// group of coloured blocks. Such a group must not mask the stroke.
bool explains_ink(const Candidate& c) {
    return c.quality >= .77f && !(c.tiled && c.density < .58f && c.quality < .89f);
}

std::vector<Candidate> loop_peers(const Scene& s, const std::vector<Candidate>& fills, Mask ink,
                                  bool faint) {
    int count = std::accumulate(ink.begin(), ink.end(), 0);
    if (count <= s.n * .002 || count >= s.n * (faint ? .2 : .13))
        return {};
    // A connected road network can enclose many blocks. It is still
    // a single line system, often leaving the frame.
    int tolerance = faint ? 2 : std::max(1, s.shorter / 260);
    // A one-pixel oblique stroke is connected through corners. Use
    // complementary connectivity for ink (8) and enclosed faces (4).
    Regions pigments(close_gaps(ink, s.w, s.h, tolerance), s.w, s.h, true, true);
    size_t count_needed = fills.empty() ? 2 : 1;
    size_t strokes = 0;
    Mask independent(pigments.parts.size());
    for (size_t i = 1; i < pigments.parts.size(); ++i) {
        const auto& p = pigments.parts[i];
        if ((!p.edge || (faint && p.edge < .08 * p.perimeter)) && p.box.area() > .023 * s.n &&
            p.area < (faint ? .56 : .42) * p.box.area()) {
            independent[i] = 1;
            ++strokes;
        }
    }
    // Subpixel antialiasing can leave no exact RGB mode along a thin,
    // coloured line. A single pigment component is safe to propose if
    // the line is thin and nearly all its pigment follows the perimeter.
    bool single = !faint && strokes == 1 && fills.empty() && count < .046 * s.n;
    if (strokes < count_needed && !single)
        return {};
    for (int i = 0; i < s.n; ++i)
        ink[i] &= independent[pigments.label[i]];
    std::vector<Candidate> out;
    closed_loops(s, ink, tolerance, out);
    std::erase_if(out, [&](const Candidate& c) {
        if (c.color.chroma() < (faint ? 17 : 48) || c.density < (faint ? .94 : .86) || c.quality < .8)
            return true;
        if (faint) {
            int support = 0;
            auto points = perimeter(c.mask, s.w, s.h);
            for (int i : points) {
                Ink q(s.rgb.data + 3 * i);
                int along = q.u() * c.color.u() + q.v() * c.color.v();
                int across = q.u() * c.color.v() - q.v() * c.color.u();
                support += q.chroma() >= 8 && std::abs(across) < along;
            }
            if (support < .77 * points.size())
                return true;
        }
        if (single) {
            if (c.density < .94 || c.main.area < .065 * s.n)
                return true;
            Mask edge(s.n);
            for (int i : perimeter(c.mask, s.w, s.h))
                edge[i] = 1;
            auto near = vote(edge, s.w, s.h, std::clamp(s.shorter / 110, 3, 7), 1);
            int aligned = 0;
            for (int i = 0; i < s.n; ++i)
                aligned += ink[i] & near[i];
            return aligned < .88 * count;
        }
        // The artwork can have a bright frame around a paler fill.
        // A peer outline must describe an independent part of the map.
        for (const auto& fill : fills) {
            if (!explains_ink(fill))
                continue;
            int common = 0;
            for (int i = 0; i < s.n; ++i)
                common += c.mask[i] & fill.mask[i];
            if (common > .2 * std::min(fill.main.area, c.main.area))
                return true;
        }
        return false;
    });
    if (out.size() < count_needed && !single)
        return {};
    return out;
}
} // namespace

// A line can be a peer of a filled zone or of another line. Remove
// explained paint before counting independent loops, even if a stroke
// uses exactly the same colour as a nearby fill.
std::vector<Candidate> pigment_loops(const Scene& s, const std::vector<Candidate>& fills) {
    if (s.photo || s.shorter < 20 || s.background.chroma() >= 32)
        return {};
    // Chroma subsampling spreads the pigment of a narrow line. Its
    // luminance usually remains sharp. Use it to locate the line,
    // then require consistent hue around the complete perimeter.
    bool neutral = s.shorter <= 384 && s.background.chroma() < 12;
    Mask ink(s.n), band(neutral ? s.n : 0);
    for (int i = 0; i < s.n; ++i) {
        Ink c(s.rgb.data + 3 * i);
        int chroma = c.chroma();
        ink[i] = chroma >= 54;
        if (neutral) {
            int strength = std::abs(c.value() - s.background.value());
            band[i] = strength >= 56 || (chroma >= 6 && strength >= 28) || chroma >= 48;
        }
    }
    for (const auto& fill : fills) {
        if (!explains_ink(fill))
            continue;
        for (int i = 0; i < s.n; ++i)
            if (fill.mask[i]) {
                ink[i] = 0;
                // A fragment grouped with a distant fill can be part
                // of a second outline drawn with the same pen.
                if (neutral && (!fill.grouped || fill.main.box.contains(i % s.w, i / s.w)))
                    band[i] = 0;
            }
    }
    if (neutral) {
        int weak = 0;
        for (int i = 0; i < s.n; ++i)
            weak += band[i] && !ink[i];
        if (weak > .001 * s.n) {
            auto peers = loop_peers(s, fills, std::move(band), true);
            if (!peers.empty()) {
                for (auto& c : peers)
                    c.pale = true;
                return peers;
            }
        }
    }
    return loop_peers(s, fills, std::move(ink), false);
}

std::vector<Candidate> strokes(const Scene& s) {
    if (s.photo || s.shorter < 20)
        return {};
    auto out = pigment_loops(s, {});
    if (!out.empty())
        return out;
    int sign = s.background.value() > 128 ? -1 : 1;
    for (int contrast : {91, 52}) {
        auto line = barriers(s, sign, contrast);
        if (line.empty())
            continue;
        int tolerance = std::max(1, s.shorter / 260);
        Mask repaired = line;
        bool bridged = bridge_markers(s, repaired);
        if (bridged)
            closed_loops(s, repaired, tolerance, out);
        if (out.empty())
            closed_loops(s, line, tolerance, out);
        if (out.empty()) {
            int caption = -std::clamp(s.shorter / 50, 4, 14);
            closed_loops(s, repaired, caption, out);
            if (out.empty() && bridged)
                closed_loops(s, line, caption, out);
        }
        if (out.empty() && finish_arc(repaired, s))
            closed_loops(s, repaired, tolerance, out);
        if (out.empty()) {
            closed_loops(s, line, std::clamp(s.shorter / 17, 5, 40), out);
        }
        if (!out.empty())
            break;
    }
    if (out.empty() && s.background.chroma() <= 3) {
        // Some exports use a barely tinted stroke with less contrast than
        // the roads. Group equal, non-neutral pixels instead of thresholding
        // the street grid, then allow one short erased segment.
        Mask pale(s.n);
        int count = 0;
        for (int i = 0; i < s.n; ++i) {
            Ink c(s.rgb.data + 3 * i);
            int d = c.delta(s.background);
            count += (pale[i] = c.chroma() >= 2 && c.chroma() <= 9 && d >= 3 && d <= 31);
        }
        if (count > .002 * s.n && count < .055 * s.n) {
            closed_loops(s, pale, std::clamp(s.shorter / 220, 1, 3), out);
            if (out.empty())
                closed_loops(s, pale, std::clamp(s.shorter / 34, 2, 18), out);
            for (auto& c : out)
                c.pale = true;
        }
    }
    if (out.empty() && s.background.chroma() <= 15 && s.shorter >= 96) {
        // In low-contrast artwork the outline can be exactly neutral
        // and only a few intensity levels away from the map. A repeated
        // stroke colour must account for a continuous loop on its own.
        int count[256]{};
        for (int i = 0; i < s.n; ++i) {
            Ink c(s.rgb.data + 3 * i);
            int d = c.delta(s.background);
            if (c.chroma() <= 2 && d >= 4 && d <= 36)
                ++count[c.value()];
        }
        for (int trial = 0; trial < 2 && out.empty(); ++trial) {
            int tone = int(std::max_element(count, count + 256) - count);
            int area = count[tone];
            count[tone] = 0;
            if (area < s.n * .002)
                break;
            if (area > s.n * .055)
                continue;
            Mask ink(s.n);
            for (int i = 0; i < s.n; ++i) {
                Ink c(s.rgb.data + 3 * i);
                ink[i] = c.chroma() <= 2 && c.value() == tone;
            }
            closed_loops(s, ink, std::clamp(s.shorter / 230, 1, 3), out);
            std::erase_if(out, [](auto& c) { return c.density < .925 || c.quality < .8; });
            for (auto& c : out)
                c.pale = true;
        }
    }
    return out;
}

} // namespace boundary
