#include "regions.hpp"

#include <pybind11/stl.h>

#include <bit>
#include <cstring>
#include <type_traits>
namespace boundary {

// Rim pixels often alternate between ink, JPEG ringing and white type.
// A dilation followed by a colour test can add disconnected specks or
// surround a one-pixel gap. Move a pixel only if its eight neighbours
// contain a single run of paint and a single run of background, each
// with an edge contact. Check the current mask after every change.
static bool simple_change(const Mask& mask, int i, int w, int h) {
    int x = i % w;
    bool top = i >= w, bottom = i < (h - 1) * w, right = x < w - 1;
    unsigned ring = (top && mask[i - w]) | ((top && right && mask[i - w + 1]) << 1) |
                    ((right && mask[i + 1]) << 2) | ((right && bottom && mask[i + w + 1]) << 3) |
                    ((bottom && mask[i + w]) << 4) | ((bottom && x && mask[i + w - 1]) << 5) |
                    ((x && mask[i - 1]) << 6) | ((x && top && mask[i - w - 1]) << 7);
    unsigned transitions = ring ^ ((ring >> 1) | ((ring & 1) << 7));
    return (ring & 0x55) && (~ring & 0x55) && std::popcount(transitions) == 2;
}

void move_border(Mask& mask, std::vector<int>& pending, int w, int h, int passes) {
    for (int pass = 0; pass < passes && !pending.empty(); ++pass) {
        size_t n = 0;
        for (int i : pending)
            if (simple_change(mask, i, w, h))
                mask[i] ^= 1;
            else
                pending[n++] = i;
        if (n == pending.size())
            break;
        pending.resize(n);
    }
}

// A compile-time radius lets the compiler process several neighboring
// columns per instruction. Keep the rolling sum for wider windows.
template <int Radius> Mask filter_rows(const Mask& src, int w, int h, int radius, int threshold) {
    constexpr bool fixed = Radius > 0;
    // At most 17 bytes contribute to a column of a fixed-size kernel.
    using Column = std::conditional_t<fixed, int16_t, int>;
    const int r = fixed ? Radius : radius;
    Mask out(w * h);
    // Repeat the outside columns once per row. The inner horizontal
    // window can then advance without clamping at either image edge.
    std::vector<Column> storage(w + 2 * r);
    Column* column = storage.data() + r;
    for (int y = -r; y < r; ++y) {
        auto row = src.data() + std::clamp(y, 0, h - 1) * w;
        for (int x = 0; x < w; ++x)
            column[x] += row[x];
    }
    for (int y = 0; y < h; ++y) {
        auto add = src.data() + std::min(y + r, h - 1) * w;
        auto drop = src.data() + std::max(y - r, 0) * w;
        for (int x = 0; x < w; ++x)
            column[x] += add[x];
        std::fill_n(column - r, r, column[0]);
        std::fill_n(column + w, r, column[w - 1]);
        Byte* target = out.data() + y * w;
        if constexpr (fixed) {
            for (int x = 0; x < w; ++x) {
                int sum = 0;
                for (int j = -Radius; j <= Radius; ++j)
                    sum += column[x + j];
                target[x] = sum >= threshold;
            }
        } else {
            int sum = 0;
            for (int x = -r; x <= r; ++x)
                sum += column[x];
            target[0] = sum >= threshold;
            for (int x = 1; x < w; ++x) {
                sum += column[x + r] - column[x - r - 1];
                target[x] = sum >= threshold;
            }
        }
        for (int x = 0; x < w; ++x)
            column[x] -= drop[x];
    }
    return out;
}

Mask vote(const Mask& src, int w, int h, int r, int threshold) {
    if (r <= 0)
        return src;
    switch (r) {
    case 1:
        return filter_rows<1>(src, w, h, r, threshold);
    case 2:
        return filter_rows<2>(src, w, h, r, threshold);
    case 3:
        return filter_rows<3>(src, w, h, r, threshold);
    case 4:
        return filter_rows<4>(src, w, h, r, threshold);
    case 5:
        return filter_rows<5>(src, w, h, r, threshold);
    case 6:
        return filter_rows<6>(src, w, h, r, threshold);
    case 7:
        return filter_rows<7>(src, w, h, r, threshold);
    case 8:
        return filter_rows<8>(src, w, h, r, threshold);
    default:
        return filter_rows<0>(src, w, h, r, threshold);
    }
}

// Rectangular closing cannot join two oblique ends with no shared
// column or row. A chamfer disk can, at a cost independent of its radius.
Mask close_diagonal(Mask line, int w, int h, int radius) {
    Mask distance(w * h);
    for (int phase : {1, 0}) {
        for (int i = 0; i < w * h; ++i)
            distance[i] = line[i] == phase ? 0 : 240;
        for (int s : {1, -1})
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    int i = s > 0 ? y * w + x : w * h - 1 - (y * w + x);
                    int d = distance[i];
                    if (!d)
                        continue;
                    if (x)
                        d = std::min(d, distance[i - s] + 3);
                    if (y > 0) {
                        d = std::min(d, distance[i - s * w] + 3);
                        if (x)
                            d = std::min(d, distance[i - s * (w + 1)] + 4);
                        if (x < w - 1)
                            d = std::min(d, distance[i - s * (w - 1)] + 4);
                    }
                    distance[i] = Byte(d);
                }
        for (int i = 0; i < w * h; ++i)
            line[i] = (distance[i] <= 3 * radius) == phase;
    }
    return line;
}

// Whole words accelerate long solid bands and empty scanlines. A
// noncanonical byte simply falls back to the per-pixel nonzero test.
static int run_end(const Byte* row, int x, int w, bool ink) {
    const uint64_t expected = ink ? 0x0101010101010101ULL : 0;
    for (; x + 8 <= w; x += 8) {
        uint64_t word;
        std::memcpy(&word, row + x, sizeof(word));
        if (word != expected)
            break;
    }
    while (x < w && bool(row[x]) == ink)
        ++x;
    return x;
}

// Label maximal runs in row order. The vertical overlap contributes two
// shared edges per pixel and merges any touching runs from the last row.
// Choosing the first root preserves scan order, including after a merge.
Regions::Regions(const Mask& src, int width, int height, bool foreground, bool diagonal)
    : w(width), h(height), label(w * h) {
    struct Run {
        int start, end, id;
    };
    std::vector<Run> previous, current;
    std::vector<int> parent{0};
    parts.push_back({});
    auto root = [&](int id) {
        while (parent[id] != id) {
            parent[id] = parent[parent[id]];
            id = parent[id];
        }
        return id;
    };
    bool merged = false;
    for (int y = 0; y < h; ++y) {
        current.clear();
        size_t above = 0;
        int offset = y * w;
        auto row = src.data() + offset;
        for (int x = 0; x < w;) {
            x = run_end(row, x, w, !foreground);
            if (x == w)
                break;
            int start = x++;
            x = run_end(row, x, w, foreground);
            int id = 0, shared = 0;
            // A diagonal contact connects linework without sharing any
            // horizontal edge. Zero shared pixels keeps the perimeter exact.
            while (above < previous.size() && previous[above].end <= start - diagonal)
                ++above;
            for (size_t j = above; j < previous.size() && previous[j].start < x + diagonal; ++j) {
                const Run& p = previous[j];
                shared += std::min(x, p.end) - std::max(start, p.start);
                int other = root(p.id);
                if (id == 0)
                    id = other;
                else if (id != other) {
                    if (other < id)
                        std::swap(id, other);
                    parent[other] = id;
                    merged = true;
                }
            }
            if (id == 0) {
                id = int(parts.size());
                parent.push_back(id);
                parts.push_back({{w, h, 0, 0}, 0, 0, 0, offset + start});
                if (parts.size() > 500000)
                    throw std::invalid_argument("Excessive image fragmentation");
            }
            current.push_back({start, x, id});
            std::fill_n(label.data() + offset + start, x - start, id);
            auto& p = parts[id];
            p.box.x0 = std::min(p.box.x0, start);
            p.box.y0 = std::min(p.box.y0, y);
            p.box.x1 = std::max(p.box.x1, x);
            p.box.y1 = y + 1;
            p.area += x - start;
            p.perimeter += 2 * (1 + x - start - shared);
            p.edge += (start == 0) + (x == w) + ((y == 0) + (y == h - 1)) * (x - start);
        }
        previous.swap(current);
    }
    if (!merged)
        return;
    // Parents only point backward. Collapse the trees and compact the
    // result in one pass, then remap the per-pixel labels exactly once.
    int next = 1;
    for (int id = 1; id < int(parent.size()); ++id) {
        const auto& p = parts[id];
        if (parent[id] == id) {
            parent[id] = next;
            parts[next++] = p;
        } else {
            parent[id] = parent[parent[id]];
            auto& q = parts[parent[id]];
            q.area += p.area;
            q.perimeter += p.perimeter;
            q.edge += p.edge;
            q.box.x0 = std::min(q.box.x0, p.box.x0);
            q.box.y0 = std::min(q.box.y0, p.box.y0);
            q.box.x1 = std::max(q.box.x1, p.box.x1);
            q.box.y1 = std::max(q.box.y1, p.box.y1);
        }
    }
    parts.resize(next);
    for (int& x : label)
        x = parent[x];
}

namespace {
// A town name is usually offset from the actual point it labels. Look
// beside the text for isolated disks in either polarity. All distances
// are relative to the printed type, independent of the raster scale.
// At small sizes a descender can join a marker to its caption. Look at
// the exposed end of the component, where the disk should first widen,
// then narrow before the joining stroke. Verify the interior as well as
// the silhouette to reject open loops, punctuation and serifs.
Rect joined_disk(const Regions& cells, int id, int side, double height) {
    Rect r = cells.parts[id].box;
    const int start = side > 0 ? r.y0 : r.y1 - 1;
    const int limit = std::min({20, int(.6 * height), r.height() / 2, r.width()});
    int width = 0, left = 0, right = 0;
    for (int step = 0; step * 2 <= limit; ++step) {
        int y = start + side * step;
        auto row = cells.label.data() + y * cells.w;
        int x0 = r.x0, x1 = r.x1;
        while (x0 < x1 && row[x0] != id)
            ++x0;
        while (x0 < x1 && row[x1 - 1] != id)
            --x1;
        if (x1 - x0 < width || x1 - x0 > limit)
            break;
        if (step && std::abs(x0 + x1 - left - right) > 2)
            break;
        width = x1 - x0;
        left = x0;
        right = x1;
        if (step * 2 >= width - 1)
            break;
    }
    if (width < std::max(4., .11 * height))
        return {};
    int neck = 0, error = 0, inset_error = 0;
    for (int v = 0; v <= width; ++v) {
        auto row = cells.label.data() + (start + side * v) * cells.w;
        for (int u = 0; u < width; ++u) {
            bool ink = row[left + u] == id;
            if (v == width) {
                neck += ink;
                continue;
            }
            int x = 2 * u + 1 - width, y = 2 * v + 1 - width;
            int d = x * x + y * y;
            if (!ink && d * 2 < width * width)
                return {};
            error += ink != (d <= width * width);
            inset_error += ink != (d <= (width - 1) * (width - 1));
        }
    }
    if ((neck * 3 > width * 2 && error > 1) ||
        std::min(error, inset_error) > std::max(1, width * width / 15))
        return {};
    int top = side > 0 ? start : start + 1 - width;
    return {left, top, right, top + width};
}

using Dot = std::array<double, 5>;
using Caption = std::array<double, 5>;
std::vector<Dot> find_dots(const RGB& src, const std::vector<Caption>& boxes) {
    if (boxes.size() > 256)
        throw std::invalid_argument("Too many symbol searches");
    std::vector<Dot> found;
    for (size_t n = 0; n < boxes.size(); ++n) {
        auto [cx, cy, width, height, angle] = boxes[n];
        if (!(cx >= 0 && cy >= 0 && cx < src.w && cy < src.h && width > 0 && width <= 1000 &&
              height >= 5 && height <= 96 && width > height && std::isfinite(angle)))
            continue;
        double c = std::cos(angle), s = std::sin(angle);
        int a = std::max(0, int(cx - width * .5 - 1.5 * height)), b = std::max(0, int(cy - 2 * height));
        int w = std::min(src.w, int(cx + width * .5 + 1.5 * height) + 1) - a;
        int h = std::min(src.h, int(cy + 2 * height) + 1) - b;
        Mask tone(w * h);
        int total = 0, low = 255, high = 0;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                int v = Ink(src.at(x + a, y + b)).value();
                tone[y * w + x] = v;
                low = std::min(low, v);
                high = std::max(high, v);
                total += v;
            }
        if (high - low < 75)
            continue;
        bool dark = 2 * total > (low + high) * w * h;
        int threshold = (low + high) / 2;
        Mask signal(w * h);
        for (int i = 0; i < w * h; ++i)
            signal[i] = dark ? tone[i] <= threshold : tone[i] >= threshold;
        Regions cells(signal, w, h);
        std::vector<std::pair<double, Dot>> choices;
        auto distance = [&](double u, double v) {
            double x = u + a - cx, y = v + b - cy;
            double dx = std::abs(x * c + y * s), dy = std::abs(y * c - x * s);
            // A rotated detector box includes padding above the actual
            // ink. A centre-aligned symbol can fall just inside that box.
            // Ignore punctuation and dots over letters along the baseline.
            const bool centered = dx < .28 * height && dy > .23 * height;
            if (dx < .48 * width && dy < .45 * height && !centered)
                return 2. * height;
            double across = std::min(dx, std::abs(.5 * width - dx));
            return std::sqrt(across * across + dy * dy);
        };
        auto consider = [&](Rect r, double size, bool joined) {
            double u = (r.x0 + r.x1 - 1) * .5, v = (r.y0 + r.y1 - 1) * .5;
            double gap = distance(u, v);
            if (gap > 1.6 * height)
                return;
            // A matching dot has paper around it. Glyphs and road
            // junctions usually run into another stroke within this halo.
            int border = std::max(2, int(.35 * size));
            int outside = 0, count = 0;
            for (int y = std::max(r.y0 - border, 0); y < std::min(h, r.y1 + border); ++y)
                for (int x = std::max(r.x0 - border, 0); x < std::min(w, r.x1 + border); ++x) {
                    if (r.contains(x, y))
                        continue;
                    outside += signal[y * w + x];
                    ++count;
                }
            if (!count || outside > (joined ? .24 : .18) * count)
                return;
            choices.push_back({gap / height + double(outside) / count + (joined ? .2 : 0) +
                                   .55 * std::abs(r.width() - r.height()) / size,
                               Dot{double(n), u + a, v + b, size, double(tone[int(v) * w + int(u)])}});
        };
        for (size_t id = 1; id < cells.parts.size(); ++id) {
            auto& p = cells.parts[id];
            auto r = p.box;
            double size = (r.width() + r.height()) * .5;
            // A disk sampled at a two-pixel radius occupies only 13/25
            // pixel centres. Keep the stricter coverage test on larger ink.
            const double coverage = size <= 5 ? .50 : .57;
            if (p.edge)
                continue;
            if (size >= std::max(3., .105 * height) && size <= .8 * height &&
                std::abs(r.width() - r.height()) <= .25 * size && p.area >= coverage * r.area()) {
                consider(r, size, false);
                continue;
            }
            if (r.height() < 8 || r.width() < 4 || r.width() > 2 * height || r.height() > 2 * height)
                continue;
            for (int side : {-1, 1}) {
                auto disk = joined_disk(cells, int(id), side, height);
                if (disk.width())
                    consider(disk, disk.width(), true);
            }
        }

        // Where a glyph overlaps a mark the two may be a single component.
        // Check for an ink core surrounded by a ring of paper, allowing
        // part of the ring to run under a thin stroke. Test the local
        // contrast because most marks are only a few pixels wide.
        int max_radius = std::clamp(int(.3 * height), 2, 9);
        for (int y = 4; y + 4 < h; ++y)
            for (int x = 4; x + 4 < w; ++x) {
                int i = y * w + x;
                if (!signal[i])
                    continue;
                int center = tone[i];
                if (std::abs(center - threshold) < 24)
                    continue;
                int sign = dark ? 1 : -1;
                auto same = [&](int v) { return sign * (tone[v] - center) < 92; };
                if (!same(i - 1) || !same(i + 1) || !same(i - w) || !same(i + w))
                    continue;
                if (!(same(i - 1 - w) && same(i + 1 - w) && same(i - 1 + w) && same(i + 1 + w)))
                    continue;
                double gap = distance(x, y);
                if (gap > 1.6 * height)
                    continue;
                int maxr = std::min({max_radius, x - 2, w - x - 3, y - 2, h - y - 3});
                for (int r = 2; r <= maxr; ++r) {
                    int reach = r + 2;
                    // Reject straight strokes before measuring the whole disk.
                    int edge = (!same(i + reach)) + (!same(i - reach)) + (!same(i + w * reach)) +
                               (!same(i - w * reach));
                    if (edge < 2)
                        continue;
                    int full = 0, inside = 0, ring = 0, light = 0, outside = 0;
                    for (int dy = -reach; dy <= reach; ++dy)
                        for (int dx = -reach; dx <= reach; ++dx) {
                            int d = dx * dx + dy * dy;
                            int v = i + dx + w * dy;
                            if (d <= (r * r + r)) {
                                ++full;
                                inside += same(v);
                            } else if (d <= reach * reach) {
                                ++ring;
                                int diff = sign * (tone[v] - center);
                                light += diff >= 94;
                                outside += std::clamp(diff, 0, 160);
                            }
                        }
                    if (inside < full * .85 || light < ring * .57 || outside < ring * 78)
                        continue;
                    double cost = gap / height + .11 + (1. - double(inside) / full) * 2 +
                                  (1. - double(outside) / (160 * ring));
                    choices.push_back({cost, Dot{double(n), double(a + x), double(b + y),
                                                 double(2 * r + 1), double(center)}});
                }
            }
        std::sort(choices.begin(), choices.end());
        const auto start = found.size();
        for (const auto& [score, dot] : choices) {
            bool repeat = false;
            for (size_t j = start; j < found.size(); ++j) {
                if (std::hypot(dot[1] - found[j][1], dot[2] - found[j][2]) <
                        .58 * std::min(dot[3], found[j][3]) &&
                    std::abs(dot[3] - found[j][3]) < .25 * std::max(dot[3], found[j][3]))
                    repeat = true;
            }
            if (!repeat)
                found.push_back(dot);
            if (found.size() >= start + 4)
                break;
        }
    }
    return found;
}

std::vector<Dot> dots(const Bytes& image, const std::vector<Caption>& boxes) {
    RGB src(image);
    py::gil_scoped_release release;
    return find_dots(src, boxes);
}

// An overlapping word changes the detector's centre, height and angle
// all at once. Estimate those from repeated, centred symbol/label pairs
// instead. This step never sees the text or the proposed location.
std::vector<Caption> symbol_captions(const Bytes& image, const std::vector<Caption>& boxes) {
    RGB src(image);
    if (boxes.size() > 64)
        throw std::invalid_argument("Too many captions");
    py::gil_scoped_release release;
    struct Anchor {
        double x, y, size, tone, angle, along, across;
    };
    std::vector<Anchor> anchors, group;
    for (auto [i, x, y, size, tone] : find_dots(src, boxes)) {
        auto [u, v, w, h, a] = boxes[size_t(i)];
        double c = std::cos(a), s = std::sin(a);
        double dx = (u - x) * c + (v - y) * s, dy = (v - y) * c - (u - x) * s;
        if (w >= 1.5 * h && std::abs(dx) < .32 * h && std::abs(dy) > std::max(.2 * h, .8 * size) &&
            std::abs(dy) < std::min(1.2 * h, 5 * size))
            anchors.push_back({x, y, size, tone, a, dx, dy});
    }
    for (auto& p : anchors) {
        std::vector<Anchor> peers;
        for (auto& q : anchors) {
            if (std::abs(p.size - q.size) > .34 * p.size || std::abs(p.tone - q.tone) > 66 ||
                std::abs(p.angle - q.angle) > .09 ||
                std::abs(std::abs(p.across) - std::abs(q.across)) > .52 * std::abs(p.across))
                continue;
            auto near = std::find_if(peers.begin(), peers.end(), [&](auto& r) {
                return std::hypot(q.x - r.x, q.y - r.y) < p.size * 1.5;
            });
            if (near == peers.end())
                peers.push_back(q);
            else if (std::abs(q.along) < std::abs(near->along))
                *near = q;
        }
        if (peers.size() > group.size())
            group = std::move(peers);
    }
    if (group.size() < 2 || group.size() > 10)
        return {};
    auto median = [&](auto field) {
        std::vector<double> values;
        for (auto& p : group)
            values.push_back(field(p));
        std::sort(values.begin(), values.end());
        return .5 * (values[values.size() / 2] + values[(values.size() - 1) / 2]);
    };
    double a = median([](auto& p) { return p.angle; });
    double gap = median([](auto& p) { return std::abs(p.across); });
    double size = median([](auto& p) { return p.size; });
    double tone = median([](auto& p) { return p.tone; });
    double c = std::cos(a), s = std::sin(a), height = gap * 1.8;
    if (height < 7 || height > 72)
        return {};
    // Displace the search window along the line. A disk next to the
    // readable half of a merged word may lie inside the original box.
    std::vector<Caption> windows;
    for (auto [x, y, w, h, angle] : boxes) {
        if (h < 7 || w < height * .95 || w > 1000)
            continue;
        for (double f : {0., -.17, .17})
            windows.push_back({x + c * f * w, y + s * f * w, w * (1 - std::abs(f)), height, a});
    }
    for (auto [i, x, y, d, t] : find_dots(src, windows)) {
        if (group.size() >= 10)
            break;
        auto [u, v, w, h, angle] = windows[size_t(i)];
        double dx = (u - x) * c + (v - y) * s, dy = (v - y) * c - (u - x) * s;
        if (std::abs(d - size) > .35 * size || std::abs(t - tone) > 65 || std::abs(dx) > 1.5 * height ||
            std::abs(dy) < .2 * gap || std::abs(dy) > 2.1 * gap)
            continue;
        if (std::none_of(group.begin(), group.end(),
                         [&](auto& p) { return std::hypot(p.x - x, p.y - y) < 1.5 * size; }))
            group.push_back({x, y, d, t, a, dx, dy});
    }
    if (group.size() < 4)
        return {};
    std::vector<Caption> result;
    for (auto& p : group) {
        double dy = std::copysign(gap, p.across);
        double u = p.x - s * dy, v = p.y + c * dy;
        if (u < 0 || v < 0 || u >= src.w || v >= src.h)
            continue;
        for (double width : {4.5 * gap, 8.5 * gap})
            result.push_back({u, v, width, height, a});
    }
    return result;
}

std::vector<std::array<double, 3>> markers(const Bytes& image) {
    RGB src(image);
    py::gil_scoped_release release;
    int w = src.w, h = src.h;
    double unit = std::min(w, h);
    Mask signal(w * h);
    for (int i = 0; i < w * h; ++i) {
        Ink c(src.data + 3 * i);
        signal[i] = c.chroma() > 64 && std::min({c.r, c.g, c.b}) < 126;
    }
    Regions zones(signal, w, h);
    struct Arc {
        double x, y, size;
        Ink color;
    };
    std::vector<Arc> shapes;
    for (size_t id = 1; id < zones.parts.size(); ++id) {
        auto& p = zones.parts[id];
        auto r = p.box;
        double size = (r.width() + r.height()) * .5;
        if (size < std::max(4., .003 * unit) || size > unit * .04 || p.area < .56 * r.area() ||
            std::abs(r.width() - r.height()) > .32 * size)
            continue;
        double x = (r.x0 + r.x1 - 1) * .5, y = (r.y0 + r.y1 - 1) * .5;
        shapes.push_back({x, y, size, Ink(src.at(int(x), int(y)))});
        if (shapes.size() >= 512)
            return {};
    }
    std::vector<std::array<double, 3>> result, group;
    double best = 0;
    for (const auto& s : shapes) {
        group.clear();
        for (const auto& t : shapes) {
            if (s.color.delta(t.color) <= 45 && std::abs(s.size - t.size) < .34 * s.size)
                group.push_back({t.x, t.y, t.size});
        }
        // Ignore swarms of tiny glyphs when larger stop dots use a
        // consistent ink and diameter. Saturate the size contribution
        // so that a few oversized controls cannot dominate the vote.
        double score = group.size() * std::min(s.size * s.size, unit * unit * .00035);
        if (group.size() >= 3 && group.size() <= 160 && score > best) {
            best = score;
            result = group;
        }
    }
    if (result.size() < 3 || result.size() > 160)
        result.clear();
    return result;
}
} // namespace

void bind_regions(py::module_& m) {
    m.def("dots", &dots);
    m.def("symbol_captions", &symbol_captions);
    m.def("markers", &markers);
}

} // namespace boundary
