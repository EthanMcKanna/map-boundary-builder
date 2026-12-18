#include "paint.hpp"

#include <pybind11/stl.h>

#include <numeric>

namespace boundary {
namespace {

// Look for a column of long narrow bars of different lengths with a
// shared margin. In a list or document these are common, in a road grid
// a line rarely has the same paper immediately above and below it.
int aligned_runs(const std::vector<uint8_t>& luma, int cols, int height, int r, int contrast) {
    int margin = std::max(1, cols / 60);
    struct Band {
        int last = -99, count = 0, lo = 65536, hi = 0;
    };
    std::vector<Band> left(cols + 1), right(cols + 1);
    int most = 0;
    auto add = [&](std::vector<Band>& bins, int y, int x, int across) {
        for (int k = std::max(0, x - margin); k <= std::min(cols, x + margin); ++k) {
            auto& b = bins[k];
            if (y - b.last > 5 * r)
                b = {};
            if (y - b.last > r * .6)
                ++b.count;
            b.last = y;
            b.lo = std::min(b.lo, across);
            b.hi = std::max(b.hi, across);
            // A justified paragraph or a stack of navigation cards
            // can have exactly the same right margin throughout. Require
            // some thickness in that case to spare parallel streets.
            int mid = y * cols + (x + across) / 2;
            bool thick = std::abs(luma[mid] - luma[mid - cols]) < 15 ||
                         std::abs(luma[mid] - luma[mid + cols]) < 15;
            if (b.hi - b.lo > cols * .10 ||
                (contrast > 20 && thick && b.count >= 3 && (x < cols * .15 || x > cols * .85) &&
                 std::abs(x - across) > cols * .27))
                most = std::max(most, b.count);
        }
    };
    for (int y = r; y < height - r; ++y) {
        int start = 0, last = 0;
        for (int j = 0; j <= cols; ++j) {
            bool ink = false;
            if (j < cols) {
                int i = y * cols + j;
                int a = luma[i];
                if (!j || std::abs(a - last) < 9) {
                    int top = luma[i - r * cols];
                    if (std::abs(top - a) > contrast) {
                        int bottom = luma[i + r * cols];
                        ink = std::abs(bottom - a) > contrast && std::abs(top - bottom) < 10;
                    }
                }
                last = a;
            }
            if (ink)
                continue;
            if (j - start > .12 * cols && j - start < .92 * cols) {
                add(left, y, start, j);
                add(right, y, j, start);
            }
            start = j + 1;
        }
        if (most >= 8)
            break;
    }
    return most;
}

int text_bars(const Bytes& image) {
    RGB rgb(image);
    if (rgb.w < 96 || rgb.h < 96)
        return 0;
    py::gil_scoped_release release;
    int step = std::max(1, rgb.w / 256), cols = (rgb.w + step - 1) / step;
    // A line height is independent of the viewport. Work from a single
    // sampled strip so zoomed cards and small type cost no extra RGB reads.
    std::vector<uint8_t> luma(cols * rgb.h);
    for (int y = 0; y < rgb.h; ++y)
        for (int j = 0; j < cols; ++j)
            luma[y * cols + j] = Ink(rgb.at(j * step, y)).value();
    int r = std::clamp(rgb.h / 61, 3, 12);
    int count = aligned_runs(luma, cols, rgb.h, r, 15);
    if (count < 5)
        count = std::max(count, aligned_runs(luma, cols, rgb.h, (r * 3 + 2) / 5, 35));
    if (count < 5)
        count = std::max(count, aligned_runs(luma, cols, rgb.h, (r * 3 + 1) / 2, 35));
    if (count < 3)
        count = std::max(count, aligned_runs(luma, cols, rgb.h, r + 1, 35));
    return count;
}

// Street matching can also ignore a full-width bottom sheet, or a very
// faint opaque bezel. These weaker cuts should never clip an outline.
std::array<int, 4> street_window(const Bytes& image) {
    RGB rgb(image);
    int w = rgb.w, h = rgb.h;
    std::array<int, 4> full{0, 0, w, h};
    if (std::min(w, h) < 100)
        return full;
    py::gil_scoped_release release;
    Ink bezel(rgb.at(2, 2));
    if (bezel.value() > 160 && bezel.chroma() < 6 && Ink(rgb.at(w - 3, h - 3)).delta(bezel) < 3) {
        auto edge = [&](bool vertical, bool reverse) {
            int end = vertical ? w : h, across = vertical ? h : w;
            for (int i = 0; i < end / 3; ++i) {
                int p = reverse ? end - i - 1 : i, votes = 0;
                for (int j = 1; j < 48; ++j) {
                    int q = across * j / 48;
                    votes += Ink(vertical ? rgb.at(p, q) : rgb.at(q, p)).delta(bezel) >= 4;
                }
                if (votes >= 17)
                    return i;
            }
            return 0;
        };
        int l = edge(true, false), r = edge(true, true), t = edge(false, false), b = edge(false, true);
        if (l > w * .035 && t > h * .035 && std::abs(l - r) <= w * .012 &&
            std::abs(t - b) <= h * .015) {
            int visible = 0;
            for (int i = 0; i < 50; ++i) {
                int x = l + (w - r - l - 1) * i / 49, y = t + (h - b - t - 1) * i / 49;
                for (auto p : {rgb.at(l, y), rgb.at(w - r - 1, y), rgb.at(x, t), rgb.at(x, h - b - 1)})
                    visible += Ink(p).delta(bezel) > 3;
            }
            if (visible >= 170)
                return {l, t, w - r, h - b};
        }
    }
    if (h < w * 1.27)
        return full;
    int start = -1, last = -1, count = 0, first = 0, end = h, best = 0;
    for (int y = 0; y <= h; ++y) {
        int detail = 0;
        if (y < h)
            for (int x = 2; x < w; x += std::max(2, w / 100))
                detail += Ink(rgb.at(x, y)).delta(Ink(rgb.at(x - 2, y))) >= 5;
        if (detail >= std::min(6, w / 40)) {
            if (start < 0)
                start = y;
            ++count;
            last = y;
        }
        if (start >= 0 && (y == h || y - last > std::max(6, w / 24))) {
            if (count > best && count > .44 * (last - start + 1)) {
                first = start;
                end = last + 1;
                best = count;
            }
            count = 0;
            start = -1;
        }
    }
    if (end > h * .91 || best < w * .27 || end - first < w * .39)
        return full;
    // Water at one end of a map may have almost no texture. A sheet
    // with a continuous full-width border gives a more precise endpoint.
    int border = end;
    double largest = 0;
    for (int y = std::max(1, end - w / 15); y < std::min(h, end + w / 7); ++y) {
        int votes = 0;
        double score = 0;
        for (int i = 1; i <= 48; ++i) {
            int x = i * w / 49;
            int d = Ink(rgb.at(x, y)).delta(Ink(rgb.at(x, y - 1)));
            votes += d > 9;
            score += std::min(48, d);
        }
        if (votes > 38 && score > largest) {
            largest = score;
            border = y;
        }
    }
    // An untextured sea or park at the end of a street network is
    // still part of the map. A bottom sheet has a horizontal seam.
    if (largest == 0)
        return full;
    if (first < w * .05)
        first = 0;
    return {0, first, w, border};
}

// Estimate an inset from support along its entire width and height. In
// low quality JPEGs the true edge can be spread across multiple columns.
// Fitting to both margins avoids snapping to the nearest dark road.
std::optional<std::array<int, 4>> inset(const RGB& rgb) {
    constexpr int threshold = 8;
    int w = rgb.w, h = rgb.h;
    int pad = std::max(2, w / 85);
    std::array<int, 3> med;
    for (int k = 0; k < 3; ++k) {
        std::array<Byte, 128> samples;
        for (int i = 0; i < 64; ++i) {
            int y = h * (i * 2 + 1) / 128;
            samples[2 * i] = rgb.at(pad, y)[k];
            samples[2 * i + 1] = rgb.at(w - 1 - pad, y)[k];
        }
        std::nth_element(samples.begin(), samples.begin() + 64, samples.end());
        med[k] = samples[64];
    }
    Ink paper(med[0], med[1], med[2]);
    if (paper.chroma() > 16)
        return {};
    int matches = 0;
    for (int i = 0; i < 64; ++i) {
        int y = h * (i * 2 + 1) / 128;
        for (int x : {pad, w - 1 - pad})
            matches += Ink(rgb.at(x, y)).delta(paper) <= 10;
    }
    if (matches < 78)
        return {};
    auto mean = [](const auto& values, int first, int last) {
        first = std::max(0, first);
        last = std::min(int(values.size()), last);
        if (first >= last)
            return 0.;
        return std::accumulate(values.begin() + first, values.begin() + last, 0.) / (last - first);
    };
    std::vector<float> rows(h), cols(w);
    int top = 0, bottom = 0, start = 0, end = 0, active = 0, longest = 0;
    for (int y = 0; y < h; ++y) {
        int votes = 0, weak = 0, n = 0;
        for (int x = w / 12; x < w - w / 12; x += std::max(1, w / 64)) {
            int d = Ink(rgb.at(x, y)).delta(paper);
            votes += d > threshold;
            weak += d > 5;
            ++n;
        }
        rows[y] = float(votes) / n;
        if (rows[y] < .17f) {
            if (active && weak > .20 * n && y - end <= std::max(3, w / 100))
                end = y;
            continue;
        }
        if (y - end > std::max(3, w / 100) || !active) {
            start = y;
            active = 0;
        }
        end = y;
        if (++active > longest) {
            longest = active;
            top = start;
            bottom = end + 1;
        }
    }
    if (longest < w * .27 || bottom - top > h * .9 || top < 4 || h - bottom < 4)
        return {};
    int l = w, r = 0;
    for (int x = 0; x < w; ++x) {
        int votes = 0, n = 0;
        for (int y = top; y < bottom; y += std::max(1, (bottom - top) / 82)) {
            votes += Ink(rgb.at(x, y)).delta(paper) > threshold;
            ++n;
        }
        cols[x] = float(votes) / n;
        // Isolated columns can be ringing at the edge of a JPEG block.
        if (x >= 2 && cols[x] > .5f && cols[x - 1] > .5f && cols[x - 2] > .5f) {
            l = std::min(l, x - 2);
            r = x + 1;
        }
    }
    if (l >= r)
        return {};
    // Fit a change of surface, tolerating a single line of ringing
    // on either side. Saturating the colour contrast stops a dark road
    // just inside a light map from overwhelming the true edge.
    auto refine = [&](int edge, int begin, int end, bool vertical, int dir) {
        int size = vertical ? w : h;
        int first = std::max(0, edge - 11), last = std::min(size, edge + 11);
        std::array<float, 22> surface{};
        for (int j = first; j < last; ++j) {
            float value = 0;
            for (int k = 1; k <= 64; ++k) {
                int i = begin + (end - begin) * k / 65;
                int d = Ink(vertical ? rgb.at(j, i) : rgb.at(i, j)).delta(paper);
                value += std::clamp(d - 6, 0, 18) + .14f * std::clamp(d - 24, 0, 50);
            }
            surface[j - first] = value / 64;
        }
        float best = 2.7f;
        int result = edge;
        for (int j = first + 3; j <= last - 3; ++j) {
            auto at = [&](int offset) { return surface[j - first - (dir < 0) + dir * offset]; };
            float after = (at(0) * 3 + at(1) * 2 + at(2)) / 6;
            float prior = (at(-1) * 3 + at(-2) * 2 + at(-3)) / 6;
            float score = std::min(13.f, after) - 1.15f * std::min(12.f, prior) +
                          .25f * (after - prior) - .16f * std::abs(j - edge) -
                          1.8f * std::max(0, (j - edge) * dir - 6);
            if (score > best) {
                best = score;
                result = j;
            }
        }
        return result;
    };
    l = refine(l, top, bottom, true, 1);
    r = refine(r, top, bottom, true, -1);
    // A long stretch of map on one side may be the same colour
    // as the card. Test the opposite margin before discarding the box.
    if (std::abs(l - (w - r)) > .035 * w) {
        auto extend = [&](int y, int dir) {
            for (int i = y; i >= 0 && i < h && std::abs(i - y) < w / 5; i += dir) {
                int votes = 0;
                for (int x = 1; x < 65; ++x)
                    votes += Ink(rgb.at(w * x / 65, i)).delta(paper) > 5;
                if (votes < 12)
                    return i - dir;
            }
            return y;
        };
        top = extend(top, -1);
        bottom = extend(bottom - 1, 1) + 1;
        l = std::min(l, w - r);
        r = w - l;
    }
    top = refine(top, l, r, false, 1);
    bottom = refine(bottom, l, r, false, -1);
    if (l >= r || top >= bottom || std::min(l, w - r) < .018 * w || std::max(l, w - r) > .21 * w)
        return {};
    double interior = mean(cols, l, r);
    double margin = mean(cols, 0, l - 3) + mean(cols, r + 3, w);
    double fringe = mean(cols, l - 8, l - 2) + mean(cols, r + 2, r + 8);
    if (interior < .34 || margin > .66 ||
        std::min(mean(rows, top - 13, top - 5), mean(rows, bottom + 5, bottom + 13)) > .27)
        return {};
    if (interior < .44 || fringe > .85) {
        // A grey map can match the panel on one side. Conversely JPEG
        // chroma can spill across both margins. Look for straight changes
        // of surface against the same quiet surround, away from the
        // compressed edge. Never use this fallback on asymmetric crops.
        if (std::abs(l - (w - r)) > 2 || std::min(l, w - r) < 5 || r - l < 16)
            return {};
        auto contrast = [&](int x, int direction) {
            int normal = 0, strong = 0;
            for (int k = 1; k <= 64; ++k) {
                int y = top + (bottom - top) * k / 65;
                Ink out(rgb.at(x - direction * 4, y)), in(rgb.at(x + direction * 3, y));
                if (out.delta(paper) >= 16)
                    continue;
                normal += in.delta(out) > 9;
                strong += in.delta(out) > 30;
            }
            return strong >= 48 ? 2 : normal >= 48 ? 1 : 0;
        };
        int left = contrast(l, 1), right = contrast(r - 1, -1);
        if (!(left == 2 && right == 2) &&
            (fringe > .08 || margin > .08 || std::max(left, right) == 0))
            return {};
    }
    // Settle small disagreements using both margins together.
    if (std::abs(l - (w - r)) >= 3) {
        int offset = 0;
        double best = 0;
        for (int x = std::max(2, std::min(l, w - r) - 2); x <= std::max(l, w - r) + 2; ++x) {
            double score = 0;
            for (int i = 0; i < 64; ++i) {
                int y = top + (bottom - top) * (2 * i + 1) / 128;
                for (int dir : {1, -1}) {
                    int j = dir == 1 ? x : w - 1 - x;
                    Ink outer(rgb.at(j - dir, y)), inner(rgb.at(j, y));
                    auto before = Ink(rgb.at(j - dir * 2, y));
                    score += std::min(50, outer.delta(inner)) - std::min(40, outer.delta(paper)) -
                             std::min(30, before.delta(paper));
                }
            }
            if (score > best) {
                best = score;
                offset = x;
            }
        }
        // With weak evidence err on the side of retaining the map.
        l = best > 128 * 1.5 ? offset : std::min(l, w - r);
        r = w - l;
    }
    int textured = 0;
    // Streets in the outer margins indicate a full map.
    for (int i = 0; i < 96; ++i) {
        int y = top + (bottom - top) * (2 * i + 1) / 192;
        for (int k = 0; k < 8; ++k)
            for (int x : {l * k / 16, w - 1 - (w - r) * k / 16})
                textured += Ink(rgb.at(x, y)).delta(paper) > 18;
    }
    if (textured > 36)
        return {};
    // A single bright area on a dark, sparse map can have quiet margins
    // too. A real panel has at least one straight transition across most
    // of a side. Allow ringing a few pixels either side of the estimate.
    if (paper.value() < 80 && std::min(l, w - r) >= 5 && r - l > 12) {
        int left = 0, right = 0;
        for (int i = 1; i <= 64; ++i) {
            int y = top + (bottom - top) * i / 65;
            left += Ink(rgb.at(l - 4, y)).delta(Ink(rgb.at(l + 3, y))) > 9;
            right += Ink(rgb.at(r + 3, y)).delta(Ink(rgb.at(r - 4, y))) > 9;
        }
        if (std::max(left, right) < 36)
            return {};
    }
    return std::array<int, 4>{l, top, r, bottom};
}

// A map embedded in a tall app card has long, repeated margins. Find the
// largest such window without using the provider, device size or any text.
// A false crop is worse than a few extra pixels, so require both side edges
// to agree across a contiguous run of rows.
std::array<int, 4> window(const Bytes& image) {
    RGB rgb(image);
    int w = rgb.w, h = rgb.h;
    std::array<int, 4> full{0, 0, w, h};
    if (std::min(w, h) < 100)
        return full;
    py::gil_scoped_release release;

    // Some screenshots have a uniform bezel on all four sides.
    Ink bezel(rgb.at(2, 2));
    auto similar = [&](int x, int y) { return Ink(rgb.at(x, y)).delta(bezel) < 9; };
    if (bezel.value() < 75 && bezel.chroma() < 5 && similar(w - 3, h - 3) && similar(w - 3, 2) &&
        similar(2, h - 3)) {
        auto edge = [&](bool vertical, bool reverse) {
            int end = vertical ? w : h, span = vertical ? h : w;
            for (int i = 0; i < end / 3; ++i) {
                int p = reverse ? end - 1 - i : i, count = 0;
                for (int j = 1; j < 32; ++j) {
                    int q = j * span / 32;
                    count += vertical ? !similar(p, q) : !similar(q, p);
                }
                if (count >= 9)
                    return i;
            }
            return 0;
        };
        int l = edge(true, false), r = edge(true, true), t = edge(false, false), b = edge(false, true);
        if (l >= w * .018 && t >= h * .025 && std::abs(l - r) <= w * .012 &&
            std::abs(t - b) <= h * .015) {
            int contrast = 0;
            for (int i = 0; i < 24; ++i) {
                int x = l + 1 + (w - l - r - 3) * i / 23, y = t + 1 + (h - t - b - 3) * i / 23;
                for (auto p :
                     {rgb.at(x, t + 1), rgb.at(x, h - b - 2), rgb.at(l + 1, y), rgb.at(w - r - 2, y)})
                    contrast += Ink(p).delta(bezel) > 55;
            }
            if (contrast >= 74)
                return {l, t, w - r, h - b};
        }
    }
    if (h < w * 1.31)
        return full;
    return inset(rgb).value_or(full);
}

// A single unpainted street network often closes dozens of cells. A
// recognizer can confidently pick one, especially when a label is present.
// Require one flat, neutral surface and a single network which continues
// through all four sides. Spare any broad patch or independent stroke.
bool bare_network(const Bytes& image) {
    RGB rgb(image);
    int w = rgb.w, h = rgb.h, n = w * h, side = std::min(w, h);
    if (side < 120 || n > 1024 * 1024)
        return false;
    py::gil_scoped_release unlock;
    std::array<int, 256> levels{};
    int tint = 0, sampled = 0;
    int step = std::max(1, side / 72);
    for (int y = 0; y < h; y += step)
        for (int x = (y / step) % step; x < w; x += step) {
            Ink c(rgb.at(x, y));
            tint += c.chroma() > 30;
            levels[c.value()]++;
            ++sampled;
        }
    if (tint > .0015 * sampled)
        return false;
    int paper = std::max_element(levels.begin(), levels.end()) - levels.begin();
    int plain = std::accumulate(levels.begin() + std::max(0, paper - 5),
                                levels.begin() + std::min(256, paper + 6), 0);
    if (plain < .53 * sampled || plain > .99 * sampled)
        return false;
    Mask ink(n), dist(n);
    std::array<int, 256> counts{};
    int total = 0;
    tint = 0;
    for (int i = 0; i < n; i++) {
        Ink pixel(rgb.data + 3 * i);
        int d = std::abs(pixel.value() - paper);
        dist[i] = Byte(d);
        counts[d]++;
        tint += pixel.chroma() > 30;
        ink[i] = d > 12;
        total += ink[i];
    }
    if (tint > .0015 * n || total < .014 * n || total > .45 * n)
        return false;
    Regions regions(ink, w, h, true, true);
    int main = 0;
    for (size_t k = 1; k < regions.parts.size(); ++k) {
        auto& p = regions.parts[k];
        if (p.area > .57 * total && p.box.width() == w && p.box.height() == h)
            main = int(k);
        else if (p.box.area() > .10 * n)
            return false;
    }
    if (!main)
        return false;
    int exits = 0;
    auto count = [&](int i, int length, int stride) {
        bool previous = false;
        for (int j = 0; j < length; j++, i += stride) {
            bool present = regions.label[i] == main;
            exits += present && !previous;
            previous = present;
        }
    };
    count(0, w, 1);
    count(n - w, w, 1);
    count(0, h, w);
    count(w - 1, h, w);
    if (exits < 6)
        return false;
    // A separate wash can overlap the street component. It will contain
    // a two-dimensional patch of tone away from the paper.
    int r = std::max(3, int(std::ceil(.034 * side)));
    for (int i = 0; i < n; ++i)
        ink[i] = dist[i] >= 7;
    auto interior = smooth(ink, w, h, r, .93);
    if (std::count(interior.begin(), interior.end(), Byte(1)) > .002 * n)
        return false;
    // The perimeter may have stronger contrast than the streets. A long
    // connected trace in that band is distinct evidence, unlike glyphs.
    // A uniformly painted hairline can have a higher histogram peak
    // than all the compressed streets. Compare to their median instead.
    int contrast = 13, rank = (total + 1) / 2;
    while (contrast < 255 && (rank -= counts[contrast]) > 0)
        ++contrast;
    for (int i = 0; i < n; i++)
        ink[i] = dist[i] > contrast * 1.55;
    Regions strong(ink, w, h, true, true);
    for (size_t j = 1; j < strong.parts.size(); ++j) {
        auto& part = strong.parts[j];
        if (part.box.area() > .018 * n || part.area > .006 * n)
            return false;
    }
    return true;
}

std::array<double, 9> measure(const Bytes& image, const Bytes& bitmap, std::array<int, 3> color) {
    RGB src(image);
    if (bitmap.ndim() != 2 || src.h != bitmap.shape(0) || src.w != bitmap.shape(1))
        throw std::invalid_argument("Mask size mismatch");
    int w = src.w, h = src.h, total = w * h;
    auto mask = bitmap.data();
    py::gil_scoped_release release;
    int area = 0, edge = 0, perimeter = 0, spikes = 0, inside = 0, outside = 0;
    int64_t deviation = 0, contrast = 0;
    Ink ink{color[0], color[1], color[2]};
    int samples = 0, supported = 0;
    // Estimate local normals from the binary mask. A fill boundary has a
    // colour step along its normal, and the paint lies on the inner side.
    // This test is independent of saturation, including on grey maps.
    const int distance = std::clamp(std::min(w, h) / 110, 2, 7);
    Rect box{w, h, 0, 0};
    // At the transition compare samples further than the antialias fringe.
    int delta = std::clamp(std::min(w, h) / 95, 2, 10);
    for (int y = 0; y < h; ++y)
        for (int x = 0, i = y * w; x < w; ++x, ++i) {
            Ink c(src.data + 3 * i);
            if (x > 0 && y > 0) {
                int lap = std::max(c.delta(Ink(src.data + 3 * (i - 1))),
                                   c.delta(Ink(src.data + 3 * (i - w))));
                if (mask[i]) {
                    inside += lap > 5;
                    deviation += lap;
                    spikes += lap > 60;
                } else
                    outside += lap > 5;
            }
            if (!mask[i])
                continue;
            ++area;
            box.x0 = std::min(box.x0, x);
            box.y0 = std::min(box.y0, y);
            box.x1 = std::max(box.x1, x + 1);
            box.y1 = std::max(box.y1, y + 1);
            auto test = [&](int step, int dist, int opposite) {
                if (dist == 0) {
                    ++edge;
                    return;
                }
                if (mask[i + step])
                    return;
                ++perimeter;
                auto in = src.data + 3 * (i - step * std::min(opposite, delta));
                auto out = src.data + 3 * (i + step * std::min(dist, delta));
                contrast += Ink(in).delta(Ink(out));
            };
            int before = perimeter;
            test(-1, x, w - 1 - x);
            test(1, w - 1 - x, x);
            test(-w, y, h - 1 - y);
            test(w, h - 1 - y, y);
            if (perimeter == before || std::min({x, y, w - 1 - x, h - 1 - y}) < distance)
                continue;
            ++samples;
            int nx = 0, ny = 0;
            for (int offset = -2; offset <= 2; ++offset) {
                nx += int(mask[i + offset * w + 2]) - mask[i + offset * w - 2];
                ny += int(mask[i + 2 * w + offset]) - mask[i - 2 * w + offset];
            }
            if (nx == 0 && ny == 0)
                continue;
            float length = distance / std::sqrt(float(nx * nx + ny * ny));
            int j = int(std::round(nx * length)) + int(std::round(ny * length)) * w;
            if (!mask[i + j] || mask[i - j])
                continue;
            Ink in(src.data + 3 * (i + j)), out(src.data + 3 * (i - j));
            supported += in.delta(out) >= 12 && in.delta(ink) + 4 < out.delta(ink);
        }
    if (!area)
        return {};
    return {area / double(total),
            edge / double(perimeter + edge),
            area / double(box.area()),
            inside / double(area),
            outside / double(std::max(1, total - area)),
            deviation / double(area),
            spikes / double(area),
            contrast / double(std::max(1, perimeter)),
            supported / double(std::max(1, samples))};
}

py::list learned(const Floats& probability, double threshold) {
    if (probability.ndim() != 2 || !(threshold > 0 && threshold < 1))
        throw std::invalid_argument("Expected a probability map and threshold");
    check_size(probability.shape(1), probability.shape(0));
    int h = int(probability.shape(0)), w = int(probability.shape(1)), n = w * h;
    if (n > 4000000)
        throw std::invalid_argument("Inference grid too large");
    auto p = probability.data();
    std::vector<std::pair<Mask, double>> masks;
    {
        py::gil_scoped_release release;
        Mask binary(n);
        int count = 0, uncertain = 0;
        for (int i = 0; i < n; ++i) {
            if (!(p[i] >= 0 && p[i] <= 1))
                throw std::invalid_argument("Invalid mask probability");
            count += (binary[i] = p[i] >= threshold);
            uncertain += std::abs(p[i] - .5f) < .2;
        }
        if (count > .004 * n && count < .88 * n && uncertain < .35 * n) {
            auto core = close_gaps(binary, w, h, std::max(1, std::min(w, h) / 200));
            Regions groups(core, w, h);
            std::vector<int> order;
            for (int k = 1; k < int(groups.parts.size()); ++k) {
                auto a = groups.parts[k];
                if (a.area >= .004 * n && a.edge < .4 * a.perimeter && a.area > .09 * a.box.area())
                    order.push_back(k);
            }
            std::stable_sort(order.begin(), order.end(),
                             [&](int i, int j) { return groups.parts[i].area > groups.parts[j].area; });
            for (int id : order) {
                auto a = groups.parts[id];
                if (a.area < .20 * groups.parts[order[0]].area)
                    break;
                Mask mask(n);
                double score = 0;
                for (int i = 0; i < n; ++i)
                    if (groups.label[i] == id) {
                        mask[i] = 1;
                        score += p[i];
                    }
                Regions gaps(mask, w, h, false);
                for (int i = 0; i < n; ++i) {
                    auto& part = gaps.parts[gaps.label[i]];
                    if (!part.edge && part.area < .001 * n)
                        mask[i] = 1;
                }
                masks.emplace_back(std::move(mask), score / a.area);
                if (masks.size() == 5)
                    break;
            }
        }
    }
    py::list output;
    for (auto& [mask, score] : masks) {
        Bytes out({h, w});
        std::copy(mask.begin(), mask.end(), out.mutable_data());
        output.append(py::make_tuple(out, score));
    }
    return output;
}
// Interleave and composite in one pass. The decoder provides gray, BGR or
// straight-alpha BGRA bytes. A white page is the reference background.
Bytes rgb(const Bytes& image, bool bgr) {
    if (image.ndim() != 2 && image.ndim() != 3)
        throw std::invalid_argument("Unsupported raster");
    check_size(image.shape(1), image.shape(0));
    int channels = image.ndim() == 2 ? 1 : image.shape(2);
    if (channels != 1 && channels != 3 && channels != 4)
        throw std::invalid_argument("Unsupported channels");
    int w = image.shape(1), h = image.shape(0);
    Bytes result({h, w, 3});
    auto src = image.data();
    auto dst = result.mutable_data();
    py::gil_scoped_release release;
    if (channels == 1) {
        for (int i = 0; i < w * h; ++i)
            dst[3 * i] = dst[3 * i + 1] = dst[3 * i + 2] = src[i];
    } else if (channels == 3 && !bgr) {
        std::copy_n(src, 3 * w * h, dst);
    } else if (channels == 3) {
        for (int i = 0; i < w * h; ++i) {
            dst[3 * i] = src[3 * i + 2];
            dst[3 * i + 1] = src[3 * i + 1];
            dst[3 * i + 2] = src[3 * i];
        }
    } else {
        for (int i = 0; i < w * h; ++i) {
            int alpha = src[4 * i + 3];
            for (int c = 0; c < 3; ++c)
                dst[3 * i + c] = 255 - ((255 - src[4 * i + (bgr ? 2 - c : c)]) * alpha + 127) / 255;
        }
    }
    return result;
}

} // namespace

void bind_raster(py::module_& m) {
    m.def("rgb", &rgb, py::arg("image"), py::arg("bgr") = true);
    m.def("window", &window);
    m.def("street_window", &street_window);
    m.def("text_bars", &text_bars);
    m.def("bare_network", &bare_network);
    m.def("measure", &measure);
    m.def("learned", &learned);
}
} // namespace boundary
