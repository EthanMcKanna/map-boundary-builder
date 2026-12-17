#include "paint.hpp"

#include <pybind11/stl.h>

#include <numeric>

namespace boundary {
namespace {

// Look for a column of long narrow bars of different lengths with a
// shared margin. In a list or document these are common, in a road grid
// a line rarely has the same paper immediately above and below it.
int text_bars(const Bytes& image) {
    RGB rgb(image);
    if (rgb.w < 96 || rgb.h < 96)
        return 0;
    py::gil_scoped_release release;
    int step = std::max(1, rgb.w / 256), cols = (rgb.w + step - 1) / step;
    int r = std::clamp(rgb.h / 61, 3, 12), margin = std::max(1, cols / 60);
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
            if (b.hi - b.lo > cols * .10)
                most = std::max(most, b.count);
        }
    };
    for (int y = r; y < rgb.h - r; ++y) {
        int start = 0, last = 0;
        for (int j = 0; j <= cols; ++j) {
            bool ink = false;
            if (j < cols) {
                int x = j * step;
                int a = Ink(rgb.at(x, y)).value();
                if (!j || std::abs(a - last) < 9) {
                    int top = Ink(rgb.at(x, y - r)).value();
                    if (std::abs(top - a) > 15) {
                        int bottom = Ink(rgb.at(x, y + r)).value();
                        ink = std::abs(bottom - a) > 15 && std::abs(top - bottom) < 10;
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
    int step = std::max(1, w / 640), pad = w / 72;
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
    // Rows are allowed to disagree about the exact edge. A gradual tint
    // often becomes indistinguishable from the margin on one side.
    std::vector<Byte> active(h);
    for (int y = 0; y < h; ++y) {
        Ink a(rgb.at(pad, y)), b(rgb.at(w - pad - 1, y));
        if (a.delta(b) > 10 || a.chroma() > 16)
            continue;
        int votes = 0;
        for (int i = 2; i < 63; ++i)
            votes += Ink(rgb.at(i * w / 64, y)).delta(a) > 6;
        active[y] = votes >= 15;
    }
    int first = 0, last = 0, best = 0, runner = 0;
    for (int y = 0; y < h;) {
        if (!active[y]) {
            ++y;
            continue;
        }
        int start = y, end = y, votes = 0;
        while (y < h && y <= end + std::clamp(w / 38, 5, 21)) {
            if (active[y]) {
                end = y;
                ++votes;
            }
            ++y;
        }
        if (votes < (end - start) * .55)
            continue;
        if (votes > best) {
            runner = best;
            best = votes;
            first = start;
            last = end + 1;
        } else
            runner = std::max(runner, votes);
    }
    if (best < w * .30 || last - first > h * .89 || runner > best * .74)
        return full;
    // Estimate the inset jointly from both vertical borders. Score a
    // persistent step away from the outside colour and penalize content
    // already visible on its exterior. Multiple samples tolerate JPEG ringing.
    double largest = 0;
    int l = 0;
    for (int offset = std::max(4, w / 54); offset < w / 5; ++offset) {
        int outside = 0, inside = 0, n = 0;
        double weight = 0;
        for (int y = first; y < last; y += std::max(2, (last - first) / 128)) {
            if (!active[y])
                continue;
            for (int dir : {1, -1}) {
                int x = dir == 1 ? offset : w - offset - 1;
                Ink paper(rgb.at(dir == 1 ? pad : w - 1 - pad, y));
                Ink edge(rgb.at(x, y));
                Ink previous(rgb.at(x - dir, y));
                int border = Ink(rgb.at(x - dir * 3, y)).delta(paper);
                int material = Ink(rgb.at(x + dir * 2, y)).delta(paper);
                outside += border > 10;
                inside += material > 6;
                weight += std::clamp(edge.delta(paper) - previous.delta(paper), -10, 26) +
                          .5 * std::clamp(material - border, -12, 20);
                ++n;
            }
        }
        if (n < 8 || outside > .23 * n || inside < .32 * n)
            continue;
        double score = (weight + inside * 5 - outside * 22) / n;
        if (score > largest) {
            l = offset;
            largest = score;
        }
    }
    if (!l || largest < 6)
        return full;
    int r = w - l;
    int activity = 0, samples = 0;
    for (int y = first; y < last; y += step * 4)
        for (int x = l + 5; x < r - 5; x += step * 4) {
            activity += Ink(rgb.at(x, y)).delta(Ink(rgb.at(x + 4, y))) > 5;
            ++samples;
        }
    if (activity < samples * .035)
        return full;
    // Compression can spread a margin over several columns. Resolve the
    // actual border at the most continuous change across the candidate edge.
    auto snap = [&](int edge, int start, int stop, bool vertical) {
        int span = vertical ? w : h, rad = std::max(9, w / 45);
        int result = edge;
        double best = 12;
        for (int j = std::max(1, edge - rad); j < std::min(span, edge + rad); ++j) {
            int count = 0;
            double sum = 0;
            for (int k = start; k < stop; k += step * 2) {
                auto a = vertical ? rgb.at(j, k) : rgb.at(k, j);
                auto b = vertical ? rgb.at(j - 1, k) : rgb.at(k, j - 1);
                int d = Ink(a).delta(Ink(b));
                sum += std::min(90, d);
                count += d > 8;
            }
            double n = std::ceil(double(stop - start) / (step * 2));
            double score = (sum + count * 18) / n;
            if (count > .47 * n && score > best) {
                best = score;
                result = j;
            }
        }
        return result;
    };
    int x0 = snap(l, first, last, true), x1 = snap(r, first, last, true);
    // A pale caption can hide one corner in the margin. Continue along
    // the visible edge while the *interior* still differs from the margins.
    auto extend = [&](int y, int direction) {
        int result = y;
        for (int j = y + direction; j >= 0 && j < h && std::abs(j - y) < w / 14; j += direction) {
            Ink a(rgb.at(pad, j)), b(rgb.at(w - 1 - pad, j));
            if (a.delta(b) > 12)
                break;
            int n = 0;
            for (int k = 1; k < 32; ++k)
                n += Ink(rgb.at(x0 + (x1 - x0) * k / 32, j)).delta(a) > 15;
            if (n >= 15)
                result = j;
            else if (std::abs(j - result) > 3)
                break;
        }
        return result;
    };
    int y0 = snap(extend(first, -1), l, r, false), y1 = snap(extend(last - 1, 1) + 1, l, r, false);
    // Empty land between streets sometimes resembles a phone bezel. A
    // genuine inset ends in a straight cut even where the overlay stops.
    auto seam = [&](int edge, int sign, bool vertical) {
        if (edge < 4 || edge > (vertical ? w : h) - 4)
            return false;
        auto at = [&](int along, int across) {
            return Ink(vertical ? rgb.at(across, along) : rgb.at(along, across));
        };
        const Ink margin = at(pad, edge - 3 * sign);
        int start = vertical ? y0 : x0, end = vertical ? y1 : x1;
        int cuts = 0, sustained = 0;
        int distance = std::min({edge - 1, (vertical ? w : h) - edge - 1, std::max(8, w / 80)});
        for (int i = 1; i <= 64; ++i) {
            int along = start + (end - start) * i / 65;
            Ink outside = at(along, edge - 3 * sign);
            Ink inside = at(along, edge + 2 * sign);
            cuts += outside.delta(margin) < 10 && outside.delta(inside) >= 7;
            sustained += outside.delta(at(along, edge + distance * sign)) >= 7;
        }
        return cuts >= 24 && sustained >= 18;
    };
    // A single horizontal street can span the putative card. A real
    // inset has a corresponding cut on a perpendicular side as well.
    if ((!seam(y0, 1, false) && !seam(y1, -1, false)) || (!seam(x0, 1, true) && !seam(x1, -1, true)))
        return full;
    return {x0, y0, x1, y1};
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
