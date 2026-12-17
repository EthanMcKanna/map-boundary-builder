#include "regions.hpp"

#include <map>

namespace boundary {
namespace {

// A partition of a map is different from a set of coloured objects on
// paper. The same tint can continue on both sides of an administrative
// boundary. Read the printed seams before classifying their interiors.
bool painted(const RGB& rgb) {
    int count = 0, tint = 0, rim = 0, edge = 0;
    int step = std::max(1, std::min(rgb.w, rgb.h) / 80);
    for (int y = 0; y < rgb.h; y += step)
        for (int x = (y / step) % step; x < rgb.w; x += step) {
            Ink c(rgb.at(x, y));
            ++count;
            tint += c.chroma() >= 25;
            if (x < 2 * step || y < 2 * step || x >= rgb.w - 2 * step || y >= rgb.h - 2 * step) {
                ++edge;
                rim += c.chroma() >= 25;
            }
        }
    return tint > .64 * count && rim > .58 * edge;
}

struct Brush {
    int n = 0, r = 0, g = 0, b = 0;
    void add(Ink c) {
        ++n;
        r += c.r;
        g += c.g;
        b += c.b;
    }
    Ink color() const { return Ink(r / n, g / n, b / n); }
};
int hue_gap(Ink a, Ink b) {
    float f = float(a.chroma()) / b.chroma();
    return std::max(std::abs(a.u() - b.u() * f), std::abs(a.v() - b.v() * f)) * 100 / a.chroma();
}
int chroma_gap(Ink a, Ink b) {
    return std::max(std::abs(a.u() - b.u()), std::abs(a.v() - b.v()));
}
// Group peaks in the two opponent channels. The relief and roads
// underneath a wash may change its brightness without changing its hue.
std::vector<Ink> palette(const RGB& rgb) {
    int w = rgb.w, h = rgb.h;
    int d = std::max(1, std::min(w, h) / 155);
    std::vector<Brush> bins(4096);
    int count = 0;
    for (int y = 0; y < h; y += d)
        for (int x = (y / d) % d; x < w; x += d) {
            Ink c(rgb.at(x, y));
            ++count;
            if (c.chroma() >= 24)
                bins[((c.u() + 256) >> 3) * 64 + ((c.v() + 256) >> 3)].add(c);
        }
    std::erase_if(bins, [&](auto& p) { return p.n < .002 * count; });
    std::sort(bins.begin(), bins.end(), [](const Brush& a, const Brush& b) { return a.n > b.n; });
    std::vector<Ink> colors;
    for (const auto& b : bins)
        if (b.n) {
            Brush near{};
            Ink c = b.color();
            for (auto& p : bins)
                if (p.n && chroma_gap(c, p.color()) < 16) {
                    near.n += p.n;
                    near.r += p.r;
                    near.g += p.g;
                    near.b += p.b;
                    p.n = 0;
                }
            if (near.n < count * .085)
                continue;
            c = near.color();
            if (std::none_of(colors.begin(), colors.end(), [&](Ink p) { return hue_gap(c, p) < 22; }))
                colors.push_back(c);
            if (colors.size() == 5)
                break;
        }
    return colors;
}

// Check that the map inside each cell carries the hue of one of the
// detected inks. An incidental grid over regularly coloured background
// (a park or a street chart) must not be interpreted as districts.
int tone(Ink c, const std::vector<Ink>& colors) {
    if (c.chroma() < 18)
        return -1;
    int result = -1;
    float distance = .54f;
    for (int k = 0; k < int(colors.size()); ++k) {
        Ink ink = colors[k];
        float delta = hue_gap(c, ink) * .01f;
        if (delta < distance) {
            distance = delta;
            result = k;
        }
    }
    return result;
}

struct Face {
    int id, tint, area;
    float support;
};

std::vector<Face> cells(const RGB& rgb, const Regions& regions, const std::vector<Ink>& colors) {
    int size = rgb.w * rgb.h;
    std::vector<Face> faces;
    int coverage = 0, rims = 0, irregular = 0;
    std::vector<int> groups(colors.size());
    for (int id = 1; id < int(regions.parts.size()); ++id) {
        const auto& p = regions.parts[id];
        if (p.area < .012 * size || p.area < .12 * p.box.area())
            continue;
        if (p.area > .82 * size)
            return {};
        std::array<int, 5> votes{};
        int samples = 0;
        for (int y = p.box.y0; y < p.box.y1; y += 3)
            for (int x = p.box.x0; x < p.box.x1; x += 3)
                if (regions.label[y * rgb.w + x] == id) {
                    int hue = tone(Ink(rgb.at(x, y)), colors);
                    if (hue >= 0)
                        ++votes[hue];
                    ++samples;
                }
        auto top = std::max_element(votes.begin(), votes.end());
        if (*top < .61 * samples || !samples)
            continue;
        int hue = int(top - votes.begin());
        faces.push_back({id, hue, p.area, float(*top) / samples});
        groups[hue] += p.area;
        coverage += p.area;
        rims += p.edge > 0;
        irregular += p.area < .94 * p.box.area();
    }
    if (!irregular || coverage < .59 * size || faces.size() < 3 || rims < 3 ||
        std::count_if(groups.begin(), groups.end(), [&](int area) { return area > .035 * size; }) < 2)
        return {};
    std::sort(faces.begin(), faces.end(), [](auto& a, auto& b) { return a.area > b.area; });
    return faces;
}

bool district_sheet(const Bytes& image) {
    RGB rgb(image);
    if (std::max(rgb.w, rgb.h) > 1600 || std::min(rgb.w, rgb.h) < 120)
        return false;
    py::gil_scoped_release release;
    return painted(rgb) && palette(rgb).size() >= 2;
}

int bin(Ink c) {
    return (c.r >> 4) * 256 + (c.g >> 4) * 16 + (c.b >> 4);
}

// Use a low threshold for recall, but extend a trace by colour alone
// only for saturated inks that are both associated with a district and
// found almost exclusively on confident parts of its border.
Mask linework(const RGB& rgb, const std::vector<Ink>& colors, const float* scores) {
    int n = rgb.w * rgb.h, count = 0, strong = 0;
    Mask line(n);
    std::vector<Brush> core(4096);
    std::vector<int> hist(4096);
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(scores[i]))
            throw std::invalid_argument("Invalid district line score");
        Ink c(rgb.data + 3 * i);
        ++hist[bin(c)];
        if (scores[i] >= -1.f && c.chroma() > 105)
            core[bin(c)].add(c);
        line[i] = scores[i] >= -3.25f;
        count += line[i];
        strong += scores[i] >= 0.f;
    }
    if (count > .18 * n || count < .003 * n || strong < .001 * n)
        return {};
    std::vector<Ink> inks;
    for (auto p : colors) {
        int best = 0;
        Ink ink{0, 0, 0};
        for (size_t i = 0; i < core.size(); ++i) {
            const auto& b = core[i];
            if (b.n < std::max(20., n * .00014) || b.n < .80 * hist[i])
                continue;
            Ink c = b.color();
            if (hue_gap(c, p) > 39)
                continue;
            int score = int(std::sqrt(b.n) * c.chroma() * c.chroma());
            if (score > best) {
                best = score;
                ink = c;
            }
        }
        if (best && ink.chroma() > 193)
            inks.push_back(ink);
    }
    if (!inks.empty())
        for (int i = 0; i < n; ++i) {
            if (line[i])
                continue;
            Ink c(rgb.data + 3 * i);
            if (c.chroma() > 99)
                for (auto ink : inks) {
                    if (c.delta(ink) < 14) {
                        line[i] = 1;
                        break;
                    }
                }
        }
    return line;
}

// When opposite banks of a long, confident seam end up in the same
// component, a label or compression may have interrupted the line.
bool leaking(const Regions& regions, const float* scores, int radius) {
    int w = regions.w, h = regions.h;
    int hits = 0, misses = 0;
    int jump = radius + 6;
    const auto& id = regions.label;
    for (int y = jump; y < h - jump; ++y)
        for (int x = jump; x < w - jump; ++x) {
            int i = y * w + x;
            if (scores[i] < -.75f)
                continue;
            ++hits;
            for (int step : {jump, jump * w})
                if (id[i - step] && id[i - step] == id[i + step]) {
                    ++misses;
                    break;
                }
        }
    return misses > .018 * hits;
}

// A change from one translucent paint to another has approximately
// the same RGB difference over streets, water and empty ground. Recover
// weak crossings only when the difference is consistent with the legend.
struct Layers {
    Mask tint;
    Mask weak;
    Layers(const RGB& rgb, const std::vector<Ink>& colors, const float* scores, Mask& line)
        : tint(line.size()), weak(line.size()) {
        int w = rgb.w, h = rgb.h;
        for (int i = 0; i < w * h; ++i) {
            Ink c(rgb.data + 3 * i);
            int best = 600, second = 600, label = 0;
            for (int k = 0; k < int(colors.size()); ++k) {
                int distance = chroma_gap(c, colors[k]);
                if (distance < best) {
                    second = best;
                    best = distance;
                    label = k;
                } else
                    second = std::min(second, distance);
            }
            if (best < 18 && second >= 2 * best + 5 && std::abs(c.value() - colors[label].value()) < 24)
                tint[i] = label + 1;
        }

        std::vector<Ink> shifts;
        for (auto a : colors)
            for (auto b : colors) {
                Ink delta{a.r - b.r, a.g - b.g, a.b - b.b};
                if (delta.chroma() >= 32)
                    shifts.push_back(delta);
            }
        for (int y = 3; y < h - 3; ++y)
            for (int x = 3; x < w - 3; ++x) {
                int i = y * w + x;
                for (int e : {3, 3 * w}) {
                    int a = tint[i - e], b = tint[i + e];
                    if (a && a == b)
                        continue;
                    if (a && b && chroma_gap(colors[a - 1], colors[b - 1]) >= 24 &&
                        std::max({scores[i], scores[i - 1], scores[i + 1], scores[i - w],
                                  scores[i + w]}) > -5.8f) {
                        line[i] = 1;
                        break;
                    }
                    if (scores[i] < -8.5f)
                        continue;
                    Ink u(rgb.data + 3 * (i - e)), v(rgb.data + 3 * (i + e));
                    Ink change{u.r - v.r, u.g - v.g, u.b - v.b};
                    if (change.chroma() < 27)
                        continue;
                    for (auto d : shifts)
                        if (chroma_gap(change, d) <= 13 && change.delta(d) < 26) {
                            weak[i] = 1;
                            break;
                        }
                }
            }
    }
};

// The counter of a letter is also a connected component. Before
// reserving a small enclosed area for a different district, check the
// pigment in it against the dominant pigment just outside.
bool contrasting(const RGB& rgb, const Regions& g, int j, const std::vector<Ink>& colors) {
    const auto& cell = g.parts[j];
    auto b = cell.box;
    std::array<int, 5> votes{};
    for (int y = b.y0; y < b.y1; ++y)
        for (int x = b.x0; x < b.x1; ++x) {
            if (g.label[y * g.w + x] != j)
                continue;
            int hue = tone(Ink(rgb.at(x, y)), colors);
            if (hue >= 0)
                ++votes[hue];
        }
    int winning = std::max_element(votes.begin(), votes.end()) - votes.begin();
    if (votes[winning] <= .42 * cell.area)
        return false;
    int matched = 0, total = 0;
    int spread = std::clamp((b.width() + b.height()) / 3, 9, 28);
    for (int y = std::max(b.y0 - spread, 0); y < std::min(b.y1 + spread, g.h); y += 2)
        for (int x = std::max(b.x0 - spread, 0); x < std::min(b.x1 + spread, g.w); x += 2) {
            int other = g.label[y * g.w + x];
            if (!other || g.parts[other].area < .01 * g.w * g.h)
                continue;
            int hue = tone(Ink(rgb.at(x, y)), colors);
            if (hue < 0)
                continue;
            ++total;
            matched += hue == winning;
        }
    return total >= 10 && matched < .14 * total;
}

Mask retained(const RGB& rgb, const Regions& g, const std::vector<Ink>& colors) {
    int n = g.w * g.h;
    Mask use(g.parts.size());
    for (size_t j = 1; j < g.parts.size(); ++j) {
        const auto& cell = g.parts[j];
        if (cell.area >= .004 * n || (cell.edge && cell.area >= .001 * n))
            use[j] = 1;
        else if (!cell.edge && cell.area >= std::max(9., .00014 * n) &&
                 cell.area >= .27 * cell.box.area())
            use[j] = cell.area > std::max(110., .00235 * n) || contrasting(rgb, g, int(j), colors);
    }
    return use;
}

// Large dilation may close a broken divider but erase an enclave.
// Restore smaller cores that belong unambiguously to one face. Assign
// a separate label to surviving enclaves. If the small-scale component
// crosses more than one large core, let the fronts meet in the gap.
void restore_cores(const RGB& rgb, const std::vector<Ink>& colors, Regions& g, const Mask& line,
                   int radius) {
    Regions detail(vote(line, g.w, g.h, radius, 1), g.w, g.h, false);
    auto keep = retained(rgb, detail, colors);
    auto& id = g.label;
    std::vector<int> label(detail.parts.size());
    for (size_t i = 0; i < id.size(); ++i)
        if (id[i]) {
            auto& pick = label[detail.label[i]];
            if (!pick)
                pick = id[i];
            else if (pick != id[i])
                pick = -1;
        }
    for (size_t i = 0; i < id.size(); ++i) {
        int k = detail.label[i];
        if (keep[k] && label[k] != -1)
            id[i] = label[k] ? label[k] : int(g.parts.size()) + k;
    }
}

// First grow from the cores up to visible strokes. Finally divide the
// width of each stroke between the fronts from the adjacent districts.
void restore(Regions& regions, const Mask& line) {
    int w = regions.w, n = w * regions.h;
    auto& id = regions.label;
    std::vector<int> q;
    q.reserve(n / 3);
    for (int i = 0; i < n; ++i)
        if (id[i] && ((i >= w && !id[i - w]) || (i < n - w && !id[i + w]) || (i % w && !id[i - 1]) ||
                      (i % w != w - 1 && !id[i + 1])))
            q.push_back(i);
    for (bool locked : {true, false}) {
        for (size_t j = 0; j < q.size(); ++j) {
            int p = q[j];
            auto visit = [&](int a) {
                if (!id[a] && (!locked || !line[a])) {
                    id[a] = id[p];
                    q.push_back(a);
                }
            };
            if (p >= w)
                visit(p - w);
            if (p < n - w)
                visit(p + w);
            if (p % w)
                visit(p - 1);
            if (p % w != w - 1)
                visit(p + 1);
        }
    }
}

struct Interface {
    int length = 0, supported = 0, strong = 0, saturated = 0;
};

// A word or shoreline can cut a face in two, especially after JPEG
// compression. Require a printed boundary along their shared edge.
std::vector<int> join_fragments(const RGB& rgb, const float* scores, std::vector<int>& id,
                                std::vector<Face>& faces) {
    int w = rgb.w, h = rgb.h, n = w * h;
    std::map<std::pair<int, int>, Interface> contacts;
    for (int y = 2; y < h - 2; ++y)
        for (int x = 2; x < w - 2; ++x) {
            int i = y * w + x;
            for (int e : {1, w}) {
                int a = id[i], b = id[i + e];
                if (a == b)
                    continue;
                auto& q = contacts[std::minmax(a, b)];
                float peak = -100;
                int ink = 0;
                for (int j = i - 2 * w; j <= i + 2 * w; j += w)
                    for (int p = j - 2; p <= j + 2; ++p) {
                        peak = std::max(peak, scores[p]);
                        ink = std::max(ink, Ink(rgb.data + 3 * p).chroma());
                    }
                ++q.length;
                q.supported += peak > -.5f;
                q.strong += peak > 2;
                q.saturated += ink >= 120;
            }
        }
    int top = *std::max_element(id.begin(), id.end()) + 1;
    std::vector<int> areas(top), merge(top), hues(top, -1), neighbours(top);
    for (auto& [pair, q] : contacts) {
        if (q.length >= 6) {
            ++neighbours[pair.first];
            ++neighbours[pair.second];
        }
    }
    for (int k : id)
        ++areas[k];
    for (auto& f : faces)
        hues[f.id] = f.tint;
    auto root = [&](int k) {
        while (merge[k])
            k = merge[k];
        return k;
    };
    for (auto& [pair, q] : contacts) {
        auto [a, b] = pair;
        // Merge towards increasing area, then increasing ID on ties.
        if (areas[b] < areas[a])
            std::swap(a, b);
        bool same = hues[a] >= 0 && hues[a] == hues[b];
        bool fragment = areas[a] <= .53 * areas[b] && areas[a] <= .115 * n;
        bool faint = q.strong <= .08 * q.length &&
                     (q.saturated <= .45 * q.length || q.supported <= .32 * q.length);
        if (q.length < std::max(10., std::sqrt(areas[a]) * .7))
            continue;
        if (!fragment && !(same && faint))
            continue;
        if (q.supported > .37 * q.length && !(faint && (same || (fragment && hues[a] < 0))))
            continue;
        if (!same && q.saturated > .45 * q.length &&
            (neighbours[a] < 2 || hues[a] >= 0 || areas[a] > .035 * n || q.strong > .23 * q.length))
            continue;
        a = root(a);
        b = root(b);
        if (a == b)
            continue;
        if (hues[a] >= 0 && hues[b] >= 0 && hues[a] != hues[b] && areas[a] > .16 * n &&
            areas[b] > .16 * n)
            continue;
        if (areas[b] < areas[a])
            std::swap(a, b);
        merge[a] = b;
    }
    for (auto& k : id)
        while (merge[k])
            k = merge[k];
    std::erase_if(faces, [&](auto f) { return merge[f.id] != 0; });
    return hues;
}

// Pale, compressed lines can isolate a small area only at a more
// permissive threshold. Accept such a cutout only when entirely inside
// a single face and painted in a different ink from that face.
void recover_enclaves(const RGB& rgb, const float* scores, const std::vector<Ink>& colors,
                      const Mask& tint, const std::vector<int>& hues, std::vector<int>& id) {
    int w = rgb.w, h = rgb.h, n = w * h;
    Mask cracks(n);
    for (int i = 0; i < n; ++i)
        cracks[i] = scores[i] >= -5.5f;
    Regions cores(vote(cracks, w, h, 1, 1), w, h, false);
    for (size_t k = 1; k < cores.parts.size(); ++k) {
        auto& p = cores.parts[k];
        auto b = p.box;
        if (p.area < .00032 * n || p.area > .009 * n || p.edge || p.area < .26 * b.area())
            continue;
        int a = id[p.first];
        if (hues[a] < 0)
            continue;
        bool uniform = true;
        std::array<int, 6> votes{};
        int distinct = 0;
        for (int y = std::max(b.y0 - 4, 0); y < std::min(h, b.y1 + 4); ++y)
            for (int x = std::max(b.x0 - 4, 0); x < std::min(w, b.x1 + 4); ++x) {
                int i = y * w + x;
                if (id[i] != a)
                    uniform = false;
                if (cores.label[i] == int(k))
                    votes[tint[i]]++;
                if (!b.contains(x, y) &&
                    (x < b.x0 - 2 || y < b.y0 - 2 || x >= b.x1 + 2 || y >= b.y1 + 2))
                    continue;
                Ink sample(rgb.at(x, y)), home = colors[hues[a]];
                int offset = chroma_gap(sample, home);
                if (offset < 45)
                    continue;
                for (auto p : colors)
                    if (chroma_gap(home, p) > 55 && chroma_gap(sample, p) < std::min(42, offset - 20) &&
                        std::abs(sample.value() - p.value()) < 48) {
                        ++distinct;
                        break;
                    }
            }
        if (!uniform)
            continue;
        int best = std::max_element(votes.begin() + 1, votes.end()) - votes.begin();
        bool clear = p.area >= .0008 * n && votes[best] >= .22 * p.area &&
                     votes[hues[a] + 1] <= .11 * p.area &&
                     chroma_gap(colors[best - 1], colors[hues[a]]) >= 32;
        if (!clear) {
            if (distinct < .33 * (b.width() + 4) * (b.height() + 4))
                continue;
            int back = 0, total = 0;
            int radius = std::max(10, (b.width() + b.height()) / 2);
            for (int y = std::max(0, b.y0 - radius - 4); y < std::min(h, b.y1 + radius + 4); y += 2)
                for (int x = std::max(0, b.x0 - radius - 4); x < std::min(w, b.x1 + radius + 4);
                     x += 2) {
                    if (x >= b.x0 - radius && x < b.x1 + radius && y >= b.y0 - radius &&
                        y < b.y1 + radius)
                        continue;
                    ++total;
                    back += tint[y * w + x] == hues[a] + 1;
                }
            if (back < .55 * total)
                continue;
        }
        for (int y = b.y0; y < b.y1; ++y)
            for (int x = b.x0; x < b.x1; ++x) {
                int i = y * w + x;
                if (cores.label[i] != int(k))
                    continue;
                for (int u = std::max(y - 3, 0); u <= std::min(y + 3, h - 1); ++u)
                    for (int v = std::max(x - 3, 0); v <= std::min(x + 3, w - 1); ++v)
                        id[u * w + v] = 0;
            }
    }
}

std::vector<Candidate> partition(const RGB& rgb, int tx, int ty, const float* scores) {
    int w = rgb.w, h = rgb.h, n = w * h;
    auto colors = palette(rgb);
    if (colors.size() < 2)
        return {};
    auto line = linework(rgb, colors, scores);
    if (line.empty())
        return {};
    Layers layers(rgb, colors, scores, line);
    int d = std::clamp(std::min(w, h) / 138, 1, 6);
    for (bool relaxed : {false, true}) {
        if (relaxed)
            for (int i = 0; i < n; ++i)
                line[i] |= layers.weak[i];
        for (int radius : {d, d + 2, d + 5, d + 10}) {
            if (!relaxed && radius >= d + 5)
                continue;
            Regions regions(vote(line, w, h, radius, 1), w, h, false);
            auto faces = cells(rgb, regions, colors);
            if (faces.empty() || faces[0].support < .71)
                continue;
            if (radius < d + 10 && leaking(regions, scores, radius))
                continue;
            auto& id = regions.label;
            auto use = retained(rgb, regions, colors);
            for (auto& k : id)
                if (!use[k])
                    k = 0;
            if (radius > d)
                restore_cores(rgb, colors, regions, line, d);
            restore(regions, line);
            auto hues = join_fragments(rgb, scores, id, faces);
            if (faces.size() < 2)
                continue;
            if (std::min(w, h) < 350)
                recover_enclaves(rgb, scores, colors, layers.tint, hues, id);
            std::vector<Candidate> selected;
            for (const Face& f : faces) {
                if (tx >= 0 && id[ty * w + tx] != f.id)
                    continue;
                if (tx < 0 && f.area < std::max(.026 * n, .09 * faces[0].area))
                    continue;
                Mask area(n);
                for (int i = 0; i < n; ++i)
                    area[i] = id[i] == f.id;
                selected.push_back({std::move(area), regions.parts[f.id], colors[f.tint],
                                    .79f + .17f * f.support, f.support, f.support});
                if (selected.size() == 5)
                    break;
            }
            return selected;
        }
    }
    return {};
}

py::list districts(const Bytes& image, int x, int y, const Floats& scores) {
    RGB rgb(image);
    if (scores.ndim() != 2 || scores.shape(0) != rgb.h || scores.shape(1) != rgb.w)
        throw std::invalid_argument("District scores must match the image dimensions");
    if (rgb.w > 1600 || rgb.h > 1600 || x < -1 || y < -1 || x >= rgb.w || y >= rgb.h ||
        (x < 0) != (y < 0))
        throw std::invalid_argument("Invalid district bounds");
    std::vector<Candidate> choices;
    if (std::min(rgb.w, rgb.h) >= 120) {
        const float* data = scores.data();
        py::gil_scoped_release release;
        if (painted(rgb))
            choices = partition(rgb, x, y, data);
    }
    py::list rows;
    for (auto& c : choices) {
        Bytes mask({rgb.h, rgb.w});
        std::copy(c.mask.begin(), c.mask.end(), mask.mutable_data());
        rows.append(py::make_tuple(mask, "district", py::make_tuple(c.color.r, c.color.g, c.color.b),
                                   c.quality, c.density, c.evidence, false));
    }
    return rows;
}
} // namespace
void bind_districts(py::module_& m) {
    m.def("district_sheet", &district_sheet);
    m.def("districts", &districts);
}
} // namespace boundary
