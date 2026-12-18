// Assign adjacent tints jointly. A caption can cross the internal boundary,
// but it cannot be a separate district. Use the field to locate interiors
// and the observed colours to attribute the pixels on either side.
#include "paint.hpp"
#include <pybind11/stl.h>

namespace boundary {
namespace {
using Color = std::array<int, 3>;

Ink to_ink(Color c) {
    for (int x : c)
        if (x < 0 || x > 255)
            throw std::invalid_argument("Invalid district color");
    return {c[0], c[1], c[2]};
}

// Through a wash of translucent ink, streets move the RGB triple along
// its grey axis. Discount that axis most when consolidating peaks.
float distance(float r, float g, float b, float discount) {
    const float v = (r + g + b) / 3;
    return std::max(0.f, r * r + g * g + b * b - discount * v * v);
}
float difference(Ink a, Ink b, float discount) {
    return distance(float(a.r - b.r), float(a.g - b.g), float(a.b - b.b), discount);
}

int biggest(const Regions& r) {
    int id = 0;
    for (int i = 1; i < int(r.parts.size()); ++i)
        if (!id || r.parts[i].area > r.parts[id].area)
            id = i;
    return id;
}

struct Sheet {
    RGB rgb;
    const float *inside, *wall, *pixels;
    int w, h, n;
    Ink background;
    std::vector<Ink> centers;
    Mask region;
    Mask interior;
    std::vector<std::vector<int>> rims;
    std::optional<std::vector<Ink>> terrain;

    // Only one continuous surface is eligible. Disjoint objects can use
    // the same paint and still be separate choices.
    bool surface() {
        for (int i = 0; i < n; ++i)
            region[i] = inside[i] > 0;
        Regions pieces(region, w, h);
        int main = biggest(pieces);
        if (!main || pieces.parts[main].area < .10 * n || pieces.parts[main].area > .84 * n ||
            pieces.parts[main].edge)
            return false;
        for (int j = 1; j < int(pieces.parts.size()); ++j)
            if (j != main && pieces.parts[j].area > .01 * n)
                return false;
        for (int i = 0; i < n; ++i)
            region[i] = pieces.label[i] == main;
        return true;
    }

    bool ground_shift(Ink a, Ink b, bool directional) {
        if (a.delta(b) >= 39)
            return false;
        if (!terrain)
            terrain = exposed_colors(rgb, background, inside);
        return underlying(a, b, background, *terrain, directional);
    }

    void add(Ink c, int distinction, bool sampled = false) {
        if (c.chroma() < 18 || difference(c, background, 2.5f) < 23 * 23)
            return;
        for (Ink other : centers) {
            if (difference(c, other, 2.64f) < distinction * distinction)
                return;
            // A little park can split a broad tint into two peaks.
            // Require the same colour shift on exposed land before
            // attributing an inferred face to the underlying map.
            if (sampled && ground_shift(c, other, true))
                return;
        }
        centers.push_back(c);
    }

    Ink sample(const Regions& islands, int id) const {
        const auto& piece = islands.parts[id];
        const Rect& box = piece.box;
        int stride = std::max(1, piece.area / 1600);
        int hist[3][256] = {}, total = 0, k = 0;
        for (int y = box.y0; y < box.y1; ++y)
            for (int x = box.x0; x < box.x1; ++x)
                if (islands.label[y * w + x] == id && k++ % stride == 0) {
                    const Byte* p = rgb.at(x, y);
                    for (int c = 0; c < 3; ++c)
                        ++hist[c][p[c]];
                    ++total;
                }
        Color median{};
        for (int c = 0; c < 3; ++c) {
            int left = total / 2;
            for (int v = 0; v < 256; ++v)
                if ((left -= hist[c][v]) < 0) {
                    median[c] = v;
                    break;
                }
        }
        return to_ink(median);
    }

    // A separate median can come from a park. Check that a divider
    // follows this interior on sides which face another painted area.
    bool divided(const Regions& islands, int id) const {
        const auto& box = islands.parts[id].box;
        int transitions = 0, borders = 0;
        int radius = std::max(3, std::min(w, h) / 54);
        for (int y = box.y0; y < box.y1; ++y)
            for (int x = box.x0; x < box.x1; ++x) {
                int i = y * w + x;
                if (islands.label[i] != id)
                    continue;
                for (int step : {-1, 1, -w, w}) {
                    if ((step == -1 && x < radius) || (step == 1 && x + radius >= w) ||
                        (step == -w && y < radius) || (step == w && y + radius >= h))
                        continue;
                    if (islands.label[i + step] == id || !region[i + radius * step])
                        continue;
                    ++transitions;
                    for (int j = 1; j <= radius; ++j)
                        if (wall[i + j * step] > 1.f) {
                            ++borders;
                            break;
                        }
                }
            }
        return transitions > .18 * std::min(w, h) && borders > .62 * transitions;
    }

    // Complete the observed palette with robust samples from the interiors
    // of faces. Some dark maps have only one global peak above the noise.
    void interiors() {
        auto extract = [&](float threshold) {
            Mask core(n);
            for (int i = 0; i < n; ++i)
                core[i] = region[i] && wall[i] < threshold;
            return Regions(vote(vote(core, w, h, 1, 9), w, h, 1, 1), w, h);
        };
        Regions islands = extract(-1.f);
        // A faint divider interrupted by a label may join two large
        // interiors. Look for a split as we move further from doubtful
        // pixels. Only trust the split into peers, not erosion fragments.
        auto broad = [&](const Regions& r) {
            int count = 0, smallest = n, largest = 0, total = 0;
            for (size_t k = 1; k < r.parts.size(); ++k) {
                int size = r.parts[k].area;
                if (size < .045 * n)
                    continue;
                ++count;
                total += size;
                smallest = std::min(smallest, size);
                largest = std::max(largest, size);
            }
            return std::make_tuple(count, total, smallest / double(std::max(1, largest)));
        };
        auto [count, total, ratio] = broad(islands);
        if (count < 6 && (ratio < .68 || count < int(centers.size()))) {
            for (float level : {-1.75f, -2.15f, -2.8f}) {
                Regions trial = extract(level);
                auto [peers, area, even] = broad(trial);
                if (area > .64 * total && even > .56 && peers >= 3 && peers > count) {
                    islands = std::move(trial);
                    break;
                }
            }
        }
        std::vector<int> ids;
        for (int id = 1; id < int(islands.parts.size()); ++id)
            if (islands.parts[id].area >= .012 * n)
                ids.push_back(id);
        std::stable_sort(ids.begin(), ids.end(),
                         [&](int a, int b) { return islands.parts[a].area > islands.parts[b].area; });
        interior.assign(n, 0);
        std::vector<Byte> owner(islands.parts.size());
        std::vector<Ink> samples;
        for (int id : ids)
            samples.push_back(sample(islands, id));
        const bool comparable = ids.size() >= 3 && islands.parts[ids[2]].area >= .045 * n &&
                                islands.parts[ids[2]].area >= .42 * islands.parts[ids[0]].area;
        std::array<bool, 11> matched{};
        std::vector<int> divided_face(ids.size(), -1);
        auto partitioned = [&](size_t k) {
            if (divided_face[k] < 0)
                divided_face[k] = divided(islands, ids[k]);
            return divided_face[k] != 0;
        };
        for (size_t k = 0; k < ids.size(); ++k) {
            int id = ids[k];
            if (centers.size() > 10)
                break;
            const auto& piece = islands.parts[id];
            Ink paint = samples[k];
            // A separate interior can also be a park under the paint.
            // Only resolve a narrow colour interval when there are other
            // independent, broad faces to support a subdivision.
            bool neighbor = false, partition = false;
            if (piece.area > .045 * n && (centers.size() >= 3 || comparable)) {
                for (size_t j = 0; j < ids.size(); ++j) {
                    if (j == k || islands.parts[ids[j]].area < .045 * n)
                        continue;
                    float d = difference(samples[j], paint, 2.64f);
                    if (d > 9 * 9 && d < 18 * 18) {
                        neighbor = true;
                        partition |= partitioned(j);
                    }
                }
            }
            int slot = -1;
            float best = 9 * 9;
            for (int j = 0; j < int(centers.size()); ++j) {
                float amount = difference(centers[j], paint, 2.f);
                if (amount < best) {
                    best = amount;
                    slot = j;
                }
            }
            if (slot >= 0 && !matched[slot]) {
                centers[slot] = paint;
                matched[slot] = true;
            } else if (ids.size() > 1 || centers.size() < 2)
                add(paint, neighbor ? 9 : 17,
                    !(neighbor && comparable && partition &&
                      islands.parts[ids[2]].area >= .76 * islands.parts[ids[0]].area &&
                      partitioned(k)));
        }
        if (centers.size() > 10)
            return;
        for (size_t k = 0; k < ids.size(); ++k) {
            int id = ids[k];
            const auto& piece = islands.parts[id];
            Ink paint = samples[k];
            if (piece.area < n * .019)
                continue;
            float mincost = 20 * 20;
            for (int j = 0; j < int(centers.size()); ++j) {
                float d = difference(paint, centers[j], 2.f);
                if (d < mincost) {
                    mincost = d;
                    owner[id] = Byte(j + 1);
                }
            }
        }
        for (int i = 0; i < n; ++i)
            interior[i] = owner[islands.label[i]];
    }

    // A patch of exposed paper may itself have letters on it.
    // Check both the depth of the bare prediction and whether a known
    // pigment continues across this particular opening.
    Mask openings(const std::vector<float>& cost, bool outlined) {
        Regions gaps(region, w, h, false);
        struct Count {
            float depth = 0, sum = 0, seam = -100;
            int matches = 0, faint = 0;
        };
        std::vector<Count> evidence(gaps.parts.size());
        for (int i = 0; i < n; ++i) {
            if (region[i])
                continue;
            int k = gaps.label[i];
            if (gaps.parts[k].edge)
                continue;
            auto& z = evidence[k];
            z.depth = std::max(z.depth, -inside[i]);
            z.sum -= inside[i];
            z.seam = std::max(z.seam, wall[i]);
            z.matches += cost[i] < 19 * 19;
            z.faint += cost[i] < 26 * 26;
        }
        float strongest = 0;
        for (size_t k = 1; k < gaps.parts.size(); ++k)
            if (gaps.parts[k].area >= .004 * n)
                strongest = std::max(strongest, evidence[k].depth);
        Mask fill(gaps.parts.size());
        for (size_t j = 1; j < gaps.parts.size(); ++j) {
            const auto& p = gaps.parts[j];
            if (p.edge || p.area > .08 * n)
                continue;
            auto z = evidence[j];
            // A word can look like a shallow gap. Look for exposed paper
            // relative to the other gaps on this map. A divider reaching
            // the opening provides independent support for a thin rim.
            float minimum = outlined && z.seam < -2.5f ? 1.8f : 1.f;
            bool open = p.area >= .0025 * n &&
                        (z.seam > -1.5f || (p.area >= .0031 * n && z.depth > minimum)) &&
                        strongest < 4 * z.depth && z.sum >= .30 * p.area && z.faint < .20 * p.area;
            fill[j] = p.area < .0019 * n ||
                      (p.area < (outlined ? .006 : .004) * n && z.depth < 2.5f && !open) ||
                      (z.matches > .60 * p.area && z.sum < 5 * p.area && z.depth < 7.5f) ||
                      (z.faint > .78 * p.area && z.depth < 3.f);
        }
        // A label over an inlet can close it with a weak bridge. If the
        // apparent opening is itself faint, check whether the outside
        // can reach it without crossing confident paint.
        int reach = std::max(3, std::min(w, h) / 24);
        Mask uncertain;
        for (size_t k = 1; k < gaps.parts.size(); ++k) {
            const auto& p = gaps.parts[k];
            if (p.edge || fill[k] || p.area > .025 * n)
                continue;
            if (uncertain.empty())
                uncertain.resize(n);
            auto b = p.box;
            // A divider can carry ink across a real inlet. Away from a
            // divider, a little continuous tint is enough to keep it closed.
            float bridge = evidence[k].seam < -1.5f ? .6f : 1.f;
            for (int y = std::max(0, b.y0 - reach); y < std::min(h, b.y1 + reach); ++y)
                for (int x = std::max(0, b.x0 - reach); x < std::min(w, b.x1 + reach); ++x)
                    uncertain[y * w + x] |= inside[y * w + x] < bridge;
        }
        if (!uncertain.empty()) {
            Regions bridges(uncertain, w, h);
            Mask open(bridges.parts.size());
            for (int i = 0; i < n; ++i)
                if (!region[i] && gaps.parts[gaps.label[i]].edge && uncertain[i])
                    open[bridges.label[i]] = 1;
            for (int i = 0; i < n; ++i) {
                if (!open[bridges.label[i]])
                    continue;
                if (region[i])
                    region[i] = 0;
                else if (!gaps.parts[gaps.label[i]].edge)
                    gaps.parts[gaps.label[i]].edge = 1;
            }
        }
        Mask exterior(n);
        rims.clear();
        std::vector<int> index(gaps.parts.size(), -1);
        for (int i = 0; i < n; ++i) {
            int k = gaps.label[i];
            if (!k) {
                exterior[i] = !region[i];
                continue;
            }
            if (gaps.parts[k].edge) {
                exterior[i] = 1;
                continue;
            }
            if (fill[k]) {
                region[i] = 1;
                continue;
            }
            if (index[k] < 0) {
                index[k] = int(rims.size());
                rims.emplace_back();
            }
            for (int j : {i - 1, i + 1, i - w, i + w, i - w - 1, i - w + 1, i + w - 1, i + w + 1})
                if (region[j])
                    rims[index[k]].push_back(j);
        }
        return exterior;
    }
};

// Nearest known interior in linear time. Find the horizontal distance in
// each row, then the lower envelope of squared-distance parabolas per
// column. All labels compete on the same grid so no pixel is claimed twice.
void extend(Mask& ids, int w, int h) {
    constexpr int none = 1 << 29;
    std::vector<int> cost(w * h);
    for (int y = 0; y < h; ++y) {
        int start = y * w, left = -1, right = -1;
        for (int x = 0; x < w; ++x) {
            int i = start + x;
            if (ids[i])
                left = x;
            cost[i] = left < 0 ? none : (x - left) * (x - left);
            if (left >= 0)
                ids[i] = ids[start + left];
        }
        for (int x = w - 1; x >= 0; --x) {
            int i = start + x;
            if (!cost[i])
                right = x;
            if (right >= 0 && (right - x) * (right - x) < cost[i]) {
                cost[i] = (right - x) * (right - x);
                ids[i] = ids[start + right];
            }
        }
    }
    std::vector<int> rows(h);
    std::vector<double> begin(h);
    Mask source(h);
    for (int x = 0; x < w; ++x) {
        int last = -1;
        for (int y = 0; y < h; ++y) {
            int i = y * w + x;
            if (cost[i] == none)
                continue;
            source[y] = ids[i];
            double at = 0;
            while (last >= 0) {
                int p = rows[last];
                at = (cost[i] + y * y - cost[p * w + x] - p * p) / (2. * (y - p));
                if (at > begin[last])
                    break;
                --last;
            }
            ++last;
            rows[last] = y;
            begin[last] = last ? at : 0;
        }
        if (last < 0)
            continue;
        for (int y = 0, j = 0; y < h; ++y) {
            while (j < last && begin[j + 1] < y)
                ++j;
            ids[y * w + x] = source[rows[j]];
        }
    }
}

// Measure travel cost through uncertain ink. Crossing a strong divider
// or an exposed part of the map should be more expensive than following
// uninterrupted paint under an inscription.
void propagate(const Sheet& s, Mask& labels) {
    int w = s.w, h = s.h;
    constexpr int unknown = 1 << 27;
    std::vector<int> dist(s.n);
    Mask tension(s.n);
    std::vector<int> band;
    for (int i = 0; i < s.n; ++i) {
        if (labels[i])
            continue;
        dist[i] = unknown;
        if (!s.region[i])
            continue;
        tension[i] = Byte(std::round(std::clamp((s.wall[i] + 1.75f) * 2.3f, 0.f, 17.f)));
        band.push_back(i);
    }
    auto sweep = [&](int i, int step) {
        int start = dist[i], cost = start, path = 0;
        for (int next : {step, step * w, step * (w + 1), step * (w - 1)}) {
            int j = i + next;
            int d = dist[j] + ((std::abs(next) == 1 || std::abs(next) == w) ? 3 : 4) + tension[i] +
                    tension[j];
            if (d < cost) {
                cost = d;
                path = j;
            }
        }
        if (cost != start) {
            labels[i] = labels[path];
            dist[i] = cost;
            return true;
        }
        return false;
    };
    for (int cycle = 0; cycle < 3; ++cycle) {
        bool changed = false;
        for (auto i : band)
            changed |= sweep(i, -1);
        for (auto i = band.rbegin(); i != band.rend(); ++i)
            changed |= sweep(*i, 1);
        if (!changed)
            break;
    }
    extend(labels, w, h);
}

struct Face {
    Ink color;
    Mask mask;
    float support;
};

float pixel_cost(const Sheet& s, int i, Ink pigment) {
    const float* p = s.pixels + 3 * i;
    return distance(p[0] - pigment.r, p[1] - pigment.g, p[2] - pigment.b, 2.f);
}

// Compare the blurred colour with every swatch in the palette. A
// single abrupt change in the terrain can otherwise overpower a small
// difference between tints.
void match(const Sheet& s, Mask& nearest, std::vector<float>& cost) {
    int n = s.n;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < int(s.centers.size()); ++j) {
            float d = pixel_cost(s, i, s.centers[j]);
            if (d < cost[i]) {
                nearest[i] = Byte(j);
                cost[i] = d;
            }
        }
    }
    // When the image leaves two similar pigments ambiguous, compare
    // with the median from the entire connected interior. Do not
    // propagate across even a weakly indicated divider.
    std::array<int, 11> present{};
    for (int i = 0; i < n; ++i)
        present[s.interior[i]]++;
    for (int i = 0; i < n; ++i) {
        if (!present[nearest[i] + 1])
            continue;
        int k = int(s.interior[i]) - 1;
        if (k < 0 || k == nearest[i] || s.wall[i] > -1.f)
            continue;
        Ink p = s.centers[k];
        if (difference(p, s.centers[nearest[i]], 2.f) > 38 * 38)
            continue;
        float d = pixel_cost(s, i, p);
        if (d < 45 * 45) {
            cost[i] = d;
            nearest[i] = k;
        }
    }
}

// A solid line around a translucent fill will be more saturated than
// the interior, including where two regions share a stroke.
bool has_outline(const Sheet& s, const Mask& nearest) {
    int n = s.n;
    int bright = 0, band = 0;
    for (int i = 0; i < n; ++i) {
        if (s.inside[i] > 0 && s.inside[i] < 4) {
            ++band;
            bright += Ink(s.rgb.data + 3 * i).chroma() > s.centers[nearest[i]].chroma() + 12;
        }
    }
    return band && bright > .10 * band;
}

// Do not fix ownership when another colour is almost as plausible.
// Compare the gap to the squared distance between the two swatches
// so the test has the same meaning on both strong and faint paint.
bool distinct(const Sheet& s, int i, int j, float cost) {
    for (int k = 0; k < int(s.centers.size()); ++k) {
        if (k == j)
            continue;
        Ink other = s.centers[k];
        if (pixel_cost(s, i, other) - cost < .12f * difference(s.centers[j], other, 2.f))
            return false;
    }
    return true;
}

std::vector<Face> seeds(const Sheet& s, const Mask& nearest, const std::vector<float>& cost,
                        bool outlined, Mask& labels) {
    const int n = s.n, w = s.w, h = s.h;
    int radius = std::max(1, int(std::round(std::min(w, h) / 154.)));
    int square = (2 * radius + 1) * (2 * radius + 1);
    std::vector<Face> faces;
    for (int j = 0; j < int(s.centers.size()); ++j) {
        Mask close(n);
        for (int i = 0; i < n; ++i)
            close[i] = s.region[i] && nearest[i] == j && cost[i] < 31 * 31;
        auto connected = close_gaps(close, w, h, 1);
        connected = vote(vote(connected, w, h, 1, 9), w, h, 1, 1);
        Regions pieces(connected, w, h);
        int id = biggest(pieces);
        bool broad = std::count(s.interior.begin(), s.interior.end(), j + 1) > .036 * n;
        if (!id || pieces.parts[id].area < (broad ? .012 : .018) * n)
            continue;
        int core = 0;
        for (int i = 0; i < n; ++i)
            core += pieces.label[i] == id && s.wall[i] < -.6f;
        if (core < (broad ? .009 : .012) * n)
            continue;
        if (faces.size() >= 5)
            return {};
        for (int i = 0; i < n; ++i)
            if (close[i] && !distinct(s, i, j, cost[i]))
                close[i] = 0;
        auto seed = vote(close, w, h, radius, square);
        int hits = 0;
        for (int i = 0; i < n; ++i)
            if (seed[i] && s.wall[i] < (outlined ? -1.8f : -1.f)) {
                labels[i] = Byte(faces.size() + 1);
                ++hits;
            }
        if (hits) {
            // A label can disconnect the clean samples in a narrow face.
            // Where several pigments compete for the gap, keep individual
            // pixels that agree with the median of a connected interior.
            bool distinct_hue = s.centers.size() > 2;
            for (int k = 0; k < int(s.centers.size()); ++k)
                if (k != j && difference(s.centers[j], s.centers[k], 2.f) < 31 * 31)
                    distinct_hue = false;
            if (distinct_hue)
                for (int i = 0; i < n; ++i)
                    if (s.interior[i] == j + 1 && s.wall[i] < -1.2f && !labels[i] && close[i])
                        labels[i] = Byte(faces.size() + 1);
            faces.push_back({s.centers[j], Mask(n), 0});
        }
    }
    return faces;
}

// Keep a single arc of occupied neighbours around a pixel we move.
// Breaking the arc can cut a peninsula or seal a hole.
bool simple_pixel(const Mask& mask, int i, int w) {
    // The previous pass can already be stale on this row. Keeping a
    // diagonal alone would strand a hole or a detached foreground pixel.
    int degree = mask[i - 1] + mask[i + 1] + mask[i - w] + mask[i + w];
    if (!degree || degree == 4)
        return false;
    int changes = 0;
    bool prev = mask[i - 1];
    for (int k : {-w - 1, -w, -w + 1, 1, w + 1, w, w - 1, -1}) {
        changes += mask[i + k] != prev;
        prev = mask[i + k];
    }
    return changes == 2;
}

// Resolve uncertain exterior pixels using the actual tint on this side,
// protecting internal exclusions. Revisit only the narrow undecided band.
void align_exterior(Sheet& s, Mask& exterior, const Mask& labels, const std::vector<Face>& faces) {
    int w = s.w;
    std::vector<int> band;
    for (int y = 1; y < s.h - 1; ++y)
        for (int x = 1; x < s.w - 1; ++x) {
            int i = y * w + x;
            if (std::abs(s.inside[i]) <= 3.f && (s.region[i] || exterior[i]))
                band.push_back(i);
        }
    Mask prior = s.region;
    for (int pass = 0; pass < 3; ++pass) {
        for (int i : band) {
            bool predicted = prior[i];
            const auto& other = predicted ? exterior : prior;
            if (!(other[i - 1] || other[i + 1] || other[i - w] || other[i + w]))
                continue;
            float tint = pixel_cost(s, i, faces[labels[i] - 1].color),
                  paper = pixel_cost(s, i, s.background);
            if (predicted ? (paper >= .5f * tint || paper >= 40 * 40)
                          : (tint >= .5f * paper || tint >= 22 * 22))
                continue;
            if (simple_pixel(s.region, i, w))
                s.region[i] = !predicted;
        }
        bool changed = false;
        for (int i : band)
            if (s.region[i] != prior[i]) {
                exterior[i] = prior[i];
                prior[i] = s.region[i];
                changed = true;
            }
        if (!changed)
            break;
    }
}

// A pale tint and a park may have comparable contrast against white.
// Grow out from a trusted edge only where one of the known colours
// continues almost unchanged. Use the same rule for exposed terrain,
// and preserve both the connectivity and the interior exclusions.
void follow_pigment(Sheet& s, Mask& exterior, const Mask& labels, const std::vector<Face>& faces) {
    int w = s.w;
    if (!s.terrain)
        s.terrain = exposed_colors(s.rgb, s.background, s.inside);
    Mask move(s.n);
    std::vector<int> front;
    for (int y = 1; y < s.h - 1; ++y)
        for (int x = 1; x < w - 1; ++x) {
            int i = y * w + x;
            if (s.inside[i] < -6.f || s.inside[i] > 5.f || (!s.region[i] && !exterior[i]))
                continue;
            Ink p = faces[labels[i] - 1].color;
            if (p.chroma() < 30)
                continue;
            float tint = pixel_cost(s, i, p);
            if (exterior[i]) {
                if (tint > 9 * 9 || pixel_cost(s, i, s.background) < 29 * 29)
                    continue;
            } else {
                if (tint < 21 * 21)
                    continue;
                bool park = false;
                for (Ink u : *s.terrain)
                    if (pixel_cost(s, i, u) < 7 * 7) {
                        park = true;
                        break;
                    }
                if (!park)
                    continue;
            }
            move[i] = 1;
            for (int j : {i - w, i + w, i - 1, i + 1})
                if ((s.region[i] ? exterior[j] : s.region[j] && labels[i] == labels[j])) {
                    front.push_back(i);
                    break;
                }
        }
    // Bridge a fine road crossing a broad patch only when the
    // original image resolves detail at this scale.
    if (std::min(w, s.h) >= 400 && front.size() > 15 &&
        std::count(move.begin(), move.end(), 1) > .005 * s.n) {
        auto joined = close_gaps(move, w, s.h, 2);
        for (int y = 1; y < s.h - 1; ++y)
            for (int x = 1; x < w - 1; ++x) {
                int i = y * w + x;
                if (joined[i] && s.region[i] && s.inside[i] < 5 &&
                    pixel_cost(s, i, faces[labels[i] - 1].color) > 16 * 16)
                    move[i] = 1;
            }
    }
    for (size_t k = 0; k < front.size(); ++k) {
        int i = front[k];
        if (!move[i] || !simple_pixel(s.region, i, w))
            continue;
        s.region[i] = !s.region[i];
        exterior[i] = !s.region[i];
        move[i] = 0;
        for (int j : {i - w, i + w, i - 1, i + 1})
            if (move[j] && s.region[j] != s.region[i] && (s.region[j] || labels[i] == labels[j]))
                front.push_back(j);
    }
}

void join_rims(const Sheet& s, Mask& labels) {
    // A caption crossing a genuine exclusion can pinch the ring open
    // by a pixel or two. Keep the rim together only if one face owns
    // almost all of it. A cut shared by several neighbours stays open.
    Mask near_divider;
    for (const auto& rim : s.rims) {
        std::array<int, 6> counts{};
        for (int i : rim)
            ++counts[labels[i]];
        int owner = int(std::max_element(counts.begin(), counts.end()) - counts.begin());
        // A divider may approach the opening without intersecting
        // the sampled rim. Check a wider band for a short interruption
        // before enforcing a single owner. Compute it once for the sheet.
        double minimum = .925;
        if (counts[owner] > .67 * rim.size() && counts[owner] < minimum * rim.size()) {
            int crossing = 0;
            for (int i : rim)
                crossing += s.wall[i] > 0;
            if (crossing <= .02 * rim.size()) {
                if (near_divider.empty()) {
                    Mask visible(s.n);
                    for (int j = 0; j < s.n; ++j)
                        visible[j] = s.wall[j] > .5f;
                    near_divider = vote(visible, s.w, s.h, std::max(4, std::min(s.w, s.h) / 34), 1);
                }
                int near = 0;
                for (int i : rim)
                    near += near_divider[i];
                if (near < .03 * rim.size())
                    minimum = .68;
                else
                    minimum = crossing ? .87 : .90;
            }
        }
        if (owner && counts[owner] >= minimum * rim.size())
            for (int i : rim)
                labels[i] = Byte(owner);
    }
}

bool connected_faces(const Sheet& s, const Mask& labels, std::vector<Face>& faces) {
    int n = s.n, w = s.w, h = s.h;
    // Suppress detached flecks in a different district. Reassign those
    // pixels to their closest continuous neighbour, preserving the union.
    Mask owners(n);
    int lost = 0;
    for (int j = 0; j < int(faces.size()); ++j) {
        auto& face = faces[j];
        for (int i = 0; i < n; ++i)
            face.mask[i] = s.region[i] && labels[i] == j + 1;
        Regions parts(face.mask, w, h);
        int main = biggest(parts);
        if (!main || parts.parts[main].area < .023 * n)
            return false;
        int reliable = 0;
        for (int i = 0; i < n; ++i) {
            if (parts.label[i] == main) {
                owners[i] = Byte(j + 1);
                // A weak swatch inferred from a road can lie within the
                // tolerance of the paper itself. Count only pixels better
                // explained by the paint than by the exposed map.
                Ink observed(s.rgb.data + 3 * i);
                float paint = difference(observed, face.color, 2.f);
                reliable += paint < 31 * 31 && paint < difference(observed, s.background, 2.f);
            } else
                lost += face.mask[i];
        }
        face.support = float(reliable) / parts.parts[main].area;
    }
    if (lost) {
        // Expand only along the surface. Euclidean distance can jump
        // across a bay and create another detached component.
        std::vector<int> queue;
        queue.reserve(lost);
        for (int i = 0; i < n; ++i) {
            if (!s.region[i] || owners[i])
                continue;
            for (int j : {i - 1, i + 1, i - w, i + w})
                if (owners[j]) {
                    queue.push_back(i);
                    break;
                }
        }
        for (size_t k = 0; k < queue.size(); ++k) {
            int i = queue[k];
            if (owners[i])
                continue;
            for (int j : {i - 1, i + 1, i - w, i + w})
                if (owners[j]) {
                    owners[i] = owners[j];
                    break;
                }
            for (int j : {i - 1, i + 1, i - w, i + w})
                if (s.region[j] && !owners[j])
                    queue.push_back(j);
        }
        // Edge cleanup can leave tiny detached fragments. Drop only
        // isolated flecks. A real island needs the independent decoder.
        int disconnected = 0;
        for (int i = 0; i < n; ++i)
            disconnected += s.region[i] && !owners[i];
        if (disconnected > .0005 * n)
            return false;
        for (int j = 0; j < int(faces.size()); ++j)
            for (int i = 0; i < n; ++i)
                faces[j].mask[i] = s.region[i] && owners[i] == j + 1;
    }
    return true;
}

std::vector<Face> assign(Sheet& s) {
    int n = s.n, w = s.w, h = s.h;
    if (s.centers.size() < 2 || s.centers.size() > 10)
        return {};
    Mask nearest(n);
    std::vector<float> cost(n, 1.e8f);
    match(s, nearest, cost);
    bool outlined = has_outline(s, nearest);
    Mask exterior = s.openings(cost, outlined);
    if (outlined) {
        auto border = vote(exterior, w, h, 1, 1);
        for (int i = 0; i < n; ++i)
            if (border[i] && s.inside[i] < 1.7f)
                s.region[i] = 0;
    }
    Mask labels(n);
    auto faces = seeds(s, nearest, cost, outlined, labels);
    if (faces.size() < 2)
        return {};
    // In a thumbnail just one word can span several adjacent
    // regions. Penalize paths that jump across a visible divider.
    if (std::min(w, h) < 300)
        propagate(s, labels);
    else
        extend(labels, w, h);
    if (!outlined) {
        align_exterior(s, exterior, labels, faces);
        follow_pigment(s, exterior, labels, faces);
    }
    join_rims(s, labels);
    if (!connected_faces(s, labels, faces))
        return {};
    return faces;
}

py::list neighbors(const Bytes& image, const Floats& smooth_rgb, const Floats& inside,
                   const Floats& wall, Color paper, const std::vector<Color>& palette,
                   const std::vector<Color>& fills) {
    RGB rgb(image);
    int w = rgb.w, h = rgb.h;
    if (w > 1024 || h > 1024 || w < 40 || h < 40 || palette.size() > 5 || fills.size() > 5 ||
        inside.ndim() != 2 || inside.shape(0) != h || inside.shape(1) != w || wall.ndim() != 2 ||
        wall.shape(0) != h || wall.shape(1) != w || smooth_rgb.ndim() != 3 ||
        smooth_rgb.shape(0) != h || smooth_rgb.shape(1) != w || smooth_rgb.shape(2) != 3)
        throw std::invalid_argument("Invalid shared boundary fields");
    std::vector<Face> faces;
    {
        py::gil_scoped_release release;
        Sheet s{rgb,   inside.data(), wall.data(), smooth_rgb.data(), w,  h,
                w * h, to_ink(paper), {},          Mask(w * h),       {}, {},
                {}};
        for (auto c : palette)
            s.add(to_ink(c), 11);
        for (auto c : fills)
            s.add(to_ink(c), 15, palette.size() >= 2 && fills.size() > palette.size());
        if (s.surface()) {
            s.interiors();
            faces = assign(s);
            if (faces.empty() && s.centers.size() > 2) {
                s.centers.clear();
                s.surface();
                s.interiors();
                faces = assign(s);
            }
            // With no second peak in the global palette, either local
            // fill can be the part of a single tint lying over a park.
            if (palette.size() < 2 && faces.size() == 2) {
                // Texture can bias the median by a few units. Check
                // the original modes as well when both correspond to
                // the recovered faces.
                auto a = faces[0].color, b = faces[1].color;
                if (s.ground_shift(a, b, false))
                    faces.clear();
                else if (fills.size() == 2) {
                    auto u = to_ink(fills[0]), v = to_ink(fills[1]);
                    if (a.delta(v) < a.delta(u))
                        std::swap(u, v);
                    if (a.delta(u) < 12 && b.delta(v) < 12 && s.ground_shift(u, v, false))
                        faces.clear();
                }
            }
        }
    }
    py::list result;
    for (auto& f : faces) {
        Bytes mask({h, w});
        std::copy(f.mask.begin(), f.mask.end(), mask.mutable_data());
        result.append(py::make_tuple(mask, Color{f.color.r, f.color.g, f.color.b}, f.support));
    }
    return result;
}
} // namespace
void bind_neighbors(py::module_& m) {
    m.def("neighbors", &neighbors);
}
} // namespace boundary
