#include "pixels.hpp"
#include <complex>
#include <optional>
#include <pybind11/stl.h>

// A label names a road but does not tell us where its centreline runs.
// Sample each OSM path near its caption. Search for a single similarity
// that puts all the paths on long, locally contrasting strokes.
namespace boundary {
namespace {
using Vec = std::complex<float>;
using Pose = std::array<float, 4>; // displacement, then change of complex gain over the long image edge
constexpr int r = 96;
using Span = std::array<float, 2 * r + 1>;
using Color = std::array<float, 3>;
struct Road {
    std::vector<Vec> labels;
    std::vector<std::pair<Vec, Vec>> parts;
};
struct Site {
    Vec pixel, normal;
    float distance, mass;
    int name;
};
struct View {
    Vec center, shift{}, gain{1, 0};
    float side;
    Vec project(Vec x) const { return center + shift + gain * (x - center); }
    void apply(Pose p) {
        Vec scale = Vec{1.f + p[2] / side, p[3] / side};
        shift = shift * scale + Vec{p[0], p[1]};
        gain *= scale;
    }
};

std::vector<Site> sample(const std::vector<Road>& roads, View view, std::vector<float>& gaps) {
    float mx = view.center.real(), my = view.center.imag();
    std::vector<Site> all;
    int index = 0;
    for (const auto& road : roads) {
        int name = index++;
        std::vector<Site> group;
        float gap = 1e6f;
        for (auto [u, v] : road.parts) {
            Vec start = view.project(u), delta = view.gain * (v - u);
            float length = std::abs(delta);
            if (length < .25f)
                continue;
            Vec tangent = delta / length;
            float distance = 1e6f;
            for (Vec label : road.labels) {
                Vec diff = label - start;
                float s = std::clamp((diff * std::conj(tangent)).real(), 0.f, length);
                distance = std::min(distance, std::abs(diff - s * tangent));
            }
            gap = std::min(gap, distance);
            if (distance >= 210)
                continue;
            // Clip very long segments before enumerating samples.
            int n = std::max(1, int(std::nearbyint(length / 18.f)));
            float stride = length / n;
            float mid = ((view.center - start) * std::conj(tangent)).real();
            int low = std::max(0, int((mid - view.side) / stride));
            int high = std::min(n, int((mid + view.side) / stride + 1));
            for (int k = low; k < high; k++) {
                Vec pixel = start + tangent * (stride * (k + .5f));
                if (pixel.real() < 6 || pixel.real() >= 2 * mx - 6 || pixel.imag() < 6 ||
                    pixel.imag() >= 2 * my - 6)
                    continue;
                float d = 1e6;
                for (Vec label : road.labels)
                    d = std::min(d, std::abs(pixel - label));
                if (d >= 210)
                    continue;
                float weight = std::min(1.f, length / 12) / (1 + d * d / (142 * 142));
                group.push_back({pixel, {tangent.imag(), -tangent.real()}, d, weight, name});
            }
        }
        gaps.push_back(gap);
        if (gap > 90)
            continue;
        if (group.size() > 24) {
            std::partial_sort(group.begin(), group.begin() + 24, group.end(),
                              [](auto a, auto b) { return a.distance < b.distance; });
            group.resize(24);
        }
        float mass = 0;
        for (auto& point : group)
            mass += point.mass;
        for (auto& point : group) {
            point.mass /= std::max(8.f, mass);
            all.push_back(point);
        }
    }
    return all;
}
inline float contrast(Color a, Color m, Color b) {
    float pos = 0;
    for (int i = 0; i < 3; i++) {
        float x = a[i] - m[i], y = b[i] - m[i];
        pos = std::max(pos, std::min(x, y));
        pos = std::max(pos, std::min(-x, -y));
    }
    return std::min(1.f, pos / 18.f);
}
struct Row {
    float x, y, nx, ny, a, b, mass;
    Span response{}, kernel{};
    int name;
    // A stroke has a colour extremum relative to both sides. Pool
    // five profiles along its tangent to suppress isolated text and
    // junctions. Colour also finds grey roads inside a yellow overlay
    // when both surfaces have the same brightness.
    Row(const RGB& im, Site s, bool global) {
        x = s.pixel.real();
        y = s.pixel.imag();
        nx = s.normal.real();
        ny = s.normal.imag();
        mass = s.mass;
        name = s.name;
        float side = std::max(im.w, im.h);
        float u = (x - im.w * .5f) / side, v = (y - im.h * .5f) / side;
        a = nx * u + ny * v;
        b = ny * u - nx * v;
        int radius = global ? r : 16;
        Span votes[5]{};
        for (int k = 0; k < 5; k++) {
            float gap = (k - 2) * 3.7f;
            float h = x - ny * gap, v = y + nx * gap;
            Color samples[2 * r + 1];
            for (int i = -radius; i <= radius; i++)
                samples[i + r] = im.bilinear(h + i * nx, v + i * ny);
            for (int i = r - radius + 4; i <= r + radius - 4; i++) {
                auto m = samples[i];
                votes[k][i] = std::max(contrast(samples[i - 2], m, samples[i + 2]),
                                       .83f * contrast(samples[i - 4], m, samples[i + 4]));
            }
        }
        for (int i = r - radius + 5; i <= r + radius - 5; i++) {
            float total = 0;
            for (auto& row : votes)
                total += std::max(row[i], .72f * std::max(row[i - 1], row[i + 1]));
            response[i] = std::max(0.f, (total - 2) * .3333333f);
        }
    }
    void smooth(float sigma) {
        kernel.fill(0);
        float inv = .5f / (sigma * sigma);
        for (int i = 0; i <= 2 * r; i++) {
            float value = response[i] * mass;
            if (value == 0)
                continue;
            for (int j = std::max(1, int(i - 2 * sigma)); j <= std::min(2 * r - 1, int(i + 2 * sigma));
                 j++)
                kernel[j] = std::max(kernel[j], value / (1 + inv * (i - j) * (i - j)));
        }
    }
    float offset(Pose p) const { return p[0] * nx + p[1] * ny + p[2] * a + p[3] * b; }
};
struct Seed {
    float score = 0;
    Pose p{};
    bool near(Pose q, float d) const {
        for (int i = 0; i < 4; i++)
            if (std::abs(p[i] - q[i]) > (i < 2 ? 1 : 2) * d)
                return false;
        return true;
    }
};
// Score a displacement by looking up one normal offset per site.
// Refine distinct maxima from a coarse grid down to one-pixel steps.
std::vector<Seed> search(std::vector<Row>& rows) {
    float mass = 0;
    for (auto& row : rows)
        mass += row.mass;
    std::vector<Seed> best{{}};
    for (float step : {8.f, 4.f, 2.f, 1.f}) {
        for (auto& row : rows)
            row.smooth(step * .79f);
        std::vector<Seed> out;
        int offset = step == 8 ? 7 : 2, zoom = step == 8 ? 6 : 2, tilt = step == 8 ? 3 : 2;
        // Translation and change of gain enter the normal equation
        // additively. Accumulate a whole grid for one profile while it
        // is hot, reusing both one-dimensional projections.
        int width = 2 * offset + 1, depth = (2 * zoom + 1) * (2 * tilt + 1);
        std::vector<float> votes(width * width * depth), angular(depth);
        for (auto& start : best) {
            std::fill(votes.begin(), votes.end(), 0);
            for (const auto& row : rows) {
                int k = 0;
                for (int a = -zoom; a <= zoom; a++)
                    for (int b = -tilt; b <= tilt; b++)
                        angular[k++] = 2 * step * (row.a * a + row.b * b);
                auto* sum = votes.data();
                float d = row.offset(start.p) + r + .5f;
                for (int i = -offset; i <= offset; i++)
                    for (int j = -offset; j <= offset; j++) {
                        float base = d + step * (i * row.nx + j * row.ny);
                        for (int l = 0; l < depth; l++) {
                            int u = std::clamp(int(base + angular[l]), 0, 2 * r);
                            sum[l] += row.kernel[u];
                        }
                        sum += depth;
                    }
            }
            auto* score = votes.data();
            float threshold = .04f * mass;
            for (int i = -offset; i <= offset; i++)
                for (int j = -offset; j <= offset; j++)
                    for (int a = -zoom; a <= zoom; a++)
                        for (int b = -tilt; b <= tilt; b++) {
                            float value = *score++;
                            if (value <= threshold)
                                continue;
                            const auto& p = start.p;
                            out.push_back({value,
                                           {p[0] + step * i, p[1] + step * j, p[2] + 2 * step * a,
                                            p[3] + 2 * step * b}});
                        }
        }
        auto stronger = [](const Seed& a, const Seed& b) { return a.score > b.score; };
        if (out.size() > 360) {
            std::nth_element(out.begin(), out.begin() + 360, out.end(), stronger);
            out.resize(360);
        }
        std::sort(out.begin(), out.end(), stronger);
        best.clear();
        for (auto& s : out) {
            bool unique = true;
            for (auto& b : best)
                if (b.near(s.p, step * 1.5f)) {
                    unique = false;
                    break;
                }
            if (unique)
                best.push_back(s);
            if (best.size() >= 9)
                break;
        }
        if (best.empty())
            break;
    }

    return best;
}
struct Normal {
    double h[4][5]{};
    void add(const Row& line, float value, float weight) {
        double a[4] = {line.nx, line.ny, line.a, line.b};
        for (int i = 0; i < 4; i++) {
            double k = a[i] * weight;
            for (int j = i; j < 4; j++)
                h[i][j] += k * a[j];
            h[i][4] += k * value;
        }
    }
    std::optional<Pose> fit() {
        Pose result{};
        for (int i = 0; i < 4; i++) {
            if (h[i][i] < 1e-6)
                return {};
            for (int j = i + 1; j < 4; j++) {
                double k = h[i][j] / h[i][i];
                for (int l = j; l < 5; l++)
                    h[j][l] -= k * h[i][l];
            }
        }
        for (int i = 3; i >= 0; i--) {
            double x = h[i][4];
            for (int j = i + 1; j < 4; j++)
                x -= result[j] * h[i][j];
            result[i] = float(x / h[i][i]);
            if (!std::isfinite(result[i]) || std::abs(result[i]) > 200)
                return {};
        }
        return result;
    }
};

// Take the centroid of the local maximum, not the nearest edge of
// the response plateau left by a thick line.
struct Observation {
    float offset, strength;
    Observation(const Row& row, float x, int radius) {
        int anchor = std::clamp(int(std::round(x)) + r, radius, 2 * r - radius);
        int peak = anchor;
        float best = 0;
        strength = 0;
        for (int j = -radius; j <= radius; j++) {
            float v = row.response[anchor + j];
            strength = std::max(strength, v);
            float score = v / (1.f + float(j * j) / (radius * radius));
            if (score > best) {
                best = score;
                peak = j + anchor;
            }
        }
        float sum = 0, weighted = 0;
        for (int i = std::max(peak - 2, anchor - radius); i <= std::min(peak + 2, anchor + radius);
             i++) {
            float v = row.response[i], mass = v * v * (std::abs(i - peak) == 2 ? .8f : 1.f);
            sum += mass;
            weighted += mass * (i - r);
        }
        offset = weighted / std::max(.001f, sum);
    }
};

std::optional<Pose> adjust(const std::vector<Row>& rows, Pose p) {
    for (int radius : {7, 5, 4, 3, 3}) {
        Normal normal;
        for (const auto& line : rows) {
            float x = line.offset(p);
            Observation point(line, x, radius);
            float residual = (point.offset - x) / (.55f * radius);
            normal.add(line, point.offset, line.mass * point.strength / (1 + residual * residual));
        }
        auto next = normal.fit();
        if (!next)
            return {};
        p = *next;
    }
    return p;
}

float magnitude(Pose p) {
    return std::hypot(p[0], p[1]) + .71f * std::hypot(p[2], p[3]);
}

float quantile(std::vector<float> values, float q) {
    std::sort(values.begin(), values.end());
    float pos = (values.size() - 1) * q;
    int i = int(pos);
    return values[i] + (pos - i) * (values[std::min(size_t(i + 1), values.size() - 1)] - values[i]);
}

struct Count {
    int found = 0, total = 0;
    float x0 = 1e5f, y0 = 1e5f, x1 = -1e5f, y1 = -1e5f;
    void add(const Row& row) {
        found++;
        x0 = std::min(x0, row.x);
        y0 = std::min(y0, row.y);
        x1 = std::max(x1, row.x);
        y1 = std::max(y1, row.y);
    }
    float spread() const { return std::hypot(x1 - x0, y1 - y0); }
};

using Summary = std::tuple<Pose, int, int, int, float, float, float, float, float, float, float, float,
                           std::vector<std::array<float, 7>>>;
std::optional<Summary> verify_lines(const std::vector<Row>& rows, const std::vector<float>& gaps, Pose p,
                                    View view) {
    // Eligible streets must run close to their own captions. Count
    // each street once, regardless of the number of vertices or labels.
    std::vector<Count> counts(gaps.size());
    std::vector<Observation> obs;
    std::vector<bool> hit;
    int n = 0;
    for (const auto& row : rows) {
        float x = row.offset(p);
        auto& point = obs.emplace_back(row, x, 6);
        auto& count = counts[row.name];
        count.total++;
        hit.push_back(point.strength >= .47f && std::abs(point.offset - x) <= 3.6f);
        if (hit.back()) {
            count.add(row);
            n++;
        }
    }
    std::vector<int> matched;
    std::vector<bool> active(gaps.size(), false);
    std::vector<float> offsets;
    int hits = 0, total = 0;
    for (size_t i = 0; i < counts.size(); i++) {
        auto& c = counts[i];
        if (c.total < 3)
            continue;
        offsets.push_back(gaps[i]);
        if (c.found < 4 || c.found < .3f * c.total || c.spread() < 36 || gaps[i] >= 23)
            continue;
        matched.push_back(int(i));
        active[i] = true;
        hits += c.found;
        total += c.total;
    }
    if (matched.size() < 4 || hits < 40)
        return {};
    // Hold out entire paths. Adjacent samples of one street can agree
    // to a fraction of a pixel while leaving one axis unconstrained.
    std::vector<float> errors, held;
    std::vector<std::array<float, 7>> covered;
    float worst = 0, noise = 0;
    for (int name : matched) {
        Normal normal;
        for (size_t i = 0; i < rows.size(); i++) {
            auto& row = rows[i];
            if (!active[row.name] || row.name == name || !hit[i])
                continue;
            normal.add(row, obs[i].offset, row.mass * obs[i].strength);
        }
        auto fit = normal.fit();
        if (!fit)
            return {};
        Pose delta = *fit;
        for (int j = 0; j < 4; j++)
            delta[j] -= p[j];
        worst = std::max(worst, magnitude(delta));
        for (size_t i = 0; i < rows.size(); i++) {
            auto& row = rows[i];
            if (row.name != name)
                continue;
            // A dense unrelated grid also has many strokes. Compare
            // with offsets just outside the final verification window.
            float side = 0;
            for (int j = 9; j <= 11; j++)
                side = std::max({side, row.response[r - j], row.response[r + j]});
            noise += side;
            Observation nearby(row, row.offset(p), 10);
            if (nearby.strength >= .47f)
                covered.push_back({row.x + row.nx * obs[i].offset, row.y + row.ny * obs[i].offset,
                                   row.nx, row.ny, float(name), nearby.offset - row.offset(p),
                                   float(hit[i])});
            if (!hit[i])
                continue;
            errors.push_back(std::abs(row.offset(p) - obs[i].offset));
            held.push_back(std::abs(row.offset(*fit) - obs[i].offset));
        }
    }
    Pose result = {view.shift.real(), view.shift.imag(), (view.gain.real() - 1) * view.side,
                   view.gain.imag() * view.side};
    return Summary{result,
                   int(matched.size()),
                   int(offsets.size()),
                   int(rows.size()),
                   float(hits) / total,
                   float(n) / rows.size(),
                   noise / total,
                   quantile(errors, .5f),
                   quantile(held, .9f),
                   worst,
                   magnitude(p),
                   quantile(offsets, .5f),
                   std::move(covered)};
}

std::optional<Summary> align_streets(const Bytes& image, const Floats& captions, const Floats& edges) {
    RGB rgb(image);
    auto labels = captions.unchecked<2>(), lines = edges.unchecked<2>();
    int m = int(labels.shape(0));
    if (labels.shape(0) > 40 || labels.shape(1) != 3 || lines.shape(0) > 10000 || lines.shape(1) != 5 ||
        std::min(rgb.w, rgb.h) < 80 || std::max(rgb.w, rgb.h) > 1024)
        throw std::invalid_argument("Invalid map or named roads");
    py::gil_scoped_release release;
    std::vector<Road> roads(m);
    auto get = [&](const float* row, int count) -> Road& {
        for (int j = 0; j < count; j++)
            if (!std::isfinite(row[j]) || std::abs(row[j]) > 1e6f)
                throw std::invalid_argument("Invalid projected road coordinate");
        if (row[0] < 0 || row[0] >= m || row[0] != std::floor(row[0]))
            throw std::invalid_argument("Invalid street identifier");
        return roads[int(row[0])];
    };
    for (int i = 0; i < m; i++) {
        const auto* a = &labels(i, 0);
        get(a, 3).labels.emplace_back(a[1], a[2]);
    }
    for (int i = 0; i < lines.shape(0); i++) {
        const auto* a = &lines(i, 0);
        get(a, 5).parts.emplace_back(Vec(a[1], a[2]), Vec(a[3], a[4]));
    }
    View view{{.5f * rgb.w, .5f * rgb.h}, {}, {1, 0}, float(std::max(rgb.w, rgb.h))};
    std::vector<Row> rows;
    std::vector<float> gaps;
    for (int pass = 0; pass <= 2; pass++) {
        gaps.clear();
        rows.clear();
        auto sites = sample(roads, view, gaps);
        if (sites.size() < 40)
            return {};
        rows.reserve(sites.size());
        for (const auto& point : sites)
            rows.emplace_back(rgb, point, pass == 0);
        if (!pass) {
            auto seeds = search(rows);
            std::optional<Pose> best;
            float score = 0;
            for (size_t k = 0; k < std::min(size_t(5), seeds.size()); k++) {
                auto pose = adjust(rows, seeds[k].p);
                if (!pose)
                    continue;
                float fit = 0;
                for (auto& row : rows) {
                    int j = r + int(std::round(row.offset(*pose)));
                    if (j >= 0 && j <= 2 * r)
                        fit += row.mass * row.response[j];
                }
                if (fit > score) {
                    score = fit;
                    best = pose;
                }
            }
            if (!best)
                return {};
            view.apply(*best);
        } else {
            auto p = adjust(rows, {});
            if (!p || magnitude(*p) > 48)
                return {};
            view.apply(*p);
            if (pass == 2 || magnitude(*p) < .5f)
                return verify_lines(rows, gaps, *p, view);
        }
    }
    return {};
}
} // namespace
void bind_captions(py::module_& m) {
    m.def("align_streets", &align_streets);
}
} // namespace boundary
