#include "pixels.hpp"
#include "rings.hpp"

#include <optional>
#include <pybind11/stl.h>
#include <queue>

namespace boundary {
namespace {

// A painted polygon often has a thin, opaque perimeter over a translucent
// interior. Estimate its center directly in the source raster. Positions
// hidden by lettering receive no vote. Supported lines on either side of
// the interruption can still meet at a precise corner.
using P = Vertex;
P operator+(P a, P b) {
    return {a[0] + b[0], a[1] + b[1]};
}
P operator-(P a, P b) {
    return {a[0] - b[0], a[1] - b[1]};
}
P operator*(P a, double k) {
    return {a[0] * k, a[1] * k};
}
P normal(P a) {
    return {-a[1], a[0]};
}
double dot(P a, P b) {
    return a[0] * b[0] + a[1] * b[1];
}
double length(P a) {
    return std::sqrt(dot(a, a));
}

Ring uniform(const Ring& polygon, double spacing) {
    Ring path;
    for (size_t j = 1; j < polygon.size(); ++j) {
        P a = polygon[j - 1], delta = polygon[j] - a;
        int n = std::max(1, int(std::round(length(delta) / spacing)));
        if (path.size() + n > 24000)
            return {};
        for (int k = 0; k < n; ++k)
            path.push_back(a + delta * (double(k) / n));
    }
    return path;
}

P direction(const Ring& path, int j, int span) {
    int n = int(path.size());
    P delta = path[(j + span) % n] - path[(j + n - span) % n];
    return normal(delta) * (1. / std::max(1., length(delta)));
}

int accent(const Byte* c, int channel) {
    int a = channel % 3, b = (a + 1 + (channel / 3) % 2) % 3;
    int v = (2 * c[a] - c[b] + 255) / 3;
    return channel < 6 ? v : 255 - v;
}

struct Pigment {
    int a, b;
    float base, gain;
    float operator()(const Byte* p) const {
        int level = a < 3 ? int(p[a]) - p[b] : accent(p, b);
        return std::clamp((level - base) * gain, 0.f, 1.f);
    }
    float sample(const RGB& rgb, P p) const {
        double x = p[0], y = p[1];
        if (x < 0 || y < 0 || x >= rgb.w - 1 || y >= rgb.h - 1)
            return 0;
        int i = int(x), j = int(y);
        auto top = rgb.at(i, j), bottom = top + 3 * rgb.w;
        float u = float(x - i), v = float(y - j);
        return (1 - v) * ((1 - u) * (*this)(top) + u * (*this)(top + 3)) +
               v * ((1 - u) * (*this)(bottom) + u * (*this)(bottom + 3));
    }
};

// Six channel differences cancel the luminance of monochrome roads.
// Require a consistent, narrow ridge above the material on *both* sides.
// Sampling along a few hundred normals bounds the negative-test cost.
std::optional<Pigment> pigment(const RGB& rgb, const Ring& path, int span, int radius, bool tonal) {
    using Hist = std::array<std::array<int, 256>, 18>;
    Hist surface{}, ridge{};
    int channels = tonal ? 18 : 6;
    auto add = [channels](Hist& hist, const int* values) {
        for (int k = 0; k < channels; ++k)
            ++hist[k][std::max(0, values[k])];
    };
    int pixels = 0, probes = 0;
    int stride = std::max(1, std::min(rgb.w, rgb.h) / 90);
    for (int y = 0; y < rgb.h; y += stride)
        for (int x = (y / stride) % stride; x < rgb.w; x += stride) {
            auto c = rgb.at(x, y);
            int d[18];
            for (int k = 0; k < 6; ++k)
                d[k] = c[k % 3] - c[(k % 3 + 1 + k / 3) % 3];
            for (int k = 6; k < channels; ++k)
                d[k] = accent(c, k - 6);
            add(surface, d);
            ++pixels;
        }
    int n = int(path.size());
    for (int j = 0; j < n; j += std::max(1, n / 320)) {
        P ray = direction(path, j, span);
        int peak[18]{};
        for (int i = -radius; i <= radius; ++i) {
            auto q = path[j] + ray * i;
            int x = int(q[0] + .5), y = int(q[1] + .5);
            if (unsigned(x) >= unsigned(rgb.w) || unsigned(y) >= unsigned(rgb.h))
                continue;
            auto c = rgb.at(x, y);
            for (int k = 6; k < channels; ++k)
                peak[k] = std::max(peak[k], accent(c, k - 6));
            for (int k = 0; k < 6; ++k)
                peak[k] = std::max(peak[k], c[k % 3] - c[(k % 3 + 1 + k / 3) % 3]);
        }
        add(ridge, peak);
        ++probes;
    }
    auto quantile = [](const auto& hist, int rank) {
        for (int i = 0; i < 255; ++i)
            if ((rank -= hist[i]) < 0)
                return i;
        return 255;
    };
    int best = -1, contrast = 0;
    float base = 0;
    for (int k = 0; k < 6; ++k) {
        int v = quantile(surface[k], int(pixels * .92));
        int high = quantile(ridge[k], probes / 2);
        if (high - v > contrast && high > 39 && high - v >= 19) {
            contrast = high - v;
            base = float(v);
            best = k;
        }
    }
    // JPEG often erases chroma in a hairline while preserving its
    // brightness. Use luminance only if no colour ridge was found.
    if (best < 0 && tonal) {
        for (int k = 6; k < 18; ++k) {
            int v = quantile(surface[k], int(pixels * .84));
            int high = quantile(ridge[k], probes / 2);
            if (high - v > contrast && high - v >= 6) {
                contrast = high - v;
                base = float(v);
                best = k;
            }
        }
        if (best >= 6)
            return Pigment{3, best - 6, base, 1.f / contrast};
    }
    if (best < 0)
        return {};
    return Pigment{best % 3, (best % 3 + 1 + best / 3) % 3, base, 1.f / contrast};
}

// Where a park looks like the fill, a corner can lie completely outside
// the normal search band. Between two established anchors, follow the
// measured ink by a bounded shortest-path search. Empty pixels are
// expensive but passable for short breaks due to text and resampling.
Ring bridge(const RGB& rgb, const Pigment& ink, P a, P b, int& budget) {
    double chord = length(a - b);
    int side = std::min(rgb.w, rgb.h);
    if (ink.a == 3 || chord < std::max(14., .03 * side) || chord > .35 * side)
        return {};
    int pad = int(std::ceil(.55 * chord));
    int x0 = std::max(0, int(std::min(a[0], b[0])) - pad);
    int y0 = std::max(0, int(std::min(a[1], b[1])) - pad);
    int w = std::min(rgb.w, int(std::max(a[0], b[0])) + pad + 1) - x0;
    int h = std::min(rgb.h, int(std::max(a[1], b[1])) + pad + 1) - y0;
    if (w <= 0 || h <= 0 || int64_t(w) * h > budget)
        return {};
    budget -= w * h;
    auto id = [&](P p) {
        int x = std::clamp(int(std::round(p[0])) - x0, 0, w - 1);
        int y = std::clamp(int(std::round(p[1])) - y0, 0, h - 1);
        return y * w + x;
    };
    int start = id(a), goal = id(b);
    if (start == goal)
        return {};
    auto remaining = [&](int x, int y) {
        int dx = std::abs(goal % w - x), dy = std::abs(goal / w - y);
        return .2f * std::max(dx, dy) + .08f * std::min(dx, dy);
    };
    using Step = std::pair<float, int>;
    std::priority_queue<Step, std::vector<Step>, std::greater<Step>> open;
    std::vector<int> previous(w * h, -1);
    float limit = float(.55 * chord);
    std::vector<float> cost(w * h, limit);
    cost[start] = 0;
    open.push({0, start});
    while (!open.empty()) {
        auto [priority, i] = open.top();
        open.pop();
        if (priority >= limit)
            break;
        int x = i % w, y = i / w;
        if (i == goal) {
            Ring points;
            int hits = 0;
            for (int j = previous[i]; j != start; j = previous[j]) {
                int u = j % w + x0, v = j / w + y0;
                hits += ink(rgb.at(u, v)) > .30f;
                points.push_back({double(u), double(v)});
            }
            if (hits < .75 * points.size())
                return {};
            std::reverse(points.begin(), points.end());
            return points;
        }
        if (priority > cost[i] + remaining(x, y))
            continue;
        for (int v = std::max(0, y - 1); v <= std::min(h - 1, y + 1); ++v)
            for (int u = std::max(0, x - 1); u <= std::min(w - 1, x + 1); ++u) {
                int j = v * w + u;
                if (cost[i] + .2f >= cost[j])
                    continue;
                float blank = 1.f - ink(rgb.at(x0 + u, y0 + v));
                float d = cost[i] + (x == u || y == v ? 1.f : 1.4143f) * (.2f + blank * blank);
                if (d < cost[j]) {
                    cost[j] = d;
                    previous[j] = i;
                    open.push({d + remaining(u, v), j});
                }
            }
    }
    return {};
}

Ring filtered_ring(const Ring& points) {
    int n = int(points.size());
    // Suppress single pixel hooks at the end of a break in the line.
    Ring filtered(n + 1);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < 2; ++k) {
            std::array<double, 5> window;
            for (int j = 0; j < 5; ++j)
                window[j] = points[(i + j + n - 2) % n][k];
            std::sort(window.begin(), window.end());
            filtered[i][k] = window[2];
        }
    // The first vertex is retained by simplification. Start at the
    // sharper end of a diameter, rather than an arbitrary pixel.
    int first = 0;
    for (int pass = 0; pass < 2; ++pass) {
        double best = 0;
        P anchor = filtered[first];
        for (int i = 0; i < n; ++i) {
            auto delta = filtered[i] - anchor;
            if (dot(delta, delta) > best) {
                best = dot(delta, delta);
                first = i;
            }
        }
    }
    std::rotate(filtered.begin(), filtered.begin() + first, filtered.begin() + n);
    filtered[n] = filtered[0];
    return filtered;
}

Ring centers(const RGB& rgb, const Pigment& pigment, const Ring& path, int span, int radius) {
    Ring points;
    points.reserve(path.size());
    for (int j = 0; j < int(path.size()); ++j) {
        P ray = direction(path, j, span);
        double sum = 0, shift = 0;
        for (int k = -radius; k <= radius; k++) {
            double x = k * .75;
            float v = std::max(0.f, pigment.sample(rgb, path[j] + ray * x) - .23f);
            sum += v;
            shift += v * x;
        }
        if (sum > .3 && sum < radius * .8)
            points.push_back(path[j] + ray * (shift / sum));
    }
    int n = int(points.size());
    if (n < 30 || n < .65 * path.size())
        return {};
    int budget = 220000;
    Ring joined;
    for (int i = 0; i < n; ++i) {
        P p = points[i], next = points[(i + 1) % n];
        joined.push_back(p);
        if (length(p - next) > 14) {
            auto route = bridge(rgb, pigment, p, next, budget);
            joined.insert(joined.end(), route.begin(), route.end());
        }
    }
    points.swap(joined);
    return filtered_ring(points);
}

struct Line {
    P center, dir;
};

// Orthogonal least squares. The normal form also handles vertical edges.
Line axis(const Ring& pixels) {
    P sum{};
    for (P p : pixels)
        sum = sum + p;
    P center = sum * (1. / pixels.size());
    double x = 0, y = 0, xy = 0;
    for (P p : pixels) {
        P t = p - center;
        x += t[0] * t[0];
        xy += t[0] * t[1];
        y += t[1] * t[1];
    }
    double angle = .5 * std::atan2(2 * xy, x - y);
    return {center, {std::cos(angle), std::sin(angle)}};
}

Ring intersect(const Ring& pixels, const Ring& rough, double scale, double spacing,
               bool interrupted = false) {
    // Across missing ink, match each fitted line to its original endpoint.
    Ring anchors;
    std::vector<Line> lines;
    Ring observed;
    std::vector<double> dev;
    for (size_t j = 1; j < rough.size(); ++j) {
        P a = rough[j - 1], dir = rough[j] - a;
        double d = length(dir);
        if (interrupted && d < std::max(5., 1.35 * scale))
            continue;
        if (d < 2)
            return {};
        dir = dir * (1 / d);
        double margin = std::min(d * .25, scale);
        observed.clear();
        for (P p : pixels) {
            double along = dot(p - a, dir);
            if (along >= margin && along <= d - margin &&
                std::abs(dot(p - a, normal(dir))) < scale * 1.32)
                observed.push_back(p);
        }
        if (observed.size() < std::max(4., d * .24 / spacing)) {
            if (interrupted)
                continue;
            return {};
        }
        Line line = axis(observed);
        if (std::abs(dot(line.dir, dir)) < .94) {
            if (interrupted)
                continue;
            return {};
        }
        dev.clear();
        auto error = [&](P p) { return std::abs(dot(p - line.center, normal(line.dir))); };
        for (P p : observed)
            dev.push_back(error(p));
        auto mid = dev.begin() + dev.size() / 2;
        std::nth_element(dev.begin(), mid, dev.end());
        double limit = std::max(1.5, 2 * (*mid));
        std::erase_if(observed, [&](P p) { return error(p) > limit; });
        if (observed.size() < 3) {
            if (interrupted)
                continue;
            return {};
        }
        anchors.push_back(rough[j]);
        lines.push_back(axis(observed));
    }
    if (lines.size() < 3)
        return {};
    Ring polygon;
    for (size_t j = 0; j < lines.size(); ++j) {
        auto a = lines[(j + lines.size() - 1) % lines.size()], b = lines[j];
        P n = normal(b.dir);
        double det = dot(a.dir, n);
        if (std::abs(det) < .018)
            return {};
        P p = a.center + a.dir * (dot(b.center - a.center, n) / det);
        if (length(p - anchors[(j + anchors.size() - 1) % anchors.size()]) >
            scale * (interrupted ? 8.5 : 4.5))
            return {};
        polygon.push_back(p);
    }
    polygon.push_back(polygon.front());
    return polygon;
}

// Intersecting extrapolated sides can produce a small loop at an
// occluded corner. Exclude it from the competition so it cannot hide a
// valid second fit. Each candidate has fewer than a hundred edges.
bool simple(const Ring& ring) {
    auto cross = [](P p, P q, P r) { return dot(normal(q - p), r - p); };
    for (size_t i = 1; i < ring.size(); ++i) {
        P a = ring[i - 1], b = ring[i];
        for (size_t j = i + 2; j < ring.size(); ++j) {
            if (i == 1 && j + 1 == ring.size())
                continue;
            P c = ring[j - 1], d = ring[j];
            if (std::max(a[0], b[0]) < std::min(c[0], d[0]) ||
                std::max(c[0], d[0]) < std::min(a[0], b[0]) ||
                std::max(a[1], b[1]) < std::min(c[1], d[1]) ||
                std::max(c[1], d[1]) < std::min(a[1], b[1]))
                continue;
            if (cross(a, b, c) * cross(a, b, d) <= 0 && cross(c, d, a) * cross(c, d, b) <= 0)
                return false;
        }
    }
    return true;
}

struct Outline {
    Ring polygon;
    double coverage = 0, score = 0;
    Pigment ink{};
    double step = 0;
};

// A colour-difference ridge can vanish in a JPEG thumbnail. Measure the
// point spread of a thin stroke on top of the step between the inside and
// outside colours. The two plateaus matter: a centroid of the raw signal
// would pull the trace into the brighter region.
struct Hairline {
    using Pixel = std::array<float, 3>;
    static constexpr int samples = 65, radius = 9, center = samples / 2;
    using Scan = std::array<Pixel, samples>;
    int channel;
    float sign, before, after, amplitude;
    float level(const Pixel& p) const { return sign * p[channel]; }
    static Pixel read(const RGB& rgb, P p) {
        auto c = rgb.bilinear(p[0], p[1]);
        float luma = .3f * c[0] + .59f * c[1] + .11f * c[2];
        for (float& v : c)
            v = .75f * v + .25f * luma;
        return c;
    }
    static std::optional<Hairline> estimate(const std::vector<Scan>& profiles) {
        Hairline best{};
        std::vector<float> left, right, maximum;
        auto median = [](std::vector<float>& a) {
            auto pos = a.begin() + a.size() / 2;
            std::nth_element(a.begin(), pos, a.end());
            return *pos;
        };
        for (int k = 0; k < 3; ++k)
            for (float s : {-1.f, 1.f}) {
                left.clear();
                right.clear();
                maximum.clear();
                for (auto& profile : profiles) {
                    float top = -256;
                    for (auto& c : profile)
                        top = std::max(top, s * c[k]);
                    maximum.push_back(top);
                    for (int i = 0; i < 5; ++i) {
                        left.push_back(s * profile[i][k]);
                        right.push_back(s * profile[samples - 1 - i][k]);
                    }
                }
                float a = median(left), b = median(right), peak = median(maximum);
                float gain = peak - .5f * (a + b);
                if (gain > best.amplitude && peak > std::max(a, b) + std::max(6.f, .18f * gain))
                    best = {k, s, a, b, gain};
            }
        if (best.amplitude < 14)
            return {};
        return best;
    }
    Ring fit(const Ring& path, const std::vector<Scan>& profiles, int span) const {
        // Sample a pixel-wide line at quarter-pixel offsets. Use a
        // clipped loss so a label crossing the stroke cannot steer the fit.
        std::array<float, 2 * radius + 1> model;
        for (int k = -radius; k <= radius; ++k) {
            float t = k * .25f;
            float base = before + (after - before) * std::clamp(.5f + .4f * t, 0.f, 1.f);
            model[k + radius] = base + amplitude * std::exp(-.8f * t * t);
        }
        // An isolated letter may have higher contrast than the line.
        // Trace the least-cost sequence of matches along the contour.
        // An L1 penalty on adjacent offsets admits sloping edges and
        // sharp corners. Two linear sweeps replace a dense transition table.
        constexpr int width = samples - 2 * radius;
        using Costs = std::array<float, width>;
        using Back = std::array<Byte, width>;
        std::vector<Costs> cost(path.size());
        std::vector<Back> links(path.size());
        float cap = amplitude * amplitude;
        for (size_t j = 0; j < path.size(); ++j) {
            for (int i = 0; i < width; ++i) {
                float error = 0;
                for (size_t k = 0; k < model.size(); ++k) {
                    float d = level(profiles[j][i + k]) - model[k];
                    error += std::min(cap, d * d);
                }
                cost[j][i] = error / (cap * model.size());
            }
        }
        Costs best{};
        // Continue across the closing edge. Only the second pass needs
        // back pointers, including around the first vertex of the shell.
        for (int lap = 0; lap < 2; ++lap)
            for (size_t j = 0; j < path.size(); ++j) {
                for (int i = 0; i < width; ++i)
                    links[j][i] = Byte(i);
                auto relax = [&](int i, int prev) {
                    constexpr float penalty = .03f;
                    if (best[i] > best[prev] + penalty) {
                        best[i] = best[prev] + penalty;
                        links[j][i] = links[j][prev];
                    }
                };
                for (int i = 1; i < width; ++i)
                    relax(i, i - 1);
                for (int i = width - 2; i >= 0; --i)
                    relax(i, i + 1);
                for (int i = 0; i < width; ++i)
                    best[i] += std::min(.20f, cost[j][i]);
            }
        int index = std::min_element(best.begin(), best.end()) - best.begin();
        Ring points;
        for (int j = int(path.size()) - 1; j >= 0; --j) {
            if (cost[j][index] < .20f)
                points.push_back(path[j] + direction(path, j, span) * ((index - width / 2) * .25));
            index = links[j][index];
        }
        std::reverse(points.begin(), points.end());
        return points;
    }
};

Outline trace_hairline(const RGB& rgb, const Ring& shell) {
    int side = std::min(rgb.w, rgb.h);
    if (side < 120 || side > 384 || shell.size() < 4 || shell.size() > 4097)
        return {};
    const int span = 6;
    auto path = uniform(simplify(shell, .012 * side), 1.);
    if (path.size() < 32 || path.size() > 4096)
        return {};
    // Average over a stroke-width neighbourhood before taking
    // normals. Otherwise a JPEG block can turn the search sideways.
    Ring guide(path.size());
    for (size_t i = 0; i < path.size(); ++i) {
        P p{};
        for (int j = -span; j <= span; ++j)
            p = p + path[(i + path.size() + j) % path.size()];
        guide[i] = p * (1. / (2 * span + 1));
    }
    path.swap(guide);
    std::vector<Hairline::Scan> profiles(path.size());
    for (size_t i = 0; i < path.size(); ++i) {
        P ray = direction(path, i, span);
        for (int j = 0; j < Hairline::samples; ++j)
            profiles[i][j] = Hairline::read(rgb, path[i] + ray * ((j - Hairline::center) * .25));
    }
    auto model = Hairline::estimate(profiles);
    if (!model)
        return {};
    auto points = model->fit(path, profiles, span);
    if (points.size() < .82 * path.size())
        return {};
    Ring dots = filtered_ring(points);
    auto polygon = simplify(dots, 1.25);
    if (polygon.size() < 4 || polygon.size() > 96)
        return {};
    auto fit = intersect(dots, polygon, 1.6, 1.);
    if (!fit.empty())
        polygon = std::move(fit);
    // Re-sample the fitted line, including sections skipped during
    // fitting. A simple change of fill colour has only one shoulder.
    auto scan = uniform(polygon, 1.);
    if (scan.size() < 32)
        return {};
    int hits = 0;
    for (size_t i = 0; i < scan.size(); ++i) {
        P ray = direction(scan, i, span);
        auto at = [&](double t) { return model->level(Hairline::read(rgb, scan[i] + ray * t)); };
        double peak = std::max({at(-.5), at(0), at(.5)});
        hits += peak - std::max(at(-2.5), at(2.5)) > .12 * model->amplitude;
    }
    double coverage = double(hits) / scan.size();
    if (coverage < .78)
        return {};
    return {std::move(polygon), coverage, coverage, Pigment{3, 0, 0, 0}};
}

bool valid_shell(const RGB& rgb, const Ring& exterior) {
    if (std::min(rgb.w, rgb.h) < 120 || exterior.size() < 4 || exterior.size() > 4097)
        return false;
    if (exterior.front() != exterior.back())
        throw std::invalid_argument("Expected a closed shell");
    for (P p : exterior)
        if (!(p[0] >= -1 && p[1] >= -1 && p[0] <= rgb.w && p[1] <= rgb.h))
            throw std::invalid_argument("Shell is outside the raster");
    return true;
}

Outline recover(const RGB& rgb, const Ring& exterior, bool tonal, std::optional<Pigment> known = {}) {
    if (!valid_shell(rgb, exterior))
        return {};
    int side = std::min(rgb.w, rgb.h);
    int radius = std::clamp(int(.012 * side), 4, 32);
    double spacing = std::max(1., side / 1280.);
    auto path = uniform(simplify(exterior, .008 * side), spacing);
    int span = std::max(3, int(radius / spacing));
    if (path.size() < size_t(4 * span))
        return {};
    auto ink = known ? known : pigment(rgb, path, span, radius * 2, tonal);
    if (!ink)
        return {};
    auto dots = centers(rgb, *ink, path, span, radius * 2);
    if (dots.empty())
        return {};
    Outline best;
    Ring previous;
    for (double fraction : {.004, .008, .015, .002, .023}) {
        double eps = std::max(1.6, side * fraction);
        auto rough = simplify(dots, eps);
        if (rough.size() > 96 || rough.size() < 4 || rough == previous)
            continue;
        previous = rough;
        auto polygon = intersect(dots, rough, std::max(eps, .003 * side), spacing);
        if (polygon.empty())
            polygon = rough;
        // Verify the fitted segments against *raw* pigment at regular
        // intervals. Point support alone could bridge an arbitrary bay.
        auto scan = uniform(polygon, spacing);
        if (scan.size() < size_t(4 * span))
            continue;
        int hits = 0, peaks = 0;
        double score = 0;
        for (int i = 0; i < int(scan.size()); ++i) {
            P p = scan[i];
            double s = ink->sample(rgb, p);
            hits += s > .22;
            score += s;
            // A small, solid district might itself be the most saturated
            // pigment in the image. Its boundary is a step, not a ridge.
            P delta = direction(scan, i, span) * radius;
            double sides = std::max(ink->sample(rgb, p + delta), ink->sample(rgb, p - delta));
            peaks += s > .24 && sides < .55 * s;
        }
        double coverage = double(hits) / scan.size();
        double quality = score / scan.size() + coverage - .0006 * polygon.size();
        // A hole must independently show ridges on both sides of
        // the line, but the outer ring already established the ink.
        if (coverage > (known ? .76 : .86) && peaks > .65 * scan.size() && quality > best.score)
            best = {std::move(polygon), coverage, quality, *ink};
    }
    return best;
}

// A road badge can be the same shade as the fill. Trace the narrow line
// itself, independently of that fill. Each trial starts on a visible
// crossing of the coarse shell. Only the visited boundary pixels are read.
double signed_area(const Ring& ring) {
    double twice = 0;
    for (size_t i = 1; i < ring.size(); ++i)
        twice += dot(normal(ring[i - 1]), ring[i]);
    return twice * .5;
}

struct Ridge {
    const RGB& rgb;
    int polarity;
    double threshold;
    int a = 3, b = 0; // a == 3 selects luminance
    // A very narrow stroke is blended with two different backgrounds.
    // Estimate and subtract that step before measuring its centroid.
    P recenter(P p, P ray) const {
        double left = level(p - ray * 3.25), right = level(p + ray * 3.25), top = level(p);
        if (std::max(left, right) >= top - 6)
            return p;
        double w = 0, offset = 0;
        for (double k = -2; k <= 2; k += .5) {
            double base = left + (right - left) * std::clamp(.5 + .52 * k, 0., 1.);
            double value = std::max(0., level(p + ray * k) - base);
            offset += k * value;
            w += value;
        }
        return p + ray * std::clamp(offset / std::max(w, 1.), -.62, .62);
    }
    bool on(int x, int y) const {
        return unsigned(x) < unsigned(rgb.w) && unsigned(y) < unsigned(rgb.h) &&
               polarity * (a == 3 ? luma(rgb.at(x, y)) : int(rgb.at(x, y)[a]) - rgb.at(x, y)[b]) >
                   threshold;
    }
    double level(P p) const {
        auto c = rgb.bilinear(p[0], p[1]);
        return polarity * (a == 3 ? .30 * c[0] + .59 * c[1] + .11 * c[2] : double(c[a] - c[b]));
    }

    // Follow the outside of 8-connected ink with the background on the
    // left. The oriented edge, not just the pixel, identifies the stop.
    Ring walk(int x, int y, int dx, int dy, int& budget) const {
        int sx = x, sy = y, nx = dx, ny = dy;
        Ring loop;
        do {
            if (--budget <= 0 || loop.size() >= 24000)
                return {};
            P p{double(x), double(y)};
            if (loop.empty() || p != loop.back())
                loop.push_back(p);
            int tx = -dy, ty = dx;
            if (on(x + tx + dx, y + ty + dy)) {
                x += tx + dx;
                y += ty + dy;
                dx = -tx;
                dy = -ty;
            } else if (on(x + tx, y + ty)) {
                x += tx;
                y += ty;
            } else {
                dx = tx;
                dy = ty;
            }
        } while (x != sx || y != sy || dx != nx || dy != ny);
        if (loop.back() != loop.front())
            loop.push_back(loop.front());
        return loop;
    }
    Ring locate(const Ring& path, int span, int radius, double area) const {
        int n = int(path.size());
        int budget = 72000;
        for (int j = 0; j < n && budget > 0; j += std::max(1, n / 32)) {
            P out = direction(path, j, span) * (area > 0 ? -1 : 1);
            bool horizontal = std::abs(out[0]) > std::abs(out[1]);
            int dx = horizontal ? (out[0] > 0 ? 1 : -1) : 0;
            int dy = horizontal ? 0 : (out[1] > 0 ? 1 : -1);
            int x = int(path[j][0] + .5), y = int(path[j][1] + .5);
            for (int i = radius * 2; i >= -radius * 2 && budget > 0; --i) {
                int u = x + i * dx, v = y + i * dy;
                if (!on(u, v) || on(u + dx, v + dy))
                    continue;
                auto loop = walk(u, v, dx, dy, budget);
                if (loop.size() >= 64 &&
                    std::abs(signed_area(loop) - std::abs(area)) < .16 * std::abs(area))
                    return loop;
            }
        }
        return {};
    }

    // Sample only the run crossing this edge, ignoring parallel letters
    // and rejecting broad areas where the stroke merges into a symbol.
    Ring midpoints(const Ring& loop, int span, int radius) const {
        Ring points;
        int n = int(loop.size()) - 1;
        for (int j = 0; j < n; ++j) {
            P p = loop[j], ray = direction(loop, j, span);
            auto extent = [&](P delta) {
                double last = level(p);
                for (double d = .5; d <= radius; d += .5) {
                    double v = level(p + delta * d);
                    if (v <= threshold)
                        return d - .5 * (threshold - v) / std::max(.01, last - v);
                    last = v;
                }
                return double(radius);
            };
            double a = extent(ray), b = extent(ray * -1);
            if (a + b < radius && a + b > .45) {
                P c = p + ray * ((a - b) * .5);
                points.push_back(a + b < 2.6 ? recenter(c, ray) : c);
            }
        }
        return points;
    }

    // If an opaque panel cuts the rim in two, collect isolated transverse
    // runs from normals to the rough polygon instead of requiring a loop.
    Ring fragments(const Ring& path, int span, int radius, double height) const {
        Ring pixels;
        for (int i = 0; i < int(path.size()); i++) {
            P p = path[i], normal = direction(path, i, span);
            double best = 0, shift = 0;
            double sum = 0, weighted = 0, peak = 0, start = 0;
            for (double a = -radius * 2.7; a <= radius * 2.7; a += .5) {
                double v = level(p + normal * a) - threshold;
                if (v > 0) {
                    if (!sum)
                        start = a;
                    sum += v;
                    weighted += a * v;
                    peak = std::max(peak, v);
                } else if (sum > 0) {
                    double x = weighted / sum;
                    double score = std::min(height, peak) * std::exp(-.55 * std::abs(x) / radius);
                    if (a - start < radius && peak > .1 * height && score > best) {
                        best = score;
                        shift = x;
                    }
                    sum = weighted = peak = 0;
                }
            }
            if (best > 0) {
                P c = p + normal * shift;
                pixels.push_back(height < 70 ? recenter(c, normal) : c);
            }
        }
        return pixels;
    }
};

// A shield touching the stroke can introduce a sharp pair of corners with
// very little support. Remove narrow spurs by the area of their triangles.
Ring remove_spurs(Ring rough, double limit) {
    while (rough.size() > 4) {
        int n = int(rough.size()) - 1, at = -1;
        double smallest = limit;
        for (int j = 0; j < n; ++j) {
            double score =
                std::abs(dot(normal(rough[(j + n - 1) % n] - rough[j]), rough[j + 1] - rough[j]));
            if (score < smallest) {
                smallest = score;
                at = j;
            }
        }
        if (at < 0)
            break;
        rough.erase(rough.begin() + at);
        rough.back() = rough.front();
    }
    return rough;
}

// A badge interrupting a stroke may create several short but visually
// sharp turns. Find straight sections supported on either side of a gap,
// in the original contour order, before estimating their intersections.
Ring straight(const Ring& pixels, double side, double spacing, double gap_fraction) {
    const double min_span = gap_fraction * .52;
    int n = int(pixels.size());
    if (n < 60 || n > 10000)
        return {};
    auto pos = [&](int i) { return pixels[(i + n) % n]; };
    double width = std::max(.78, .0014 * side);
    int r = std::clamp(int(.019 * side / spacing), 4, 36);
    int gap = std::max(6, int(gap_fraction * side / spacing));
    struct Track {
        Line model;
        int a, b, weight;
    };
    std::vector<Track> lines;
    Ring pts;
    int budget = 360000;
    for (int i = 0; i < n; i += r) {
        pts.clear();
        for (int k = i - r; k <= i + r; k++)
            pts.push_back(pos(k));
        if (length(pts.front() - pts.back()) < r)
            continue;
        auto line = axis(pts);
        auto error = [&](P p) { return std::abs(dot(p - line.center, normal(line.dir))); };
        if (std::count_if(pts.begin(), pts.end(), [&](P p) { return error(p) > width; }) > r / 3)
            continue;
        int a = i, b = i;
        for (int loop = 0; loop < 3; loop++) {
            double tol = (loop == 0 ? 1.5 : 1) * width;
            pts.clear();
            a = b = i;
            for (int sign : {-1, 1}) {
                int& end = sign < 0 ? a : b;
                for (int k = i + (sign == 1); std::abs(k - i) < n / 2 && std::abs(k - end) < gap;
                     k += sign) {
                    P p = pos(k);
                    if (--budget <= 0)
                        return {};
                    if (error(p) > tol)
                        continue;
                    if (length(p - pos(end)) > (gap_fraction + .03) * side)
                        break;
                    pts.push_back(p);
                    end = k;
                }
            }
            if (pts.size() < size_t(r))
                break;
            line = axis(pts);
        }
        double span = length(pos(a) - pos(b));
        if (span < min_span * side || pts.size() * spacing < .47 * span || pts.size() < .37 * (b - a))
            continue;
        lines.push_back({line, a, b, int(pts.size())});
    }
    // Keep the best-supported estimate for each side.
    std::stable_sort(lines.begin(), lines.end(),
                     [](const auto& a, const auto& b) { return a.weight > b.weight; });
    std::vector<Track> kept;
    Mask seen(n);
    for (auto& line : lines) {
        int count = 0;
        for (int k = line.a; k <= line.b; k++)
            count += !seen[(k + n) % n];
        if (count < .56 * (line.b - line.a) || count * spacing < min_span * .38 * side)
            continue;
        for (int k = line.a; k <= line.b; k++)
            seen[(k + n) % n] = 1;
        kept.push_back(line);
    }
    int size = int(kept.size());
    if (size < 3 || size > 64)
        return {};
    auto index = [&](auto& a) { return ((a.a + a.b + 2 * n) % (2 * n)); };
    std::sort(kept.begin(), kept.end(), [&](auto& a, auto& b) { return index(a) < index(b); });
    Ring polygon;
    for (int i = 0; i < size; i++) {
        auto &prev = kept[(i + size - 1) % size], &next = kept[i];
        auto a = prev.model, b = next.model;
        double det = dot(a.dir, normal(b.dir));
        if (std::abs(det) < .02)
            return {};
        P p = a.center + a.dir * (dot(b.center - a.center, normal(b.dir)) / det);
        if (length(p - pos(prev.b)) > .16 * side || length(p - pos(next.a)) > .16 * side)
            return {};
        polygon.push_back(p);
    }
    polygon.push_back(polygon.front());
    return polygon;
}

// Score competing reconstructions against the original raster. A road
// shield can have the right colour on its edge, but rarely carries the
// same inside/outside step. A pair of tight turns on a very short edge
// also requires stronger evidence than an uninterrupted line.
struct RimFit {
    const Ridge& ridge;
    double low, high, side, spacing;
    int radius, span;
    size_t samples;
    Pigment ink;
    Outline& best;
    bool estimated_surface;

    void evaluate(Ring poly) const {
        if (poly.size() < 4)
            return;
        for (P p : poly)
            if (!(p[0] >= -1 && p[0] <= ridge.rgb.w && p[1] >= -1 && p[1] <= ridge.rgb.h))
                return;
        Ring scan = uniform(poly, spacing);
        if (scan.size() < size_t(4 * span) || scan.size() > 2 * samples)
            return;
        double winding = signed_area(poly) > 0 ? 1. : -1.;
        int hits = 0;
        double gradient = 0, total = 0;
        for (int j = 0; j < int(scan.size()); ++j) {
            P p = scan[j], delta = direction(scan, j, span) * radius;
            double peak = ridge.level(p);
            double left = ridge.level(p + delta), right = ridge.level(p - delta);
            gradient += std::clamp(winding * (left - right) / 32., -1., 1.);
            hits += peak > low + .38 * (high - low) && peak - std::max(left, right) > .2 * (high - low);
            total += std::clamp((peak - low) / (high - low), 0., 1.);
        }
        double coverage = double(hits) / scan.size();
        if (coverage <= .64 &&
            !(estimated_surface && side <= 384 && coverage >= .29 && gradient > .65 * scan.size()))
            return;
        double kinks = 0;
        for (size_t j = 0; j + 1 < poly.size(); ++j) {
            P u = poly[j] - poly[j ? j - 1 : poly.size() - 2], v = poly[j + 1] - poly[j];
            double a = length(u), b = length(v);
            if (std::min(a, b) < .1)
                return;
            double bend = 1 - dot(u, v) / (a * b);
            kinks += bend * std::max(0., 1 - std::min(a, b) / (.115 * side));
        }
        double step = gradient / scan.size();
        double score =
            total / scan.size() + .45 * step + coverage - .006 * poly.size() -
            .90 * scan.size() / samples -
            .04 * kinks *
                (estimated_surface && step < .94 ? 1 : std::clamp((.97 - coverage) * 10., 0., 1.));
        if (score > best.score && simple(poly))
            best = {std::move(poly), coverage, score, ink, step};
    }

    void solve(const Ring& pixels, double pitch) const {
        // Try progressively larger gaps for interrupted straight sides.
        for (double gap : {.044, .076, .11, .158})
            evaluate(straight(pixels, side, pitch, gap));

        // Non-uniform sides can be too short to grow a line from. Use
        // ordered vertices at several scales, then refit their supports.
        Ring reference = filtered_ring(pixels), previous;
        auto fit = [&](const Ring& rough, double tolerance) {
            if (rough.size() < 4 || rough.size() > 96 || previous == rough)
                return;
            previous = rough;
            if (best.coverage < .83 && estimated_surface)
                evaluate(rough);
            evaluate(intersect(pixels, rough, std::max({tolerance, .0035 * side, 1.55}), pitch, true));
        };
        for (double fraction : {.002, .0038, .008, .015}) {
            double tolerance = std::max(.82, side * fraction);
            fit(simplify(reference, tolerance), tolerance);
        }
        double tolerance = std::max(.85, .0025 * side);
        auto rough = simplify(reference, tolerance);
        if (rough.size() > 111)
            return;
        for (double area : {.00025, .00065, .0013, .0025, .005}) {
            rough = remove_spurs(std::move(rough), area * side * side);
            fit(rough, tolerance);
        }
    }
};

double median(std::vector<double>& values) {
    auto mid = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), mid, values.end());
    return *mid;
}

Outline trace_rim(const RGB& rgb, const Ring& exterior, bool tonal, int surface_polarity = 0) {
    if (!valid_shell(rgb, exterior))
        return {};
    double area = signed_area(exterior);
    if (std::abs(area) < .015 * rgb.w * rgb.h)
        return {};
    int side = std::min(rgb.w, rgb.h);
    int radius = std::clamp(int(.012 * side), 5, 32);
    double spacing = std::max(1., side / 1280.);
    auto path = uniform(simplify(exterior, .008 * side), spacing);
    int span = std::max(3, int(radius / spacing));
    if (path.size() < size_t(4 * span) || path.size() > 12000)
        return {};

    Outline best;
    std::optional<Pigment> color;
    if (!surface_polarity)
        color = pigment(rgb, path, span, radius * 2, false);
    if (!color && !tonal)
        return {};
    Pigment ink = color.value_or(Pigment{3, 0, 0, 0});
    for (int polarity : {1, -1}) {
        if ((surface_polarity && surface_polarity != polarity) || (color && polarity < 0))
            continue;
        Ridge ridge{rgb, polarity, 0, ink.a, ink.b};
        std::vector<double> peaks, flanks;
        for (int j = 0; j < int(path.size()); j += std::max(1, int(path.size() / 192))) {
            P ray = direction(path, j, span);
            auto sample = [&](int k) { return ridge.level(path[j] + ray * k); };
            double high = -256;
            for (int k = -radius; k <= radius; ++k)
                high = std::max(high, sample(k));
            peaks.push_back(high);
            flanks.push_back(std::max(sample(-2 * radius), sample(2 * radius)));
        }
        double high = median(peaks), low = median(flanks);
        // At thumbnail scale subpixel strokes can disappear into the
        // baseline across much of the perimeter. Look for a brighter
        // population, then apply the same full perimeter support test.
        if (surface_polarity && high - low < 32) {
            auto q = peaks.begin() + peaks.size() * 73 / 100;
            std::nth_element(peaks.begin(), q, peaks.end());
            high = *q;
        }
        if (high - low < (surface_polarity && side <= 384 ? 12 : 19))
            continue;
        RimFit fit{ridge,       low, high, double(side),          spacing, radius, span,
                   path.size(), ink, best, bool(surface_polarity)};
        if (surface_polarity)
            for (double eps : {.002, .004, .007, .012}) {
                auto initial = simplify(exterior, eps * side);
                if (initial.size() <= 96)
                    fit.evaluate(initial);
            }
        struct Trial {
            double level;
            bool closed;
        };
        for (auto trial : std::array<Trial, 5>{
                 {{.54, true}, {.62, false}, {.36, true}, {.34, false}, {.72, true}}}) {
            ridge.threshold = low + trial.level * (high - low);
            if (trial.closed) {
                Ring loop = ridge.locate(path, span, radius, area);
                if (loop.empty())
                    continue;
                auto pixels = ridge.midpoints(loop, std::min(radius, 10), radius);
                if (pixels.size() >= .58 * loop.size())
                    fit.solve(pixels, 1.);
            } else {
                auto pixels = ridge.fragments(path, span, radius, high - ridge.threshold);
                if (pixels.size() >= 8 && pixels.size() >= .42 * path.size())
                    fit.solve(pixels, spacing);
            }
            if (best.coverage > .993 && best.polygon.size() < 15)
                return best;
        }
        // A coarse trace may detour around a label by more than the
        // search radius. Resample from the first supported fit.
        if (best.coverage < .987 && !best.polygon.empty()) {
            auto aligned = uniform(best.polygon, spacing);
            for (double fraction : {.37, .65}) {
                ridge.threshold = low + fraction * (high - low);
                auto pix = ridge.fragments(aligned, span, radius, high - ridge.threshold);
                if (pix.size() >= 8 && pix.size() >= .52 * aligned.size())
                    fit.solve(pix, spacing);
            }
        }
    }
    return best;
}

// Two surfaces sufficiently far apart in brightness to support a
// neutral overlay. Sample before allocating a full-resolution plane.
// The border selects the background, not the size of either region.
std::optional<std::array<int, 2>> tone_levels(const Bytes& image) {
    RGB rgb(image);
    if (std::min(rgb.w, rgb.h) < 120)
        return {};
    int dx = std::max(1, rgb.w / 65), dy = std::max(1, rgb.h / 65);
    std::array<int, 256> values{}, edge{};
    std::array<int, 256> red{}, blue{};
    int total = 0, outer = 0, tint = 0;
    for (int y = 0; y < rgb.h; y += dy) {
        for (int x = 0; x < rgb.w; x += dx) {
            auto c = rgb.at(x, y);
            tint += std::max({c[0], c[1], c[2]}) - std::min({c[0], c[1], c[2]}) > 30;
            ++values[c[1]];
            red[c[1]] += std::clamp(c[0] - c[1], -40, 40);
            blue[c[1]] += std::clamp(c[2] - c[1], -40, 40);
            ++total;
            if (x < 5 * dx || y < 5 * dy || x + 5 * dx >= rgb.w || y + 5 * dy >= rgb.h) {
                ++edge[c[1]];
                ++outer;
            }
        }
    }
    if (tint > .15 * total)
        return {};
    auto quantile = [](const auto& hist, int rank) {
        for (int i = 0; i < 255; ++i)
            if ((rank -= hist[i]) < 0)
                return i;
        return 255;
    };
    int base = quantile(edge, outer / 2);
    bool light = base >= 128;
    if (light) {
        std::reverse(values.begin(), values.end());
        base = 255 - base;
    }
    int lo = quantile(values, total / 5), hi = quantile(values, total * 3 / 4);
    if (hi - lo < 21)
        return {};
    auto mode = [&](int a, int b) {
        int best = a, weight = 0;
        for (int i = a; i < b; i++) {
            int sum = 0;
            for (int k = std::max(i - 4, 0); k <= std::min(i + 4, 255); k++)
                sum += values[k] * (5 - std::abs(k - i));
            if (sum > weight) {
                weight = sum;
                best = i;
            }
        }
        return best;
    };
    int mid = lo + int(std::round(.52 * (hi - lo)));
    int low_mode = mode(0, mid);
    hi = mode(mid, 256);
    if (hi - low_mode < 21 && hi - base >= 22)
        low_mode = mode(0, std::min(mid, base + 9));
    lo = low_mode;
    if (hi - lo < 21) {
        // An intermediate shade of terrain can be more frequent than the
        // overlay. Look for a separate peak beyond that patch, but
        // require a mode on both sides of a genuine histogram dip.
        if (hi - lo < 9 || std::abs(base - lo) > 10)
            return {};
        int start = std::max(lo + 22, hi + 7);
        if (start >= 253)
            return {};
        int next = mode(start, 256);
        if (next == start || next > lo + 120)
            return {};
        auto density = [&](int j) {
            int count = 0;
            for (int k = std::max(0, j - 3); k <= std::min(255, j + 3); ++k)
                count += values[k];
            return count;
        };
        int trough = total;
        for (int j = hi + 2; j < next; ++j)
            trough = std::min(trough, density(j));
        if (density(next) < .036 * total || trough > .8 * density(next))
            return {};
        hi = next;
    }
    if (hi - lo < 21 || base > lo + .45 * (hi - lo))
        return {};
    // A faint dye can shift every pixel by a little in the same
    // direction without any single pixel looking very saturated.
    // Retain that information for the colour separator. Group by the
    // two measured levels so isolated symbols have little influence.
    auto tint_at = [&](int level, const auto& channel) {
        int sum = 0, n = 0;
        for (int i = std::max(0, level - 5); i <= std::min(255, level + 5); ++i) {
            n += values[i];
            sum += channel[light ? 255 - i : i];
        }
        return double(sum) / std::max(1, n);
    };
    double u = tint_at(hi, red) - tint_at(lo, red);
    double v = tint_at(hi, blue) - tint_at(lo, blue);
    if (std::max({std::abs(u), std::abs(v), std::abs(u - v)}) >= 18)
        return {};
    return std::array<int, 2>{light ? 255 - lo : lo, light ? 255 - hi : hi};
}

py::object band(const Bytes& image, const Ring& shell, int polarity) {
    RGB rgb(image);
    if (polarity != 1 && polarity != -1)
        throw std::invalid_argument("Expected light or dark ink");
    Outline best;
    {
        py::gil_scoped_release unlock;
        best = trace_rim(rgb, shell, true, polarity);
    }
    if (best.polygon.empty())
        return py::none();
    return py::make_tuple(best.polygon, best.coverage, best.step);
}

py::object outline(const Bytes& image, const Ring& shell, const std::vector<Ring>& holes, bool tonal) {
    RGB src(image);
    Outline best;
    std::vector<std::pair<size_t, Ring>> traced;
    {
        py::gil_scoped_release unlock;
        best = recover(src, shell, tonal);
        bool strong = best.coverage > .965 && best.ink.a < 3 && best.polygon.size() <= 28;
        if (!strong && (tonal || !best.polygon.empty())) {
            auto ridge = trace_rim(src, shell, tonal);
            if (ridge.coverage > .86)
                best = std::move(ridge);
        }
        if (tonal && best.polygon.empty())
            best = trace_hairline(src, shell);
        if (!best.polygon.empty() && best.ink.a < 3 && holes.size() <= 32) {
            for (size_t i = 0; i < holes.size(); ++i) {
                auto fit = recover(src, holes[i], false, best.ink);
                if (!fit.polygon.empty())
                    traced.emplace_back(i, std::move(fit.polygon));
            }
        }
    }
    if (best.polygon.empty())
        return py::none();
    return py::make_tuple(best.polygon, best.coverage, traced);
}

} // namespace

void bind_rims(py::module_& m) {
    m.def("tone_levels", &tone_levels);
    m.def("band", &band);
    m.def("outline", &outline);
}
} // namespace boundary
