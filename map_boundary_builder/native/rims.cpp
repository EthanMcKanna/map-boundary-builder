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

Ring intersect(const Ring& pixels, const Ring& rough, double scale, double spacing) {
    std::vector<Line> lines;
    Ring observed;
    std::vector<double> dev;
    for (size_t j = 1; j < rough.size(); ++j) {
        P a = rough[j - 1], dir = rough[j] - a;
        double d = length(dir);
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
        if (observed.size() < std::max(4., d * .24 / spacing))
            return {};
        Line line = axis(observed);
        if (std::abs(dot(line.dir, dir)) < .94)
            return {};
        dev.clear();
        auto error = [&](P p) { return std::abs(dot(p - line.center, normal(line.dir))); };
        for (P p : observed)
            dev.push_back(error(p));
        auto mid = dev.begin() + dev.size() / 2;
        std::nth_element(dev.begin(), mid, dev.end());
        double limit = std::max(1.5, 2 * (*mid));
        std::erase_if(observed, [&](P p) { return error(p) > limit; });
        if (observed.size() < 3)
            return {};
        lines.push_back(axis(observed));
    }
    Ring polygon;
    for (size_t j = 0; j < lines.size(); ++j) {
        auto a = lines[(j + lines.size() - 1) % lines.size()], b = lines[j];
        P n = normal(b.dir);
        double det = dot(a.dir, n);
        if (std::abs(det) < .018)
            return {};
        P p = a.center + a.dir * (dot(b.center - a.center, n) / det);
        if (length(p - rough[j]) > scale * 4.5)
            return {};
        polygon.push_back(p);
    }
    polygon.push_back(polygon.front());
    return polygon;
}

struct Outline {
    Ring polygon;
    double coverage = 0, score = 0;
    Pigment ink{};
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

Outline recover(const RGB& rgb, const Ring& exterior, bool tonal, std::optional<Pigment> known = {}) {
    int side = std::min(rgb.w, rgb.h);
    if (side < 120 || exterior.size() < 4 || exterior.size() > 4097)
        return {};
    if (exterior.front() != exterior.back())
        throw std::invalid_argument("Expected a closed shell");
    for (P p : exterior)
        if (!(p[0] >= -1 && p[1] >= -1 && p[0] <= rgb.w && p[1] <= rgb.h))
            throw std::invalid_argument("Shell is outside the raster");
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

py::object outline(const Bytes& image, const Ring& shell, const std::vector<Ring>& holes, bool tonal) {
    RGB src(image);
    Outline best;
    std::vector<std::pair<size_t, Ring>> traced;
    {
        py::gil_scoped_release unlock;
        best = recover(src, shell, tonal);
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
    m.def("outline", &outline);
}
} // namespace boundary
