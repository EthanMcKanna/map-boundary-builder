#include "pixels.hpp"

#include <pybind11/stl.h>

// The atlas is sparse. At the last scale it is cheaper to ask how well the
// projected road centres land on the screenshot than to resample every pixel.
namespace boundary {
namespace {

using Delta = std::array<double, 4>;
struct Site {
    float u, v, weight;
};

struct Basis {
    float w[5], g[5];
    explicit Basis(float d) {
        // Interpolate the three overlapping [1,2,1]/4 averages with a
        // parabola around the nearest integer. The second derivative
        // is the very same three-tap difference at step two.
        for (int i = 0; i < 5; i++) {
            constexpr float a[5] = {0, .25, .5, .25, 0};
            constexpr float b[5] = {-.125, -.25, 0, .25, .125};
            constexpr float c[5] = {.25, 0, -.5, 0, .25};
            w[i] = a[i] + d * (b[i] + .5f * d * c[i]);
            g[i] = b[i] + d * c[i];
        }
    }
};

inline int background(const Byte* src, int stride) {
    return (src[-4] + src[4] + src[-4 * stride] + src[4 * stride] + src[-3 - 3 * stride] +
            src[3 - 3 * stride] + src[-3 + 3 * stride] + src[3 + 3 * stride] + 4) /
           8;
}

// A street can be lighter or darker than its surroundings, and can
// switch polarity under the overlay. Measure the polarity from observed
// street centres, grouped by the brightness of the surrounding map.
// Keep it fixed across optimizer steps so an off-road peak cannot flip it.
struct Contrast {
    std::array<double, 2> signal{}, mass{};
    void add(const Byte* src, int stride, double weight) {
        int bg = background(src, stride);
        int middle = (4 * src[0] + src[-1] + src[1] + src[-stride] + src[stride] + 4) / 8;
        signal[bg > 172] += weight * std::clamp(middle - bg, -16, 16);
        mass[bg > 172] += weight;
    }
    int sign(int gray) const {
        auto k = gray > 172;
        if (mass[k] < 30 || std::abs(signal[k]) < .5 * mass[k])
            return 0;
        return signal[k] > 0 ? 1 : -1;
    }
};

struct Response {
    float value = 0, gx = 0, gy = 0, xx = 0, xy = 0, yy = 0;

    Response(const Byte* src, int stride, float dx, float dy, const Contrast& contrast) {
        int bg = background(src, stride);
        int sign = contrast.sign(bg);
        if (!sign)
            return;
        Basis x(dx), y(dy);
        float row[5];
        for (int j = 0; j < 5; j++) {
            float line[5];
            float a = 0, g = 0;
            for (int i = 0; i < 5; i++) {
                float l = float(std::clamp(sign * (src[(j - 2) * stride + i - 2] - bg), -4, 20));
                line[i] = l;
                a += x.w[i] * l;
                g += x.g[i] * l;
            }
            row[j] = a;
            value += a * y.w[j];
            gx += g * y.w[j];
            gy += a * y.g[j];
            xx += .25f * (2 * line[2] - line[0] - line[4]) * y.w[j];
            xy -= g * y.g[j];
        }
        yy = .25f * (2 * row[2] - row[0] - row[4]);
    }
};

struct System {
    double a[4][5]{};
    void add(const Response& r, Site point) {
        const auto [u, v, w] = point;
        // Inverse similarity: translation, real and imaginary parts of gain.
        float x[4] = {1, 0, u, -v}, y[4] = {0, 1, v, u};
        for (int i = 0; i < 4; i++) {
            float dx = x[i] * w, dy = y[i] * w;
            float m = r.xx * dx + r.xy * dy, n = r.xy * dx + r.yy * dy;
            for (int j = i; j < 4; j++)
                a[i][j] += x[j] * m + y[j] * n;
            a[i][4] += dx * r.gx + dy * r.gy;
        }
    }

    bool solve(Delta& step, double damping) const {
        // Translation and rotation can have very different leverage.
        // Use the damped Hessian only if it is positive definite.
        for (int attempt = 0; attempt < 5; attempt++, damping *= 4) {
            auto copy = *this;
            auto& h = copy.a;
            bool ok = true;
            for (int i = 0; i < 4; i++) {
                h[i][i] += damping * (i < 2 ? 1. : .15);
                if (h[i][i] <= 1e-6) {
                    ok = false;
                    break;
                }
                for (int j = i + 1; j < 4; j++) {
                    double factor = h[i][j] / h[i][i];
                    for (int k = j; k < 5; k++)
                        h[j][k] -= factor * h[i][k];
                }
            }
            if (!ok)
                continue;
            for (int i = 3; i >= 0; i--) {
                double v = h[i][4];
                for (int j = i + 1; j < 4; j++)
                    v -= h[i][j] * step[j];
                step[i] = v / h[i][i];
            }
            return true;
        }
        return false;
    }
};

using Stats = std::array<double, 6>;

std::pair<Delta, Stats> centerlines(const Bytes& gray, const Bytes& tile, Delta start, int budget) {
    if (gray.ndim() != 2 || tile.ndim() != 2 || budget < 100 || budget > 50000)
        throw std::invalid_argument("Invalid road refinement inputs");
    check_size(gray.shape(1), gray.shape(0));
    check_size(tile.shape(1), tile.shape(0));
    for (double value : start)
        if (!std::isfinite(value) || std::abs(value) > 1e6)
            throw std::invalid_argument("Invalid initial view");
    auto [cx, cy, span, angle] = start;
    if (span < 1)
        throw std::invalid_argument("Invalid initial scale");
    int w = int(gray.shape(1)), h = int(gray.shape(0)), tw = int(tile.shape(1)), th = int(tile.shape(0));
    float side = std::max(w, h), mx = .5f * (w - 1), my = .5f * (h - 1);
    auto pixels = gray.data(), roads = tile.data();
    py::gil_scoped_release release;
    int x0 = std::max(0, int(cx - span * .72)), y0 = std::max(0, int(cy - span * .72));
    int x1 = std::min(tw, int(cx + span * .72 + 1)), y1 = std::min(th, int(cy + span * .72 + 1));
    std::vector<Site> points;
    double xscale = std::cos(angle) / span, yscale = std::sin(angle) / span;
    float inset = 5 + .006f * side;
    // Sample in scan order for locality. A fixed limit bounds cost even
    // on a tile containing hundreds of thousands of narrow streets.
    int stride = 1, count = 0;
    points.reserve(budget);
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++) {
            int b = roads[y * tw + x];
            if (!b)
                continue;
            float u = (x - cx) * xscale + (y - cy) * yscale, v = (y - cy) * xscale - (x - cx) * yscale;
            if (std::abs(u) * side > mx - inset || std::abs(v) * side > my - inset)
                continue;
            if (count++ % stride)
                continue;
            points.push_back({u, v, float(b) / 255});
            if (int(points.size()) >= budget) {
                for (size_t i = 0; i < points.size() / 2; i++)
                    points[i] = points[2 * i];
                points.resize(points.size() / 2);
                stride *= 2;
            }
        }
    Delta p{}, best{};
    Stats metrics{};
    if (points.size() < 400)
        return {best, metrics};
    Contrast contrast;
    for (Site point : points) {
        int i = int(mx + side * point.u + .5f), j = int(my + side * point.v + .5f);
        if (i >= 4 && i < w - 4 && j >= 4 && j < h - 4)
            contrast.add(pixels + j * w + i, w, point.weight);
    }
    double top = -1e9;
    std::array<double, 4> initial{};
    for (int iteration = 0; iteration <= 6; iteration++) {
        System normal;
        double value = 0, weight = 0;
        std::array<double, 4> region{};
        for (Site site : points) {
            float x = mx + p[0] + (side + p[2]) * site.u - p[3] * site.v;
            float y = my + p[1] + (side + p[2]) * site.v + p[3] * site.u;
            if (!(x >= 4 && y >= 4 && x < w - 5 && y < h - 5))
                continue;
            int i = int(x + .5f), j = int(y + .5f);
            Response r(pixels + j * w + i, w, x - i, y - j, contrast);
            normal.add(r, site);
            value += site.weight * r.value;
            weight += site.weight;
            region[(site.u > 0) + 2 * (site.v > 0)] += site.weight * r.value;
        }
        if (weight < 100)
            break;
        if (!iteration) {
            initial = region;
            metrics[0] = value / weight;
        }
        if (value > top) {
            top = value;
            best = p;
            metrics[1] = value / weight;
            for (int k = 0; k < 4; k++)
                metrics[k + 2] = (region[k] - initial[k]) / weight;
        }
        if (value < top - weight * .08)
            break;
        Delta step{};
        if (!normal.solve(step, .02 * weight))
            break;
        auto length = [](Delta t) { return std::hypot(t[0], t[1]) + .71 * std::hypot(t[2], t[3]); };
        double d = length(step);
        if (d < .025 || !std::isfinite(d))
            break;
        for (int i = 0; i < 4; i++)
            p[i] += step[i] / std::max(1., d / 2.25);
        if (length(p) > .006 * side)
            break;
    }
    return {best, metrics};
}
} // namespace

void bind_centerlines(py::module_& m) {
    m.def("centerlines", &centerlines);
}
} // namespace boundary
