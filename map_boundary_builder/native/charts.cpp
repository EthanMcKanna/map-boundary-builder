// Distinguish neighbouring districts from the slices of a circular chart.
// A round perimeter alone is common on real maps. A chart also has a flat
// radial colour profile and several abrupt changes along the circumference.
#include "regions.hpp"

namespace boundary {
namespace {
bool sectors(const RGB& rgb, Rect box) {
    double width = box.width(), height = box.height();
    if (std::min(width, height) < .91 * std::max(width, height))
        return false;
    double x0 = box.x0 + .5 * (width - 1), y0 = box.y0 + .5 * (height - 1);
    constexpr int samples = 96;
    int outside = 0, flat = 0;
    std::vector<Ink> colors;
    for (int k = 0; k < samples; ++k) {
        double angle = 6.283185307179586 * k / samples;
        double dx = .5 * width * std::cos(angle), dy = .5 * height * std::sin(angle);
        auto at = [&](double r) {
            int x = std::clamp(int(x0 + r * dx + .5), 0, rgb.w - 1);
            int y = std::clamp(int(y0 + r * dy + .5), 0, rgb.h - 1);
            return Ink(rgb.at(x, y));
        };
        Ink arc = at(.79);
        if (arc.chroma() < 18)
            continue;
        outside += at(1.09).chroma() < 30;
        if (arc.delta(at(.66)) > 13 || arc.delta(at(.91)) > 13)
            continue;
        ++flat;
        if (std::none_of(colors.begin(), colors.end(), [&](Ink c) { return arc.delta(c) < 19; }))
            colors.push_back(arc);
    }
    return flat >= .78 * samples && outside >= .72 * samples && colors.size() >= 3;
}

// Bars can touch through the drawn axis. Opening the colour field first
// reveals rectangles of near-equal width, ending at the same baseline.
bool repeated_bars(const RGB& rgb, const std::vector<Rect>& bars) {
    auto middle = [&](Rect b) { return Ink(rgb.at((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2)); };
    for (Rect a : bars) {
        int low = a.height(), high = low, count = 0;
        Ink paint = middle(a);
        for (Rect b : bars) {
            if (std::abs(a.y1 - b.y1) > std::max(2, rgb.h / 150) ||
                std::abs(a.width() - b.width()) > std::max(2, a.width() / 6) ||
                paint.delta(middle(b)) > 18)
                continue;
            low = std::min(low, b.height());
            high = std::max(high, b.height());
            ++count;
        }
        if (count >= 4 && high - low > std::max(rgb.h / 12, high / 5))
            return true;
    }
    return false;
}

// In a photograph an apparent contour is often the boundary of a
// gradient (sky, shadow or reflection). Test linear colour change over
// a quarter of the frame. Flat and stepped colours contribute no votes.
bool smooth_gradient(const Bytes& image) {
    RGB rgb(image);
    if (std::min(rgb.w, rgb.h) < 64)
        return false;
    std::array<Ink, 32 * 32> grid;
    for (int y = 0; y < 32; ++y)
        for (int x = 0; x < 32; ++x)
            grid[32 * y + x] = Ink(rgb.at((2 * x + 1) * rgb.w / 64, (2 * y + 1) * rgb.h / 64));
    for (int step : {1, 32}) {
        int votes = 0, strength = 0, red = 0, green = 0, blue = 0;
        for (int y = 0; y < 32; ++y)
            for (int x = 0; x < 24; ++x) {
                const Ink* p = grid.data() + (step == 1 ? y * 32 + x : x * 32 + y);
                Ink a = p[0], b = p[8 * step];
                int change = a.delta(b);
                if (change < 10)
                    continue;
                int error = 0;
                for (int j = 1; j < 4; ++j) {
                    auto channel = [&](int u, int v) { return ((4 - j) * u + j * v + 2) / 4; };
                    Ink expected(channel(a.r, b.r), channel(a.g, b.g), channel(a.b, b.b));
                    error += expected.delta(p[2 * j * step]);
                }
                // For shallow gradients require a proportionately
                // closer fit to avoid counting ordinary JPEG noise.
                if (error < 25 && 4 * error <= 7 * change) {
                    ++votes;
                    strength += change;
                    red += b.r - a.r;
                    green += b.g - a.g;
                    blue += b.b - a.b;
                }
            }
        // A street grid can produce many shallow ramps, alternating
        // in direction. A gradient has a consistent direction as well.
        int drift = std::max({std::abs(red), std::abs(green), std::abs(blue)});
        if (votes > 32 * 24 / 5 && drift > .35 * strength)
            return true;
    }
    return false;
}

bool chart_geometry(const Bytes& image) {
    RGB rgb(image);
    int w = rgb.w, h = rgb.h, n = w * h;
    if (n > 2000000)
        throw std::invalid_argument("Analysis image too large");
    py::gil_scoped_release release;
    // A dark dashboard is often blue-grey, a light one nearly
    // neutral. Include muted wedges while keeping the paper separate.
    int histogram[256] = {}, samples = 0;
    for (int i = 0; i < n; i += 53) {
        ++histogram[Ink(rgb.data + 3 * i).chroma()];
        ++samples;
    }
    int base = 0, rank = samples / 3;
    while (base < 32 && (rank -= histogram[base]) >= 0)
        ++base;
    int threshold = std::max(18, base + 6);
    Mask colored(n);
    for (int i = 0; i < n; ++i)
        colored[i] = Ink(rgb.data + 3 * i).chroma() >= threshold;
    int r = std::clamp(std::min(w, h) / 160, 1, 4);
    colored = vote(vote(colored, w, h, r, (2 * r + 1) * (2 * r + 1)), w, h, r, 1);
    Regions regions(colored, w, h);
    std::vector<Rect> bars;
    for (size_t i = 1; i < regions.parts.size(); ++i) {
        auto& part = regions.parts[i];
        if (part.edge)
            continue;
        if (part.area > .032 * n && part.area > .40 * part.box.area() && sectors(rgb, part.box))
            return true;
        if (part.area > .003 * n && part.area > .94 * part.box.area() && part.box.height() > h / 22)
            bars.push_back(part.box);
    }
    return bars.size() >= 4 && repeated_bars(rgb, bars);
}
} // namespace
void bind_charts(py::module_& m) {
    m.def("chart_geometry", &chart_geometry);
    m.def("smooth_gradient", &smooth_gradient);
}
} // namespace boundary
