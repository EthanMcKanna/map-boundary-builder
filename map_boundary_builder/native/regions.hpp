#pragma once

#include "pixels.hpp"

#include <limits>

namespace boundary {

struct Rect {
    int x0, y0, x1, y1; // half open, like image slices
    int width() const { return x1 - x0; }
    int height() const { return y1 - y0; }
    int area() const { return width() * height(); }
    bool contains(int x, int y) const { return x >= x0 && x < x1 && y >= y0 && y < y1; }
};

struct Region {
    Rect box;
    int area = 0;
    int edge = 0;
    int perimeter = 0;
    int first = 0;
};

// Flip the requested pixels when the change preserves local connectivity.
void move_border(Mask& mask, std::vector<int>& pending, int w, int h, int passes);

struct Regions {
    int w, h;
    std::vector<int> label;
    std::vector<Region> parts;
    Regions(const Mask& src, int w, int h, bool foreground = true, bool diagonal = false);
};

// Radius-independent separable neighbourhood operator. Threshold one
// is dilation, the full area erosion. Replicate the outside edge to keep
// a region that is clipped by the screen clipped all the way to its edge.
Mask vote(const Mask& src, int w, int h, int radius, int threshold);
Mask close_diagonal(Mask line, int w, int h, int radius);
inline Mask close_gaps(const Mask& src, int w, int h, int radius) {
    int d = 2 * radius + 1;
    return vote(vote(src, w, h, radius, 1), w, h, radius, d * d);
}
inline Mask smooth(const Mask& src, int w, int h, int radius, double fraction = .5) {
    int d = 2 * radius + 1;
    return vote(src, w, h, radius, std::max(1, int(std::ceil(fraction * d * d))));
}

struct Ink {
    int r, g, b;
    Ink() = default;
    Ink(int r, int g, int b) : r(r), g(g), b(b) {}
    explicit Ink(const Byte* p) : r(p[0]), g(p[1]), b(p[2]) {}
    int u() const { return r - g; }
    int v() const { return b - g; }
    int value() const { return (r + 2 * g + b + 2) >> 2; }
    int chroma() const { return std::max({r, g, b}) - std::min({r, g, b}); }
    int delta(Ink t) const {
        return std::max({std::abs(r - t.r), std::abs(g - t.g), std::abs(b - t.b)});
    }
};

struct Candidate {
    Mask mask;
    Region main;
    Ink color;
    float quality = 0;
    float density = 0;
    float evidence = 0;
    bool outline = false;
    bool bordered = false;
    bool pale = false;
    bool grouped = false;
    bool tiled = false;
};

} // namespace boundary
