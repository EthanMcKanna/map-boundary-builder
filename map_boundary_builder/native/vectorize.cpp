#include "pixels.hpp"
#include "rings.hpp"

#include <pybind11/stl.h>

#include <numeric>
#include <optional>

namespace boundary {
namespace {

double distance2(Vertex p, Vertex a, Vertex b) {
    double x = b[0] - a[0], y = b[1] - a[1];
    double u = p[0] - a[0], v = p[1] - a[1];
    double sq = x * x + y * y;
    if (sq > 0) {
        double alpha = std::clamp((x * u + y * v) / sq, 0., 1.);
        u -= alpha * x;
        v -= alpha * y;
    }
    return u * u + v * v;
}

} // namespace

static Ring simplify_line(const Ring& points, double tolerance, bool closed) {
    // Iterative Ramer-Douglas-Peucker, with a per-ring error bound.
    // The first split spans the ring so small exclusions cannot collapse.
    int end = int(points.size()) - 1;
    if (end < (closed ? 5 : 2) || tolerance <= 0)
        return points;
    double max_distance = 0;
    int split = 0;
    for (int i = 1; i < end; ++i) {
        double d = distance2(points[i], points.front(), points.front());
        if (d > max_distance) {
            max_distance = d;
            split = i;
        }
    }
    if (!split)
        return points;
    double limit = std::min(tolerance * tolerance, max_distance * .0009);
    std::vector<std::pair<int, int>> stack;
    if (closed)
        stack = {{0, split}, {split, end}};
    else
        stack = {{0, end}};
    Mask keep(points.size());
    keep[0] = keep[end] = 1;
    if (closed)
        keep[split] = 1;
    size_t remaining = 256 * points.size();
    while (!stack.empty()) {
        auto [start, stop] = stack.back();
        stack.pop_back();
        if (size_t(stop - start) > remaining)
            return points;
        remaining -= stop - start;
        int next = 0;
        double maximum = limit;
        for (int i = start + 1; i < stop; ++i) {
            double d = distance2(points[i], points[start], points[stop]);
            if (d > maximum) {
                maximum = d;
                next = i;
            }
        }
        if (next) {
            keep[next] = 1;
            stack.emplace_back(start, next);
            stack.emplace_back(next, stop);
        }
    }
    Ring out;
    for (int i = 0; i <= end; ++i)
        if (keep[i])
            out.push_back(points[i]);
    return !closed || out.size() >= 4 ? out : points;
}

Ring simplify(const Ring& points, double tolerance) {
    return simplify_line(points, tolerance, true);
}

namespace {
// A ring can start in the middle of another face's straight segment.
// Split both walks at every junction, then orient each arc canonically
// so ties in the simplifier are resolved identically on either side.
struct Partition {
    const Byte* labels;
    int w, h;

    bool junction(int x, int y) const {
        if (!labels)
            return false;
        auto at = [&](int u, int v) {
            return unsigned(u) < unsigned(w) && unsigned(v) < unsigned(h) ? labels[v * w + u] : 0;
        };
        int a = at(x - 1, y - 1), b = at(x, y - 1), c = at(x, y), d = at(x - 1, y);
        return (a != b) + (b != c) + (c != d) + (d != a) > 2;
    }

    Ring trace(const Ring& ring, double tolerance) const {
        if (!labels || tolerance <= 0)
            return simplify(ring, tolerance);
        int n = int(ring.size()) - 1;
        std::vector<int> nodes;
        for (int i = 0; i < n; ++i)
            if (junction(int(ring[i][0] + .5), int(ring[i][1] + .5)))
                nodes.push_back(i);
        if (nodes.empty())
            nodes.push_back(int(std::min_element(ring.begin(), ring.end() - 1) - ring.begin()));
        nodes.push_back(n + nodes.front());
        Ring result;
        for (size_t j = 1; j < nodes.size(); ++j) {
            Ring arc;
            for (int i = nodes[j - 1]; i <= nodes[j]; ++i)
                arc.push_back(ring[i % n]);
            bool loop = arc.front() == arc.back();
            bool flip = loop ? arc[1] > arc[arc.size() - 2] : arc.front() > arc.back();
            if (flip)
                std::reverse(arc.begin(), arc.end());
            auto reduced = simplify_line(arc, tolerance, loop);
            if (flip)
                std::reverse(reduced.begin(), reduced.end());
            result.insert(result.end(), reduced.begin(), reduced.end() - 1);
        }
        result.push_back(result.front());
        return result.size() >= 4 ? result : ring;
    }
};

struct Loop {
    Ring vertices;
    double area;
};

bool contains(const Ring& polygon, Vertex p) {
    bool inside = false;
    for (size_t i = 1; i < polygon.size(); ++i) {
        auto a = polygon[i - 1], b = polygon[i];
        if ((a[1] > p[1]) != (b[1] > p[1]) &&
            p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
            inside = !inside;
    }
    return inside;
}

std::vector<std::vector<Ring>> contours(const Bytes& bitmap, double tolerance,
                                        const std::optional<Bytes>& labels) {
    if (bitmap.ndim() != 2 || !std::isfinite(tolerance) || tolerance < 0)
        throw std::invalid_argument("Expected a binary mask and nonnegative tolerance");
    check_size(bitmap.shape(1), bitmap.shape(0));
    int w = int(bitmap.shape(1)), h = int(bitmap.shape(0));
    if (labels && (labels->ndim() != 2 || labels->shape(0) != h || labels->shape(1) != w))
        throw std::invalid_argument("Expected a label for every pixel");
    Partition partition{labels ? labels->data() : nullptr, w, h};
    auto mask = bitmap.data();
    py::gil_scoped_release release;
    Mask visited(w * h);
    std::vector<Loop> shells, holes;
    auto filled = [&](int x, int y) {
        return unsigned(x) < unsigned(w) && unsigned(y) < unsigned(h) && mask[y * w + x];
    };
    // Walk the pixel *edges*, including the half-pixel at the outer frame.
    // Directed edges with ink on the right keep holes and islands distinct
    // at diagonal contacts. Interior runs never allocate any vertices.
    const int dx[]{1, 0, -1, 0}, dy[]{0, 1, 0, -1};
    const int ix[]{0, -1, -1, 0}, iy[]{0, 0, -1, -1};
    auto edge = [&](int x, int y, int d) {
        int other = (d + 3) & 3;
        return filled(x + ix[d], y + iy[d]) && !filled(x + ix[other], y + iy[other]);
    };
    size_t budget = 2000000;
    auto walk = [&](int x, int y, int d) {
        Ring ring;
        double area = 0;
        int before = -1;
        for (;;) {
            auto& seen = visited[(y + iy[d]) * w + x + ix[d]];
            if (seen & (1 << d))
                break;
            seen |= 1 << d;
            if (before != d || partition.junction(x, y))
                ring.push_back({x - .5, y - .5});
            area += double(x) * dy[d];
            x += dx[d];
            y += dy[d];
            before = d;
            if (edge(x, y, (d + 1) & 3))
                d = (d + 1) & 3;
            else if (!edge(x, y, d))
                d = (d + 3) & 3;
            if (!budget--)
                throw std::invalid_argument("Boundary is too complex");
        }
        if (ring.size() < 3 || std::abs(area) < 4)
            return;
        if (before == d && !partition.junction(x, y))
            ring.erase(ring.begin());
        ring.push_back(ring.front());
        (area > 0 ? shells : holes).push_back({std::move(ring), area});
    };
    for (int i = 0; i < w * h; ++i) {
        if (!mask[i])
            continue;
        if ((i < w || !mask[i - w]) && !(visited[i] & 1))
            walk(i % w, i / w, 0);
        if ((i >= w * (h - 1) || !mask[i + w]) && !(visited[i] & 4))
            walk(i % w + 1, i / w + 1, 2);
    }
    if (shells.size() + holes.size() > 4096)
        throw std::invalid_argument("Too many rings");
    std::stable_sort(shells.begin(), shells.end(),
                     [](const Loop& a, const Loop& b) { return a.area > b.area; });
    std::vector<std::vector<Ring>> partitions;
    for (const auto& shell : shells)
        partitions.push_back({partition.trace(shell.vertices, tolerance)});
    for (const auto& hole : holes) {
        // The enclosing shell with least area owns this hole. Test before
        // simplification so a concave inset does not migrate to an island.
        for (size_t j = shells.size(); j > 0; --j) {
            if (shells[j - 1].area > -hole.area &&
                contains(shells[j - 1].vertices, hole.vertices.front())) {
                partitions[j - 1].push_back(partition.trace(hole.vertices, tolerance));
                break;
            }
        }
    }
    return partitions;
}
} // namespace

void bind_vectors(py::module_& m) {
    m.def("contours", &contours, py::arg("bitmap"), py::arg("tolerance"),
          py::arg("labels") = py::none());
}
} // namespace boundary
