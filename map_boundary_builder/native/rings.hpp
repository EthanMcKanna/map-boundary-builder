#pragma once

#include <array>
#include <vector>

namespace boundary {
using Vertex = std::array<double, 2>;
using Ring = std::vector<Vertex>;

Ring simplify(const Ring& points, double tolerance);
} // namespace boundary
