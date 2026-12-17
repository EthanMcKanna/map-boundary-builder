#pragma once

#include "regions.hpp"

#include <optional>

namespace boundary {
std::optional<Candidate> trace_loop(const RGB& rgb, const Mask& ink, Ink color);
std::optional<Candidate> trace_freehand(const RGB& rgb);
} // namespace boundary
