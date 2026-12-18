#pragma once

#include <complex>
#include <optional>
#include <vector>

namespace boundary {

using Point = std::complex<double>;

struct Match {
    Point pixel, world; // north positive in both frames
    int label, name;    // mutually exclusive OCR box and canonical name
    double weight;
};

struct Camera {
    Point gain, offset; // world = gain * pixel + offset
    Point project(Point p) const { return gain * p + offset; }
};

struct Solution {
    Camera camera;
    double score = 0;
    double median = 0, p90 = 0, omission = 0, minor = 0, major = 0, uncertainty = 0;
    double amplification = 0;
    std::vector<int> support;
};

// A datum can have many matches. Fit the associations and camera jointly,
// exposing distinct competitors to the caller instead of choosing a city first.
std::vector<Solution> estimate(const std::vector<Match>& matches, int w, int h, double radius,
                               double min_scale, double max_scale, double max_angle);
std::optional<Camera> regress(const std::vector<Match>& matches, const std::vector<int>& support,
                              int omit = -1, const Camera* prior = nullptr, double radius = 0);

} // namespace boundary
