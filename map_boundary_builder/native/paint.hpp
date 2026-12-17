#pragma once

#include "regions.hpp"
#include <optional>

namespace boundary {

struct Paint {
    Ink ink, paper;
    int u, v, value;
    float norm;
    bool gray, wash;
    int sign;
    Paint(Ink a, Ink b) : ink(a), paper(b) {
        u = a.u() - b.u();
        v = a.v() - b.v();
        value = a.value() - b.value();
        norm = float(u * u + v * v);
        gray = norm < 64 || (norm < 230 && value * value > 5 * norm);
        wash = a.value() > 196 && b.value() >= 247 && a.chroma() >= 2 &&
               (a.chroma() >= 5 || a.value() >= 236) && a.chroma() < 14 && value < 0 && value >= -50;
        sign = value >= 0 ? 1 : -1;
    }
    bool gradient() const { return wash && ink.u() > 0 && ink.r - ink.b >= 2; }
    bool operator()(Ink x) const {
        int a = x.u() - paper.u(), b = x.v() - paper.v(), t = x.value() - paper.value();
        int along = u * a + v * b;
        if (wash) {
            // A very light wash on a printed page can be just two levels
            // away from paper and darken smoothly towards its edge.
            if (gradient())
                return x.r >= 213 && x.g >= 202 && x.b >= 188 && x.g <= 251 && x.r - x.b >= 2 &&
                       x.r > x.g && x.g >= x.b - 1 && (x.r >= 235 || x.r - x.b >= 7) && x.r - x.b < 47;
            return x.value() > 198 && t <= -2 && along > 0 && x.chroma() >= 2 &&
                   std::abs(u * b - v * a) <= std::max(5.f, along * .98f) && x.chroma() < 48;
        }
        if (gray) {
            if (paper.value() > 249 && ink.value() > 215)
                return std::abs(x.value() - ink.value()) < std::min(13, std::max(6, -value * 2 / 3)) &&
                       x.chroma() < std::max(9, ink.chroma() + 6);
            int relative = sign * t;
            int d = std::abs(value);
            return relative * 2 >= d && relative <= std::max(2 * d, d + 23) &&
                   x.chroma() <= std::max(15, ink.chroma() + 8);
        }
        // Opponent coordinates cancel monochrome roads seen through a
        // translucent overlay. Keep lighting changes along the tint vector.
        if (paper.chroma() < 10 && ink.chroma() > 30 && x.chroma() < .48f * ink.chroma())
            return false;
        if (along < .46f * norm || along > 2.85f * norm)
            return false;
        if (std::abs(u * b - v * a) > std::max(.60f * along, .45f * norm))
            return false;
        if (ink.chroma() < 22 || norm < 420) {
            if (std::abs(t - value) > std::max(44, std::abs(value)))
                return false;
            if (std::abs(value) > 24 && t * sign < .30 * std::abs(value))
                return false;
        }
        return true;
    }
};

struct Mode {
    Ink color;
    int count, border;
};

struct Scene {
    RGB rgb;
    int w, h, shorter, n;
    std::vector<Mode> modes, accents, palette;
    std::vector<Ink> surfaces;
    std::vector<std::pair<Ink, Ink>> variations;
    Ink background;
    bool paper = false;
    bool photo = false;
    explicit Scene(RGB src);
};

struct ColorMask {
    Mask pixels;
    int count;
    bool contested;
};

bool similar_ink(Ink a, Ink b);
bool underlying(Ink a, Ink b, Ink paper, const std::vector<Ink>& surfaces, bool directional = false);
std::vector<Ink> exposed_colors(const RGB& rgb, Ink paper, const float* inside);
ColorMask classify(const Scene& scene, const Paint& paint);

float shape_score(Region region, int w, int h);
bool plausible(const Region& p, int short_side, int minimum);
std::vector<Candidate> shaded_blocks(const Scene& s, const Paint& paint, const Mask& raw, int total);
Mask wash_layer(const Scene& scene, const Mask& raw);
void restore_interrupted(Mask& mask, const Scene& scene, const Paint& paint, const Mask& raw,
                         bool narrow);
std::vector<Candidate> pigment_loops(const Scene& scene, const std::vector<Candidate>& fills);
std::optional<Candidate> isolated_ink(RGB grid, RGB src);
std::vector<Candidate> strokes(const Scene& scene);
void resolve_ownership(const Scene& s, std::vector<Candidate>& selected);
void complete_outline(Candidate& candidate, const Scene& scene, std::vector<Candidate>& divisions);

} // namespace boundary
