// Discover pigments once, then classify pixels independently per layer.
#include "paint.hpp"

namespace boundary {
namespace {
struct Bin {
    int r = 0, g = 0, b = 0, total = 0, edge = 0;
    void add(Ink c, bool border) {
        r += c.r;
        g += c.g;
        b += c.b;
        ++total;
        edge += border;
    }
    Ink average() const {
        return {(r + total / 2) / total, (g + total / 2) / total, (b + total / 2) / total};
    }
};

int index(Ink c) {
    if (c.chroma() <= 5)
        return 32768 + (c.value() >> 1) * 2 + (c.chroma() >= 2);
    return (c.r >> 3) * 1024 + (c.g >> 3) * 32 + (c.b >> 3);
}

// Streets seen through the same translucent ink change luminance far more
// than chromaticity. Adjacent tints can pass the same angular colour test
// while having separate, very populated peaks in opponent coordinates.
int color_distance(Ink a, Ink b) {
    int u = a.u() - b.u(), v = a.v() - b.v(), t = a.value() - b.value();
    return 4 * (u * u + v * v) + t * t;
}

// Multiply blending can darken one overlay across an entire body of
// water without changing its RGB ratios. A separate zone needs evidence
// beyond that single change in brightness.
bool same_pigment(Ink a, Ink b) {
    int scale = b.r * b.r + b.g * b.g + b.b * b.b;
    int dot = a.r * b.r + a.g * b.g + a.b * b.b;
    if (!scale || dot < .66 * scale || dot > 1.5 * scale)
        return false;
    return (a.r * a.r + a.g * a.g + a.b * a.b) - double(dot) * dot / scale < 18;
}

// Opponent distance is squared. Neighbouring JPEG bins below the first
// limit represent a single observed mode. Beyond the second limit only
// a direct colour match can make two tints compete.
constexpr int same_mode = 475;
constexpr int near_mode = 42000;

std::vector<Ink> competing_colors(const Scene& s, const Paint& paint) {
    std::vector<Ink> result;
    if (s.palette.size() < 2 || paint.ink.chroma() < 28)
        return result;
    int own = std::numeric_limits<int>::max();
    for (const auto& m : s.palette) {
        int d = color_distance(paint.ink, m.color);
        own = std::min(own, d);
        if (d > same_mode && (d < near_mode || paint(m.color)))
            result.push_back(m.color);
    }
    for (Ink c : s.surfaces) {
        int d = color_distance(paint.ink, c);
        own = std::min(own, d);
        if (d > same_mode && paint(c))
            result.push_back(c);
    }
    if (own > same_mode && result.size() < 2)
        result.clear();
    return result;
}

// A road or a shadow can be a strong peak in the colour histogram. To
// separate two very similar inks, require the second colour to cover a
// neighbourhood, not just many isolated pixels along a network of lines.
bool wide_patches(const Scene& s, Ink color, Ink other, double fraction) {
    int r = std::max(5, s.shorter / 44);
    int samples = 0, interior = 0;
    for (int y = r; y < s.h - r; y += 3)
        for (int x = r; x < s.w - r; x += 3) {
            if (color.delta(Ink(s.rgb.at(x, y))) >= 8)
                continue;
            ++samples;
            int neighbours = 0;
            for (int dy : {-r, 0, r})
                for (int dx : {-r, 0, r}) {
                    if (!dx && !dy)
                        continue;
                    Ink c(s.rgb.at(x + dx, y + dy));
                    int d = c.delta(color);
                    neighbours += d < 13 && d < c.delta(other);
                }
            interior += neighbours >= 6;
        }
    return interior > fraction * samples;
}

void read_palette(Scene& scene, const std::vector<Bin>& peaks) {
    // Only broad, stable pigments confined to the map interior may
    // compete. Preserve the normal tolerance for noisy and shaded maps.
    Ink background = scene.background;
    if (background.chroma() >= 16 || scene.shorter <= 144)
        return;
    const int n = scene.n;
    auto& palette = scene.palette;
    auto& variations = scene.variations;
    std::vector<Ink> surfaces;
    auto repeated_shift = [&](Ink shade, Ink base) {
        int r = shade.r - base.r, g = shade.g - base.g, b = shade.b - base.b;
        if (std::max({r, g, b}) - std::min({r, g, b}) < 9 || shade.delta(base) < 12 ||
            shade.delta(base) >= 38 || shade.value() >= base.value() || std::max({r, g, b}) > 5)
            return false;
        for (auto& anchor : palette) {
            auto other = anchor.color;
            if (other.delta(base) < 40)
                continue;
            Ink expected(other.r + r, other.g + g, other.b + b);
            for (const Bin& m : peaks) {
                if (m.total >= .002 * n && m.edge < .2 * m.total && expected.delta(m.average()) <= 4)
                    return true;
            }
        }
        return false;
    };
    // Small visible pieces of water and parkland can explain the
    // larger area of those same surfaces seen beneath a translucent fill.
    constexpr int min_contrast = 45;
    for (const Bin& b : peaks) {
        if (b.total < .0015 * n)
            continue;
        Ink c = b.average();
        if (c.delta(background) < min_contrast && c.chroma() > 12)
            surfaces.push_back(c);
    }
    for (const Bin& b : peaks) {
        if (b.total < .012 * n || b.edge > .015 * b.total)
            continue;
        Ink c = b.average();
        if (c.chroma() < 28 || c.delta(background) < min_contrast)
            continue;
        auto alike = [&](const Mode& m) {
            Ink z = m.color;
            int chroma = std::max(std::abs(c.u() - z.u()), std::abs(c.v() - z.v()));
            // A busy grid or JPEG shadow can form a second peak without
            // a broad patch. Require less spatial support to keep a more
            // distinct or more frequent pigment separate.
            double fraction = chroma <= 8 && b.total < .45 * m.count ? .5 : .16;
            return c.delta(z) < 13 || color_distance(c, z) <= same_mode || chroma < 5 ||
                   same_pigment(c, z) ||
                   (c.delta(z) < 38 &&
                    (b.total < .19 * m.count || underlying(c, z, background, surfaces) ||
                     (b.total < .42 * m.count && repeated_shift(c, z)))) ||
                   (chroma <= 12 && b.total < .55 * m.count && !wide_patches(scene, c, z, fraction));
        };
        auto match = std::find_if(palette.begin(), palette.end(), alike);
        if (match == palette.end())
            palette.push_back({c, b.total, b.edge});
        else if (c.value() > match->color.value() && c.delta(match->color) >= 12 &&
                 underlying(match->color, c, background, surfaces, true) &&
                 repeated_shift(match->color, c))
            *match = {c, b.total, b.edge};
        if (palette.size() == 5)
            break;
    }
    bool compete = false;
    for (auto& m : palette)
        for (auto& t : palette)
            if (&m != &t && Paint(m.color, background)(t.color))
                compete = true;
    // Preserve distinct interior zones in the trial list even when
    // the coarser colour grouping would have merged their shades.
    if (compete)
        scene.modes = palette;
    if (palette.size() < 2)
        return;
    // Associate a secondary peak only with an observed pigment
    // whose colour shift is explained by a visible background.
    {
        for (const Bin& b : peaks) {
            if (b.total < .002 * n || b.edge > .20 * b.total)
                continue;
            Ink c = b.average();
            if (c.chroma() < 24 || std::any_of(palette.begin(), palette.end(), [&](auto& m) {
                    return color_distance(c, m.color) < 165;
                }))
                continue;
            const Mode* source = nullptr;
            int nearest = std::numeric_limits<int>::max();
            for (const auto& m : palette) {
                int d = c.delta(m.color);
                if (d < 9 || d > 38)
                    continue;
                if (!underlying(c, m.color, background, surfaces, true)) {
                    if (!repeated_shift(c, m.color))
                        continue;
                    d += 40;
                }
                if (d < nearest) {
                    nearest = d;
                    source = &m;
                }
            }
            if (source && std::none_of(variations.begin(), variations.end(),
                                       [&](auto& v) { return c.delta(v.second) < 6; }))
                variations.emplace_back(source->color, c);
            if (variations.size() >= 10)
                break;
        }
    }
    // A similarly coloured background feature can abut an actual
    // zone. It can veto membership, without becoming a new trial.
    for (auto c : surfaces) {
        if (c.chroma() < 16 || std::abs(c.value() - background.value()) > 28)
            continue;
        if (std::any_of(palette.begin(), palette.end(), [&](const auto& m) {
                return Paint(m.color, background)(c) && c.delta(m.color) > 12;
            })) {
            scene.surfaces.push_back(c);
        }
        if (scene.surfaces.size() + palette.size() >= 9)
            break;
    }
}

} // namespace

// The same ink transmits a fraction of the contrast between two
// underlying surfaces. If both surfaces are visible elsewhere on the
// map, that colour shift is not evidence for an additional zone.
bool underlying(Ink a, Ink b, Ink paper, const std::vector<Ink>& surfaces, bool directional) {
    int r = a.r - b.r, g = a.g - b.g, z = a.b - b.b;
    for (Ink c : surfaces) {
        int x = c.r - paper.r, y = c.g - paper.g, v = c.b - paper.b;
        int scale = x * x + y * y + v * v;
        int d = r * x + g * y + z * v;
        if (!scale || (directional && d <= 0) || std::abs(d) < .10 * scale || std::abs(d) > .92 * scale)
            continue;
        float residual = r * r + g * g + z * z - float(d) * d / scale;
        // A very transparent layer transmits almost the entire
        // background step. Require agreement to rounding precision
        // before treating such a slight tint as the same material.
        if (residual < (std::abs(d) > .85 * scale ? 4 : 25))
            return true;
    }
    return false;
}

// The regular palette includes peaks from under the overlay. For a
// proposed subdivision we need independent evidence that the same land
// cover is also present away from the paint.
std::vector<Ink> exposed_colors(const RGB& rgb, Ink paper, const float* inside) {
    std::vector<Bin> hist(32768);
    const int n = rgb.w * rgb.h;
    for (int i = 0; i < n; i += 3) {
        if (inside[i] >= -2.f)
            continue;
        Ink c(rgb.data + 3 * i);
        if (c.chroma() > 12 && c.delta(paper) < 45)
            hist[index(c)].add(c, false);
    }
    std::vector<Ink> surfaces;
    for (auto& bin : hist)
        if (bin.total >= .001 * n)
            surfaces.push_back(bin.average());
    return surfaces;
}

bool similar_ink(Ink a, Ink b) {
    if (a.delta(b) < 23 && a.value() >= 238 && b.value() >= 238 && a.chroma() + b.chroma() >= 2 &&
        std::abs(a.chroma() - b.chroma()) >= 2)
        return false;
    int delta = std::max(std::abs(a.u() - b.u()), std::abs(a.v() - b.v()));
    return (delta < 9 && std::abs(a.value() - b.value()) < 17) ||
           (delta < .28 * a.chroma() && a.delta(b) < 48);
}

Scene::Scene(RGB src) : rgb(src), w(src.w), h(src.h), shorter(std::min(w, h)), n(w * h) {
    std::vector<Bin> hist(32768 + 256);
    int edge_width = std::max(2, shorter / 20);
    int light = 0, dark = 0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            Ink c(src.at(x, y));
            bool edge = std::min({x, y, w - 1 - x, h - 1 - y}) < edge_width;
            hist[index(c)].add(c, edge);
            light += c.value() >= 249;
            dark += c.value() <= 30;
        }
    }
    std::vector<Bin> peaks;
    for (auto& b : hist)
        if (b.total >= std::max(4, int(n * .001)))
            peaks.push_back(b);
    if (peaks.empty()) {
        photo = true;
        background = Ink(src.data);
        return;
    }
    std::sort(peaks.begin(), peaks.end(),
              [](const Bin& a, const Bin& b) { return a.edge * 8 + a.total > b.edge * 8 + b.total; });
    background = peaks[0].average();
    // On sparse maps JPEG shading can spread the paper over many bins
    // while the saturated interior stays in one. Prefer a well represented
    // neutral margin over a pigment essentially absent from the border.
    if (background.chroma() > 48 && peaks[0].edge < .005 * peaks[0].total) {
        auto border = std::max_element(peaks.begin(), peaks.end(),
                                       [](const Bin& a, const Bin& b) { return a.edge < b.edge; });
        if (border->edge > .012 * n && border->average().chroma() < 18)
            background = border->average();
    }
    if (background.value() < 6) {
        for (const auto& bin : peaks)
            if (bin.average().value() > 18 && bin.total > .06 * n && bin.edge > .013 * n) {
                background = bin.average();
                break;
            }
    }
    paper = light > n * .17 && dark < n * .24;
    if (paper && background.value() > 216 && background.chroma() < 6)
        background = Ink(255, 255, 255);
    std::sort(peaks.begin(), peaks.end(),
              [](const Bin& a, const Bin& b) { return a.total - 3 * a.edge > b.total - 3 * b.edge; });
    read_palette(*this, peaks);
    int largest = 0;
    for (const auto& bin : peaks)
        largest = std::max(largest, bin.total);
    for (const auto& bin : peaks) {
        Ink c = bin.average();
        bool printed = paper && c.chroma() >= 2 && c.value() > 228 && c.value() < 254;
        if (bin.total < .002 * n || (!printed && bin.edge > .30 * bin.total) ||
            (similar_ink(c, background) && !printed))
            continue;
        if (!variations.empty() && std::any_of(variations.begin(), variations.end(),
                                               [&](auto& v) { return c.delta(v.second) < 6; }))
            continue;
        if (std::any_of(modes.begin(), modes.end(),
                        [&](const Mode& m) { return similar_ink(c, m.color); }))
            continue;
        modes.push_back({c, bin.total, bin.edge});
        if (modes.size() >= 9)
            break;
    }
    // Compression bleeds the shading into high-contrast pavement, creating
    // many near-white peaks at the expense of the separated paint cores.
    // Reserve distinct chromatic modes even when none is a dominant bin.
    auto clear = [&](Ink c) { return c.chroma() >= 34 && c.delta(background) >= 32; };
    auto same_hue = [](Ink z, Ink c) {
        int dot = z.u() * c.u() + z.v() * c.v();
        int cross = z.u() * c.v() - z.v() * c.u();
        return dot > 0 && std::abs(cross) < .52 * dot;
    };
    // Multiple brightness levels of one ink still occupy just one slot.
    std::array<Ink, 6> distinct;
    int count = 0;
    for (size_t i = 0; i < std::min(distinct.size(), modes.size()); ++i) {
        Ink c = modes[i].color;
        if (clear(c) && std::none_of(distinct.begin(), distinct.begin() + count,
                                     [&](Ink z) { return same_hue(z, c); }))
            distinct[count++] = c;
    }
    if (count < 3 || largest < .12 * n) {
        auto weight = [&](const Bin& b) {
            auto color = b.average();
            return (b.total - 3. * b.edge) * std::min(96, color.chroma()) *
                   std::min(96, color.delta(background));
        };
        std::stable_sort(peaks.begin(), peaks.end(),
                         [&](auto& a, auto& b) { return weight(a) > weight(b); });
        auto add_accent = [&](const Bin& b) {
            auto c = b.average();
            if (!clear(c) || b.total < .001 * n || b.edge > .14 * b.total)
                return;
            if (std::any_of(accents.begin(), accents.end(),
                            [&](const Mode& m) { return same_hue(m.color, c); }))
                return;
            accents.push_back({c, b.total, b.edge});
        };
        for (const auto& b : peaks) {
            add_accent(b);
            if (accents.size() >= 3)
                break;
        }
        // If the most common colours are all pale, a narrow grid of
        // shaded parcels can have its entire peak split over adjacent
        // JPEG bins. Reuse the histogram at half resolution. A coarse
        // peak must still pass the separate block layout checks.
        if (paper && !count && accents.size() < 3 && modes.size() >= 6) {
            std::vector<Bin> coarse(4096);
            for (int i = 0; i < 32768; ++i) {
                if (!hist[i].total)
                    continue;
                int red = i >> 11, green = (i >> 6) & 15, blue = (i >> 1) & 15;
                auto& b = coarse[256 * red + 16 * green + blue];
                b.r += hist[i].r;
                b.g += hist[i].g;
                b.b += hist[i].b;
                b.total += hist[i].total;
                b.edge += hist[i].edge;
            }
            std::erase_if(coarse, [&](const Bin& b) { return b.total < .003 * n; });
            std::stable_sort(coarse.begin(), coarse.end(),
                             [&](auto& a, auto& b) { return weight(a) > weight(b); });
            for (const auto& b : coarse) {
                add_accent(b);
                if (accents.size() >= 3)
                    break;
            }
        }
    }
    photo = largest < .045 * n && peaks.size() >= 75;
    if (paper && background.value() == 255) {
        int faint = 0;
        Bin representative{};
        for (const auto& b : peaks) {
            auto c = b.average();
            if (c.u() > 0 && c.r - c.b >= 2 && c.chroma() < 14 && c.value() > 236) {
                faint += b.total;
                if (b.total > representative.total)
                    representative = b;
            }
        }
        if (faint > .02 * n) {
            auto is_same = [](const Mode& mode) {
                Ink c = mode.color;
                return c.u() > 0 && c.r - c.b >= 2 && c.chroma() < 14;
            };
            std::erase_if(modes, is_same);
            modes.insert(modes.begin(), {representative.average(), faint, 0});
        }
    }
}

ColorMask classify(const Scene& s, const Paint& paint) {
    Mask raw(s.n);
    int total = 0;
    auto rivals = competing_colors(s, paint);
    std::vector<Ink> shifts;
    if (!s.variations.empty())
        for (auto& [base, shade] : s.variations) {
            int d = color_distance(base, paint.ink);
            if (d <= same_mode)
                shifts.push_back(shade);
            else if (d < near_mode)
                rivals.push_back(shade);
        }
    // Pay no per-pixel cost for colour competition in the common case.
    if (rivals.empty() && shifts.empty()) {
        for (int i = 0; i < s.n; ++i) {
            raw[i] = paint(Ink(s.rgb.data + 3 * i));
            total += raw[i];
        }
        return {std::move(raw), total, false};
    }
    for (int i = 0; i < s.n; ++i) {
        Ink c(s.rgb.data + 3 * i);
        bool matched = paint(c);
        if (!matched && (shifts.empty() || c.delta(paint.ink) >= 42))
            continue;
        int best = color_distance(c, paint.ink);
        for (Ink shift : shifts)
            best = std::min(best, color_distance(c, shift) + 24);
        if (!matched && best >= 210)
            continue;
        if (std::any_of(rivals.begin(), rivals.end(),
                        [&](Ink rival) { return color_distance(c, rival) < best; }))
            continue;
        raw[i] = 1;
        ++total;
    }
    return {std::move(raw), total, true};
}
} // namespace boundary
