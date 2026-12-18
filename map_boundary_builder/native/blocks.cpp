#include "paint.hpp"

namespace boundary {
namespace {
// A painted parcel and a piece of unpainted land give opposite evidence.
// The pavement between them gives neither. Estimate the visible fraction of
// a parcel from this map so the interpolation also works at different zooms.
template <class T> std::vector<int> local_sum(const std::vector<T>& src, int w, int h, int r) {
    std::vector<int> sum(w * h), col(w);
    for (int y = -r; y < r; ++y) {
        const T* row = src.data() + std::clamp(y, 0, h - 1) * w;
        for (int x = 0; x < w; ++x)
            col[x] += row[x];
    }
    for (int y = 0; y < h; ++y) {
        const T* add = src.data() + std::min(y + r, h - 1) * w;
        const T* drop = src.data() + std::max(y - r, 0) * w;
        for (int x = 0; x < w; ++x)
            col[x] += add[x];
        int window = 0;
        for (int x = -r; x <= r; ++x)
            window += col[std::clamp(x, 0, w - 1)];
        int* out = sum.data() + y * w;
        out[0] = window;
        for (int x = 1; x < w; ++x) {
            window += col[std::min(w - 1, x + r)] - col[std::max(0, x - 1 - r)];
            out[x] = window;
        }
        for (int x = 0; x < w; ++x)
            col[x] -= drop[x];
    }
    return sum;
}

Mask interpolate_blocks(const Scene& s, const Paint& paint, const Mask& raw, int span, Mask& color) {
    // Compression spreads paint across the edges of a block. Adjacent
    // tones can land in competing histogram bins in the first pass.
    int tol = std::clamp(paint.ink.delta(paint.paper) / 2, 13, 37);
    color = raw;
    for (int i = 0; i < s.n; ++i)
        color[i] |= Ink(s.rgb.data + 3 * i).delta(paint.ink) <= tol;
    int radius = std::max(std::clamp(s.shorter / 50, 4, 8), int(std::round(1.25 * span)));
    int window = (2 * radius + 1) * (2 * radius + 1);
    auto density = local_sum(color, s.w, s.h, radius);
    std::vector<int> histogram(window + 1);
    int count = 0;
    for (int i = 0; i < s.n; ++i) {
        if (color[i]) {
            ++histogram[density[i]];
            ++count;
        }
    }
    int typical = 0;
    for (int rank = 3 * count / 4; typical < window; ++typical)
        if ((rank -= histogram[typical]) < 0)
            break;
    if (typical < .15 * window)
        return {};
    // Learn the two common surfaces on the clear part of the map.
    // Both can be lighter or darker in night mode. The surface which
    // remains visible between the painted blocks is the pavement.
    std::array<int, 256> outside{}, inside{};
    int field = 0, road = 0;
    for (int i = 0; i < s.n; ++i) {
        if (color[i])
            continue;
        auto p = s.rgb.data + 3 * i;
        if (Ink(p).chroma() >= 28)
            continue;
        if (density[i] < .03 * typical) {
            ++outside[luma(p)];
            ++field;
        } else if (density[i] > .75 * typical) {
            ++inside[luma(p)];
            ++road;
        }
    }
    if (road < .006 * s.n || field < .04 * s.n)
        return {};
    auto percentile = [&](int rank) {
        int i = 0;
        while (i < 255 && (rank -= outside[i]) >= 0)
            ++i;
        return i;
    };
    int lo = percentile(.035 * field), hi = percentile(.965 * field);
    int split = (lo + hi) / 2;
    double low = 0, high = 0;
    for (int pass = 0; pass < 3; ++pass) {
        double weight[2]{}, sum[2]{};
        for (int i = lo; i <= hi; ++i) {
            weight[i > split] += outside[i];
            sum[i > split] += i * outside[i];
        }
        if (!weight[0] || !weight[1])
            return {};
        low = sum[0] / weight[0];
        high = sum[1] / weight[1];
        if (high - low < 7)
            return {};
        split = int(.5 * (low + high));
    }
    int dark_road = 0;
    for (int i = 0; i <= split; ++i) {
        dark_road += inside[i];
    }
    bool pale_land = 2 * dark_road > road;
    // Use only the part of the distribution closest to the bare
    // land mode. Compression and shading push road pixels towards
    // the midpoint, especially when the palette has very low contrast.
    split = int(pale_land ? .75 * high + .25 * low : .75 * low + .25 * high);
    int dark_area = 0;
    for (int i = 0; i <= split; ++i)
        dark_area += outside[i];
    int exposed = pale_land ? field - dark_area : dark_area;
    if (exposed < .10 * field)
        return {};
    Mask bare(s.n);
    for (int i = 0; i < s.n; ++i) {
        auto p = s.rgb.data + 3 * i;
        int level = luma(p);
        bare[i] = !color[i] && Ink(p).chroma() < 28 && level >= lo - 5 && level <= hi + 5 &&
                  ((level > split) == pale_land);
    }
    // Two separable windows give nearby observations more weight.
    // Normalize the two votes independently so broad streets cannot
    // eat into an exclusion or leave a line of artificial holes.
    int r = std::clamp(span, std::clamp(s.shorter / 38, 6, 10), 15), k = (r + 1) / 2;
    auto smooth_counts = [&](const Mask& x) {
        return local_sum(local_sum(x, s.w, s.h, r), s.w, s.h, k);
    };
    auto colored = smooth_counts(color);
    auto uncolored = smooth_counts(bare);
    double norm = 1. / ((2 * r + 1) * (2 * r + 1) * (2 * k + 1) * (2 * k + 1));
    double scale_ink = norm * window / typical, scale_base = norm * field / exposed;
    Mask result(s.n);
    for (int i = 0; i < s.n; ++i) {
        double ink = colored[i] * scale_ink, substrate = uncolored[i] * scale_base;
        double balance = s.shorter <= 384 ? .80 : 1.;
        result[i] = ink >= balance * std::max(.08 + .8 * substrate, substrate);
    }
    Regions gaps(result, s.w, s.h, false);
    if (gaps.parts.size() <= 2)
        return result;
    // An exclusion contains the cores of unpainted blocks. A road
    // intersection may be bare too, but the paint is still close by.
    int inset = std::max(s.shorter < 384 ? 1 : 2, int(std::round(.22 * span)));
    auto quiet = local_sum(bare, s.w, s.h, inset);
    int minimum = .82 * (2 * inset + 1) * (2 * inset + 1);
    std::vector<int> votes(gaps.parts.size());
    std::vector<int> land(gaps.parts.size());
    std::vector<int> nearest(gaps.parts.size(), std::numeric_limits<int>::max());
    for (int i = 0; i < s.n; ++i) {
        if (!result[i]) {
            int id = gaps.label[i];
            votes[id] += quiet[i] > minimum;
            land[id] += bare[i];
            nearest[id] = std::min(nearest[id], colored[i]);
        }
    }
    Mask fill(gaps.parts.size());
    for (size_t i = 1; i < gaps.parts.size(); ++i) {
        auto& g = gaps.parts[i];
        double ink = nearest[i] * scale_ink;
        bool interior = ink < .26 && votes[i] >= std::max(inset == 1 ? 4. : 14., .08 * g.area);
        // An exclusion smaller than a few blocks can straddle a junction.
        // Check its total bare surface, even when no full parcel fits.
        double cover = land[i] * double(field) / (double(exposed) * g.area);
        if (ink < .10 && g.area > 1.5 * span * span && cover > .4 && votes[i] >= 5)
            interior = true;
        // A thumbnail can have no complete parcel in a genuine cutout.
        // Look at total visible land relative to the surrounding map.
        if (inset == 1 && ink < .24 && cover > .70 && g.area > 3 * span * span)
            interior = true;
        fill[i] = !g.edge && (g.area < std::max(36., .8 * span * span) ||
                              (g.area < std::max(.004 * s.n, 7. * span * span) && !interior) ||
                              (inset == 1 && ink > .4 && g.area < .02 * s.n));
    }
    for (int i = 0; i < s.n; ++i)
        result[i] |= fill[gaps.label[i]];
    return result;
}

// A road runs through the shading. An exclusion contains unpainted
// blocks, which also appear outside the area. Learn these two colour
// distributions from the same map. Street width varies with zoom.
void classify_gaps(const Scene& s, const Mask& raw, Mask& envelope, int span) {
    Regions gaps(envelope, s.w, s.h, false);
    if (gaps.parts.size() < 3)
        return;
    auto bin = [](Ink c) {
        return (c.value() / 4) * 64 + (c.r >> 6) * 16 + (c.g >> 6) * 4 + (c.b >> 6);
    };
    struct Counts {
        int outside = 0, inside = 0;
    };
    std::array<Counts, 4096> bins{};
    Counts total;
    for (int i = 0; i < s.n; ++i)
        if (!raw[i]) {
            auto& b = bins[bin(Ink(s.rgb.data + 3 * i))];
            if (envelope[i]) {
                ++b.inside;
                ++total.inside;
            } else if (gaps.parts[gaps.label[i]].edge) {
                ++b.outside;
                ++total.outside;
            }
        }
    std::array<Byte, 4096> background{};
    for (int j = 0; j < int(bins.size()); ++j) {
        auto b = bins[j];
        background[j] =
            b.outside > 6 && b.outside * double(total.inside) > 3.5 * (b.inside + 1) * total.outside;
    }
    std::vector<int> votes(gaps.parts.size());
    for (int i = 0; i < s.n; ++i)
        if (!envelope[i] && !raw[i] && !gaps.parts[gaps.label[i]].edge) {
            votes[gaps.label[i]] += background[bin(Ink(s.rgb.data + 3 * i))];
        }
    int threshold = std::max(int(s.n * .001), std::min(int(s.n * .010), 30 * span * span));
    std::vector<Byte> fill(gaps.parts.size());
    for (size_t id = 1; id < fill.size(); ++id) {
        auto& g = gaps.parts[id];
        bool exclusion = g.area > std::max(3 * span * span, int(.0005 * s.n)) &&
                         votes[id] > std::max(18., .15 * g.area);
        fill[id] = !g.edge && g.area < threshold && !exclusion;
    }
    for (int i = 0; i < s.n; ++i)
        envelope[i] |= fill[gaps.label[i]];
}
} // namespace

// Some maps tint individual blocks but leave the streets between them
// untouched. Estimate a typical block from the connected cores of the
// tint. This has to be a property of the layer, not a single busy corner.
std::vector<Candidate> shaded_blocks(const Scene& s, const Paint& paint, const Mask& raw, int total) {
    const int tolerance = std::clamp(int(.30 * paint.ink.delta(paint.paper)), 9, 34);
    int breaks = 0;
    for (int i = 1; i < s.n; i += 3)
        breaks += raw[i] != raw[i - 1];
    if (breaks * 3 < .012 * total)
        return {};
    int strong = 0;
    Mask core(s.n);
    for (int i = 0; i < s.n; ++i) {
        core[i] = raw[i] && Ink(s.rgb.data + 3 * i).delta(paint.ink) <= tolerance;
        strong += core[i];
    }
    if (strong < .22 * total)
        return {};
    std::vector<int> sizes;
    int support = 0;
    {
        Regions tiles(core, s.w, s.h);
        for (const auto& p : tiles.parts) {
            if (p.area > .24 * strong)
                return {};
            if (p.area < std::clamp(s.shorter / 60, 2, 7) || p.area > .006 * s.n ||
                p.area < .4 * p.box.area() ||
                (s.shorter >= 300 && std::min(p.box.width(), p.box.height()) < 2))
                continue;
            support += p.area;
            sizes.push_back(p.area);
        }
    }
    if (sizes.size() < 44 || support < .38 * strong)
        return {};
    auto p = sizes.begin() + sizes.size() * 2 / 3;
    std::nth_element(sizes.begin(), p, sizes.end());
    // Roads and parks can split a continuous tint into dozens of
    // irregular pieces. Only bridge at block scale if a typical area
    // recurs across the map. A dense grid can span several scales.
    if (sizes.size() < 180) {
        auto repeated = std::count_if(sizes.begin(), sizes.end(),
                                      [&](int a) { return a > .5 * *p && a < 1.8 * *p; });
        if (repeated < .55 * sizes.size())
            return {};
    }
    int span = std::clamp(int(std::round(std::sqrt(*p))), 3, 38);
    if (s.photo && (support < .72 * strong || sizes.size() < 100))
        return {};
    Mask color;
    Mask envelope = interpolate_blocks(s, paint, raw, span, color);
    bool balanced = !envelope.empty();
    if (!balanced) {
        // Fragmented cores underestimate the grid spacing. Estimate
        // the mean width from the ink per tile, corrected by the
        // fraction of ink represented by those cores. Bound the
        // correction so larger openings survive.
        if (sizes.size() >= 500 && support < .62 * strong && span < 12) {
            double pitch = total / std::sqrt(double(support) * sizes.size());
            span = std::clamp(int(std::round(pitch)), span, std::min(12, 3 * span));
        }
        int gap = std::clamp((span * 4 + 4) / 5, 3, 16);
        envelope = close_gaps(smooth(raw, s.w, s.h, 1, .44), s.w, s.h, gap);
        envelope = smooth(envelope, s.w, s.h, std::max(2, span / 3));
        classify_gaps(s, raw, envelope, span);
    }
    Regions zones(envelope, s.w, s.h);
    std::vector<Candidate> found;
    for (int id = 1; id < int(zones.parts.size()); ++id) {
        auto& r = zones.parts[id];
        if (!plausible(r, s.shorter, std::max(int(.15 * total), int(.03 * s.n))))
            continue;
        float shape = shape_score(r, s.w, s.h);
        if (shape < .72f)
            continue;
        Mask mask(s.n);
        int backing = 0, cores = 0, near = 0, gap_light = 0;
        for (int i = 0; i < s.n; ++i)
            if (zones.label[i] == id) {
                mask[i] = 1;
                backing += raw[i];
                cores += core[i];
                near += color[i];
                if (!core[i])
                    gap_light += Ink(s.rgb.data + 3 * i).value();
            }
        float density = float(balanced ? near : backing) / r.area;
        // Secondary ink can classify the shadow of an adjacent zone.
        // The same pigment must have direct support in each component.
        if (cores < .17 * backing)
            continue;
        if (density < (balanced ? .17f : .25f) || backing < .15 * total)
            continue;
        // Dense paint with few block-sized cores is usually a continuous
        // tint interrupted by type. On a real block map the intervening
        // roads leave visible unshaded gaps, even on an irregular grid.
        // On a fine grid, JPEG chroma can spill across nearly every
        // street. The gaps still have a luminance closer to the paper
        // and hundreds of separate parcels remain visible.
        int gaps = r.area - cores;
        int separation = paint.sign * (gap_light - gaps * paint.ink.value());
        bool fine_grid = sizes.size() >= 500 && 3 * support > 2 * strong && separation < -9 * gaps;
        if ((density > .80f && 3 * support < 2 * strong) ||
            (density > .90f && 8 * support < 7 * strong && !fine_grid))
            continue;
        // With a continuous translucent wash even the streets carry the
        // tint. Between the solid cores their tone can go further away
        // from the paper, instead of returning towards the bare map.
        // Leave that surface to the fill tracer, which can see islands
        // smaller than a block or an unpainted gap under a label.
        if (density > .70f && cores > .40 * r.area && std::abs(paint.value) >= 12 &&
            separation > 9 * gaps)
            continue;
        float confidence = .58f * shape + .24f * std::min(1.f, (balanced ? 2.7f : 2.f) * density) +
                           .18f * std::min(1.f, paint.ink.chroma() / 60.f);
        found.push_back({std::move(mask), r, paint.ink, confidence, density, float(support) / strong,
                         false, false, false, false, true});
    }
    return found;
}

} // namespace boundary
