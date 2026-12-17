#include "paint.hpp"

namespace boundary {
namespace {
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
        bool exclusion = g.area > span * span && votes[id] > std::max(18., .15 * g.area);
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
    if (breaks * 3 < .025 * total)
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
            if (p.area < 7 || p.area > .006 * s.n || p.area < .4 * p.box.area() ||
                std::min(p.box.width(), p.box.height()) < 2)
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
    int gap = std::clamp((span * 4 + 4) / 5, 3, 16);
    auto envelope = close_gaps(smooth(raw, s.w, s.h, 1, .44), s.w, s.h, gap);
    envelope = smooth(envelope, s.w, s.h, std::max(2, span / 3));
    classify_gaps(s, raw, envelope, span);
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
        int backing = 0;
        for (int i = 0; i < s.n; ++i)
            if (zones.label[i] == id) {
                mask[i] = 1;
                backing += raw[i];
            }
        float density = float(backing) / r.area;
        if (density < .25f || backing < .15 * total)
            continue;
        // Dense paint with few block-sized cores is usually a continuous
        // tint interrupted by type. On a real block map the intervening
        // roads leave visible unshaded gaps, even on an irregular grid.
        if (density > .80f && 3 * support < 2 * strong)
            continue;
        float confidence = .58f * shape + .24f * std::min(1.f, 2 * density) +
                           .18f * std::min(1.f, paint.ink.chroma() / 60.f);
        found.push_back({std::move(mask), r, paint.ink, confidence, density, float(support) / strong,
                         false, false, false, false, true});
    }
    return found;
}

} // namespace boundary
