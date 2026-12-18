#include "paint.hpp"

namespace boundary {

// Repair an interruption only if it contains foreign ink. Closing all
// breaks at the same radius would also join across genuine paper gaps.
void restore_interrupted(Mask& mask, const Scene& s, const Paint& paint, const Mask& raw, bool narrow) {
    int w = s.w, h = s.h;
    bool muted = paint.paper.value() < 232 && paint.paper.value() > 156 && paint.ink.chroma() < 85;
    int limit = std::clamp(int(s.shorter * (narrow ? .022 : muted ? .075 : .045)), 9, 52);
    auto obstacle = [&](int i) {
        if (raw[i])
            return false;
        Ink c(s.rgb.data + 3 * i);
        // Wide translucent areas already have colour support across
        // most streets. Bridge only a narrow, opaque stroke here. A
        // closed divider can still separate the faces in the rim pass.
        if (narrow)
            return c.chroma() < 48 && std::abs(c.value() - paint.paper.value()) > 100;
        if (paint.ink.u() > 0 && c.b - c.r > 15 && c.b >= 215 && c.chroma() < 62)
            return false;
        return c.delta(paint.paper) > 33 && (c.chroma() > 12 || c.delta(paint.paper) > 100);
    };
    auto scan = [&](int start, int step, int end) {
        int last = -limit, other = 0;
        for (int j = 0, i = start; j < end; ++j, i += step) {
            if (mask[i]) {
                int gap = j - last - 1;
                if (last >= 0 && gap > 0 && gap <= limit && other >= .39 * gap)
                    for (int k = last + 1; k < j; ++k)
                        mask[start + k * step] = 1;
                last = j;
                other = 0;
            } else if (j - last < limit)
                other += obstacle(i);
        }
    };
    for (int y = 0; y < h; ++y)
        scan(y * w, 1, w);
    for (int x = 0; x < w; ++x)
        scan(x, w, h);
    if (narrow)
        return;
    if (!muted) {
        if (paint.ink.u() > 0) {
            // Preserve water, but not hairlines that run across a zone.
            Mask water(s.n);
            for (int i = 0; i < s.n; ++i)
                if (!raw[i]) {
                    Ink c(s.rgb.data + 3 * i);
                    water[i] = c.b >= 218 && c.b - c.r > 19 && c.chroma() < 63;
                }
            int r = std::clamp(s.shorter / 90, 3, 9);
            auto broad = smooth(water, w, h, r, .74);
            Regions patches(water, w, h);
            Mask keep(patches.parts.size());
            for (int i = 0; i < s.n; ++i)
                if (broad[i])
                    keep[patches.label[i]] = 1;
            for (int i = 0; i < s.n; ++i)
                if (water[i] && keep[patches.label[i]])
                    mask[i] = 0;
        }
        if (paint.paper.value() < 246 || paint.ink.chroma() < 48)
            return;
    }
    Mask blockers(s.n);
    for (int i = 0; i < s.n; ++i) {
        auto c = Ink(s.rgb.data + 3 * i);
        blockers[i] =
            !raw[i] && (muted ? (c.chroma() > 20 && c.delta(paint.paper) > 25)
                              : (c.chroma() > 60 && c.value() < 178 && c.delta(paint.ink) > 94));
    }
    auto groups =
        Regions(close_gaps(blockers, w, h, muted ? 2 : std::clamp(s.shorter / 122, 2, 6)), w, h);
    auto neighbor = vote(mask, w, h, 3, 1);
    std::vector<int> contact(groups.parts.size());
    for (int i = 0; i < s.n; ++i)
        if (groups.label[i] && neighbor[i])
            ++contact[groups.label[i]];
    for (int i = 0; i < s.n; ++i)
        if (groups.label[i]) {
            auto& p = groups.parts[groups.label[i]];
            if (!p.edge &&
                (muted ? p.area >= s.n * .0005 && p.area < .035 * s.n
                       : p.area >= s.n * .00013 && p.area < .002 * s.n && p.area > .48 * p.box.area()) &&
                contact[groups.label[i]] > .63 * p.perimeter)
                mask[i] = 1;
        }
}

} // namespace boundary
