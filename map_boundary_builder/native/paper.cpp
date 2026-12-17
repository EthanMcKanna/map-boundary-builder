#include "paint.hpp"

namespace boundary {

// A gradient on white paper is often just two chroma levels away from
// neutral, weaker than JPEG fringes around letters. Only let coherent
// patches originate a region. Classify obstructions separately, so that
// gaps in a label can be crossed without painting actual background.
Mask wash_layer(const Scene& s, const Mask& raw) {
    int w = s.w, h = s.h;
    int r = std::clamp(int(std::round(s.shorter * .0155)), 4, 20);
    int narrow = std::clamp(int(std::round(s.shorter * .0025)), 1, 3);
    auto centers = smooth(raw, w, h, narrow, .87);
    auto body = close_diagonal(vote(centers, w, h, narrow, 1), w, h, r);
    Mask paper(s.n), label(s.n), route(s.n), water(s.n), road(s.n);
    for (int i = 0; i < s.n; ++i) {
        Ink c(s.rgb.data + 3 * i);
        paper[i] = std::min({c.r, c.g, c.b}) >= 252;
        label[i] = std::max({c.r, c.g, c.b}) < 130;
        water[i] = c.b >= 226 && c.b - c.r >= 9 && c.g - c.r >= 5 && c.b - c.r < 48;
        route[i] = c.chroma() > 61 && c.value() > 50;
        road[i] = c.chroma() < 14 && c.value() < 229;
    }
    auto page = smooth(paper, w, h, r, .78);
    auto channel = vote(smooth(water, w, h, 2, .62), w, h, 2, 1);
    for (int i = 0; i < s.n; ++i)
        page[i] |= channel[i];
    auto text = vote(label, w, h, 2 * r, 1);
    auto result = body;
    auto context = smooth(body, w, h, 4 * r, .52);
    auto join = [&](int start, int step, int count) {
        int last = -1, printed = 0, empty = 0, obscured = 0;
        for (int j = 0, i = start; j < count; ++j, i += step) {
            if (!body[i]) {
                printed += text[i];
                empty += page[i];
                obscured += road[i];
                continue;
            }
            int gap = j - last - 1;
            if (last >= 0 && gap > 0 && gap <= 10 * r && empty <= gap / 4 &&
                (gap <= 2 * r || printed > .6 * gap ||
                 (gap <= 6 * r && obscured > .45 * gap && context[i - (gap / 2) * step])))
                for (int k = last + 1; k < j; ++k) {
                    int p = start + step * k;
                    if (!page[p])
                        result[p] = 1;
                }
            last = j;
            printed = empty = obscured = 0;
        }
    };
    for (int j = 0; j < h; ++j)
        join(j * w, 1, w);
    for (int i = 0; i < w; ++i)
        join(i, w, h);
    auto neighbor = vote(result, w, h, r, 1);
    auto majority = smooth(result, w, h, 3 * r, .28);
    auto paint = vote(route, w, h, std::max(1, r / 2), 1);
    for (int i = 0; i < s.n; ++i)
        if (neighbor[i] && majority[i] && paint[i])
            result[i] = 1;
    result = close_gaps(result, w, h, 3);
    // Retain unprinted corridors without cutting across white type.
    auto opening = smooth(paper, w, h, std::max(2, r / 2), .56);
    auto keep = vote(opening, w, h, std::max(1, r / 4), 1);
    for (int i = 0; i < s.n; ++i)
        if (keep[i] && !raw[i] && !text[i] && !route[i])
            result[i] = 0;
    // Long cool channels are unpainted. Preserve them if their banks
    // extend beyond the current region, even under a label or a bridge.
    auto clear = vote(channel, w, h, 2, 1);
    for (int i = 0; i < s.n; ++i)
        if (clear[i] && !raw[i] && !route[i])
            result[i] = 0;
    // Closing a road where two corners meet can produce a hairline
    // bridge. Erode only those thin joins that have no supporting dye.
    int gap = std::max(2, r / 3);
    auto interior = smooth(result, w, h, gap, 1.);
    auto stable = vote(interior, w, h, gap, 1);
    for (int i = 0; i < s.n; ++i)
        if (!stable[i] && !raw[i] && !context[i] && !text[i])
            result[i] = 0;

    // On a blue, compact lake with paint on most banks, a label or a
    // crossing can obscure the remaining narrow strip. Leave channels
    // reaching the edge open, and never infer a bank from water alone.
    if (std::count(channel.begin(), channel.end(), 1) > .007 * s.n) {
        Regions lakes(channel, w, h);
        std::vector<int> near(lakes.parts.size()), almost(lakes.parts.size());
        auto bank = vote(result, w, h, r, 1);
        auto wide = vote(result, w, h, 3 * r, 1);
        for (int i = 0; i < s.n; ++i)
            if (auto id = lakes.label[i]) {
                near[id] += bank[i];
                almost[id] += wide[i];
            }
        Mask restore(s.n);
        bool found = false;
        for (size_t j = 1; j < lakes.parts.size(); ++j) {
            auto& lake = lakes.parts[j];
            auto box = lake.box;
            if (lake.edge || lake.area < .007 * s.n || lake.area < .60 * box.area() ||
                near[j] < .12 * lake.area || almost[j] < .39 * lake.area)
                continue;
            for (int y = box.y0; y < box.y1; ++y)
                for (int x = box.x0; x < box.x1; ++x)
                    if (lakes.label[y * w + x] == int(j))
                        restore[y * w + x] = 1;
            found = true;
        }
        if (found) {
            auto margin = vote(restore, w, h, std::max(5, r), 1);
            for (int i = 0; i < s.n; ++i)
                if (margin[i] && !clear[i])
                    result[i] = 1;
        }
    }
    return result;
}

} // namespace boundary
