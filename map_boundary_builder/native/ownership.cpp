#include "paint.hpp"

namespace boundary {
namespace {
// A tinted park in a neighbouring district may be much closer to this
// district's colour than to its own. For each disconnected patch ask
// which other layer actually surrounds it, and whether it has a core of
// the same paint. Count diagonal contacts as separate, as in vectorize.
void assign_patches(const Scene& s, std::vector<Candidate>& selected) {
    auto solid = [](const Candidate& c) {
        return !c.outline && !c.pale && !c.tiled && c.quality >= .77f && c.density > .70f;
    };
    if (std::count_if(selected.begin(), selected.end(), solid) < 2)
        return;
    for (auto& c : selected) {
        if (!solid(c) || c.bordered)
            continue;
        Regions parts(c.mask, s.w, s.h);
        if (parts.parts.size() <= 2 || parts.parts.size() > 128)
            continue;
        Mask remove(parts.parts.size());
        for (size_t k = 1; k < parts.parts.size(); ++k) {
            const auto& p = parts.parts[k];
            if (p.area >= .10 * c.main.area)
                continue;
            // Narrow strokes can leave small detached tips after text
            // removal. These weren't islands of the input layer.
            if (!c.grouped && p.area < std::max(36., .00035 * s.n)) {
                remove[k] = 1;
                continue;
            }
            if (!c.grouped || p.area > .009 * s.n)
                continue;
            auto b = p.box;
            int pad = std::max(3, s.shorter / 72);
            int core = 0, margin = 0, surrounded = 0;
            for (int y = std::max(0, b.y0 - pad); y < std::min(s.h, b.y1 + pad); ++y)
                for (int x = std::max(0, b.x0 - pad); x < std::min(s.w, b.x1 + pad); ++x) {
                    int i = y * s.w + x;
                    if (parts.label[i] == int(k)) {
                        core += Ink(s.rgb.data + 3 * i).delta(c.color) <= 5;
                        continue;
                    }
                    ++margin;
                    for (const auto& peer : selected) {
                        if (&peer != &c && solid(peer) && peer.mask[i]) {
                            ++surrounded;
                            break;
                        }
                    }
                }
            if (core < .22 * p.area && surrounded > .30 * margin)
                remove[k] = 1;
        }
        if (std::find(remove.begin(), remove.end(), 1) != remove.end()) {
            for (int i = 0; i < s.n; ++i)
                if (remove[parts.label[i]])
                    c.mask[i] = 0;
            c.grouped = std::count(remove.begin() + 1, remove.end(), 0) > 1;
        }
    }
}

// A nearby outline drawn in the same ink may have contributed a few
// detached arcs to a fill. Once both objects are known, give those arcs
// to the line. Don't cut a connected fill or an island inside its bounds.
void assign_arcs(const Scene& s, std::vector<Candidate>& selected) {
    for (auto& fill : selected) {
        if (!fill.grouped || fill.tiled || fill.outline)
            continue;
        for (const auto& peer : selected) {
            if (!peer.outline || !peer.pale || peer.density < .94f)
                continue;
            Regions parts(fill.mask, s.w, s.h, true, true);
            if (parts.parts.size() <= 2)
                break;
            auto outer = vote(peer.mask, s.w, s.h, 2, 1);
            auto inner = vote(peer.mask, s.w, s.h, 2, 25);
            std::vector<int> matches(parts.parts.size());
            for (int i = 0; i < s.n; ++i)
                if (fill.mask[i] && outer[i] && !inner[i] && !fill.main.box.contains(i % s.w, i / s.w))
                    ++matches[parts.label[i]];
            int kept = 0;
            Mask arc(parts.parts.size());
            for (size_t j = 1; j < parts.parts.size(); ++j) {
                auto area = parts.parts[j].area;
                arc[j] = area < .15 * peer.main.area && matches[j] > .85 * area;
                kept += !arc[j];
            }
            if (kept && kept + 1 < int(parts.parts.size())) {
                for (int i = 0; i < s.n; ++i)
                    if (arc[parts.label[i]])
                        fill.mask[i] = 0;
                fill.grouped = kept > 1;
            }
        }
    }
}

// Closing across a word can also seal the mouth of a short indentation.
// Reopen the gap only where the original pixels provide an uninterrupted
// path back to the exterior. Preserve any chain of the actual pigment.
void restore_notches(const Scene& s, Candidate& c) {
    if (c.outline || c.tiled || c.pale || c.bordered || c.quality < .77f || c.color.chroma() < 32)
        return;
    Regions paper(c.mask, s.w, s.h, false);
    if (paper.parts.size() <= 2 ||
        std::none_of(paper.parts.begin() + 1, paper.parts.end(),
                     [&](const Region& r) { return !r.edge && r.area < .002 * s.n; }))
        return;
    Mask gaps(s.n), outside(s.n);
    for (int i = 0; i < s.n; ++i) {
        int j = paper.label[i];
        if (!j)
            continue;
        const auto& part = paper.parts[j];
        if (part.edge)
            outside[i] = 1;
        else if (part.area < .002 * s.n)
            gaps[i] = 1;
    }
    int radius = std::clamp(s.shorter / 80, 3, 8);
    outside = vote(outside, s.w, s.h, radius, 1);
    gaps = vote(gaps, s.w, s.h, radius, 1);
    Mask exposed(s.n);
    for (int i = 0; i < s.n; ++i) {
        if (!c.mask[i] || !outside[i] || !gaps[i])
            continue;
        Ink px(s.rgb.data + 3 * i);
        if (px.delta(c.color) > std::clamp(c.color.chroma() / 3, 18, 38) &&
            (px.delta(s.background) < 56 || px.chroma() < .60 * c.color.chroma()))
            exposed[i] = 1;
    }
    // Withdraw only the exposed patch. An unsupported pixel on the
    // inside of a genuine opening is not sufficient evidence.
    // Measure each bridge separately. Opening one into the exterior
    // must not release unrelated pixels facing the same exterior.
    Regions bridges(exposed, s.w, s.h);
    Mask contacts(bridges.parts.size());
    for (int i = 0; i < s.n; ++i) {
        int k = bridges.label[i];
        if (!k)
            continue;
        auto adjacent = [&](int j) {
            if (int id = paper.label[j]) {
                const Region& r = paper.parts[id];
                if (r.edge)
                    contacts[k] |= 1;
                else if (r.area < .002 * s.n)
                    contacts[k] |= 2;
            }
        };
        if (i % s.w)
            adjacent(i - 1);
        if (i % s.w + 1 < s.w)
            adjacent(i + 1);
        if (i >= s.w)
            adjacent(i - s.w);
        if (i + s.w < s.n)
            adjacent(i + s.w);
    }
    if (std::find(contacts.begin(), contacts.end(), 3) == contacts.end())
        return;
    Mask proposed = c.mask;
    for (int i = 0; i < s.n; ++i)
        if (contacts[bridges.label[i]] == 3)
            proposed[i] = 0;
    // A notch in a single face may change its outline, but cannot
    // produce a detached island. A word on the perimeter can.
    if (!c.grouped && Regions(proposed, s.w, s.h).parts.size() > 2)
        return;
    c.mask = std::move(proposed);
}

// When a shared border runs along an irregular coastline it can enter
// the land more than once. Look for a separate piece of the smaller
// region with the same two neighbours, one on each side of its paint.
void trace_fragments(const Scene& s, Candidate& small, Candidate& large) {
    if (small.outline || large.outline || small.tiled || large.tiled || small.pale || large.pale ||
        small.bordered || large.bordered || small.main.area > .36 * large.main.area ||
        std::min(small.density, large.density) < .90 || std::min(small.quality, large.quality) < .80 ||
        small.color.delta(large.color) < 27 || small.color.chroma() < 38)
        return;
    int pad = std::max(3, s.shorter / 90);
    auto contact = vote(large.mask, s.w, s.h, pad, 1);
    int shared = 0;
    for (int i = 0; i < s.n; ++i)
        shared += small.mask[i] && contact[i] && !large.mask[i];
    if (shared < .10 * s.shorter * pad)
        return;
    int overlap = 0;
    Mask ink(s.n);
    for (int i = 0; i < s.n; ++i) {
        Ink c(s.rgb.data + 3 * i);
        int d = c.delta(small.color);
        ink[i] = d < c.delta(large.color) && d < c.delta(s.background);
        overlap += large.mask[i] & small.mask[i];
    }
    if (overlap > .18 * small.main.area)
        return;
    // The two traces measure opposite edges of an antialiased seam.
    // Award disputed pixels to the closer ink only within the seam.
    if (overlap > .045 * small.main.area) {
        for (int i = 0; i < s.n; ++i)
            if (small.mask[i] && large.mask[i]) {
                large.mask[i] = !ink[i];
                small.mask[i] = ink[i];
            }
    }
    Regions patches(ink, s.w, s.h);
    if (patches.parts.size() > 2048)
        return;
    // A tip attached through a diagonal is still part of the parent.
    Regions diagonal(ink, s.w, s.h, true, true);
    int tol = std::clamp(int(small.color.chroma() * .36), 14, 42);
    auto reach = vote(small.mask, s.w, s.h, std::max(1, s.shorter / 6), 1);
    Mask fragment(s.n);
    bool found = false;
    for (size_t id = 1; id < patches.parts.size(); ++id) {
        const auto& p = patches.parts[id];
        if (p.area < 12 || p.area > .16 * small.main.area || p.edge ||
            diagonal.parts[diagonal.label[p.first]].area > .16 * small.main.area)
            continue;
        auto b = p.box;
        if (std::min({b.x0, b.y0, s.w - b.x1, s.h - b.y1}) < pad || p.area < .18 * b.area())
            continue;
        int core = 0, total = 0, exposed = 0, adjacent = 0;
        bool distinct = false;
        bool near = false;
        for (int y = b.y0 - pad; y < b.y1 + pad; ++y)
            for (int x = b.x0 - pad; x < b.x1 + pad; ++x) {
                int i = y * s.w + x;
                Ink c(s.rgb.data + 3 * i);
                if (patches.label[i] == int(id)) {
                    int distance = c.delta(small.color);
                    core += distance < tol;
                    distinct |= 2 * distance < std::min(c.delta(large.color), c.delta(s.background));
                    near |= reach[i];
                } else {
                    ++total;
                    adjacent += large.mask[i];
                    exposed += !large.mask[i] && c.delta(s.background) < 42;
                }
            }
        // JPEG chroma can spread across almost the entire width of a
        // narrow tip. Allow a smaller core if its colour is substantially
        // closer to the small region than to either adjacent surface.
        bool tip = distinct && core >= 3 && core >= .16 * p.area && exposed >= .25 * total &&
                   adjacent >= .25 * total;
        if (!near || (core < .24 * p.area && !tip) || exposed < .17 * total || adjacent < .15 * total)
            continue;
        found = true;
        for (int y = b.y0; y < b.y1; ++y)
            for (int i = y * s.w + b.x0; i < y * s.w + b.x1; ++i)
                if (patches.label[i] == int(id))
                    fragment[i] = 1;
    }
    if (!found)
        return;
    auto around = vote(fragment, s.w, s.h, 1, 1);
    for (int i = 0; i < s.n; ++i)
        if (around[i]) {
            small.mask[i] = fragment[i];
            if (fragment[i])
                large.mask[i] = 0;
        }
    small.grouped = true;
}

} // namespace

void resolve_ownership(const Scene& s, std::vector<Candidate>& selected) {
    assign_arcs(s, selected);
    for (auto& c : selected)
        restore_notches(s, c);
    assign_patches(s, selected);
    if (selected.size() == 2 || (selected.size() > 2 && selected[2].quality < .74)) {
        trace_fragments(s, selected[1], selected[0]);
        trace_fragments(s, selected[0], selected[1]);
    }
}
} // namespace boundary
