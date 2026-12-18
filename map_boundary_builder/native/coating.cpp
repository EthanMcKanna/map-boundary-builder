#include "regions.hpp"

#include <optional>
#include <pybind11/stl.h>

namespace boundary {
namespace {

// A translucent overlay is a change in the distribution of colours.
// Estimate both distributions away from the uncertain boundary. This
// learns the appearances of a street, park or river on each side of the
// line. Pixels of an unrecognised colour are missing observations.
using Pair = std::array<int, 6>;
constexpr int bins = 1 << 15;
inline int index(const Byte* c) {
    return ((c[0] >> 3) << 10) | ((c[1] >> 3) << 5) | (c[2] >> 3);
}
struct Sample {
    int r = 0, g = 0, b = 0, n = 0;
    void add(const Byte* c) {
        r += c[0];
        g += c[1];
        b += c[2];
        ++n;
    }
    Ink mean() const { return {(r + n / 2) / n, (g + n / 2) / n, (b + n / 2) / n}; }
};
struct Histogram {
    std::vector<Sample> samples = std::vector<Sample>(bins);
    int total = 0;
    void add(const Byte* c) {
        samples[index(c)].add(c);
        ++total;
    }
    const Sample& peak() const {
        return *std::max_element(samples.begin(), samples.end(),
                                 [](const Sample& a, const Sample& b) { return a.n < b.n; });
    }
};

std::optional<Pair> classify(const RGB& rgb, const Byte* survey, const Byte* edge, Byte* substrate,
                             Byte* overlay) {
    int size = rgb.w * rgb.h;
    Histogram hist[2];
    for (int i = 0; i < size; ++i)
        if (survey[i] < 2 && edge[i] < 49)
            hist[survey[i]].add(rgb.data + 3 * i);
    for (auto& h : hist)
        if (h.total < size * .025 || h.peak().n < h.total * .08)
            return {};
    Ink paper = hist[0].peak().mean(), paint = hist[1].peak().mean();
    Ink delta{paint.r - paper.r, paint.g - paper.g, paint.b - paper.b};
    if (delta.chroma() < 14)
        return {};
    // The initial proposal can include entire parks, or only the
    // portion of the overlay above a park. Use a second population
    // along the image margin to check ambiguous colour matches.
    int strip = std::max(1, std::min(rgb.w, rgb.h) / 12);
    int observed = 0;
    std::vector<int> margin(bins);
    for (int y = 0; y < rgb.h; ++y) {
        bool middle = y >= strip && y < rgb.h - strip;
        for (int x = 0; x < rgb.w; ++x) {
            if (middle && x == strip)
                x = rgb.w - strip;
            int i = y * rgb.w + x;
            if (edge[i] < 49) {
                ++margin[index(rgb.data + 3 * i)];
                ++observed;
            }
        }
    }
    // Project onto the chromatic change between the modes, orthogonal
    // to brightness. A neutral light or dark road cannot on its own
    // become strong evidence for the overlay.
    int sum = delta.r + delta.g + delta.b;
    double r = 3 * delta.r - sum, g = 3 * delta.g - sum, b = 3 * delta.b - sum;
    double norm = r * delta.r + g * delta.g + b * delta.b;
    Mask lut(bins);
    for (int i = 0; i < bins; ++i) {
        double bg = double(hist[0].samples[i].n) / hist[0].total;
        double fg = double(hist[1].samples[i].n) / hist[1].total;
        Ink color{8 * (i >> 10) + 4, 8 * ((i >> 5) & 31) + 4, 8 * (i & 31) + 4};
        int dp = color.delta(paper), df = color.delta(paint);
        if (std::min(dp, df) >= 55)
            continue;
        int x = color.r - paper.r, y = color.g - paper.g, z = color.b - paper.b;
        double q = (x * r + y * g + z * b) / norm;
        double dr = x - q * delta.r, dg = y - q * delta.g, db = z - q * delta.b;
        double residual = std::max({dr, dg, db}) - std::min({dr, dg, db});
        bool material =
            bg > std::max(.0005, 1.8 * fg) && dp < 55 && q < .82 && (color.chroma() >= 6 || dp < 11);
        // A highway can be more saturated than the tinted paper, in the
        // same direction. It is still a background sample when this
        // precise shade is common outside and distinct from the paint.
        if (delta.chroma() > 35 && q >= .82 && df > 12 && bg > std::max(.0005, 1.8 * fg))
            material = true;
        // A common exterior material (e.g. woodland) may have almost
        // the same hue and intensity as the tint. Respect measured
        // colour modes before interpolating between quantised bins.
        if (bg > .012 && margin[i] > observed * std::max(.04, .8 * fg)) {
            Ink peak = hist[0].samples[i].mean();
            if (peak.chroma() > 12 && peak.delta(paint) > 5)
                material = true;
        }
        bool tinted = fg > std::max(.0005, 4.2 * bg) && df < 55 && q > .22;
        // Include close neighbours of a peak split by quantisation.
        if (material || (dp < 10 && q < .35 && !tinted))
            lut[i] = 1;
        else if (tinted || (df < 10 && q > .65) || (q > .59 && q < 1.75 && residual < 12 && df < 23))
            lut[i] = 2;
    }
    for (int i = 0; i < size; ++i) {
        int v = edge[i] < 49 ? lut[index(rgb.data + 3 * i)] : 0;
        substrate[i] = v == 1;
        overlay[i] = v == 2;
    }
    return Pair{paper.r, paper.g, paper.b, paint.r, paint.g, paint.b};
}

py::object samples(const Bytes& image, const Bytes& survey, const Bytes& gradient) {
    RGB rgb(image);
    for (auto& src : {survey, gradient})
        if (src.ndim() != 2 || src.shape(0) != rgb.h || src.shape(1) != rgb.w ||
            rgb.h * rgb.w > 2000000)
            throw std::invalid_argument("Invalid coating grid");
    Bytes paper({rgb.h, rgb.w}), paint({rgb.h, rgb.w});
    std::optional<Pair> pair;
    {
        py::gil_scoped_release unlock;
        pair =
            classify(rgb, survey.data(), gradient.data(), paper.mutable_data(), paint.mutable_data());
    }
    if (!pair)
        return py::none();
    return py::make_tuple(paper, paint, *pair);
}

// A word may cover the centre of a small island, leaving just the top
// and bottom of its perimeter. The opaque stroke extends the same ray
// in colour space as the fill. Test that ray before rejecting letters
// by their intensity gradients.
Bytes pigment(const Bytes& image, Pair pair) {
    RGB rgb(image);
    if (rgb.w * rgb.h > 2000000 ||
        std::any_of(pair.begin(), pair.end(), [](int c) { return c < 0 || c > 255; }))
        throw std::invalid_argument("Invalid pigment sample");
    int v[3]{pair[3] - pair[0], pair[4] - pair[1], pair[5] - pair[2]};
    int high = int(std::max_element(v, v + 3) - v);
    int low = int(std::min_element(v, v + 3) - v);
    int other = 3 - high - low;
    if (v[high] - v[low] < 1)
        throw std::invalid_argument("No pigment contrast");
    Bytes out({rgb.h, rgb.w});
    {
        py::gil_scoped_release unlock;
        float gain = 1.f / (v[high] - v[low]);
        auto dst = out.mutable_data();
        for (int i = 0; i < rgb.w * rgb.h; ++i) {
            auto c = rgb.data + 3 * i;
            int peak = c[high] - pair[high], base = c[low] - pair[low];
            float first = float(peak - base);
            float q = first * gain;
            float residual = std::abs(c[other] - pair[other] - base - q * (v[other] - v[low]));
            bool match = q > .44f && residual < std::max(12.f, .27f * first) &&
                         std::abs(peak - q * v[high]) < std::max(21.f, .42f * first);
            bool strong = q > .74f && residual < std::max(9.f, .19f * first);
            dst[i] = match ? 1 + int(strong) : 0;
        }
    }
    return out;
}

// Do not promote a matching logo or distant legend swatch. A detached
// part needs either an anchor in the selected proposal or independent
// evidence inside a geographic exclusion (examined in the next pass).
Bytes focus(const Bytes& image, const Bytes& prior, const Bytes& mask, const Bytes& paper,
            const Bytes& paint, Pair colors) {
    RGB rgb(image);
    int n = rgb.w * rgb.h;
    for (const auto& array : {prior, mask, paper, paint})
        if (array.ndim() != 2 || array.shape(0) != rgb.h || array.shape(1) != rgb.w || n > 2000000)
            throw std::invalid_argument("Invalid coating grid");
    if (std::any_of(colors.begin(), colors.end(), [](int c) { return c < 0 || c > 255; }))
        throw std::invalid_argument("Invalid pigment sample");
    Bytes result({rgb.h, rgb.w});
    {
        py::gil_scoped_release unlock;
        Mask area(mask.data(), mask.data() + n);
        auto source = prior.data();
        auto surface = paper.data();
        Ink base(colors[0], colors[1], colors[2]);
        {
            Regions parts(area, rgb.w, rgb.h);
            if (parts.parts.size() > 2) {
                std::vector<int> overlap(parts.parts.size());
                for (int i = 0; i < n; ++i)
                    if (parts.label[i])
                        overlap[parts.label[i]] += source[i] != 0;
                Mask keep(parts.parts.size());
                Ink pigment(colors[3], colors[4], colors[5]);
                for (size_t k = 1; k < parts.parts.size(); ++k) {
                    auto& p = parts.parts[k];
                    keep[k] =
                        overlap[k] >= std::max({6., .18 * p.area, .00011 * n}) && p.area >= .00015 * n;
                    // An unrelated patch of terrain may nick the
                    // original selection, then detach after interpolation.
                    // Require some direct colour support when most of a
                    // small component was outside the selected footprint.
                    bool detached = p.area < .02 * n && overlap[k] < .50 * p.area;
                    if (keep[k] && (p.area < .001 * n || detached)) {
                        int confirmed = 0;
                        int tolerance = std::clamp(pigment.delta(base) / 5, 5, 12);
                        Rect box = p.box;
                        for (int y = box.y0; y < box.y1; ++y)
                            for (int i = y * rgb.w + box.x0; i < y * rgb.w + box.x1; ++i)
                                if (parts.label[i] == int(k))
                                    confirmed += Ink(rgb.data + 3 * i).delta(pigment) < tolerance;
                        keep[k] = confirmed >= (p.area < .001 * n ? .14 : .06) * p.area;
                    }
                }
                for (int i = 0; i < n; ++i)
                    area[i] = keep[parts.label[i]];
            }
        }
        Regions holes(area, rgb.w, rgb.h, false);
        auto dst = result.mutable_data();
        std::vector<int> quiet(holes.parts.size()), missing(holes.parts.size());
        for (int i = 0; i < n; ++i) {
            int k = holes.label[i];
            if (k && !holes.parts[k].edge) {
                missing[k] += !source[i];
                quiet[k] += surface[i] && base.delta(Ink(rgb.data + 3 * i)) < 12;
            }
        }
        Mask fill(holes.parts.size());
        for (size_t k = 1; k < holes.parts.size(); ++k) {
            auto& p = holes.parts[k];
            // A tiny sliver at a letter or street needs stronger
            // backing from the source, especially when the original
            // segmentation saw paint across the entire sliver.
            if (!p.edge && p.area < .0003 * n && quiet[k] < p.area * .5 && missing[k] < .8 * p.area)
                fill[k] = 1;
            else if (!p.edge && p.area < .006 * n && quiet[k] < p.area * .16 &&
                     (missing[k] < .18 * p.area || p.area < .00065 * n))
                fill[k] = 1;
        }
        for (int i = 0; i < n; ++i)
            dst[i] = area[i] | fill[holes.label[i]];

        // In dense road grids there may be no quiet patch large enough
        // to see the whole exclusion. When a substantial gap survives
        // in both masks and almost every observation in it is untinted,
        // prefer its directly observed edge over the interpolation.
        if (holes.parts.size() > 2 && Ink(colors[3], colors[4], colors[5]).delta(base) > 45) {
            Regions original(Mask(source, source + n), rgb.w, rgb.h, false);
            auto ink = paint.data();
            for (size_t k = 1; k < original.parts.size(); ++k) {
                auto& p = original.parts[k];
                auto b = p.box;
                if (p.edge || p.area < .002 * n || p.area < .46 * b.area() ||
                    std::min(b.width(), b.height()) < .10 * std::min(rgb.w, rgb.h))
                    continue;
                int bare = 0, colored = 0, overlap = 0;
                for (int y = b.y0; y < b.y1; ++y)
                    for (int i = y * rgb.w + b.x0; i < y * rgb.w + b.x1; ++i)
                        if (original.label[i] == int(k)) {
                            bare += surface[i] != 0;
                            colored += ink[i] != 0;
                            overlap += !dst[i] && !holes.parts[holes.label[i]].edge;
                        }
                if (overlap > .17 * p.area && overlap < .7 * p.area &&
                    bare > std::max(9. * colored, .025 * p.area))
                    for (int y = b.y0; y < b.y1; ++y)
                        for (int i = y * rgb.w + b.x0; i < y * rgb.w + b.x1; ++i)
                            if (original.label[i] == int(k))
                                dst[i] = 0;
            }
        }
    }
    return result;
}

using Tones = std::array<std::array<float, 3>, 2>;
std::optional<Tones> tones(const RGB& rgb, const Byte* mask) {
    Histogram hist[2];
    for (int y = 0; y < rgb.h; y += 2)
        for (int x = 0; x < rgb.w; x += 2)
            hist[mask[y * rgb.w + x] != 0].add(rgb.at(x, y));
    Tones pair{};
    for (int j = 0; j < 2; ++j) {
        const auto& a = hist[j].peak();
        if (hist[j].total < rgb.w * rgb.h * .012f || a.n < .034f * hist[j].total || !a.n)
            return {};
        pair[j] = {float(a.r) / a.n, float(a.g) / a.n, float(a.b) / a.n};
    }
    return pair;
}

std::optional<Tones> surface_colors(const Bytes& image, const Bytes& prior) {
    RGB rgb(image);
    if (prior.ndim() != 2 || prior.shape(0) != rgb.h || prior.shape(1) != rgb.w ||
        rgb.h * rgb.w > 768 * 768)
        throw std::invalid_argument("Invalid surface grid");
    const Byte* mask = prior.data();
    py::gil_scoped_release unlock;
    return tones(rgb, mask);
}

// At low resolution individual parcels can blend into the intervening
// pavement. A grid still has short brightness transitions throughout
// the frame, even where there is no paint. Skip the reader on flat maps.
bool parcel_texture(const Bytes& image) {
    RGB rgb(image);
    int w = rgb.w, h = rgb.h, side = std::min(w, h);
    if (side < 120 || side > 384 || std::max(w, h) > std::min(768, 3 * side))
        return false;
    py::gil_scoped_release unlock;
    int weak = 0, strong = 0;
    std::array<int, 16> tiles{};
    std::vector<int> above(w);
    for (int x = 0; x < w; ++x)
        above[x] = Ink(rgb.at(x, 0)).value();
    for (int y = 1; y < h; ++y) {
        int left = Ink(rgb.at(0, y)).value();
        int row = 4 * (4 * y / h);
        for (int x = 1; x < w; ++x) {
            int value = Ink(rgb.at(x, y)).value();
            int change = std::max(std::abs(value - left), std::abs(value - above[x]));
            above[x] = left = value;
            if (change > 4) {
                ++tiles[row + 4 * x / w];
                ++weak;
                strong += change > 8;
            }
        }
    }
    int n = (w - 1) * (h - 1);
    return strong > .15 * n && weak > .25 * n &&
           (weak > .35 * n || *std::min_element(tiles.begin(), tiles.end()) > .14 * n / 16);
}

// A translucent wash over two materials preserves the difference between
// those materials up to a common attenuation. A pair of unrelated coloured
// regions has no reason to repeat that difference outside the selection.
bool shared_tint(const Bytes& image, const Bytes& hull, const std::optional<Bytes>& peer,
                 bool enclosed) {
    RGB rgb(image);
    int n = rgb.w * rgb.h;
    auto valid = [&](const Bytes& a) {
        return a.ndim() == 2 && a.shape(0) == rgb.h && a.shape(1) == rgb.w;
    };
    if (!valid(hull) || (peer && !valid(*peer)) || (enclosed && !peer) || n > 768 * 768)
        throw std::invalid_argument("Invalid tint survey");
    const auto* mask = hull.data();
    const auto* region = peer ? peer->data() : nullptr;
    py::gil_scoped_release unlock;
    auto pair = tones(rgb, mask);
    if (!pair)
        return false;
    auto color = [&](int k) {
        auto& a = (*pair)[k];
        return Ink(int(a[0] + .5), int(a[1] + .5), int(a[2] + .5));
    };
    Ink paper = color(0), paint = color(1);
    if (paint.delta(paper) < 22)
        return false;

    Histogram remaining;
    int inner = 0;
    for (int i = 0; i < n; ++i)
        if (mask[i]) {
            ++inner;
            auto q = rgb.data + 3 * i;
            if ((enclosed && region[i]) || (!enclosed && Ink(q).delta(paint) > 10))
                remaining.add(q);
        }
    auto& mode = remaining.peak();
    if (!mode.n || mode.n < .012 * inner)
        return false;
    Ink other = mode.mean();
    if (other.delta(paint) < (region ? 12 : 15) || other.delta(paint) > 48)
        return false;
    if (enclosed && (other.delta(paper) < 17 || other.chroma() < 14))
        return false;
    // The original colour difference will be at least as large as
    // the one under the wash. Quantisation may split a peak over bins.
    auto exposed = [&](double gain) {
        return Ink(paper.r + int(std::round(gain * (other.r - paint.r))),
                   paper.g + int(std::round(gain * (other.g - paint.g))),
                   paper.b + int(std::round(gain * (other.b - paint.b))));
    };
    Ink bare[] = {exposed(1), exposed(1.25), exposed(1.6)};
    int match[3]{}, on_peer[3]{}, total = 0, inside = 0, outside = 0;
    int covered = 0, bare_votes = 0;
    for (int i = 0; i < n; ++i) {
        Ink c(rgb.data + 3 * i);
        if (mask[i]) {
            inside += c.delta(other) <= 8;
            if (enclosed && region[i]) {
                ++total;
                covered += c.delta(other) <= 10;
                bare_votes += c.delta(paper) <= 8;
            }
        } else {
            outside += c.delta(other) <= 8;
            bool selected = !enclosed && region && region[i];
            total += selected;
            for (int j = 0; j < 3; ++j) {
                if (c.delta(bare[j]) > 8)
                    continue;
                ++match[j];
                on_peer[j] += selected;
            }
        }
    }
    if (outside >= .012 * (n - inner))
        return false;
    if (enclosed)
        return covered > .45 * total && bare_votes < .035 * total &&
               std::max({match[0], match[1], match[2]}) > .02 * (n - inner);
    if (inside <= .055 * inner)
        return false;
    // Discard an alternative only if this very surface also recurs
    // independently of both candidates, e.g. a park crossing the rim.
    for (int j = 0; j < 3; ++j)
        if (match[j] > .02 * (n - inner) &&
            (!region || (on_peer[j] > .35 * total && match[j] - on_peer[j] > .015 * (n - inner))))
            return true;
    return false;
}

// Compute the conditioning features in a single pass over the full image.
// Quantized modes make a street or label crossing a face an outlier. Use
// colour differences orthogonal to luminance to measure the amount of ink.
py::object detail_input(const Bytes& image, const Bytes& prior) {
    RGB rgb(image);
    int w = rgb.w, h = rgb.h;
    if (prior.ndim() != 2 || prior.shape(0) != h || prior.shape(1) != w || h * w > 384 * 768)
        throw std::invalid_argument("Invalid detail grid");
    const Byte* mask = prior.data();
    float bg[3] = {}, delta[3] = {}, direction[3];
    auto prepare = [&]() {
        py::gil_scoped_release unlock;
        auto pair = tones(rgb, mask);
        if (!pair)
            return false;
        for (int k = 0; k < 3; ++k) {
            bg[k] = (*pair)[0][k];
            delta[k] = (*pair)[1][k] - bg[k];
        }
        auto spread = [](const float* a) {
            return std::max({a[0], a[1], a[2]}) - std::min({a[0], a[1], a[2]});
        };
        if (spread(bg) > 42 || spread(delta) < 16)
            return false;
        float mean = (delta[0] + delta[1] + delta[2]) / 3.f;
        float norm = 0;
        for (int k = 0; k < 3; ++k) {
            direction[k] = delta[k] - mean;
            norm += direction[k] * direction[k];
        }
        for (auto& q : direction)
            q /= std::max(50.f, norm);
        return true;
    };
    if (!prepare())
        return py::none();
    int stride = (w + 15) & ~15, rows = (h + 15) & ~15;
    int n = rows * stride;
    Floats output({1, 8, rows, stride});
    {
        py::gil_scoped_release unlock;
        float* data = output.mutable_data();
        std::vector<int> sum((w + 1) * (h + 1));
        for (int y = 0; y < h; ++y) {
            int* at = sum.data() + (w + 1) * y;
            int total = 0;
            for (int x = 0; x < w; ++x) {
                total += mask[y * w + x] != 0;
                at[w + 2 + x] = at[x + 1] + total;
            }
        }
        for (int y = 0; y < h; ++y) {
            int top = std::max(0, y - 6), bottom = std::min(h, y + 7);
            int* a = sum.data() + top * (w + 1);
            int* b = sum.data() + bottom * (w + 1);
            for (int x = 0; x < w; ++x) {
                int i = y * stride + x;
                const Byte* px = rgb.at(x, y);
                float r = px[0] - bg[0], g = px[1] - bg[1], blue = px[2] - bg[2];
                float ink = r * direction[0] + g * direction[1] + blue * direction[2];
                r -= ink * delta[0];
                g -= ink * delta[1];
                blue -= ink * delta[2];
                data[i] = (px[0] + px[1] + px[2] - 384) / 300.f;
                data[n + i] = std::clamp((px[0] - px[1]) / 65.f, -2.f, 2.f);
                data[2 * n + i] = std::clamp((px[2] - px[1]) / 65.f, -2.f, 2.f);
                data[3 * n + i] = std::clamp(ink - .5f, -2.f, 2.f);
                data[4 * n + i] = std::clamp((r + g + blue) / 126.f, -2.f, 2.f);
                data[5 * n + i] = std::min((std::abs(r) + std::abs(g) + std::abs(blue)) / 96.f, 2.f);
                data[6 * n + i] = mask[y * w + x] ? .5f : -.5f;
                int lo = std::max(0, x - 6), hi = std::min(w, x + 7);
                int included = b[hi] - b[lo] - a[hi] + a[lo];
                data[7 * n + i] = float(included) / ((bottom - top) * (hi - lo)) - .5f;
            }
        }
        for (int j = 0; j < 8; ++j) {
            float* plane = data + j * n;
            if (stride != w)
                for (int y = 0; y < h; ++y) {
                    float* row = plane + y * stride;
                    std::fill(row + w, row + stride, row[w - 1]);
                }
            for (int y = h; y < rows; ++y)
                std::copy_n(plane + (h - 1) * stride, stride, plane + y * stride);
        }
    }
    return output;
}

// Constrain the refinement to a region that was already found. In
// particular, a weak response over a letter must not turn into a new
// component merely because one pixel crossed the classification threshold.
py::object detail_mask(const Bytes& prior, const Floats& scores, const Floats& features,
                       const py::object& interior) {
    if (prior.ndim() != 2 || scores.ndim() != 2 || features.ndim() != 4)
        throw std::invalid_argument("Invalid detail planes");
    check_size(prior.shape(1), prior.shape(0));
    int w = prior.shape(1), h = prior.shape(0), size = w * h;
    if (size > 384 * 768 || scores.shape(0) < h || scores.shape(0) > h + 15 || scores.shape(1) < w ||
        scores.shape(1) > w + 15 || features.shape(0) != 1 || features.shape(1) != 8 ||
        features.shape(2) != scores.shape(0) || features.shape(3) != scores.shape(1))
        throw std::invalid_argument("Invalid detail dimensions");
    Floats nested;
    if (!interior.is_none()) {
        nested = interior.cast<Floats>();
        if (nested.ndim() != 2 || nested.shape(0) != scores.shape(0) ||
            nested.shape(1) != scores.shape(1))
            throw std::invalid_argument("Invalid interior dimensions");
    }
    const float* inside = interior.is_none() ? nullptr : nested.data();
    Bytes output({h, w});
    bool reliable;
    {
        py::gil_scoped_release unlock;
        int stride = scores.shape(1);
        const Byte* src = prior.data();
        const float* pred = scores.data();
        const float* axis = features.data(0, 3);
        const float* residual = features.data(0, 5);
        Mask mask(size);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                float value = pred[y * stride + x];
                if (!std::isfinite(value) || (inside && !std::isfinite(inside[y * stride + x])))
                    throw std::invalid_argument("Invalid detail logits");
                mask[y * w + x] = value > 0;
            }
        for (bool fg : {true, false}) {
            Regions group(mask, w, h, fg);
            if (group.parts.size() <= 2)
                continue;
            std::vector<float> peak(group.parts.size()), coating(group.parts.size());
            std::vector<int> outer(group.parts.size());
            std::vector<int> prior_votes(group.parts.size());
            std::vector<int> material(group.parts.size()), visible(group.parts.size());
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    int i = y * w + x;
                    int k = group.label[i];
                    if (!k || group.parts[k].area >= (fg ? .02 : .009) * size)
                        continue;
                    prior_votes[k] += (src[i] != 0) == fg;
                    int at = y * stride + x;
                    peak[k] = std::max(peak[k], std::abs(pred[at]));
                    float q = axis[at] + .5f;
                    coating[k] += q;
                    if (inside && inside[at] < -1)
                        ++outer[k];
                    material[k] += std::abs(q - float(fg)) < .24f && residual[at] < .55f;
                    visible[k] += fg ? q > .43f : q < .35f;
                }
            Mask discard(group.parts.size());
            for (size_t k = 1; k < group.parts.size(); ++k) {
                const Region& part = group.parts[k];
                if (part.area >= (fg ? .02 : .009) * size || (!fg && part.edge))
                    continue;
                bool matched = prior_votes[k] >= .4 * part.area;
                bool backing = material[k] >= .08 * part.area;
                // White rings and the centre of a pin can resemble an
                // exclusion. A cutout should expose some unpainted map.
                bool clear = visible[k] >= .18 * part.area;
                bool keep =
                    peak[k] >= (fg ? 2.4f : 3.5f) || (matched && peak[k] >= (fg ? 1.f : 1.5f) && clear);
                // Small patches of sky or parkland can mimic the overlay.
                // Demand stronger material evidence outside an exclusion,
                // where an embedded island cannot explain the extra patch.
                if (fg && outer[k] > .86 * part.area) {
                    if (!matched || !backing || coating[k] < .72 * part.area)
                        keep = keep && peak[k] >= 5.3f;
                    if (!backing && coating[k] < .65 * part.area)
                        keep = false;
                }
                // A park inside the cutout can be a convincing island
                // by shape. If it was absent from the colour trace and
                // its pixels still show no tint, require a clear margin.
                // Tiny islands can fit entirely under a word or its halo.
                if (fg && part.area > 200 && !prior_votes[k] && !backing && !clear && peak[k] < 4.5f)
                    keep = false;
                if (!fg && !matched) {
                    if (!backing && peak[k] < 5.8f)
                        keep = false;
                    if (backing && visible[k] > .52 * part.area && peak[k] > 2.f &&
                        coating[k] > -.06f * part.area)
                        keep = true;
                    // A sliver of bright plate beside a pin can vote
                    // for paper locally. Check the entire proposed gap.
                    if ((coating[k] > .62 * part.area && peak[k] < 5.8f) ||
                        (part.area < .003 * size && peak[k] < 3.5f))
                        keep = false;
                }
                discard[k] = part.area < std::max(9., .00027 * size) || !keep;
            }
            for (int i = 0; i < size; ++i)
                if (discard[group.label[i]])
                    mask[i] = !fg;
        }
        int intersection = 0, combined = 0;
        for (int i = 0; i < size; ++i) {
            intersection += mask[i] && src[i];
            combined += mask[i] || src[i];
        }
        reliable = intersection >= .76 * combined && intersection >= .032 * size;
        if (reliable)
            std::copy(mask.begin(), mask.end(), output.mutable_data());
    }
    if (!reliable)
        return py::none();
    return output;
}

} // namespace
void bind_coating(py::module_& m) {
    m.def("parcel_texture", &parcel_texture);
    m.def("surface_colors", &surface_colors);
    m.def("shared_tint", &shared_tint, py::arg("image"), py::arg("hull"), py::arg("peer") = py::none(),
          py::arg("enclosed") = false);
    m.def("detail_input", &detail_input);
    m.def("detail_mask", &detail_mask, py::arg("prior"), py::arg("scores"), py::arg("features"),
          py::arg("interior") = py::none());
    m.def("coating_samples", &samples);
    m.def("focus", &focus);
    m.def("pigment", &pigment);
}
} // namespace boundary
