#include "fit.hpp"
#include "pixels.hpp"
#include <numeric>
#include <pybind11/stl.h>
#include <unordered_map>

namespace boundary {
namespace {
// A name may refer to a point, or to an entire street. For the latter
// only the displacement normal to the street constrains the camera.
struct Primitive {
    Point a, b;
    double inverse;
    Point closest(Point p) const {
        auto d = b - a;
        return a + std::clamp(((p - a) * std::conj(d)).real() * inverse, 0., 1.) * d;
    }
};

struct Feature {
    Point pixel;
    int token, box;
    bool road;
    double weight;
    std::vector<Primitive> pieces;
};

struct Observation {
    int index;
    Point target;
    double error;
    double vote;
};

struct Model {
    Camera view;
    double support = 0;
    std::vector<Observation> inliers;
};

struct Bin {
    int last = -1;
    double weight = 0;
    int count = 0;
    void add(int token, double strength) {
        if (last == token)
            return;
        last = token;
        ++count;
        weight += strength;
    }
};

// Vote for map centres in a coarse scale space. Work in regional coordinates
// and count each name only once even when a road has hundreds of vertices.
std::vector<Camera> proposals(const std::vector<Feature>& groups) {
    std::unordered_map<uint64_t, Bin> bins;
    bins.reserve(1024);
    std::vector<Camera> candidates;
    for (double scale = 1200.; scale < 65000.; scale *= 1.21) {
        double cell = .115 * scale;
        bins.clear();
        for (auto& group : groups) {
            for (auto& piece : group.pieces) {
                Point a = (piece.a - scale * group.pixel) / cell;
                Point delta = (piece.b - piece.a) / cell;
                int count = std::clamp(int(std::ceil(std::abs(delta))), 1, 10);
                for (int i = 0; i < count; ++i) {
                    auto p = a + delta * ((i + .5) / count);
                    int x = int(std::floor(p.real())), y = int(std::floor(p.imag()));
                    for (int j = 0; j < 2; ++j)
                        for (int k = 0; k < 2; ++k) {
                            uint64_t id = uint64_t(uint32_t(x + j)) << 32 | uint32_t(y + k);
                            bins[id].add(group.token, group.weight);
                        }
                }
            }
        }
        std::vector<std::pair<double, uint64_t>> order;
        for (auto [id, b] : bins)
            if (b.count >= 4)
                order.emplace_back(b.weight, id);
        auto size = std::min<size_t>(order.size(), 5);
        std::partial_sort(order.begin(), order.begin() + size, order.end(), std::greater<>());
        for (size_t i = 0; i < size; ++i) {
            auto id = order[i].second;
            candidates.push_back({{scale, 0}, Point(int32_t(id >> 32), int32_t(id)) * cell});
        }
    }
    return candidates;
}

Model associate_lines(const std::vector<Feature>& groups, Camera view, double radius) {
    Model result;
    result.view = view;
    std::vector<Observation> votes;
    for (int i = 0; i < int(groups.size()); ++i) {
        auto& f = groups[i];
        Point pos = view.project(f.pixel);
        Point foot{};
        double limit = std::norm(view.gain) * radius * radius;
        double best = limit;
        for (auto& s : f.pieces) {
            Point p = s.closest(pos);
            double error = std::norm(p - pos);
            if (error < best) {
                best = error;
                foot = p;
            }
        }
        if (best < limit)
            votes.push_back(
                {i, foot, std::sqrt(best) / std::abs(view.gain), f.weight / (1. + 1.8 * best / limit)});
    }
    std::sort(votes.begin(), votes.end(), [](auto& a, auto& b) { return a.vote > b.vote; });
    for (auto& hit : votes) {
        auto& f = groups[hit.index];
        bool duplicate = false;
        for (auto& old : result.inliers) {
            auto& o = groups[old.index];
            if (f.token == o.token || f.box == o.box || std::norm(f.pixel - o.pixel) < .0009 ||
                std::norm(old.target - hit.target) < .0004 * std::norm(view.gain)) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            result.support += hit.vote;
            result.inliers.push_back(hit);
        }
    }
    return result;
}

Model fit_lines(const std::vector<Feature>& groups, Camera c) {
    for (int j = 0; j < 8; ++j) {
        auto model = associate_lines(groups, c, std::max(.052, .128 - .016 * j));
        if (model.inliers.size() < 4)
            return {};
        Point u{}, v{};
        double sum = 0;
        for (auto& row : model.inliers) {
            u += row.vote * groups[row.index].pixel;
            v += row.vote * row.target;
            sum += row.vote;
        }
        u /= sum;
        v /= sum;
        Point cov{};
        double xx = 0;
        for (auto& row : model.inliers) {
            Point delta = groups[row.index].pixel - u;
            cov += row.vote * std::conj(delta) * (row.target - v);
            xx += row.vote * std::norm(delta);
        }
        if (xx < .018)
            return {};
        // North-up is a weak prior for a schematic street grid. In
        // particular do not let a nearly parallel set rotate freely.
        c.gain = {cov.real() / xx, cov.imag() / (xx + .075 * sum)};
        if (c.gain.real() < 700 || c.gain.real() > 80000 || std::abs(std::arg(c.gain)) > .205)
            return {};
        c.offset = v - c.gain * u;
    }
    return associate_lines(groups, c, .065);
}

using Matrix = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Inlier = std::tuple<int, double, double, double>;
using Result = std::tuple<double, double, double, double, double, std::vector<Inlier>>;

std::vector<Result> diagram(const Matrix& features, const Matrix& segments) {
    auto data = features.unchecked<2>(), edges = segments.unchecked<2>();
    if (data.shape(1) != 8 || edges.shape(1) != 4 || data.shape(0) > 96 || edges.shape(0) > 10000)
        throw std::invalid_argument("Invalid road feature matrix");
    py::gil_scoped_release release;
    std::vector<Feature> groups;
    int used = 0;
    for (int i = 0; i < data.shape(0); ++i) {
        auto row = &data(i, 0);
        for (int col = 0; col < 8; ++col)
            if (!std::isfinite(row[col]) || std::abs(row[col]) > 100000)
                throw std::invalid_argument("Invalid road observation");
        int first = int(row[6]), count = int(row[7]);
        if (first < 0 || count < 1 || first + count > edges.shape(0) || row[2] < 0 || row[5] <= 0 ||
            row[5] > 5 || std::abs(row[0]) > 5 || std::abs(row[1]) > 5 || (used += count) > 16000)
            throw std::invalid_argument("Invalid road span");
        Feature f{{row[0], row[1]}, int(row[2]), int(row[3]), bool(row[4]), row[5], {}};
        f.pieces.reserve(count);
        for (int j = first; j < first + count; ++j) {
            auto r = &edges(j, 0);
            for (int k = 0; k < 4; ++k)
                if (!std::isfinite(r[k]) || std::abs(r[k]) > 21000000)
                    throw std::invalid_argument("Invalid street coordinate");
            Point a{r[0], r[1]}, b{r[2], r[3]};
            double d = std::norm(b - a);
            f.pieces.push_back({a, b, d > 1e-8 ? 1 / d : 0.});
        }
        groups.push_back(std::move(f));
    }
    if (groups.size() < 4)
        return {};
    std::vector<Model> best;
    for (auto& c : proposals(groups)) {
        auto model = fit_lines(groups, c);
        if (model.inliers.size() < 4)
            continue;
        auto same = std::find_if(best.begin(), best.end(), [&](auto& b) {
            auto s = std::abs(model.view.gain);
            return std::abs(model.view.gain - b.view.gain) < .19 * s &&
                   std::abs(model.view.offset - b.view.offset) < .145 * s;
        });
        if (same == best.end())
            best.push_back(std::move(model));
        else if (same->support < model.support)
            *same = std::move(model);
    }
    std::sort(best.begin(), best.end(), [](auto& a, auto& b) { return a.support > b.support; });
    if (best.size() > 4)
        best.resize(4);
    std::vector<Result> results;
    for (auto& m : best) {
        std::vector<Inlier> ids;
        for (auto& p : m.inliers)
            ids.emplace_back(p.index, p.target.real(), p.target.imag(), p.error);
        auto [g, o] = m.view;
        results.emplace_back(g.real(), g.imag(), o.real(), o.imag(), m.support, std::move(ids));
    }
    return results;
}
} // namespace
void bind_diagram(py::module_& m) {
    m.def("diagram", &diagram);
}
} // namespace boundary
