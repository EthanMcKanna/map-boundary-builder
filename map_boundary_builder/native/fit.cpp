#include "fit.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace boundary {

std::optional<Camera> regress(const std::vector<Match>& rows, const std::vector<int>& support, int omit,
                              const Camera* prior, double radius) {
    if (support.size() < 2)
        return {};
    double sum = 0, xx = 0;
    Point x{}, y{}, xy{};
    // Center the large Mercator coordinates before accumulating products.
    Point anchor = rows[support.front()].world;
    double scale2 = prior ? std::norm(prior->gain) * radius * radius * .25 : 0;
    for (int i : support) {
        if (i == omit)
            continue;
        const auto& m = rows[i];
        double weight = m.weight;
        if (prior)
            weight /= 1 + std::norm(prior->project(m.pixel) - m.world) / scale2;
        sum += weight;
        x += weight * m.pixel;
        y += weight * (m.world - anchor);
        xx += weight * std::norm(m.pixel);
        xy += weight * std::conj(m.pixel) * (m.world - anchor);
    }
    if (sum <= 0)
        return {};
    xx -= std::norm(x) / sum;
    if (xx <= 1e-7)
        return {};
    Point gain = (xy - std::conj(x) * y / sum) / xx;
    return Camera{gain, anchor + (y - gain * x) / sum};
}

namespace {
struct Hypothesis {
    Camera camera;
    double strength;
};

bool allowed(Camera c, double lo, double hi, double angle) {
    double scale = std::abs(c.gain);
    return scale >= lo && scale <= hi && std::abs(std::arg(c.gain)) <= angle;
}

double disagreement(Camera a, Camera b, int w, int h) {
    double d = 0;
    for (int x : {0, w})
        for (int y : {0, -h}) {
            Point p(x, y);
            d = std::max(d, std::abs(a.project(p) - b.project(p)));
        }
    return d / std::min(std::abs(a.gain), std::abs(b.gain));
}

// Each name votes at most once for a pose regardless of the number of
// branches in a chain, spellings in the OCR lattice, or sampled street points.
double associate(const std::vector<Match>& rows, Camera c, double radius, std::vector<int>& ids,
                 std::vector<std::pair<double, int>>& votes) {
    votes.clear();
    ids.clear();
    double limit = std::norm(c.gain) * radius * radius;
    for (int i = 0; i < int(rows.size()); ++i) {
        const auto& m = rows[i];
        double d = std::norm(c.project(m.pixel) - m.world);
        if (d < limit)
            votes.emplace_back(m.weight / (1 + 1.8 * d / limit), i);
    }
    std::sort(votes.rbegin(), votes.rend());
    double score = 0;
    double gap = .28 * radius * .28 * radius;
    for (auto [vote, i] : votes) {
        const auto& m = rows[i];
        bool duplicate = false;
        for (int j : ids) {
            const auto& n = rows[j];
            if (m.label == n.label || m.name == n.name || std::norm(m.pixel - n.pixel) < gap ||
                std::norm(m.world - n.world) < gap * std::norm(c.gain)) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            score += vote;
            ids.push_back(i);
        }
    }
    return score;
}

void diagnose(Solution& s, const std::vector<Match>& rows, int w, int h) {
    Point center{};
    std::vector<double> errors;
    auto& ids = s.support;
    double scale = std::abs(s.camera.gain);
    for (int i : ids) {
        const auto& m = rows[i];
        center += m.pixel;
        errors.push_back(std::abs(m.world - s.camera.project(m.pixel)) / scale);
        auto check = regress(rows, ids, i);
        s.omission =
            std::max(s.omission, check ? std::abs(m.world - check->project(m.pixel)) / scale : 1e9);
    }
    std::sort(errors.begin(), errors.end());
    int n = int(ids.size());
    s.median = (errors[n / 2] + errors[(n - 1) / 2]) / 2;
    s.p90 = errors[(9 * n - 1) / 10];
    center /= double(n);
    double xx = 0, xy = 0, yy = 0;
    for (int i : ids) {
        Point t = rows[i].pixel - center;
        xx += t.real() * t.real();
        xy += t.real() * t.imag();
        yy += t.imag() * t.imag();
    }
    double disc = std::hypot(xx - yy, 2 * xy);
    s.minor = std::sqrt(std::max(0., (xx + yy - disc) / (2 * n)));
    s.major = std::sqrt((xx + yy + disc) / (2 * n));
    double reach = 0;
    for (int x : {0, w})
        for (int y : {0, -h})
            reach = std::max(reach, std::norm(Point(x, y) - center));
    double rss = std::inner_product(errors.begin(), errors.end(), errors.begin(), 0.);
    // Keep the geometric amplification separate from the observed residual.
    // In a small cluster of captions both the offsets and the residual may
    // be correlated. Agreement there need not predict an opposite corner.
    double leverage = 1. / n + reach / std::max(1., xx + yy);
    s.amplification = std::sqrt(leverage);
    s.uncertainty = std::sqrt(leverage * rss / (n - 2));
}

} // namespace

std::vector<Solution> estimate(const std::vector<Match>& rows, int w, int h, double radius,
                               double min_scale, double max_scale, double max_angle) {
    int count = int(rows.size());
    if (count < 3)
        return {};
    std::vector<int> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int i, int j) { return rows[i].weight > rows[j].weight; });
    // Reserve seeds for spatially separated, high-information pairs. Bound
    // work independently of how many POIs on the map share a chain name.
    order.resize(std::min(128, count));
    double gap = std::max(.095 * std::min(w, h), 1.5 * radius);
    std::vector<Hypothesis> seeds;
    for (int a : order)
        for (int b : order) {
            if (a >= b)
                continue;
            const auto& p = rows[a];
            const auto& q = rows[b];
            if (p.name == q.name || p.label == q.label)
                continue;
            Point delta = p.pixel - q.pixel;
            double d = std::abs(delta);
            if (d < gap)
                continue;
            Point k = (p.world - q.world) / delta;
            Camera c{k, p.world - k * p.pixel};
            if (!allowed(c, min_scale, max_scale, max_angle))
                continue;
            seeds.push_back({c, p.weight * q.weight * std::min(d / (4 * gap), 1.)});
        }
    if (seeds.size() > 1536) {
        std::nth_element(seeds.begin(), seeds.begin() + 1536, seeds.end(),
                         [](auto& a, auto& b) { return a.strength > b.strength; });
        seeds.resize(1536);
    }
    std::vector<int> ids;
    std::vector<std::pair<double, int>> votes;
    std::vector<Solution> best;
    for (const auto& seed : seeds) {
        Camera c = seed.camera;
        double score = associate(rows, c, radius, ids, votes);
        if (ids.size() < 3 || (!best.empty() && score < .47 * best.front().score))
            continue;
        bool redundant = false;
        for (const auto& s : best) {
            if (score <= s.score && disagreement(c, s.camera, w, h) < .16 * radius) {
                redundant = true;
                break;
            }
        }
        if (redundant)
            continue;
        for (int it = 0; it < 4; ++it) {
            auto fit = regress(rows, ids, -1, it ? &c : nullptr, radius);
            if (!fit || !allowed(*fit, min_scale, max_scale, max_angle))
                break;
            double update = disagreement(*fit, c, w, h);
            c = *fit;
            score = associate(rows, c, radius, ids, votes);
            if (ids.size() < 3 || update < .005)
                break;
        }
        if (ids.size() < 3)
            continue;
        auto same = std::find_if(best.begin(), best.end(), [&](const Solution& s) {
            return disagreement(c, s.camera, w, h) < 1.6 * radius;
        });
        if (same != best.end()) {
            if (same->score >= score)
                continue;
            best.erase(same);
        }
        Solution s;
        s.camera = c;
        s.score = score;
        s.support = ids;
        best.push_back(std::move(s));
        std::sort(best.begin(), best.end(),
                  [](const auto& a, const auto& b) { return a.score > b.score; });
        if (best.size() > 5)
            best.pop_back();
    }
    for (auto& s : best)
        diagnose(s, rows, w, h);
    return best;
}

} // namespace boundary
