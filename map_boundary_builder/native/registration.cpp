#include "pixels.hpp"

#include "parallel.hpp"

#include <pybind11/stl.h>

#include <numeric>

namespace boundary {
namespace {

using Params = std::array<double, 4>; // centre of view, scale, rotation in image axes

struct Correlation {
    double x = 0, y = 0, xx = 0, yy = 0, xy = 0;
    int n = 0;
    void add(double a, double b) {
        ++n;
        x += a;
        y += b;
        xx += a * a;
        yy += b * b;
        xy += a * b;
    }
    double coefficient() const {
        double u = n * xx - x * x, v = n * yy - y * y;
        if (std::min(u, v) <= .0001)
            return 0;
        return (n * xy - x * y) / std::sqrt(u * v);
    }
};

struct Grid {
    const float* d;
    int w, h;
    explicit Grid(const Floats& src) {
        if (src.ndim() != 2)
            throw std::invalid_argument("Expected a two-dimensional street grid");
        check_size(src.shape(1), src.shape(0));
        w = int(src.shape(1));
        h = int(src.shape(0));
        d = src.data();
    }
    bool fits(float x, float y) const { return x >= 1 && y >= 1 && x < w - 2 && y < h - 2; }
    static inline float interpolate(const float* p, int w, float dx, float dy) {
        float a = p[0] + dx * (p[1] - p[0]);
        float b = p[w] + dx * (p[w + 1] - p[w]);
        return a + dy * (b - a);
    }
    float sample(float x, float y) const {
        int i = int(x), j = int(y);
        return interpolate(d + i + j * w, w, x - i, y - j);
    }
};

// Fractional box integration. The query is reused at many nearby
// resolutions. Accumulate separable contributions without OpenCV's
// general-purpose area table or per-call parallel scheduler.
struct Axis {
    struct Block {
        int begin, end;
        float left, right;
    };
    float norm;
    std::vector<Block> blocks;
    Axis(int size, int dest) : norm(float(dest) / size) {
        blocks.reserve(dest);
        for (int x = 0; x < dest; ++x) {
            double start = double(x) * size / dest, finish = double(x + 1) * size / dest;
            int a = int(std::floor(start)), b = int(std::ceil(finish)) - 1;
            blocks.push_back({a, b, float(1 + a - start), float(finish - b)});
        }
    }
};

Floats area(const Floats& image, int width, int height) {
    Grid src(image);
    if (width < 1 || width > src.w || height < 1 || height > src.h)
        throw std::invalid_argument("Area integration requires a smaller output");
    Floats result({height, width});
    auto dst = result.mutable_data();
    py::gil_scoped_release release;
    Axis across(src.w, width), down(src.h, height);
    std::vector<float> column(src.w);
    float norm = across.norm * down.norm;
    for (auto y : down.blocks) {
        auto a = src.d + src.w * y.begin, b = src.d + src.w * y.end;
        if (a == b)
            std::copy(a, a + src.w, column.begin());
        else {
            for (int i = 0; i < src.w; ++i)
                column[i] = a[i] * y.left + b[i] * y.right;
            for (auto row = a + src.w; row < b; row += src.w)
                for (int i = 0; i < src.w; ++i)
                    column[i] += row[i];
        }
        for (auto x : across.blocks) {
            float sum = column[x.begin];
            if (x.begin != x.end) {
                sum = sum * x.left + column[x.end] * x.right;
                for (int i = x.begin + 1; i < x.end; ++i)
                    sum += column[i];
            }
            *dst++ = sum * norm;
        }
    }
    return result;
}

// Solve the local four-parameter similarity update with an independent
// contrast and offset for the reference. Eliminating the two photometric
// variables prevents contrast or the number of streets biasing the scale.
struct Equations {
    double a[6][7]{};
    void add(float gx, float gy, float u, float v, float q, float ref) {
        double j[7]{gx, gy, u * gx + v * gy, u * gy - v * gx, q, 1., -ref};
        for (int i = 0; i < 6; ++i)
            for (int k = i; k <= 6; ++k)
                a[i][k] += j[i] * j[k];
    }
    bool solve(Params& delta) {
        for (int i = 0; i < 6; ++i) {
            a[i][i] *= 1.0001;
            for (int k = 0; k < i; ++k)
                a[i][k] = a[k][i];
        }
        for (int i = 0; i < 6; ++i) {
            if (a[i][i] < 1e-9)
                return false;
            for (int k = i + 1; k < 6; ++k) {
                double factor = a[k][i] / a[i][i];
                for (int j = i + 1; j <= 6; ++j)
                    a[k][j] -= factor * a[i][j];
            }
        }
        for (int i = 5; i >= 0; --i) {
            for (int j = i + 1; j < 6; ++j)
                a[i][6] -= a[i][j] * a[j][6];
            a[i][6] /= a[i][i];
            if (i < 4)
                delta[i] = a[i][6];
        }
        return true;
    }
};

struct Pose {
    float cx, cy, a, b;
    Pose(Params p, int side)
        : cx(float(p[0])), cy(float(p[1])), a(float(p[2] * std::cos(p[3]) / side)),
          b(float(p[2] * std::sin(p[3]) / side)) {}
};

void check_pose(Params p) {
    for (double value : p)
        if (!std::isfinite(value) || std::abs(value) > 1e7)
            throw std::invalid_argument("Non-finite registration");
    if (p[2] <= 0)
        throw std::invalid_argument("Invalid registration scale");
}

std::pair<double, Params> fit(const Grid& src, const Grid& dst, Params start, int iterations) {
    int side = std::max(src.w, src.h);
    double best = -1;
    Params p = start, answer = p;
    for (int it = 0; it <= iterations; ++it) {
        Pose pose(p, side);
        Correlation total;
        Equations normal;
        for (int j = 0; j < src.h; ++j) {
            float v = j - (src.h - 1) * .5f;
            float x0 = pose.cx - v * pose.b, y0 = pose.cy + v * pose.a;
            for (int i = 0; i < src.w; ++i) {
                float u = i - (src.w - 1) * .5f;
                float x = x0 + u * pose.a, y = y0 + u * pose.b;
                if (!dst.fits(x, y))
                    continue;
                // A unit step to either side has the same fractional
                // position. Reuse the interpolation weights for all five
                // samples in the centered differences.
                int ix = int(x), iy = int(y);
                float dx = x - ix, dy = y - iy;
                auto pixel = dst.d + ix + iy * dst.w;
                auto sample = [&](int offset) {
                    return Grid::interpolate(pixel + offset, dst.w, dx, dy);
                };
                float ref = sample(0);
                float q = src.d[j * src.w + i];
                if (it == iterations) {
                    total.add(q, ref);
                    continue;
                }
                total.yy += double(ref) * ref;
                float gx = .5f * (sample(1) - sample(-1));
                float gy = .5f * (sample(dst.w) - sample(-dst.w));
                normal.add(gx, gy, u / side, v / side, q, ref);
            }
        }
        if (it != iterations) {
            // The last three columns already contain the sufficient
            // statistics for the normalized correlation, except ref².
            total.n = int(normal.a[5][5]);
            total.x = normal.a[4][5];
            total.y = -normal.a[5][6];
            total.xx = normal.a[4][4];
            total.xy = -normal.a[4][6];
        }
        if (total.n < .42 * src.w * src.h)
            break;
        double score = total.coefficient();
        if (score > best) {
            best = score;
            answer = p;
        }
        if (score < .075 || score < best - .022 || it == iterations)
            break;
        Params delta;
        if (!normal.solve(delta))
            break;
        double step = std::max(
            {std::abs(delta[0]), std::abs(delta[1]), std::abs(delta[2]) * .4, std::abs(delta[3]) * .4});
        if (step < .007)
            break;
        double gain = std::min(.97, 1.25 / step);
        p[0] += delta[0] * gain;
        p[1] += delta[1] * gain;
        double sx = pose.a * side + delta[2] * gain, sy = pose.b * side + delta[3] * gain;
        p[2] = std::hypot(sx, sy);
        p[3] = std::atan2(sy, sx);
        if (!(p[2] >= start[2] * .8 && p[2] <= start[2] * 1.22 && std::abs(p[3] - start[3]) < .18))
            break;
    }
    return {best, answer};
}

// Each pose reads one immutable atlas level. Fit the small shortlist in
// parallel and return it in input order, including on single-core hosts.
using Solution = std::pair<double, Params>;

Solution optimize(const Floats& image, const Floats& tile, Params start, int iterations) {
    Grid src(image), dst(tile);
    check_pose(start);
    if (iterations < 0 || iterations > 40 || src.w * src.h > 1000000)
        throw std::invalid_argument("Registration budget exceeded");
    py::gil_scoped_release release;
    return fit(src, dst, start, iterations);
}

std::vector<Solution> optimize_many(const Floats& image, const std::vector<Floats>& tiles,
                                    const std::vector<Params>& starts, int iterations, int threads) {
    Grid src(image);
    if (tiles.size() != starts.size() || tiles.size() > 32 || iterations < 0 || iterations > 40 ||
        threads < 1 || threads > 16 || src.w * src.h > 1000000)
        throw std::invalid_argument("Invalid registration batch");
    std::vector<Grid> targets;
    for (auto& tile : tiles)
        targets.emplace_back(tile);
    for (auto p : starts)
        check_pose(p);
    std::vector<Solution> out(starts.size());
    py::gil_scoped_release release;
    // The best peaks usually take the most iterations. Start those
    // first and let free workers pull the shorter remaining fits.
    parallel_for(int(starts.size()), threads,
                 [&](int i, int) { out[i] = fit(src, targets[i], starts[i], iterations); });
    return out;
}

// Independent patch checks. Sample on the image grid so an offset of one
// always means one *query* pixel, regardless of which pyramid is in use.
// A repetitive grid may have high global correlation but near-equal peaks
// in widely separated offset windows.
using Check = std::array<double, 7>;
// Fixed search diameters let the compiler keep the shift accumulators
// in vector registers across an entire row. Other radii use one generic loop.
template <int D>
std::vector<Check> check_patches(const Grid& src, const std::vector<float>& reference, int step,
                                 int cells, int radius) {
    const int d = D ? D : radius * 2 + 1;
    std::vector<Check> out;
    out.reserve(cells * cells);
    std::vector<double> heat(d * d);
    for (int j = 0; j < cells; ++j)
        for (int i = 0; i < cells; ++i) {
            int x0 = i * src.w / cells, x1 = (i + 1) * src.w / cells;
            int y0 = j * src.h / cells, y1 = (j + 1) * src.h / cells;
            int peak = 0;
            double best = -1;
            // Every horizontal shift samples consecutive reference pixels.
            // Accumulate all shifts together, while traversing the query once.
            Correlation source;
            for (int y = y0; y < y1; y += 2)
                for (int x = x0; x < x1; x += 2)
                    source.add(src.d[y * src.w + x], 0.);
            for (int row = 0; row < d; ++row) {
                constexpr int capacity = D ? D : 25;
                double sum[capacity]{}, square[capacity]{}, product[capacity]{};
                for (int y = y0; y < y1; y += 2) {
                    auto a = src.d + y * src.w;
                    auto b = reference.data() + (y + row) * step;
                    for (int x = x0; x < x1; x += 2) {
                        double q = a[x];
                        for (int dx = 0; dx < 2; ++dx) {
                            double v = b[x + dx];
                            sum[dx] += v;
                            square[dx] += v * v;
                        }
                        for (int dx = 0; dx < d; ++dx)
                            product[dx] += q * b[x + dx];
                    }
                    // Successive even offsets visit the same samples except
                    // for one leaving and one entering per row. The odd
                    // offsets form a second, independent sliding window.
                    int end = x1 + ((x1 - x0) & 1);
                    for (int dx = 2; dx < d; ++dx) {
                        double left = b[x0 + dx - 2], right = b[end + dx - 2];
                        sum[dx] += right - left;
                        square[dx] += right * right - left * left;
                    }
                }
                for (int dx = 2; dx < d; ++dx) {
                    sum[dx] += sum[dx - 2];
                    square[dx] += square[dx - 2];
                }
                for (int dx = 0; dx < d; ++dx) {
                    Correlation c = source;
                    c.y = sum[dx];
                    c.yy = square[dx];
                    c.xy = product[dx];
                    int k = row * d + dx;
                    heat[k] = c.coefficient();
                    if (heat[k] > best) {
                        peak = k;
                        best = heat[k];
                    }
                }
            }
            double runner = -1;
            int x = peak % d, y = peak / d;
            for (int k = 0; k < d * d; ++k) {
                if (std::abs(k % d - x) > 2 || std::abs(k / d - y) > 2)
                    runner = std::max(runner, heat[k]);
            }
            auto offset = [&](int step) {
                double a = heat[peak - step], b = heat[peak + step];
                return .5 * (b - a) / std::max(1e-8, 2 * best - a - b);
            };
            double dx = x - radius + (x && x < d - 1 ? offset(1) : 0);
            double dy = y - radius + (y && y < d - 1 ? offset(d) : 0);
            out.push_back(
                {(x0 + x1 - src.w) * .5, (y0 + y1 - src.h) * .5, dx, dy, best, runner, heat[d * d / 2]});
        }
    return out;
}

std::vector<Check> verify(const Floats& image, const Floats& tile, Params p, int cells, int radius) {
    Grid src(image), dst(tile);
    check_pose(p);
    if (cells < 2 || cells > 12 || radius < 1 || radius > 12 || src.w * src.h > 250000)
        throw std::invalid_argument("Invalid patch budget");
    py::gil_scoped_release release;
    int side = std::max(src.w, src.h), step = src.w + 2 * radius;
    Pose pose(p, side);
    std::vector<float> reference(step * (src.h + 2 * radius));
    for (int y = -radius; y < src.h + radius; ++y)
        for (int x = -radius; x < src.w + radius; ++x) {
            float u = x - (src.w - 1) * .5f, v = y - (src.h - 1) * .5f;
            float a = pose.cx + pose.a * u - pose.b * v, b = pose.cy + pose.b * u + pose.a * v;
            reference[(y + radius) * step + x + radius] = dst.fits(a, b) ? dst.sample(a, b) : 0;
        }
    if (radius == 4)
        return check_patches<9>(src, reference, step, cells, radius);
    if (radius == 5)
        return check_patches<11>(src, reference, step, cells, radius);
    if (radius == 3)
        return check_patches<7>(src, reference, step, cells, radius);
    return check_patches<0>(src, reference, step, cells, radius);
}

// Long parallel lines can generate many apparent tie points in cities
// with unrelated street grids. Difference along each image axis in turn.
// The residual is zero on additive rows + columns, while bends, junctions,
// ramps and varying block lengths retain spatial information.
void remove_lines(float* image, int w, int h) {
    std::vector<float> row(std::max(w, h));
    auto filter = [&](float* data, int n, int step) {
        // In the 160-pixel verification image a street ridge spans
        // roughly three pixels. Use a neighbourhood only a few ridge
        // widths long so oblique straight streets are suppressed too.
        int r = std::min(5, n - 1);
        double sum = 0;
        for (int i = 0; i < n; ++i)
            row[i] = data[i * step];
        for (int i = 1; i <= r; ++i)
            sum += row[i];
        sum = 2 * sum + row[0];
        double inverse = 1. / (2 * r + 1);
        for (int i = 0; i < n; ++i) {
            data[i * step] = float(row[i] - sum * inverse);
            if (i + 1 < n) {
                int right = i + r + 1;
                sum += row[right < n ? right : 2 * n - 2 - right] - row[std::abs(i - r)];
            }
        }
    };
    for (int j = 0; j < h; ++j)
        filter(image + j * w, w, 1);
    for (int i = 0; i < w; ++i)
        filter(image + i, h, w);
}

// The fourth angular moment treats perpendicular streets as a single
// direction. Only deskew images with a well-defined dominant grid.
double grid_angle(const Grid& src) {
    double x = 0, y = 0, weight = 0;
    for (int j = 1; j < src.h - 1; ++j)
        for (int i = 1; i < src.w - 1; ++i) {
            auto p = src.d + j * src.w + i;
            double u = p[1] - p[-1], v = p[src.w] - p[-src.w];
            double norm = u * u + v * v;
            if (norm < 1e-10)
                continue;
            double a = u * u - v * v, b = 2 * u * v;
            x += (a * a - b * b) / norm;
            y += 2 * a * b / norm;
            weight += norm;
        }
    if (std::hypot(x, y) < .36 * weight)
        return 0.;
    return .25 * std::atan2(y, x);
}

std::pair<double, double> distinctive(const Floats& image, const Floats& tile, Params p) {
    Grid src(image), dst(tile);
    check_pose(p);
    if (src.w * src.h > 250000)
        throw std::invalid_argument("Oversized street comparison");
    py::gil_scoped_release release;
    Pose pose(p, std::max(src.w, src.h));
    double theta = grid_angle(src);
    bool deskew = std::abs(theta) > .025 && std::min(src.w, src.h) >= 28;
    float c = std::cos(theta), s = std::sin(theta);
    int w = src.w, h = src.h;
    if (deskew) {
        // Crop to a common inscribed rectangle. Shared padded borders
        // would introduce artificial evidence for the estimated camera.
        double extent =
            std::min((w - 4) / (w * c + h * std::abs(s)), (h - 4) / (h * c + w * std::abs(s)));
        w = std::max(1, int(w * extent));
        h = std::max(1, int(h * extent));
    }
    std::vector<float> query(w * h), reference(w * h);
    Correlation original, residual;
    for (int j = 0; j < h; ++j)
        for (int i = 0; i < w; ++i) {
            int k = i + j * w;
            float x = i - (w - 1) * .5f, y = j - (h - 1) * .5f;
            if (deskew) {
                float xx = c * x - s * y;
                y = s * x + c * y;
                x = xx;
                float a = x + (src.w - 1) * .5f, b = y + (src.h - 1) * .5f;
                if (!src.fits(a, b))
                    return {0, 0};
                query[k] = src.sample(a, b);
            } else
                query[k] = src.d[k];
            float u = pose.cx + pose.a * x - pose.b * y, v = pose.cy + pose.b * x + pose.a * y;
            if (dst.fits(u, v))
                reference[k] = dst.sample(u, v);
            original.add(query[k], reference[k]);
        }
    remove_lines(query.data(), w, h);
    remove_lines(reference.data(), w, h);
    for (size_t i = 0; i < query.size(); ++i)
        residual.add(query[i], reference[i]);
    double xx = original.n * original.xx - original.x * original.x;
    double yy = original.n * original.yy - original.y * original.y;
    double fraction = std::min(xx, yy) > 1e-4
                          ? (residual.n * residual.xy - residual.x * residual.y) / std::sqrt(xx * yy)
                          : 0;
    return {fraction, residual.coefficient()};
}

} // namespace
void bind_registration(py::module_& m) {
    m.def("optimize", &optimize);
    m.def("optimize_many", &optimize_many);
    m.def("verify", &verify);
    m.def("distinctive", &distinctive);
    m.def("area", &area);
}
} // namespace boundary
