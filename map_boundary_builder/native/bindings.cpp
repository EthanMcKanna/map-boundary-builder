#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "fit.hpp"
#include "places.hpp"

#include <algorithm>
#include <numbers>
#include <stdexcept>

namespace py = pybind11;
using namespace boundary;
using Matrix = py::array_t<double, py::array::c_style | py::array::forcecast>;

static py::list solve(Matrix evidence, int w, int h, double radius, double lo, double hi,
                      double angle) {
    auto data = evidence.unchecked<2>();
    if (data.shape(1) != 7 || data.shape(0) > 4096 || w < 1 || h < 1 || w > 65536 || h > 65536 ||
        !(radius >= 1e-8 && radius <= 1e9 && lo >= 1e-8 && hi > lo && hi <= 1e9 &&
          std::isfinite(angle) && angle > 0))
        throw std::invalid_argument("Invalid registration problem");
    std::vector<Match> rows;
    std::vector<Solution> solutions;
    {
        py::gil_scoped_release release;
        for (int i = 0; i < data.shape(0); ++i) {
            auto r = &data(i, 0);
            for (int j = 0; j < 7; ++j)
                if (!std::isfinite(r[j]) || std::abs(r[j]) > 1e9)
                    throw std::invalid_argument("Invalid control point");
            if (r[6] <= 0)
                throw std::invalid_argument("Weights must be positive");
            rows.push_back({{r[0], -r[1]}, {r[2], r[3]}, int(r[4]), int(r[5]), r[6]});
        }
        solutions = estimate(rows, w, h, radius, lo, hi, angle);
    }
    py::list result;
    for (const auto& s : solutions) {
        auto c = s.camera;
        result.append(py::make_tuple(c.gain.real(), c.gain.imag(), c.offset.real(), c.offset.imag(),
                                     s.score, s.median, s.p90, s.omission, s.minor, s.major,
                                     s.uncertainty, s.amplification, s.support));
    }
    return result;
}

static Matrix project(Matrix coordinates, double x0, double y0, double lon, double lat, double scale,
                      double angle) {
    constexpr double rad = std::numbers::pi / 180., radius = 6378137.;
    auto src = coordinates.unchecked<2>();
    if (src.shape(1) != 2 ||
        !(std::abs(lon) <= 180 && std::abs(lat) < 85.051129 && scale > 0 && std::isfinite(scale) &&
          std::isfinite(angle) && std::isfinite(x0) && std::isfinite(y0)))
        throw std::invalid_argument("Invalid Mercator transform");
    Matrix output({src.shape(0), src.shape(1)});
    auto dst = output.mutable_unchecked<2>();
    {
        py::gil_scoped_release release;
        Point origin(lon * rad, std::asinh(std::tan(lat * rad)));
        Point gain = std::polar(scale / radius, angle);
        for (py::ssize_t i = 0; i < src.shape(0); ++i) {
            Point p = origin + gain * Point(src(i, 0) - x0, y0 - src(i, 1));
            if (!(std::abs(p.real()) <= std::numbers::pi && std::abs(p.imag()) <= std::numbers::pi))
                throw std::invalid_argument("Boundary extends outside Web Mercator");
            dst(i, 0) = std::round(p.real() / rad * 1e7) / 1e7;
            dst(i, 1) = std::round(std::atan(std::sinh(p.imag())) / rad * 1e7) / 1e7;
        }
    }
    return output;
}

namespace boundary {
void bind_captions(py::module_&);
void bind_coating(py::module_&);
void bind_occlusion(py::module_&);
void bind_centerlines(py::module_&);
void bind_diagram(py::module_&);
void bind_districts(py::module_&);
void bind_neighbors(py::module_&);
void bind_charts(py::module_&);
void bind_text(py::module_&);
void bind_rims(py::module_&);
void bind_regions(py::module_&);
void bind_vectors(py::module_&);
void bind_paint(py::module_&);
void bind_raster(py::module_&);
void bind_streets(py::module_&);
void bind_registration(py::module_&);
void bind_resample(py::module_&);
} // namespace boundary

PYBIND11_MODULE(_boundary_native, m) {
    bind_text(m);
    bind_captions(m);
    bind_centerlines(m);
    bind_coating(m);
    bind_occlusion(m);
    bind_diagram(m);
    bind_districts(m);
    bind_neighbors(m);
    bind_charts(m);
    bind_rims(m);
    bind_regions(m);
    bind_vectors(m);
    bind_paint(m);
    bind_raster(m);
    bind_streets(m);
    bind_registration(m);
    bind_resample(m);
    m.def("solve", &solve);
    m.def("project", &project);
    py::class_<Gazetteer>(m, "Gazetteer")
        .def(py::init<std::string_view>(), py::call_guard<py::gil_scoped_release>())
        .def_static(
            "unpack", [](std::string_view data) { return std::make_unique<Gazetteer>(data, true); },
            py::call_guard<py::gil_scoped_release>())
        .def("pack", [](const Gazetteer& db) { return py::bytes(db.pack()); })
        .def_static(
            "facilities",
            [](const std::string& rows) { return std::make_unique<Gazetteer>(facility_table(rows)); },
            py::call_guard<py::gil_scoped_release>())
        .def("__len__", &Gazetteer::size)
        .def(
            "local",
            [](const Gazetteer& db, std::string_view key, double lon, double lat, double radius,
               bool fragments) {
                std::vector<Hit> hits;
                {
                    py::gil_scoped_release unlock;
                    hits = db.local(key, lon, lat, radius, fragments);
                }
                py::list results;
                for (auto [id, cost] : hits) {
                    auto p = db.at(id);
                    results.append(py::make_tuple(p.key, p.name, p.lon / 1e5, p.lat / 1e5, p.region,
                                                  p.kind, cost));
                }
                return results;
            },
            py::arg("key"), py::arg("lon"), py::arg("lat"), py::arg("radius"),
            py::arg("fragments") = false)
        .def("nearby",
             [](const Gazetteer& db, double lon, double lat) -> py::object {
                 auto p = db.nearby(lon, lat);
                 if (!p)
                     return py::none();
                 return py::make_tuple(0, p->key, p->name, p->lon / 1e5, p->lat / 1e5, p->population,
                                       p->region, p->kind, 0.);
             })
        .def(
            "lookup",
            [](const Gazetteer& db, const std::vector<std::string>& keys, bool fuzzy, bool anchored,
               const std::string& region, bool prefix, size_t max_hits) {
                std::vector<std::vector<Hit>> groups;
                {
                    py::gil_scoped_release release;
                    for (auto& key : keys)
                        groups.push_back(db.find(key, fuzzy, anchored, region, prefix, max_hits));
                }
                py::list rows;
                for (size_t i = 0; i < groups.size(); ++i) {
                    for (auto [id, cost] : groups[i]) {
                        auto p = db.at(id);
                        rows.append(py::make_tuple(i, p.key, p.name, p.lon / 1e5, p.lat / 1e5,
                                                   p.population, p.region, p.kind, cost));
                    }
                }
                return rows;
            },
            py::arg("keys"), py::arg("fuzzy"), py::arg("anchored") = false, py::arg("region") = "",
            py::arg("prefix") = false, py::arg("max_hits") = 0);
}
