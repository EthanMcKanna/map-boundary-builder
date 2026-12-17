#include "lines.hpp"

#include <expat.h>
#include <memory>
#include <pybind11/numpy.h>
#include <vector>

namespace artwork {
namespace py = pybind11;

struct Attributes {
    const char** items;
    View operator[](View name) const {
        for (auto p = items; *p; p += 2)
            if (name == *p)
                return p[1];
        return {};
    }
    double length(View key, double fallback = 0) const {
        auto text = (*this)[key];
        return text.empty() ? fallback : Numbers{text}.length();
    }
};

void shape(cairo_t* ctx, View tag, Attributes a) {
    if (tag == "path")
        path(ctx, a["d"]);
    else if (tag == "line") {
        cairo_move_to(ctx, a.length("x1"), a.length("y1"));
        cairo_line_to(ctx, a.length("x2"), a.length("y2"));
    } else if (tag == "polyline" || tag == "polygon") {
        Numbers stream{a["points"]};
        bool first = true;
        while (stream.available()) {
            double x = stream.read(), y = stream.read();
            if (first)
                cairo_move_to(ctx, x, y);
            else
                cairo_line_to(ctx, x, y);
            first = false;
        }
        if (tag == "polygon")
            cairo_close_path(ctx);
    } else if (tag == "rect") {
        auto rx = a.length("rx", a.length("ry"));
        rectangle(ctx, a.length("x"), a.length("y"), a.length("width"), a.length("height"), rx,
                  a.length("ry", rx));
    } else if (tag == "circle") {
        auto radius = a.length("r");
        require(radius >= 0);
        cairo_arc(ctx, a.length("cx"), a.length("cy"), radius, 0, 2 * std::numbers::pi);
    } else
        throw Unsupported{};
}

using Clip = std::unique_ptr<cairo_path_t, decltype(&cairo_path_destroy)>;
struct Document {
    XML_Parser parser;
    cairo_t* ctx;
    int width, height;
    Styles styles;
    Lines lines;
    std::unordered_map<std::string, Clip> clips;
    std::vector<Layer> layers;
    std::string css, clip;
    std::string previous_class;
    Style inherited;
    Layer resolved;
    int depth = 0, skip = 0, buffers = 0;
    bool writing_css = false, painted = false, defs = false, failed = false;
    size_t nodes = 0;
    Document(XML_Parser p, cairo_t* cr, int w, int h, bool overlap)
        : parser(p), ctx(cr), width(w), height(h), lines(cr, overlap) {}
    void root(Attributes a) {
        require(a["preserveAspectRatio"].empty() && a["width"].empty() && a["height"].empty());
        Numbers box{a["viewBox"]};
        double x = box.read(), y = box.read(), w = box.read(), h = box.read();
        require(w > 0 && h > 0 && !box.available());
        double scale = width / w;
        require(scale < 100 && std::abs(scale * h - height) < 1.01);
        cairo_scale(ctx, scale, scale);
        cairo_translate(ctx, -x, -y);
    }
    Layer attributes(Attributes a) {
        Layer frame;
        if (!layers.empty())
            frame.style = layers.back().style;
        bool simple = true;
        for (auto attr = a.items; *attr; attr += 2) {
            View name = *attr;
            if (name == "id" || name == "class" || name == "d" || name == "points" || name == "x" ||
                name == "y" || name == "x1" || name == "x2" || name == "y1" || name == "y2" ||
                name == "cx" || name == "cy" || name == "r" || name == "rx" || name == "ry" ||
                name == "width" || name == "height" || name == "transform" || name == "style" ||
                name == "viewBox" || name == "version" || name == "xmlns" || name == "xmlns:xlink")
                continue;
            simple = false;
            frame.property(name, attr[1]);
        }
        auto name = a["class"];
        if (!name.empty()) {
            require(name.size() <= 128);
            // A road layer may draw thousands of separate lines using
            // the same rule. Reuse only with identical inherited paint.
            if (simple && name == previous_class && frame.style == inherited) {
                frame = resolved;
                frame.properties(a["style"]);
                return frame;
            }
            auto it = styles.rules.find(std::string(name));
            require(it != styles.rules.end());
            if (simple)
                inherited = frame.style;
            frame.properties(it->second);
            if (simple) {
                previous_class = name;
                resolved = frame;
            }
        }
        frame.properties(a["style"]);
        return frame;
    }

    void start(View tag, Attributes a) {
        require(++depth <= 96 && ++nodes <= 300000);
        if (skip)
            return;
        bool line = tag == "line" || tag == "polyline";
        if (!line)
            lines.flush();
        if (depth == 1) {
            require(tag == "svg");
            root(a);
        } else
            require(tag != "svg" && !writing_css);
        if (tag == "title" || tag == "desc" || tag == "metadata") {
            skip = depth;
            return;
        }
        if (tag == "defs") {
            require(!defs);
            defs = true;
            return;
        }
        if (tag == "style") {
            require(!painted && clip.empty());
            writing_css = true;
            return;
        }
        if (tag == "clipPath") {
            require(defs && clip.empty() && !a["id"].empty() && a["id"].size() < 128 &&
                    a["transform"].empty() && a["clipPathUnits"].empty() && clips.size() < 256);
            clip = a["id"];
            return;
        }
        auto frame = attributes(a);
        if (frame.hidden) {
            skip = depth;
            return;
        }
        if (!clip.empty()) {
            require(a["transform"].empty() && a["clip-rule"].empty() && !clips.contains(clip));
            shape(ctx, tag, a);
            Clip data(cairo_copy_path(ctx), &cairo_path_destroy);
            require(data && data->status == CAIRO_STATUS_SUCCESS);
            clips.emplace(clip, std::move(data));
            cairo_new_path(ctx);
            return;
        }
        require(!defs);
        bool group = tag == "svg" || tag == "g";
        bool saved = group || !frame.clip.empty() || !a["transform"].empty() || frame.multiply;
        if (line && !saved && frame.opacity == 1 && !frame.isolated && frame.style.fill < 0 &&
            frame.style.stroke >= 0 && frame.style.width > 0 && a["points"].size() < 65536) {
            painted = true;
            lines.add(frame.style, tag, a);
            return;
        }
        if (line)
            lines.flush();
        if (saved)
            cairo_save(ctx);
        if (!a["transform"].empty())
            Numbers{a["transform"]}.transform(ctx);
        if (!frame.clip.empty()) {
            auto it = clips.find(std::string(frame.clip));
            require(it != clips.end());
            if (group && it->second->num_data > 20) {
                // Apply complex clip paths once after painting the layer.
                // Thousands of short road strokes share this border.
                frame.boundary = it->second.get();
            } else {
                cairo_append_path(ctx, it->second.get());
                cairo_clip(ctx);
            }
            frame.clip = {};
        }
        if (frame.multiply || frame.opacity < 1 || frame.isolated || frame.boundary) {
            require(++buffers <= 5 && int64_t(buffers) * width * height < 32000000);
            cairo_push_group(ctx);
            frame.offscreen = true;
        }
        if (group) {
            layers.push_back(frame);
        } else {
            painted = true;
            shape(ctx, tag, a);
            frame.paint(ctx);
            finish(frame);
            if (saved)
                cairo_restore(ctx);
        }
        require(cairo_status(ctx) == CAIRO_STATUS_SUCCESS);
    }
    void finish(const Layer& frame) {
        if (!frame.offscreen)
            return;
        cairo_pop_group_to_source(ctx);
        if (frame.boundary) {
            cairo_append_path(ctx, frame.boundary);
            cairo_clip(ctx);
        }
        if (frame.multiply)
            cairo_set_operator(ctx, CAIRO_OPERATOR_MULTIPLY);
        cairo_paint_with_alpha(ctx, frame.opacity);
        --buffers;
    }
    void end(View tag) {
        if (skip) {
            if (depth == skip)
                skip = 0;
        } else if (tag == "style") {
            previous_class.clear();
            styles.parse(css);
            css.clear();
            writing_css = false;
        } else if (tag == "clipPath")
            clip.clear();
        else if (tag == "defs")
            defs = false;
        else if (tag == "svg" || tag == "g") {
            lines.flush();
            require(!layers.empty());
            finish(layers.back());
            layers.pop_back();
            cairo_restore(ctx);
        }
        --depth;
    }
    template <typename F> void guard(F fn) noexcept {
        if (failed)
            return;
        try {
            fn();
        } catch (...) {
            failed = true;
            XML_StopParser(parser, XML_FALSE);
        }
    }
};

// Expat feeds the rasterizer in paint order. No external entity loader,
// file resolver or font service is installed. A stopped parse is discarded.
py::object render(const py::bytes& xml, int width, int height, bool overlap) {
    char* text;
    Py_ssize_t length;
    if (PyBytes_AsStringAndSize(xml.ptr(), &text, &length) < 0)
        throw py::error_already_set();
    if (length > 32000000 || width < 1 || height < 1 || width > 32768 || height > 32768 ||
        int64_t(width) * height > 8000000)
        return py::none();
    py::array_t<uint8_t> result({height, width, 3});
    auto* out = result.mutable_data();
    try {
        py::gil_scoped_release release;
        std::unique_ptr<XML_ParserStruct, decltype(&XML_ParserFree)> parser(XML_ParserCreate(nullptr),
                                                                            XML_ParserFree);
        require(bool(parser));
        std::unique_ptr<cairo_surface_t, decltype(&cairo_surface_destroy)> surface(
            cairo_image_surface_create(CAIRO_FORMAT_RGB24, width, height), cairo_surface_destroy);
        require(cairo_surface_status(surface.get()) == CAIRO_STATUS_SUCCESS);
        std::unique_ptr<cairo_t, decltype(&cairo_destroy)> cr(cairo_create(surface.get()),
                                                              cairo_destroy);
        cairo_set_source_rgb(cr.get(), 1, 1, 1);
        cairo_paint(cr.get());
        Document doc(parser.get(), cr.get(), width, height, overlap);
        XML_SetUserData(parser.get(), &doc);
        XML_SetStartElementHandler(parser.get(), [](void* p, const char* tag, const char** attrs) {
            auto& d = *static_cast<Document*>(p);
            d.guard([&] { d.start(tag, {attrs}); });
        });
        XML_SetEndElementHandler(parser.get(), [](void* p, const char* tag) {
            auto& d = *static_cast<Document*>(p);
            d.guard([&] { d.end(tag); });
        });
        XML_SetCharacterDataHandler(parser.get(), [](void* p, const char* chars, int n) {
            auto& d = *static_cast<Document*>(p);
            if (d.writing_css)
                d.guard([&] {
                    require(d.css.size() + n < 131072);
                    d.css.append(chars, n);
                });
        });
        XML_SetStartDoctypeDeclHandler(parser.get(),
                                       [](void* p, const char*, const char*, const char*, int) {
                                           auto& d = *static_cast<Document*>(p);
                                           d.guard([] { throw Unsupported{}; });
                                       });
        require(XML_Parse(parser.get(), text, int(length), 1) == XML_STATUS_OK && !doc.failed &&
                doc.painted);
        require(cairo_status(cr.get()) == CAIRO_STATUS_SUCCESS);
        cairo_surface_flush(surface.get());
        auto* data = cairo_image_surface_get_data(surface.get());
        int pitch = cairo_image_surface_get_stride(surface.get());
        for (int y = 0; y < height; ++y) {
            auto* row = reinterpret_cast<const uint32_t*>(data + y * pitch);
            for (int x = 0; x < width; ++x) {
                uint32_t pixel = row[x];
                *out++ = uint8_t(pixel >> 16);
                *out++ = uint8_t(pixel >> 8);
                *out++ = uint8_t(pixel);
            }
        }
    } catch (const Unsupported&) {
        return py::none();
    }
    return result;
}
} // namespace artwork

PYBIND11_MODULE(_boundary_svg, m) {
    m.def("render", &artwork::render, pybind11::arg("data"), pybind11::arg("width"),
          pybind11::arg("height"), pybind11::arg("overlap") = true);
    m.attr("cairo_version") = cairo_version_string();
}
