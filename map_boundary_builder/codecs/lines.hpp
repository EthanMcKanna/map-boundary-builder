#pragma once

#include "style.hpp"
#include <thread>
#include <vector>

namespace artwork {

// Preserve paint order, including sub-pixel intersections and inherited
// clips. Only one thread ever uses the Cairo context. While it draws a
// batch, the XML parser fills the other buffer with numeric coordinates.
struct LineBatch {
    Style style;
    std::vector<Point> points;
    std::vector<size_t> ends;

    void paint(cairo_t* ctx) noexcept {
        if (ends.empty())
            return;
        style.prepare_stroke(ctx);
        size_t i = 0;
        for (size_t end : ends) {
            if (i == end)
                continue;
            cairo_move_to(ctx, points[i].x, points[i].y);
            while (++i < end)
                cairo_line_to(ctx, points[i].x, points[i].y);
            cairo_stroke(ctx);
        }
        points.clear();
        ends.clear();
    }
};

struct Lines {
    cairo_t* ctx;
    bool parallel;
    LineBatch collecting, drawing;
    // Declared last so parse failures also join before releasing the buffers.
    std::jthread painter;

    Lines(cairo_t* target, bool overlap) : ctx(target), parallel(overlap) {}

    void wait() {
        if (painter.joinable())
            painter.join();
    }

    void flush() {
        wait();
        collecting.paint(ctx);
    }

    template <class Attributes> void add(const Style& style, View tag, Attributes a) {
        if (style != collecting.style) {
            flush();
            collecting.style = style;
        }
        auto& points = collecting.points;
        if (tag == "line") {
            points.push_back({a.length("x1"), a.length("y1")});
            points.push_back({a.length("x2"), a.length("y2")});
        } else {
            Numbers stream{a["points"]};
            while (stream.available())
                points.push_back({stream.read(), stream.read()});
        }
        collecting.ends.push_back(points.size());
        if (collecting.ends.size() < 2048 && points.size() < 16384)
            return;
        wait();
        if (parallel) {
            std::swap(collecting, drawing);
            collecting.style = style;
            try {
                painter = std::jthread([this] { drawing.paint(ctx); });
            } catch (const std::system_error&) {
                parallel = false;
                drawing.paint(ctx);
            }
        } else
            collecting.paint(ctx);
    }
};
} // namespace artwork
