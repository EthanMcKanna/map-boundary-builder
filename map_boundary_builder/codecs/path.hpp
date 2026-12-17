#pragma once

#include <algorithm>
#include <array>
#include <cairo.h>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <string_view>

// The direct renderer accepts flat vector artwork. Anything outside its
// grammar goes to the general renderer, never a partially rendered image.
namespace artwork {
using View = std::string_view;
struct Unsupported {};
inline void require(bool ok) {
    if (!ok)
        throw Unsupported{};
}

struct Numbers {
    View more;
    void skip() {
        auto p = more.find_first_not_of(" \t\n\r,");
        more.remove_prefix(std::min(p, more.size()));
    }
    bool available() {
        skip();
        return !more.empty();
    }
    double read() {
        require(available());
        auto first = more.data();
        const char* end = first + more.size();
        auto p = first;
        bool negative = *p == '-';
        if (*p == '+' || *p == '-')
            ++p;
        bool digit = false;
        double v = 0;
        for (; p != end && *p >= '0' && *p <= '9'; ++p) {
            digit = true;
            v = v * 10 + (*p - '0');
        }
        if (p != end && *p == '.') {
            ++p;
            double part = .1;
            for (; p != end && *p >= '0' && *p <= '9'; ++p) {
                digit = true;
                v += (*p - '0') * part;
                part *= .1;
            }
        }
        require(digit && v <= 1e6 && (p == end || (*p != 'e' && *p != 'E')));
        more.remove_prefix(p - first);
        return negative ? -v : v;
    }
    double length() {
        auto v = read();
        require(!available() || more == "px");
        return v;
    }
    void transform(cairo_t* context) {
        while (available()) {
            auto i = more.find('(');
            require(i != View::npos);
            auto name = more.substr(0, i);
            more.remove_prefix(i + 1);
            double a = read();
            skip();
            bool pair = more.size() && more.front() != ')';
            if (name == "translate")
                cairo_translate(context, a, pair ? read() : 0);
            else if (name == "scale")
                cairo_scale(context, a, pair ? read() : a);
            else if (name == "rotate") {
                double x = 0, y = 0;
                if (pair) {
                    x = read();
                    y = read();
                }
                cairo_translate(context, x, y);
                cairo_rotate(context, a * std::numbers::pi / 180);
                cairo_translate(context, -x, -y);
            } else
                throw Unsupported{};
            require(available() && more.front() == ')');
            more.remove_prefix(1);
        }
        cairo_matrix_t m;
        cairo_get_matrix(context, &m);
        require(std::max({std::abs(m.xx), std::abs(m.xy), std::abs(m.yx), std::abs(m.yy)}) < 100);
    }
};

struct Point {
    double x = 0, y = 0;
    Point operator+(Point p) const { return {x + p.x, y + p.y}; }
    Point operator-(Point p) const { return {x - p.x, y - p.y}; }
    Point control(Point target) const { return {(x + 2 * target.x) / 3, (y + 2 * target.y) / 3}; }
};

// Stream the SVG path, avoiding a second tree of nodes and segments.
inline void path(cairo_t* ctx, View data) {
    Numbers stream{data};
    Point start, p, handle;
    char cmd = 0, previous = 0;
    while (stream.available()) {
        char c = stream.more.front();
        if (std::isalpha(static_cast<unsigned char>(c))) {
            cmd = c;
            stream.more.remove_prefix(1);
        }
        char kind = char(std::toupper(static_cast<unsigned char>(cmd)));
        require(previous || kind == 'M');
        auto offset = cmd == kind ? Point{} : p;
        auto xy = [&]() { return Point{stream.read(), stream.read()} + offset; };
        switch (kind) {
        case 'M':
            start = p = xy();
            cairo_move_to(ctx, p.x, p.y);
            cmd = cmd == 'm' ? 'l' : 'L';
            break;
        case 'H':
        case 'V':
        case 'L':
            if (kind == 'H')
                p.x = stream.read() + offset.x;
            else if (kind == 'V')
                p.y = stream.read() + offset.y;
            else
                p = xy();
            cairo_line_to(ctx, p.x, p.y);
            break;
        case 'C':
        case 'S': {
            Point a = kind == 'C' ? xy() : (previous == 'C' || previous == 'S') ? p + p - handle : p;
            handle = xy();
            p = xy();
            cairo_curve_to(ctx, a.x, a.y, handle.x, handle.y, p.x, p.y);
            break;
        }
        case 'T':
        case 'Q': {
            handle = kind == 'Q' ? xy() : (previous == 'Q' || previous == 'T') ? p + p - handle : p;
            auto a = p.control(handle);
            p = xy();
            auto b = p.control(handle);
            cairo_curve_to(ctx, a.x, a.y, b.x, b.y, p.x, p.y);
            break;
        }
        case 'Z':
            cairo_close_path(ctx);
            p = start;
            cmd = 0;
            break;
        default:
            throw Unsupported{};
        }
        previous = kind;
        require(std::abs(p.x) <= 1e6 && std::abs(p.y) <= 1e6);
    }
}

inline void rectangle(cairo_t* ctx, double x, double y, double w, double h, double rx, double ry) {
    require(w >= 0 && h >= 0 && rx >= 0 && ry >= 0);
    if (!rx || !ry) {
        cairo_rectangle(ctx, x, y, w, h);
        return;
    }
    rx = std::min(w / 2, rx);
    ry = std::min(h / 2, ry);
    if (!rx || !ry)
        return;
    cairo_save(ctx);
    cairo_translate(ctx, x, y);
    cairo_scale(ctx, rx, ry);
    constexpr double q = std::numbers::pi / 2;
    cairo_arc(ctx, w / rx - 1, 1, 1, -q, 0);
    cairo_arc(ctx, w / rx - 1, h / ry - 1, 1, 0, q);
    cairo_arc(ctx, 1, h / ry - 1, 1, q, 2 * q);
    cairo_arc(ctx, 1, 1, 1, 2 * q, 3 * q);
    cairo_close_path(ctx);
    cairo_restore(ctx);
}
} // namespace artwork
