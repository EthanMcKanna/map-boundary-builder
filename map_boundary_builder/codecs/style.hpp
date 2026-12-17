#pragma once

#include "path.hpp"
#include <charconv>
#include <string>
#include <unordered_map>

namespace artwork {
inline View trim(View value) {
    auto i = value.find_first_not_of(" \t\r\n");
    return i == View::npos ? View{} : value.substr(i, value.find_last_not_of(" \t\r\n") - i + 1);
}

inline int color(View value) {
    if (value == "none")
        return -1;
    if (value == "white")
        return 0xffffff;
    if (value == "black")
        return 0;
    require((value.size() == 4 || value.size() == 7) && value[0] == '#');
    const char* end = value.data() + value.size();
    unsigned n;
    auto r = std::from_chars(value.data() + 1, end, n, 16);
    require(r.ec == std::errc{} && r.ptr == end);
    return value.size() == 7 ? int(n) : int(17 * ((n & 15) + ((n & 240) << 4) + ((n & 3840) << 8)));
}

struct Style {
    int fill = 0, stroke = -1;
    double width = 1, miter = 4;
    cairo_fill_rule_t rule = CAIRO_FILL_RULE_WINDING;
    cairo_line_cap_t cap = CAIRO_LINE_CAP_BUTT;
    cairo_line_join_t join = CAIRO_LINE_JOIN_MITER;
    bool operator==(const Style&) const = default;
    static void source(cairo_t* ctx, int rgb) {
        cairo_set_source_rgb(ctx, (rgb >> 16) / 255., ((rgb >> 8) & 255) / 255., (rgb & 255) / 255.);
    }
    void prepare_stroke(cairo_t* ctx) const {
        source(ctx, stroke);
        cairo_set_line_width(ctx, width);
        cairo_set_line_join(ctx, join);
        cairo_set_line_cap(ctx, cap);
        cairo_set_miter_limit(ctx, miter);
    }
};

struct Layer {
    Style style;
    double opacity = 1;
    bool multiply = false, hidden = false, offscreen = false, isolated = false;
    View clip;
    const cairo_path_t* boundary = nullptr;
    void property(View name, View value) {
        if (name == "fill")
            style.fill = color(value);
        else if (name == "stroke")
            style.stroke = color(value);
        else if (name == "stroke-width") {
            style.width = Numbers{value}.length();
            require(style.width >= 0 && style.width < 2000);
        } else if (name == "stroke-linecap") {
            if (value == "round")
                style.cap = CAIRO_LINE_CAP_ROUND;
            else if (value == "square")
                style.cap = CAIRO_LINE_CAP_SQUARE;
            else if (value == "butt")
                style.cap = CAIRO_LINE_CAP_BUTT;
            else
                throw Unsupported{};
        } else if (name == "stroke-linejoin") {
            if (value == "round")
                style.join = CAIRO_LINE_JOIN_ROUND;
            else if (value == "bevel")
                style.join = CAIRO_LINE_JOIN_BEVEL;
            else if (value == "miter")
                style.join = CAIRO_LINE_JOIN_MITER;
            else
                throw Unsupported{};
        } else if (name == "stroke-miterlimit") {
            style.miter = Numbers{value}.length();
            require(style.miter >= 1 && style.miter <= 100);
        } else if (name == "opacity")
            opacity = std::clamp(Numbers{value}.length(), 0., 1.);
        else if (name == "clip-path" && value.starts_with("url(#") && value.ends_with(')'))
            clip = value.substr(5, value.size() - 6);
        else if (name == "fill-rule" && value == "evenodd")
            style.rule = CAIRO_FILL_RULE_EVEN_ODD;
        else if (name == "fill-rule" && value == "nonzero")
            style.rule = CAIRO_FILL_RULE_WINDING;
        else if (name == "mix-blend-mode" && value == "multiply")
            multiply = true;
        else if (name == "display" && value == "none")
            hidden = true;
        else if (name == "isolation" && value == "isolate")
            isolated = true;
        else
            throw Unsupported{};
    }
    void properties(View text) {
        while (!text.empty()) {
            auto end = text.find(';');
            auto item = trim(text.substr(0, end));
            if (!item.empty()) {
                auto colon = item.find(':');
                require(colon != View::npos);
                property(trim(item.substr(0, colon)), trim(item.substr(colon + 1)));
            }
            if (end == View::npos)
                break;
            text.remove_prefix(end + 1);
        }
    }

    void paint(cairo_t* ctx) const {
        bool stroke = style.stroke >= 0 && style.width > 0;
        if (style.fill >= 0) {
            Style::source(ctx, style.fill);
            cairo_set_fill_rule(ctx, style.rule);
            if (stroke)
                cairo_fill_preserve(ctx);
            else
                cairo_fill(ctx);
        }
        if (stroke) {
            style.prepare_stroke(ctx);
            cairo_stroke(ctx);
        } else if (style.fill < 0)
            cairo_new_path(ctx);
    }
};

// Reuse simple class declarations. Complex selectors have document-wide
// semantics, so do not guess at specificity or inheritance.
struct Styles {
    std::unordered_map<std::string, std::string> rules;
    void parse(View css) {
        size_t budget = 512 * 1024;
        while (!(css = trim(css)).empty()) {
            auto open = css.find('{'), close = css.find('}');
            require(open < close && close != View::npos);
            auto names = css.substr(0, open), properties = css.substr(open + 1, close - open - 1);
            while (!names.empty()) {
                auto end = names.find(',');
                auto name = trim(names.substr(0, end));
                require(name.size() >= 2 && name[0] == '.' && name.size() < 128);
                name.remove_prefix(1);
                for (unsigned char c : name)
                    require(std::isalnum(c) || c == '-' || c == '_');
                auto& rule = rules[std::string(name)];
                require(properties.size() + 1 < budget && rule.size() + properties.size() < 4096);
                budget -= properties.size() + 1;
                rule.append(properties);
                rule.push_back(';');
                if (end == View::npos)
                    break;
                names.remove_prefix(end + 1);
            }
            css.remove_prefix(close + 1);
        }
    }
};
} // namespace artwork
