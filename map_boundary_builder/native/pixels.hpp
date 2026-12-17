#pragma once

#include <pybind11/numpy.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace boundary {

namespace py = pybind11;
using Byte = std::uint8_t;
using Bytes = py::array_t<Byte, py::array::c_style | py::array::forcecast>;
using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Mask = std::vector<Byte>;

inline void check_size(py::ssize_t w, py::ssize_t h) {
    if (w < 1 || h < 1 || w > 65536 || h > 65536 || w * h > 64000000)
        throw std::invalid_argument("Image dimensions outside processing limits");
}

struct RGB {
    const Byte* data;
    int w, h;
    explicit RGB(const Bytes& a) {
        if (a.ndim() != 3 || a.shape(2) != 3)
            throw std::invalid_argument("Expected an RGB image");
        check_size(a.shape(1), a.shape(0));
        data = a.data();
        w = int(a.shape(1));
        h = int(a.shape(0));
    }

    const Byte* at(int x, int y) const { return data + 3 * (y * w + x); }
    std::array<float, 3> bilinear(float x, float y) const {
        x = std::clamp(x, 0.f, float(w - 1));
        y = std::clamp(y, 0.f, float(h - 1));
        int i = int(x), j = int(y);
        float dx = x - i, dy = y - j;
        const Byte* a = at(i, j);
        const Byte* b = i + 1 < w ? a + 3 : a;
        const Byte* c = j + 1 < h ? a + 3 * w : a;
        const Byte* d = i + 1 < w ? c + 3 : c;
        std::array<float, 3> value;
        for (int k = 0; k < 3; ++k) {
            float top = a[k] + dx * (b[k] - a[k]);
            float bottom = c[k] + dx * (d[k] - c[k]);
            value[k] = top + dy * (bottom - top);
        }
        return value;
    }
};

inline int luma(const Byte* rgb) {
    return (77 * rgb[0] + 150 * rgb[1] + 29 * rgb[2] + 128) >> 8;
}

} // namespace boundary
