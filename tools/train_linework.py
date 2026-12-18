"""Predict inside regions and outlines from generated map fragments."""

from __future__ import annotations

import argparse
import math
import random
import string
import time
from functools import lru_cache
from pathlib import Path

import _boundary_native
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from map_boundary_builder.linework import features
from map_boundary_builder.synthetic import generator
from tools.train_detail import block


def patch(seed, side):
    rng = random.Random(seed)
    random_array = np.random.default_rng(seed)
    coin, dice, uniform, choice = rng.random, rng.randint, rng.uniform, rng.choice
    mult = choice((1, 2, 2, 2, 3, 3, 3, 3, 4))
    n = side * mult

    def tone(level, shift=10):
        return tuple(int(max(0, min(255, level + dice(-shift, shift)))) for _ in range(3))

    def hue(light, saturation):
        x = np.uint8([[[dice(0, 179), light, saturation]]])
        return tuple(map(int, cv2.cvtColor(x, cv2.COLOR_HLS2RGB)[0, 0]))

    def points(length):
        return random_array.integers(-n // 4, n * 5 // 4, (length, 2), dtype=np.int32)

    light = coin() < 0.56
    level = choice((dice(225, 255), dice(185, 247), 255)) if light else dice(17, 64)
    paper = tone(level, choice((1, 5, 10, 22)))
    base = np.empty((n, n, 3), np.uint8)
    base[:] = paper
    way = tone(level + (-1 if light else 1) * dice(9, 59), dice(2, 16))
    avenue = choice(
        (
            tone(level + (-1 if light else 1) * dice(15, 109), dice(3, 29)),
            tone(dice(140, 228), 5),
            tone(dice(235, 255), 6),
        )
    )
    casing = choice((way, avenue, tone(dice(51, 240), 12)))
    highway = choice(
        (hue(dice(126, 232), dice(116, 239)), tone(dice(154, 255), 15), avenue, avenue)
    )
    inkwell = tone(dice(8, 112) if light else dice(142, 255), 19)

    def ribbon(shape, swatches):
        for color, width in swatches:
            cv2.polylines(base, [shape], False, color, width, lineType)

    if coin() < 0.75:
        for _ in range(dice(1, 20)):
            point = points(1)[0]
            scale = dice(10, max(17, n // 3))
            pts = random_array.integers(-scale, scale, (dice(4, 19), 2), dtype=np.int32) + point
            color = choice(
                (
                    hue(level + (-dice(6, 56) if light else dice(6, 48)), dice(45, 131)),
                    tone(level + dice(-15, 18), 24),
                )
            )
            if coin() < 0.4:
                pts = cv2.convexHull(pts)
            cv2.fillPoly(base, [pts], color)
    if coin() < 0.28:
        x = dice(0, n)
        coast = [(x, -1)]
        for y in range(0, n + 20, 12):
            x += dice(-15, 15)
            coast.append((x, y))
        sea = hue(dice(110, 200) if light else dice(26, 100), dice(90, 172))
        cv2.fillPoly(base, [np.int32([*coast, (n, n + 6), (n, -1)])], sea, cv2.LINE_AA)
    if coin() < 0.38:
        field = random_array.normal(0, dice(3, 16), (dice(7, 40), dice(8, 49))).astype(np.float32)
        z = cv2.resize(field, (n, n), interpolation=cv2.INTER_CUBIC)[:, :, None]
        base = np.uint8(np.clip(base + z, 0, 255))

    lineType = choice((cv2.LINE_8, cv2.LINE_AA))
    step = dice(max(4, n // 44), max(11, n // 4))
    angle = uniform(-1.5, 1.5) if coin() < 0.4 else uniform(-0.13, 0.13)
    width = choice((1, 1, 2, 2, 3))
    for k in range(2):
        c, s = math.cos(angle), math.sin(angle)
        for i in range(-n, n + step, step):
            if coin() < 0.27:
                continue
            a = i + dice(-step // 3, step // 3)
            b = a + dice(-step, step)
            pts = np.int32(
                [
                    (n / 2 + a * s - n * c, n / 2 + a * c + n * s),
                    (n / 2 + b * s + n * c, n / 2 + b * c - n * s),
                ]
            )
            ribbon(pts, ((way, width),))
        angle += uniform(1.0, 1.9)
    for _ in range(dice(1, 15)):
        length = dice(2, 9)
        x0, x1 = dice(-n // 2, n // 2), dice(n // 2, 3 * n // 2)
        a, b = dice(-n // 4, n), dice(0, n + n // 4)
        if coin() < 0.4:
            b = a + dice(-30, 30)
        pts = np.int32(
            np.column_stack(
                [
                    np.linspace(x0, x1, length),
                    np.linspace(a, b, length) + random_array.normal(0, dice(1, 33), length),
                ]
            )
        )
        if coin() < 0.46:
            pts = pts[:, ::-1].copy()
        width = dice(1, dice(3, 9))
        if coin() < 0.28:
            ribbon(pts, ((casing, width + 2), (highway, width)))
        elif coin() < 0.5:
            ribbon(pts, ((casing, width + 2), (avenue, width)))
        else:
            ribbon(pts, ((way, width),))

    def legend():
        for _ in range(dice(0, 9)):
            x, y = dice(-15, n), dice(1, n)
            if coin() < 0.26:
                d = dice(3, 16)
                cv2.circle(
                    base,
                    (x, y),
                    d,
                    choice((inkwell, highway, hue(dice(80, 160), dice(70, 222)))),
                    -1,
                    cv2.LINE_AA,
                )
                cv2.circle(base, (x, y), d, paper, choice((1, 2)), cv2.LINE_AA)
            if coin() < 0.72:
                text = "".join(rng.choices(string.ascii_letters, k=dice(2, 12)))
                size = uniform(0.23, 0.73)
                if coin() < 0.46:
                    cv2.putText(base, text, (x, y), 0, size, paper, dice(2, 5), cv2.LINE_AA)
                cv2.putText(base, text, (x, y), 0, size, inkwell, choice((1, 1, 1, 2)), cv2.LINE_AA)

    if coin() < 0.55:
        legend()

    mask = np.zeros((n, n), np.uint8)
    painted = np.zeros_like(mask)

    def ring():
        x0, y0 = uniform(0.35, 0.65) * n, uniform(0.35, 0.65) * n
        r1, r2 = uniform(0.18, 0.48) * n, uniform(0.19, 0.48) * n
        if coin() < 0.69:
            r1 = min(r1, x0 - 0.05 * n, 0.95 * n - x0)
            r2 = min(r2, y0 - 0.05 * n, 0.95 * n - y0)
        if coin() < 0.7:
            k = dice(5, 12) if coin() < 0.45 else dice(11, 57)
            phi = (np.arange(k) + random_array.uniform(-0.38, 0.38, k)) * 2 * math.pi / k
            radius = random_array.uniform(uniform(0.34, 0.87), 1.17, k)
            pts = np.column_stack((x0 + r1 * radius * np.cos(phi), y0 + r2 * radius * np.sin(phi)))
        else:
            k = dice(4, 17)
            columns = np.linspace(x0 - r1, x0 + r1, k)
            rows = random_array.uniform(-0.34, 0.34, k) * r2
            high = y0 - r2 + rows
            low = y0 + r2 + random_array.uniform(-0.39, 0.4, k) * r2
            pts = np.vstack(
                [np.column_stack([columns, high]), np.column_stack([columns[::-1], low[::-1]])]
            )
        if coin() < 0.4:
            amount = uniform(0.03, 0.2) * n
            pts = np.round(pts / amount) * amount
            joint = np.column_stack([pts[:, 0], np.roll(pts[:, 1], -1)])
            pts = np.stack([pts, joint], axis=1).reshape(-1, 2)
        if coin() < 0.3:
            angle = uniform(-1, 1)
            c, s = math.cos(angle), math.sin(angle)
            pts = (pts - n * 0.5) @ np.array([[c, s], [-s, c]]) + 0.5 * n
        return np.int32(pts)

    if coin() > 0.14:
        pts = ring()
        cv2.fillPoly(mask, [pts], 255)
        width = dice(1, 8) if mult >= 2 else dice(1, 4)
        if coin() < 0.52:
            width = max(1, round(mult * uniform(0.25, 2.56)))
        sw = coin()
        color = (
            tone(dice(195, 259), choice((1, 2, 5, 14)))
            if sw < 0.57
            else tone(dice(5, 186), 7)
            if sw < 0.64
            else hue(dice(35, 188), dice(95, 251))
        )
        lineType = choice((cv2.LINE_8, cv2.LINE_8, cv2.LINE_AA))
        if coin() < 0.32:
            period = max(4, round(uniform(2.9, 11) * mult))
            fraction = uniform(0.35, 0.8)
            start = 0.0
            for a, b in zip(pts, np.roll(pts, -1, axis=0)):
                delta = b - a
                length = math.hypot(*delta)
                if length < 1:
                    continue
                unit = delta / length
                begin = -start
                while begin < length:
                    end = begin + period * fraction
                    if end > 0:
                        p = tuple(np.int32(a + max(0, begin) * unit))
                        q = tuple(np.int32(a + min(length, end) * unit))
                        cv2.line(painted, p, q, 255, width, lineType)
                    begin += period
                start = (start + length) % period
        else:
            cv2.polylines(painted, [pts], True, 255, width, lineType)
        if coin() < 0.18:
            tint = choice([tone(dice(55, 233)), color, hue(dice(40, 210), dice(53, 220))])
            op = uniform(0.06, 0.41)
            base[mask != 0] = cv2.addWeighted(base, 1 - op, np.full_like(base, tint), op, 0)[
                mask != 0
            ]
        if coin() < 0.17:
            another = np.int32(
                (ring() - n * 0.5) * uniform(0.17, 0.5) + random_array.uniform(0.05, 0.95, 2) * n
            )
            cv2.polylines(
                base,
                [another],
                True,
                choice([tone(dice(30, 255)), hue(dice(98, 230), dice(30, 255))]),
                dice(1, 5),
                lineType,
            )
        use = painted > 0
        opacity = uniform(0.5, 1) if coin() < 0.30 else 1.0
        base[use] = base[use] + (np.float32(color) - base[use]) * (
            painted[use, None] * np.float32(opacity / 255)
        )
    if coin() < 0.74:
        legend()
    if coin() < 0.34:
        # Independent UI markings on the picture.
        for _ in range(dice(1, 4)):
            x = choice((0, n // 8, dice(0, n // 2)))
            y = choice((0, n - dice(1, n // 8), dice(0, n // 16)))
            width = choice((dice(n // 10, n // 2), n))
            cv2.rectangle(
                base,
                (x, y),
                (x + width, y + dice(n // 22, n // 12)),
                choice((tone(242), tone(24), tone(255), paper)),
                -1,
            )
    if coin() < 0.67:
        factor = uniform(0.72, 1.31)
        delta = uniform(-22, 19)
        base = cv2.addWeighted(base, factor, base, 0, delta)
    if coin() < 0.35:
        base = cv2.GaussianBlur(base, (3, 3), uniform(0.35, 1.2))
    if coin() < 0.23:
        sm = cv2.resize(base, (n // 2, n // 2), interpolation=cv2.INTER_AREA)
        base = cv2.resize(sm, (n, n))
    if coin() < 0.39:
        base = cv2.imdecode(cv2.imencode(".jpg", base[:, :, ::-1], [1, dice(42, 97)])[1], 1)[
            :, :, ::-1
        ].copy()

    def small(x):
        return cv2.resize(x, (side, side), interpolation=cv2.INTER_AREA) if mult > 1 else x

    return np.dstack((small(base), small(mask)))


@lru_cache(maxsize=150)
def paper(index):
    """Generate a reusable street background in memory."""
    seed = 8197516 + 95361 * index
    rng = random.Random(seed + 41)
    cfg = generator.SyntheticSceneConfig(
        seed=seed, provider_style="waymo-web" if index % 2 else "tesla-dark", width=912, height=608
    )
    rgb = generator._render_basemap(cfg, rng)
    if rng.random() < 0.23:
        rgb = generator._render_admin_shading(rgb, cfg, rng)
    if rng.random() < 0.27:
        rgb = generator._apply_basemap_texture(rgb, rng)
    return np.asarray(rgb)


def streets(seed, side, *, faint):
    """Supervise the area and the line that delimits it before adding clutter."""
    rng = random.Random(seed)
    gen = np.random.default_rng(seed)
    uniform, dice, choose, chance = rng.uniform, rng.randint, rng.choice, rng.random
    bg = paper(dice(0, 149))
    H, W = bg.shape[:2]
    if faint:
        mult = choose([1.78, 2.6, 2.92, 3.0, 3.15, 3.18, 3.4, 3.41, 3.66, 4.0])
    else:
        mult = choose([1.9, 2.5, 2.85, 3.1667, 3.1667, 3.1667, 3.0, 3.5, 4])
    h, w = round(side * mult), round(side * 1.5 * mult)
    if chance() < (0.33 if faint else 0.47):
        M = cv2.getRotationMatrix2D(
            (W / 2, H / 2), choose([uniform(-180, 180), 0]), uniform(0.88, 1.46) * mult / 3.0
        )
        M[:, 2] += [
            w / 2 - W / 2 + uniform(-0.15, 0.15) * w,
            h / 2 - H / 2 + uniform(-0.16, 0.16) * h,
        ]
        image = cv2.warpAffine(bg, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    else:
        image = cv2.resize(bg, (w, h)) if (w, h) != (W, H) else bg.copy()
    if chance() < 0.4:
        image = cv2.flip(image, choose([0, 1, -1]))

    def hue():
        if faint:
            level = choose([dice(190, 255), dice(205, 255), dice(214, 255), dice(211, 254)])
            jitter = choose([0, 0, 0, 1, 1, 1, 2, 3, 8, 14])
            if chance() < 0.65:
                return tuple(min(255, level + dice(-jitter, jitter)) for _ in range(3))
        else:
            level = dice(196, 255)
            jitter = choose([0, 1, 3, 8, 17])
            if chance() < 0.48:
                return tuple(min(255, level + dice(-jitter, jitter)) for _ in range(3))
        x = np.uint8([[[dice(0, 179), dice(35, 177), dice(50, 255)]]])
        return tuple(map(int, cv2.cvtColor(x, cv2.COLOR_HLS2RGB)[0, 0]))

    def poly():
        x, y = uniform(0.32, 0.68) * w, uniform(0.32, 0.68) * h
        if faint:
            r, s = uniform(0.17, 0.41) * w, uniform(0.22, 0.48) * h
            k = choose([dice(5, 11), dice(8, 21), dice(12, 34)])
        else:
            r, s = uniform(0.18, 0.48) * w, uniform(0.21, 0.47) * h
            k = choose([dice(4, 10), dice(11, 36), dice(16, 45)])
        theta = (np.arange(k) + gen.uniform(-0.4, 0.4, k)) * 2 * np.pi / k
        rad = gen.uniform(uniform(0.36, 0.88), uniform(0.94, 1.18), k)
        pts = np.column_stack([x + r * rad * np.cos(theta), y + s * rad * np.sin(theta)])
        if chance() < 0.45:
            step = uniform(0.025, 0.14) * h
            pts = np.round(pts / step) * step
            if chance() < 0.9:
                corners = np.column_stack([pts[:, 0], np.roll(pts[:, 1], -1)])
                pts = np.stack([pts, corners], axis=1).reshape(-1, 2)
        scale = (pts.max(0) - pts.min(0)).clip(min=1)
        dims = np.minimum(scale, np.array([w, h]) * uniform(0.72, 0.97))
        pos = gen.uniform(0, 1, 2) * ([w, h] - dims)
        if chance() < 0.19:
            j = rng.randrange(2)
            pos[j] = choose([0, (w, h)[j] - dims[j] - 1])
        pts = (pts - pts.min(0)) * dims / scale + pos
        return np.int32(pts)

    truth = np.zeros((h, w), np.uint8)
    if chance() < (0.19 if faint else 0.21):
        zone = poly()
        center = gen.uniform([0, 0], [w, h])
        zone = np.int32((zone - np.array([w, h]) / 2) * uniform(0.14, 0.5) + center)
        cv2.polylines(image, [zone], True, hue(), dice(1, 6), cv2.LINE_AA)
    if chance() > (0.16 if faint else 0.13):
        pts = poly()
        cv2.fillPoly(truth, [pts], 255)
        paths = cv2.findContours(
            truth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE if faint else cv2.CHAIN_APPROX_NONE
        )[0]
        truth[:] = 0
        cv2.drawContours(truth, paths, -1, 255, -1)
        color = hue()
        if chance() < (0.17 if faint else 0.12):
            opacity = uniform(0.13, 0.55) if faint else uniform(0.08, 0.6)
            overlay = image.copy()
            overlay[truth > 0] = hue()
            image = cv2.addWeighted(image, 1 - opacity, overlay, opacity, 0)
        width = max(1, round((uniform(0.45, 2.66) if faint else uniform(0.42, 2.16)) * mult))
        mode = choose([cv2.LINE_8, cv2.LINE_8, cv2.LINE_8, cv2.LINE_AA])
        if not faint:
            for curve in paths:
                if chance() < 0.34:
                    step = round(uniform(4.2, 10.5) * mult)
                    d = round(step * uniform(0.35, 0.64))
                    for j in range(0, len(curve), step):
                        cv2.polylines(image, [curve[j : j + d]], False, color, width, mode)
                else:
                    cv2.polylines(image, [curve], True, color, width, mode)
        elif chance() < 0.27:
            step = round(uniform(4.0, 12.0) * mult)
            d = round(step * uniform(0.46, 0.72))
            curve = cv2.findContours(truth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            for path in curve:
                for j in range(0, len(path), step):
                    cv2.polylines(image, [path[j : j + d]], False, color, width, mode)
        elif chance() < 0.50:
            cv2.polylines(image, [pts], True, color, width, mode)
        else:
            lo = max(0, width // 2)
            hi = max(1, width - lo)
            inner = cv2.erode(
                truth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * lo + 1, 2 * lo + 1))
            )
            outer = cv2.dilate(
                truth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * hi + 1, 2 * hi + 1))
            )
            image[outer > inner] = color
    elif faint and chance() < 0.68:
        for _ in range(dice(1, 5)):
            pts = poly()
            ct = dice(2, max(2, int(len(pts) * 0.65)))
            cv2.polylines(image, [pts[:ct]], False, hue(), dice(1, 9), cv2.LINE_AA)
    if faint and chance() < 0.18:
        tip = choose([0, 0.82])
        x = round(tip * w)
        y = dice(0, h // 6)
        delta = dice(20, min(135, h // 3))
        polyline = np.int32(
            [
                [x, y],
                [x + delta, y + dice(-10, 12)],
                [x + delta * 1.2, y + delta * 0.6],
                [x + delta * 0.4, y + delta],
                [x, y + delta * 0.6],
            ]
        )
        cv2.polylines(image, [polyline], True, hue(), dice(1, 5))
    if faint and chance() < 0.1:
        valid = cv2.ellipse(
            np.zeros_like(truth), (w // 2, h // 2), (w // 2, h // 2), 0, 0, 360, 1, -1
        )
        truth *= valid
        image[valid == 0] = choose([0, 255, 25])
    if chance() < 0.53:
        for i in range(dice(1, 16)):
            xy = dice(0, w), dice(0, h)
            word = choose(["East Bend", "CENTER", "Lake", "Exit", "Port City", "Greenfield", "Bay"])
            tone = choose([(42, 51, 56), (248, 247, 251)])
            fs = uniform(0.23, 0.6)
            cv2.putText(
                image, word, xy, 0, fs, tuple(283 - v for v in tone), dice(2, 4), cv2.LINE_AA
            )
            cv2.putText(image, word, xy, 0, fs, tone, 1, cv2.LINE_AA)
    if chance() < 0.19:
        x = dice(0, 32)
        y = dice(0, 30)
        cv2.rectangle(
            image,
            (x, y),
            (x + dice(35, 185), y + dice(20, 51)),
            choose([(32, 43, 49), (253, 251, 249)]),
            -1,
        )
    # independent global tone and white balance
    level = float(np.mean(image[::9, ::9]))
    gain = uniform(0.74, 1.23)
    contrast = uniform(0.72, 1.33)
    if faint:
        image = cv2.convertScaleAbs(image, alpha=gain)
        image = cv2.addWeighted(image, contrast, image, 0, level * gain * (1 - contrast))
    else:
        image = cv2.addWeighted(image, gain * contrast, image, 0, level * gain * (1 - contrast))
    if chance() < (0.89 if faint else 0.55):
        gray = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        sat = uniform(0.45, 1.5)
        image = cv2.addWeighted(image, sat, gray, 1 - sat, 0)
    if chance() < 0.4:
        image = cv2.GaussianBlur(image, (3, 3), uniform(0.27, 1.24))
    if chance() < 0.24:
        image = cv2.resize(
            cv2.resize(image, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (w, h)
        )
    if chance() < (0.31 if faint else 0.33):
        image = cv2.imdecode(cv2.imencode(".jpg", image[:, :, ::-1], [1, dice(48, 97)])[1], 1)[
            :, :, ::-1
        ].copy()
    dst = side * 3 // 2, side
    if not faint:
        return np.dstack(
            [
                cv2.resize(image, dst, interpolation=cv2.INTER_AREA),
                cv2.resize(truth, dst, interpolation=cv2.INTER_AREA),
            ]
        )
    return np.dstack([_boundary_native.shrink(image, *dst), _boundary_native.shrink(truth, *dst)])


class Fragments(torch.utils.data.Dataset):
    def __init__(self, args):
        self.stage = args.stage
        self.seed = args.seed
        self.side = args.side
        self.count = args.steps * args.batch

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if self.stage == "art":
            data = patch(self.seed + index, self.side)
        elif index % (17 if self.stage == "faint" else 7) == 1:
            tile = patch(self.seed + index, self.side)
            data = cv2.resize(tile, (self.side * 3 // 2, self.side))
        else:
            data = streets(self.seed + index, self.side, faint=self.stage == "faint")
        return features(data[:, :, :3]), data[:, :, 3].copy()


class Contour(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(block(8, 16, 4, 2), block(16, 16))
        self.mid = nn.Sequential(block(16, 24, 3, 2), block(24, 24), block(24, 24))
        self.high = nn.Sequential(block(24, 40, 3, 2), block(40, 40), block(40, 40))
        self.zone = nn.Sequential(block(40, 56, 3, 2), block(56, 56), block(56, 56))
        self.global_area = nn.Sequential(
            block(56, 64, 3, 2), block(64, 64), block(64, 64), block(64, 64)
        )
        self.merge_zone = nn.Sequential(block(120, 56, 1), block(56, 48), block(48, 48))
        self.merge_high = nn.Sequential(block(88, 48, 1), block(48, 40))
        self.merge_mid = nn.Sequential(block(64, 32, 1), block(32, 28))
        self.read = nn.Sequential(
            block(44, 24, 1), block(24, 24), nn.Conv2d(24, 12, 3, padding=1), nn.PixelShuffle(2)
        )

    def forward(self, rgb):
        a = self.stem(rgb)
        b = self.mid(a)
        c = self.high(b)
        d = self.zone(c)

        def join(x, y):
            return torch.cat([x, F.interpolate(y, scale_factor=2)], dim=1)

        e = self.merge_zone(join(d, self.global_area(d)))
        f = self.merge_high(join(c, e))
        q = self.merge_mid(join(b, f))
        return self.read(join(a, q))


def fit(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net = Contour()
    if args.tune:
        net.load_state_dict(torch.load(args.tune, weights_only=True, map_location="cpu"))
    net.to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.rate)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, args.rate, args.steps, pct_start=0.08)
    args.output.mkdir(parents=True, exist_ok=True)
    batches = torch.utils.data.DataLoader(
        Fragments(args), batch_size=args.batch, num_workers=args.workers
    )
    total = torch.zeros(5, device=args.device)
    stamp = time.monotonic()
    for step, (x, m) in enumerate(batches, 1):
        x = x.to(args.device)
        y = m.to(args.device).float()[:, None] / 255
        active = (y.mean((1, 2, 3)) > 0.018).float()
        edge = F.max_pool2d(y, 5, 1, 2) + F.max_pool2d(-y, 5, 1, 2)
        z = net(x)
        err = F.binary_cross_entropy_with_logits(z[:, 0:1], y, reduction="none")
        loss_edge = F.binary_cross_entropy_with_logits(z[:, 1:2], edge, reduction="none")
        region = (err * (1 + 3 * edge)).mean()
        contour = (loss_edge * (1 + 2 * edge)).mean()
        p = z[:, 0:1].sigmoid()
        dice = (1 - (2 * (p * y).sum((1, 2, 3)) + 1) / ((p + y).sum((1, 2, 3)) + 1)) * active
        found = F.binary_cross_entropy_with_logits(z[:, 2].mean((1, 2)), active)
        if args.stage == "faint":
            loss = region + 0.53 * contour + 0.14 * found + 0.38 * dice.mean()
        else:
            loss = region + 0.62 * contour + 0.09 * found + 0.19 * dice.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        total += torch.stack((loss, region, contour, found, dice.mean())).detach()
        if step % 100 == 0 or step == 5:
            count = 5 if step == 5 else 95 if step == 100 else 100
            print(
                step,
                "loss region outline object dice",
                *[round(v / count, 5) for v in total.tolist()],
                "elapsed",
                round(time.monotonic() - stamp, 2),
                flush=True,
            )
            total.zero_()
        if step % 2000 == 0 or step == args.steps:
            torch.save(net.state_dict(), args.output / f"{step:06}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("art", "streets", "faint"), default="art")
    parser.add_argument("--seed", type=int, default=216692105)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--side", type=int, default=192)
    parser.add_argument("--steps", type=int, default=26000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--rate", type=float, default=0.0035)
    parser.add_argument("--tune", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    fit(parser.parse_args())
