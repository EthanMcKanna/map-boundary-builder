"""Infer which edges belong to neighbouring tints, including JPEG renditions.

All terrain, zones and annotations are generated independently of evaluation.
"""

import argparse
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from tools.train_detail import Detail, annotate, outline
from tools.train_parcels import jpg


def chain(r, count, n, offset):
    # Follow a series of meanders like a natural or administrative border.
    knots = r.randint(4, 17)
    ys = np.linspace(-0.08, 1.08, knots)
    phase = r.uniform(0, math.tau)
    amplitude = r.uniform(0.05, 0.39) / count
    return [
        (
            round(n * (offset + amplitude * (math.sin(5 * y + phase) + r.uniform(-0.8, 0.8)))),
            round(n * y),
        )
        for y in ys
    ]


def subregions(r, count, n):
    # Subdivide a quadrilateral by crossing a small number of boundaries.
    fields = np.ones((n, n), np.uint8)
    base = r.uniform(0.04, 0.21)
    available = 1 - base - r.uniform(0.02, 0.20)
    for k in range(1, count):
        offset = base + k * available / count
        if count == 2 and r.random() < 0.25:
            offset += r.uniform(0.14, 0.34)
        cuts = chain(r, count, n, offset) + [(n, n), (n, 0)]
        cv2.fillPoly(fields, [np.int32(cuts)], k + 1)
    if r.random() < 0.45:
        fields = np.ascontiguousarray(fields.T)
    return fields


def network(r, floor, scale):
    """Meandering routes and blocks at several different viewing scales."""
    # Draw lighter and darker roads, without changing the underlying hue.
    h, w = floor.shape[:2]
    lines = np.zeros((h, w), np.float32)
    for k in range(r.randint(1, 5)):
        x0, y0 = r.randrange(w), r.randrange(h)
        region = r.uniform(0.14, 0.68)
        slope = r.uniform(-1, 1)
        side = r.uniform(3.3, 14.5) * scale
        thick = r.randint(1, scale)
        level = r.uniform(-74, 52)
        for j in range(-16, 17):
            x = j * side
            if abs(x) > w * region:
                continue
            a, b = -r.uniform(0.28, 1) * w * region, r.uniform(0.28, 1) * w * region
            start = (round(x0 + x - slope * a), round(y0 + slope * x + a))
            end = (round(x0 + x - slope * b), round(y0 + slope * x + b))
            cv2.line(lines, start, end, level, thick)
            start = (round(x0 + x * slope - a), round(y0 + slope * a + x))
            end = (round(x0 + x * slope - b), round(y0 + slope * b + x))
            cv2.line(lines, start, end, level, thick)
    for k in range(r.randint(7, 23)):
        path = chain(r, 1, w, r.uniform(-0.1, 1.1))
        if r.random() < 0.35:
            path = [(b, a) for a, b in path]
        thick = r.randint(scale, 4 * scale)
        cv2.polylines(lines, [np.int32(path)], False, r.uniform(-80, 65), thick)
        if r.random() < 0.6:
            cv2.polylines(lines, [np.int32(path)], False, r.uniform(-80, 65), max(1, thick - scale))
    floor += cv2.GaussianBlur(lines, (3, 3), r.uniform(0.3, 1.0))[..., None]
    np.clip(floor, 0, 255, out=floor)


def sample(
    seed, size=160, varied=False, sheets=False, crowded=False, occluded=False, scatter=False
):
    r = random.Random(seed)
    g = np.random.default_rng(seed)
    u = r.uniform
    c = r.random
    i = r.randint
    hard = c() < 0.41
    printed = c() < 0.70
    striped = c() < 0.39
    cartography = sheets and c() < 0.72
    if cartography:
        printed = True
        striped = c() < 0.61
    cluster = crowded and c() < (0.83 if occluded else 0.69)
    dense = cluster and occluded and c() < 0.83
    if cluster:
        cartography = printed = True
        striped = c() < 0.64
    factor = r.choice((2, 2, 3) if hard else (1, 2, 2, 2, 3))
    if dense:
        factor = r.choice((1, 2, 2))
    n = size * factor
    day = c() < 0.68
    value = u(209, 252) if day else u(23, 55)
    bg = g.uniform(-9, 9, 3) + value
    floor = np.full((n, n, 3), bg, np.float32)
    for j in range(i(6, 25) if hard else i(4, 42)):
        x, y = i(0, n), i(0, n)
        scale = u(2, 24) * factor
        water = r.choice(([-17, 4, -16], [-41, -12, 4], [3, -11, -22]))
        shade = np.clip(bg + np.float32(water) * u(0.48, 1.72) + u(-12, 12), 0, 255)
        cv2.fillPoly(floor, [outline(r, x, y, scale, u(0.35, 1.6) * scale, 0.26)], tuple(shade))
    for j in range(i(12, 37) if hard else i(10, 62)):
        a, b = i(0, n), i(0, n)
        dx, dy = i(-n, n), i(-n, n)
        if c() < 0.53:
            dy = i(-n // 8, n // 8)
        if c() < 0.5:
            dx, dy = dy, dx
        shade = np.clip(bg + u(-48, 40) + g.uniform(-17, 17, 3) * (c() < 0.28), 0, 255)
        cv2.line(
            floor,
            (a, b),
            (a + dx, b + dy),
            tuple(shade),
            r.choice([1, 1, 2, factor, factor * 2]),
            cv2.LINE_AA,
        )
    for scale in [i(6, 17), i(35, 87)]:
        field = g.normal(0, u(0.2, 6), (scale, scale)).astype("f")
        floor += cv2.resize(field, (n, n))[..., None]
    if cartography:
        # Parks and lakes with coherent shorelines on both sides of a
        # boundary. A light wash leaves the ground visible underneath.
        for _ in range(i(4, 14)):
            pen = r.choice(((-31, -7, -35), (-44, -20, -6), (13, 31, 21), (13, 24, 36)))
            shade = np.clip(bg + np.float32(pen) * u(0.55, 1.28), 0, 255)
            span = u(0.03, 0.21) * n
            cv2.fillPoly(
                floor,
                [outline(r, i(0, n), i(0, n), span, span * u(0.38, 1.35), u(0.03, 0.24))],
                tuple(shade),
            )
    if printed:
        # Grids interrupted by winding arterials.
        tone = tuple(np.clip(bg + u(-41, 31), 0, 255))
        for _ in range(i(7, 43)):
            a = i(0, n)
            b = i(-n // 10, n // 10)
            cv2.line(floor, (a, 0), (a + b, n), tone, 1)
            cv2.line(floor, (0, n - a), (n, n - a - b), tone, 1)
    if varied and c() < (0.35 if cartography else 0.85):
        network(r, floor, factor)
    count = r.choice((2, 3, 4, 5, 5) if hard else (1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5))
    if dense and c() < 0.52:
        count = i(3, 5)
    cover = np.zeros((n, n), np.uint8)
    x, y = i(n // 4, 3 * n // 4), i(n // 4, 3 * n // 4)
    sx, sy = u(0.26, 0.62) * n, u(0.24, 0.6) * n
    cv2.fillPoly(cover, [outline(r, x, y, sx, sy, u(0.07, 0.34))], 1)
    if c() < 0.25:
        cv2.fillPoly(cover, [outline(r, i(0, n), i(0, n), sx * 0.48, sy * 0.48)], 0)
    style = c()
    if hard and c() < 0.64:
        style = u(0.2, 0.7)
    sections = np.ones_like(cover)
    if style < 0.20 and count > 1:
        # Concentric regions have an outer and an inner seam.
        for k in range(1, count):
            ratio = 1 - 0.76 * k / count
            cv2.fillPoly(sections, [outline(r, x, y, sx * ratio, sy * ratio, u(0.06, 0.21))], k + 1)
    elif style < 0.7:
        # Voronoi faces with different centres and metric axes.
        best = np.full((n, n), 1.0e8, "f")
        y0, x0 = np.indices((n, n), dtype=np.float32)
        theta = u(0, 6.283)
        for k in range(count):
            phase = theta + 6.283 * (k + u(-0.18, 0.18)) / count
            a = x + sx * math.cos(phase) * u(0.23, 0.76)
            b = y + sy * math.sin(phase) * u(0.23, 0.76)
            d = (x0 - a) ** 2 + u(0.74, 1.39) * (y0 - b) ** 2
            sections[d < best] = k + 1
            best = np.minimum(best, d)
    elif count > 1:
        # Subdivision by oblique cuts. The cuts need not be straight
        # or go through a common point.
        for k in range(1, count):
            label = np.bincount(sections[cover > 0]).argmax()
            q, p = np.nonzero((sections == label) & (cover > 0))
            if not len(q):
                break
            a, b = p.mean() + u(-0.13, 0.13) * sx, q.mean() + u(-0.13, 0.13) * sy
            theta = u(0, math.pi)

            def at(d, h, a=a, b=b, theta=theta):
                return [
                    a + 0.01 * n * (d * math.cos(theta) - h * math.sin(theta)),
                    b + 0.01 * n * (d * math.sin(theta) + h * math.cos(theta)),
                ]

            trace = [at(d, u(-5, 5)) for d in range(-200, 201, 14)] + [at(200, 200), at(-200, 200)]
            mask = cv2.fillPoly(np.zeros_like(cover), [np.int32(trace)], 1)
            sections[(sections == label) & (mask > 0)] = k + 1
    if striped:
        sections = subregions(r, count, n)
        if c() < 0.64:
            # A deformed block or corridor with a broken coast.
            cover.fill(0)
            left = chain(r, 3, n, u(0.02, 0.22))
            right = chain(r, 3, n, u(0.77, 0.95))
            cv2.fillPoly(cover, [np.int32(left + right[::-1])], 1)
            low = chain(r, 2, n, u(0.04, 0.21))
            high = chain(r, 2, n, u(0.74, 0.97))
            cap = np.zeros_like(cover)
            cv2.fillPoly(cap, [np.int32(low + high[::-1])], 1)
            cover &= cap.T
    if cartography:
        if c() < 0.58:
            x, y = i(41, 59) * n // 100, i(40, 60) * n // 100
            sx, sy = u(0.32, 0.45) * n, u(0.29, 0.47) * n
            cover.fill(0)
            cv2.fillPoly(cover, [outline(r, x, y, sx, sy, u(0.04, 0.28))], 1)
        if c() < 0.18:
            for j in range(i(1, 4)):
                span = u(0.015, 0.085) * n
                cv2.fillPoly(
                    cover,
                    [outline(r, i(0, n), i(0, n), span, span * u(0.48, 1.55), u(0.03, 0.2))],
                    0,
                )
    sections *= cover
    anchor = (i(n // 6, 5 * n // 6), i(n // 6, 5 * n // 6))
    # Exclusions may run through a boundary or touch several districts.
    # Choose a random point on an interior interface, reserving comparable
    # examples with no gap at all. Avoid learning a bias towards holes
    # at the deepest point of any one district.
    if scatter and cluster and count > 1 and c() < 0.65:
        margin = cv2.distanceTransform(cover, cv2.DIST_L2, 3)
        step = cv2.morphologyEx(sections, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        near = margin > n * u(0.067, 0.172)
        if c() < 0.84:
            near &= step > 0
        ys, xs = np.nonzero(near)
        if len(xs):
            idx = i(0, len(xs) - 1)
            x, y = int(xs[idx]), int(ys[idx])
            radius = min(u(0.028, 0.112) * n, u(0.14, 0.36) * n / count, margin[y, x] * 0.61)
            shift = u(0.03, 0.99)
            xx = x + round(radius * shift * u(-1, 1))
            yy = y + round(radius * shift * u(-1, 1))
            anchor = (xx, yy)
            if c() < 0.61:
                path = outline(r, xx, yy, radius, radius * u(0.5, 1.55), u(0.015, 0.33))
                cv2.fillPoly(cover, [path], 0)
                sections *= cover
            if c() < 0.27:
                anchor = (x, y)
    elif cluster or c() < 0.62:
        interior = np.uint8(sections == i(1, count))
        _, depth, _, ab = cv2.minMaxLoc(cv2.distanceTransform(interior, cv2.DIST_L2, 3))
        if depth > (0.024 if dense else 0.038) * n:
            anchor = ab
            if c() < (0.54 if cluster else 0.73):
                radius = min(u(0.027, 0.14) * n, depth * u(0.32, 0.75))
                if cluster:
                    radius = min(depth * u(0.32, 0.68), n * u(0.04, 0.12))
                if dense:
                    radius = min(depth * u(0.45, 0.78), n * u(0.037, 0.073))
                path = outline(r, *anchor, radius, radius * u(0.49, 1.22), u(0.04, 0.27))
                cv2.fillPoly(cover, [path], 0)
                sections *= cover
    # Nearby pigments, contrasting pigments and folded outlines.
    hue = i(0, 179)
    related = c() < 0.35
    alpha = u(0.23, 0.82)
    rim = c() < 0.34
    mono = c() < 0.14
    swatch = c() < 0.42
    if hard:
        alpha = u(0.39, 0.85)
        mono = False
        rim = c() < 0.18
    if cartography:
        mono = False
        alpha = u(0.24, 0.49) if c() < 0.47 else u(0.47, 0.83)
        rim = c() < 0.39
    if dense and c() < 0.62:
        alpha = u(0.34, 0.7)
        hard = c() < 0.41
    offset = i(0, 179)
    delta = r.choice((-1, 1)) * u(3.5, 11)
    base_s = i(120, 225)
    base_v = i(130, 235)
    colors = []
    traces = []
    for k in range(count):
        h = (hue + int(k * (u(9, 27) if related else 180 / count))) % 180
        p = cv2.cvtColor(np.uint8([[[h, i(135, 252), i(146, 254)]]]), cv2.COLOR_HSV2RGB)[0, 0]
        if hard:
            # A sequential colour scale or neighboring shades on a
            # choropleth. Keep changes visible after resampling.
            for attempt in range(14):
                light = 18 * (k - count * 0.5) if attempt < 3 else u(-56, 63)
                paint = np.uint8(
                    [
                        [
                            [
                                round(offset + delta * k) % 180,
                                np.clip(round(base_s + u(-49, 49)), 76, 255),
                                np.clip(round(base_v + light), 92, 255),
                            ]
                        ]
                    ]
                )
                p = cv2.cvtColor(paint, cv2.COLOR_HSV2RGB)[0, 0]
                if all(np.linalg.norm(np.float32(p) - other) * alpha > 16 for other in colors):
                    break
        if k and mono:
            p = colors[0]
        colors.append(p)
        selected = sections == k + 1
        floor[selected] = floor[selected] * (1 - alpha) + p * alpha
        if swatch:
            cv2.rectangle(
                floor,
                (factor * (5 + 12 * k), factor * 3),
                (factor * (11 + 12 * k), factor * 7),
                tuple(map(float, p)),
                -1,
            )
        traces.append(
            cv2.findContours(np.uint8(selected), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        )
    stroke = tuple([u(32, 104) if day else u(168, 235)] * 3)
    neutral = mono or c() < 0.23
    if rim or mono:
        pairs = list(zip(traces, colors))
        if cartography:
            r.shuffle(pairs)
        for outlines, p in pairs:
            cv2.drawContours(
                floor, outlines, -1, stroke if neutral else tuple(map(float, p)), i(1, 2 * factor)
            )
    if c() < (0.08 if cartography else 0.35):
        for k in range(i(1, 3)):
            cv2.line(
                floor,
                (0, i(0, n)),
                (n, i(0, n)),
                stroke if c() < 0.6 else tuple(bg),
                i(1, 3 * factor),
            )
    if printed:
        overlays = cluster or (varied and c() < 0.78)
        if overlays:
            from PIL import Image, ImageDraw

            from tools.train_detail import font_at

            frame = Image.fromarray(np.clip(floor, 0, 255).astype(np.uint8))
            draw = ImageDraw.Draw(frame)
        # Opaque text, road shields, translucent halos and text across
        # narrow dividers. Leave the target clean under every inscription.
        lines = r.choice([1, 2, 2, 3, 3, 3, 4]) if cluster else 0
        if cluster:
            if dense:
                lines = r.choice((1, 2, 2, 3, 3, 3, 4))
            font_height = u(6.5, 14.0) * factor
            pitch = font_height * u(0.78, 1.54)
            start = anchor[1] - (lines - 1) * pitch * u(0.21, 0.79)
        for j in range(i(2, 13) + lines):
            x, y = anchor if not j else (i(0, n), i(0, n))
            size_px = round(u(4.7, 12.3) * factor)
            if cartography:
                size_px = round(u(4.3, 11.0) * factor)
                if j and j < 5 and c() < 0.56:
                    x, y = anchor[0] + i(-n // 3, n // 3), anchor[1] + i(-n // 8, n // 8)
            if j < lines:
                size_px = round(font_height)
                x = anchor[0] + round(pitch * u(-0.85, 0.85))
                y = round(start + j * pitch)
            pen = i(23, 86) if day else i(180, 251)
            halo = i(201, 255) if day else i(12, 62)
            text = r.choice(
                [
                    "Village",
                    "Long Island",
                    "West End",
                    "St Joseph",
                    "Brookside",
                    "Station",
                    "Bus Rd",
                    "17",
                    "Ballpark",
                    "4th",
                    "Pine Creek",
                ]
            )
            if overlays:
                if dense and j < lines:
                    size_px = round(font_height * u(0.86, 1.13))
                else:
                    size_px = round(size_px * u(0.74, 1.3))

                def color(v):
                    return tuple(int(np.clip(v + i(-9, 9), 0, 255)) for _ in range(3))

                if c() < 0.13:
                    dx = round(size_px * u(0.45, 1.8))
                    dy = round(size_px * 0.67)
                    draw.rounded_rectangle(
                        (x - dx, y - dy, x + dx, y + dy), radius=i(1, 5), fill=color(halo)
                    )
                    text = str(i(1, 99))
                draw.text(
                    (x, y),
                    text,
                    fill=color(pen),
                    font=font_at(size_px),
                    anchor="mm",
                    stroke_width=round(factor * u(0.55, 1.4)) if dense else i(1, factor + 1),
                    stroke_fill=color(halo),
                )
            else:
                annotate(floor, x, y, text, size_px, r.choice((0, 1, 1, factor)), pen, halo)
        if overlays:
            floor = np.float32(frame)
        if dense:
            turns = i(0, 3)
            for _ in range(turns):
                floor = cv2.rotate(floor, cv2.ROTATE_90_CLOCKWISE)
                sections = cv2.rotate(sections, cv2.ROTATE_90_CLOCKWISE)
                cover = cv2.rotate(cover, cv2.ROTATE_90_CLOCKWISE)
                anchor = n - 1 - anchor[1], anchor[0]
        elif c() < 0.33:
            floor = cv2.rotate(floor, cv2.ROTATE_90_CLOCKWISE)
            sections = cv2.rotate(sections, cv2.ROTATE_90_CLOCKWISE)
            cover = cv2.rotate(cover, cv2.ROTATE_90_CLOCKWISE)
            anchor = n - 1 - anchor[1], anchor[0]
    for k in range(i(0, 6) if printed else i(0, 19)):
        s = r.choice(["Pine", "Spring", "Oakville", "Newport", "Rd", "120", "N", "Seaside"])
        cv2.putText(
            floor, s, (i(-n // 9, n), i(0, n)), 0, u(0.08, 0.31) * factor, stroke, 1, cv2.LINE_AA
        )
    img = np.clip(floor, 0, 255).astype(np.uint8)
    if not cluster and c() < 0.75:
        img = jpg(img, i(57 if hard else 52, 96))
    if dense and c() < 0.55:
        width = round(size * u(0.93, 1.37))
        img = cv2.resize(img, (width, width), interpolation=cv2.INTER_AREA)
        img = jpg(img, i(51, 95))
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    if c() < 0.81:
        img = jpg(img, i(39, 92))
    full = cv2.resize(cover * 255, (size, size), interpolation=cv2.INTER_AREA)
    views = np.stack(
        [
            cv2.resize(
                np.uint8(sections == k + 1) * 255, (size, size), interpolation=cv2.INTER_AREA
            )
            for k in range(count)
        ],
        0,
    )
    labels = np.argmax(views, 0) + 1
    labels[full < 70] = 0
    ids = [k + 1 for k in range(count) if np.mean(labels == k + 1) > 0.014]

    votes = np.zeros_like(full)
    for k in range(count):
        votes += cv2.dilate(np.uint8(labels == k + 1), np.ones((5, 5), np.uint8))
    seam = np.uint8(votes > 1) * 255
    layers = [full, seam]
    if crowded:
        focus = np.zeros_like(full)
        if cluster:
            point = tuple(round(x / factor) for x in anchor)
            cv2.circle(focus, point, round(0.16 * size), 255, -1)
        layers.append(focus)
    return img, np.stack(layers, -1), int(len(ids) > 1)


class Scenes(torch.utils.data.Dataset):
    def __init__(self, args):
        self.args = args

    def __len__(self):
        return self.args.batch * self.args.steps

    def __getitem__(self, k):
        return sample(
            self.args.seed + k,
            self.args.side,
            self.args.varied,
            self.args.sheets,
            self.args.crowded,
            self.args.occluded,
            self.args.scatter,
        )


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    model = Detail(3)
    if args.tune:
        model.load_state_dict(torch.load(args.tune, map_location="cpu", weights_only=True))
    model.to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.rate)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, args.rate, args.steps, pct_start=0.06)
    data = torch.utils.data.DataLoader(
        Scenes(args), batch_size=args.batch, num_workers=args.workers
    )
    start = time.monotonic()
    avg = torch.zeros(4, device=args.device)
    for i, (x, y, c) in enumerate(data, 1):
        x = x.permute(0, 3, 1, 2).contiguous().to(args.device).float() / 100 - 1.28
        target = y.permute(0, 3, 1, 2).contiguous().to(args.device).float() / 255
        if args.crowded:
            focus, target = target[:, 2:3], target[:, :2]
        label = c.float().to(args.device)
        logits = model(x)
        a = target[:, :1]
        borders = F.max_pool2d(a, 5, 1, 2) + F.max_pool2d(-a, 5, 1, 2)
        err = F.binary_cross_entropy_with_logits(logits[:, :2], target, reduction="none")
        main = (err[:, :1] * (1 + 2 * borders)).mean()
        if args.crowded:
            main += 5.0 * (err[:, :1] * focus).mean()
        if args.varied:
            # Penalize islands of confident error away from a true edge.
            main += (torch.square(logits[:, :1].sigmoid() - a) * (1 - borders)).mean()
        cells = (err[:, 1] * (1 + 0.8 * target[:, 1])).mean()
        if args.crowded:
            cells += 2.0 * (err[:, 1:2] * focus).mean()
        if args.sheets:
            # Weight the least reliable areas by local connected error.
            dev = (logits[:, :2].sigmoid() - target).abs()
            windows = F.avg_pool2d(dev, 7, 4)
            main += 0.1 * torch.amax(windows[:, 0], dim=(1, 2)).mean()
            cells += 0.055 * torch.amax(windows[:, 1], dim=(1, 2)).mean()
        if args.occluded:
            # A narrow bridge or a small enclosed opening can disappear
            # with very little effect on the average per-pixel loss.
            surface = logits[:, :1].sigmoid()
            delta = F.avg_pool2d((surface - a) * (1 - borders), 9, 4)
            largest = torch.amax(delta, dim=(1, 2, 3)) - torch.amin(delta, dim=(1, 2, 3))
            main += 0.086 * largest.mean()
        evidence = logits[:, 2].mean((1, 2))
        classification = F.binary_cross_entropy_with_logits(evidence, label)
        loss = main + 1.15 * cells + 0.045 * classification
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lr.step()
        avg += torch.stack(
            [main, cells, classification, ((evidence > 0) != label).float().mean()]
        ).detach()
        if i % 100 == 0:
            print(
                i,
                np.round(avg.cpu().numpy() / 100, 4),
                round(time.monotonic() - start, 1),
                flush=True,
            )
            avg.zero_()
        if i % args.save == 0 or i == args.steps:
            torch.save(model.state_dict(), args.output / f"{i:06d}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--side", type=int, default=160)
    parser.add_argument("--seed", type=int, default=241936185)
    parser.add_argument("--steps", type=int, default=18000)
    parser.add_argument("--save", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tune", type=Path)
    parser.add_argument("--crowded", action="store_true")
    parser.add_argument("--occluded", action="store_true")
    parser.add_argument("--scatter", action="store_true")
    parser.add_argument("--sheets", action="store_true")
    parser.add_argument("--varied", action="store_true")
    parser.add_argument("--rate", type=float, default=0.004)
    train(parser.parse_args())
