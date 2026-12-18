"""Train the small, conditional boundary refiner from generated layers.

This script consumes a random seed. It never reads screenshots, the map
atlas, real boundaries or evaluation scenes. Labels and outlines are drawn
after the target mask is complete. Training-only dependencies are torch and
onnx. The exported graph accepts a variable size padded to a multiple of 16.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import ImageFont
from torch import nn


def outline(rng, x, y, a, b, rough=0.2):
    n = rng.randint(5, 26)
    theta = rng.uniform(-math.pi, math.pi)
    radii = [rng.uniform(1 - rough, 1 + rough) for _ in range(n)]
    return np.int32(
        [
            (x + a * r * math.cos(t), y + b * r * math.sin(t))
            for r, t in zip(radii, theta + (2 * math.pi / n) * np.arange(n))
        ]
    )


def shift(c, delta):
    return tuple(min(255, max(0, a + b)) for a, b in zip(c, delta))


@lru_cache(maxsize=64)
def font_at(size: int):
    return ImageFont.load_default(size)


@lru_cache(maxsize=512)
def raster(text, size):
    font = font_at(size)
    tile = font.getmask(text, mode="L")
    return np.asarray(tile, np.uint8).reshape(tile.size[::-1])


def annotate(image, x, y, text, size, stroke, color, halo):
    tile = raster(text, size)
    mask = cv2.copyMakeBorder(tile, stroke, stroke, stroke, stroke, cv2.BORDER_CONSTANT)
    h, w = mask.shape
    x -= w // 2
    y -= h // 2
    if x + w <= 0 or y + h <= 0:
        return
    x0, y0 = max(0, x), max(0, y)
    a = image[y0 : y + h, x0 : x + w]
    if not a.size:
        return
    under = cv2.dilate(mask, np.ones((stroke * 2 + 1,) * 2, np.uint8)) if stroke else None
    for layer, ink in [(under, halo), (mask, color)]:
        if layer is None:
            continue
        opacity = (
            layer[y0 - y : y0 - y + a.shape[0], x0 - x : x0 - x + a.shape[1], None].astype(
                np.float32
            )
            / 255
        )
        a[:] = a + (np.asarray(ink, np.float32) - a) * opacity


def sample(seed: int, size: int):
    rng = random.Random(seed)
    uniform = rng.uniform
    randint = rng.randint
    choice = rng.choice
    local = rng.random() < 0.65
    occluded = rng.random() < 0.82
    scale = choice((1, 2, 2, 3, 3, 4, 4, 5, 6)) if occluded else choice((1, 2, 2, 3, 4))
    if local:
        scale = choice((2, 3, 3, 4, 4, 5, 6, 7))
    side = size * scale

    def point():
        return randint(0, side), randint(0, side)

    dark = rng.random() < 0.47
    base = randint(18, 68) if dark else randint(202, 253)
    paper = shift([base] * 3, [randint(-10, 10) for _ in range(3)])
    color = [randint(0, 255), randint(0, 90), randint(157, 255)]
    rng.shuffle(color)
    ink = tuple(color)
    alpha = uniform(0.13, 0.44) if rng.random() < 0.78 else uniform(0.45, 0.79)
    if max(color) - min(color) < 115:
        alpha = max(0.32, alpha)
    if occluded and rng.random() < 0.5:
        alpha = max(uniform(0.10, 0.31), 17.0 / max(45, max(color) - min(color)))
    opaque = rng.random() < 0.70
    strength = max(1, round(scale * uniform(0.45, 2.2)))
    if occluded and rng.random() < 0.72:
        strength = max(1, round(scale * uniform(0.18, 1.16)))
    contrast = (1 if dark else -1) * randint(16, 55)
    roads = shift(paper, [contrast] * 3)
    labels = (218, 224, 229) if dark else (42, 51, 65)
    outline_color = (11, 17, 24) if dark else (254, 253, 252)
    if local:
        labels = shift(labels, [randint(-25, 26)] * 3)
        opaque = rng.random() < 0.77
        strength = max(1, round(scale * uniform(0.13, 1.45)))
        base_swing = randint(-12, 12)
        if rng.random() < 0.58:
            roads = shift(paper, [choice((-1, 1)) * randint(20, 64)] * 3)
        outline_color = shift(outline_color, [base_swing] * 3)
    park = (
        choice(((44, 64, 50), (36, 56, 63))) if dark else choice(((208, 232, 204), (234, 243, 213)))
    )
    water = (24, 50, 74) if dark else choice(((172, 212, 235), (193, 225, 248)))
    image = np.empty((side, side, 3), np.uint8)
    image[:] = paper
    # Terrain and roads are independent of the region to be extracted.
    for _ in range(randint(1, 7) if local else randint(3, 11) if occluded else randint(4, 18)):
        x, y = point()
        a, b = randint(3, 32) * scale, randint(5, 29) * scale
        patch = choice([park, water, shift(paper, [randint(-22, 21) for _ in range(3)])])
        cv2.fillPoly(image, [outline(rng, x, y, a, b, 0.32)], patch)
    for _ in range(randint(0, 3)):
        x, y = point()
        cv2.line(image, (x, 0), (randint(0, side), side), water, randint(2, 7) * scale, cv2.LINE_AA)
    for _ in range(randint(1, 3)):
        theta = uniform(0, math.pi)
        ux, uy = math.cos(theta), math.sin(theta)
        gap = max(3, round(scale * uniform(4, 24)))
        width = max(
            1, round(scale * uniform(0.18, 0.85) if occluded else scale * uniform(0.3, 1.4))
        )
        for i in range(-side, side, gap):
            x, y = side * 0.5 - uy * i, side * 0.5 + ux * i
            reach = side * uniform(0.4, 1.0)
            cv2.line(
                image,
                (int(x - ux * reach), int(y - uy * reach)),
                (int(x + ux * reach), int(y + uy * reach)),
                roads,
                width,
                cv2.LINE_AA,
            )
    for j in range(randint(4, 17)):
        c = roads if j > 1 else choice((park, water, roads, outline_color))
        cv2.line(image, point(), point(), c, randint(1, scale + 1), cv2.LINE_AA)
    if rng.random() < 0.6:
        for _ in range(randint(3, 12)):
            c = shift(paper, [randint(-10, 9)] * 3)
            x, y = point()
            cv2.rectangle(
                image, (x, y), (x + randint(5, 21) * scale, y + randint(3, 13) * scale), c, -1
            )

    if local:
        # A second lattice, aligned to the city blocks below the overlay.
        dx = uniform(-0.36, 0.36)
        for _ in range(randint(0, 3)):
            angle = uniform(-0.3, 0.3)
            tone = shift(paper, [randint(-90, 90)] * 3)
            for k in range(-side // 4, side, randint(6, 25) * scale):
                cv2.line(
                    image,
                    (0, k),
                    (side, int(k + side * angle)),
                    tone,
                    randint(1, scale),
                    cv2.LINE_AA,
                )
                cv2.line(
                    image, (k, 0), (int(k + side * dx), side), tone, randint(1, scale), cv2.LINE_AA
                )
    # Vary scale independently of the size of the training crop.
    x = randint(int(0.29 * side), int(0.71 * side))
    y = randint(int(0.29 * side), int(0.71 * side))
    a = uniform(0.27, 0.8) * side
    b = uniform(0.28, 0.72) * side
    shell = outline(rng, x, y, a, b, uniform(0.04, 0.38))
    truth = cv2.fillPoly(np.zeros((side, side), np.uint8), [shell], 255)
    # Separate auxiliary targets teach the topology even if the gap is
    # hidden by the type. Intersections with the shell can be partial.
    inside = np.zeros_like(truth)
    child = np.zeros_like(truth)
    prior = truth.copy()
    edges = [shell]
    free = [(x, y)]
    weights = np.zeros((size, size), np.uint8)
    for j in range(choice((0, 1, 1, 1, 1, 1, 2)) if local else choice((0, 1, 1, 1, 1, 2))):
        center = (int(x + uniform(-0.34, 0.34) * a), int(y + uniform(-0.36, 0.36) * b))
        u, v = center
        if not (0 <= u < side and 0 <= v < side):
            continue
        r = uniform(10, min(42, min(a, b) * 0.40 / scale)) * scale
        if occluded and rng.random() < 0.72:
            r = uniform(7.0, 22.0) * scale
        w = uniform(0.70, 1.65) * r
        if local:
            r = uniform(6, 23) * scale
            w = r * uniform(0.84, 1.58)
            cv2.circle(
                weights, (round(u / scale), round(v / scale)), round(1.18 * r / scale), 4, -1
            )
        hole = outline(rng, u, v, w, r, uniform(0.01, 0.26))
        cv2.fillPoly(truth, [hole], 0)
        cv2.fillPoly(inside, [hole], 255)
        cv2.fillPoly(child, [hole], 0)
        if rng.random() < (0.68 if local else 0.5):
            cv2.fillPoly(prior, [hole], 0)
        gap_rim = opaque and rng.random() < 0.68
        if local and rng.random() < 0.4:
            gap_rim = rng.random() < 0.72
        if gap_rim:
            edges.append(hole)
        if rng.random() < (0.54 if local else 0.52):
            t = uniform(0.27 if occluded else 0.18, 0.55)
            if local:
                t = uniform(0.18, 0.56)
            island = outline(
                rng,
                u + uniform(-0.15, 0.15) * w,
                v + uniform(-0.15, 0.15) * r,
                w * t,
                r * t,
                uniform(0.02, 0.22),
            )
            cv2.fillPoly(truth, [island], 255)
            cv2.fillPoly(child, [island], 255)
            if rng.random() < 0.3:
                cv2.fillPoly(prior, [island], 255)
            if gap_rim or (opaque and rng.random() < 0.29):
                edges.append(island)
            if local:
                cv2.fillPoly(weights, [np.int32(np.round(island / scale))], 9)
                if rng.random() < 0.18:
                    cv2.fillPoly(prior, [island], 255)
        elif rng.random() < 0.40:
            cv2.circle(prior, center, round(r * uniform(0.13, 0.5)), 255, -1)
        free.append(center)
    if rng.random() < 0.14:
        # Unrelated components elsewhere can also be painted. They are
        # different from an island enclosed by a missing area.
        u, v = point()
        r = uniform(4, 18) * scale
        patch = outline(rng, u, v, r, r * uniform(0.72, 2))
        cv2.fillPoly(truth, [patch], 255)
        if rng.random() < 0.77:
            cv2.fillPoly(prior, [patch], 255)
        if opaque:
            edges.append(patch)
    if local and rng.random() < 0.14:
        prior = cv2.fillConvexPoly(np.zeros_like(prior), cv2.convexHull(shell), 255)
    color_layer = np.empty_like(image)
    color_layer[:] = ink
    cv2.addWeighted(image, 1 - alpha, color_layer, alpha, 0, dst=color_layer)
    cv2.copyTo(color_layer, truth, image)
    if opaque or len(edges) > 1:
        if local:
            for edge in edges:
                blend = uniform(0.37, 1.0) if rng.random() < 0.45 else 1.0
                brush = shift(
                    [
                        round(c * blend + (alpha * c + (1 - alpha) * v) * (1 - blend))
                        for c, v in zip(ink, paper)
                    ],
                    [randint(-12, 12)] * 3,
                )
                cv2.polylines(
                    image,
                    [edge],
                    True,
                    brush,
                    max(1, round(strength * uniform(0.68, 1.4))),
                    cv2.LINE_AA,
                )
        else:
            cv2.polylines(image, edges, True, ink, strength, cv2.LINE_AA)
    if rng.random() < 0.2:
        cv2.line(
            image,
            point(),
            point(),
            choice((roads, outline_color)),
            randint(1, scale + 1),
            cv2.LINE_AA,
        )
    # A proposal can lose a tip, have a bogus hole or contain a nearby
    # patch of similarly coloured paper. Only the underlying clean fill supplies the target.
    for _ in range(randint(0, 8)):
        cv2.circle(prior, point(), randint(2, 16) * scale, choice((0, 255)), -1)
    for i in range(randint(3, 13)):
        u, v = point() if i else free[-1]
        if local and not i:
            u += randint(-6, 6) * scale
            v += randint(-3, 3) * scale
        if not i and rng.random() < (0.19 if local else 0.54):
            u += randint(-14, 14) * scale
            v += randint(-8, 8) * scale
        text = choice(
            (
                "West Side",
                "Woodland",
                "Cleveland",
                "Garden",
                "Expo",
                "14",
                "Plaza",
                "Monroe",
                "Inner Loop",
                "Old Station",
                "New Bridge",
                "Central Ave",
                "Sullivan",
            )
        )
        sz = randint(3, 9) * scale if occluded else randint(4, 14) * scale
        if local:
            sz = round(uniform(3.1, 9.5) * scale)
        stroke = max(1, round(sz * uniform(0.04, 0.16)))
        annotate(image, u, v, text, sz, stroke, labels, outline_color)
        if local and rng.random() < 0.35:
            cv2.ellipse(
                prior, (u, v), (round(0.16 * sz * len(text)), round(0.5 * sz)), 0, 0, 360, 255, -1
            )
        if rng.random() < 0.29:
            cv2.ellipse(
                prior, (u, v), (round(0.2 * sz * len(text)), round(0.6 * sz)), 0, 0, 360, 0, -1
            )
    for j in range(randint(0, 4) if local else randint(1, 10) if occluded else randint(3, 16)):
        u, v = point()
        if j == 0 and rng.random() < 0.18:
            u, v = free[-1]
        text = choice(
            (
                "Rd",
                "N",
                "City",
                "District",
                "Heights",
                "Park",
                "Village",
                "Avenue",
                "NE",
                "14",
                "Union",
                "Hill",
                "Old",
                "Square",
            )
        )
        font = choice((0, 0, 0, 1, 2))
        px = uniform(3.0, 10.0) * scale
        stroke = max(1, round(scale * uniform(0.5, 1.25)))
        factor = px / (9 if font == 1 else 21)
        (tw, th), _ = cv2.getTextSize(text, font, factor, stroke)
        start = (u - tw // 2, v + th // 2)
        weight = stroke + 2 * int(rng.random() < 0.75) * randint(1, max(1, scale))
        cv2.putText(image, text, start, font, factor, outline_color, weight, cv2.LINE_AA)
        cv2.putText(image, text, start, font, factor, labels, stroke, cv2.LINE_AA)
        if rng.random() < 0.36:
            cv2.putText(prior, text, start, font, factor, 0, weight + scale)
    for j in range(choice((0, 1, 1, 2, 2, 3, 4))):
        center = point()
        if not j and rng.random() < (0.24 if occluded else 0.6):
            center = choice(free)
        r = randint(3, 11) * scale
        marker = choice(((18, 137, 248), (236, 71, 58), (68, 134, 209), outline_color))
        if rng.random() < 0.7:
            if j == 0 and rng.random() < 0.5:
                center = (x + randint(-18, 18) * scale, y + randint(-22, 22) * scale)
            marker = choice(
                (ink, marker, (31, 94, 208), (19, 149, 233), (203, 48, 34), (12, 187, 121))
            )
            cv2.circle(image, center, r, marker, -1, cv2.LINE_AA)
            if rng.random() < 0.28:
                mx, my = center
                cv2.fillConvexPoly(
                    image, np.int32([(mx - r, my), (mx, my + 2 * r), (mx + r, my)]), marker
                )
            cv2.circle(
                image,
                center,
                int(r * uniform(0.53, 0.88)),
                choice((outline_color, (245, 246, 250))),
                -1,
                cv2.LINE_AA,
            )
            if rng.random() < 0.8:
                cv2.circle(
                    image,
                    center,
                    int(r * uniform(0.18, 0.44)),
                    choice((labels, marker)),
                    -1,
                    cv2.LINE_AA,
                )
        elif rng.random() < 0.7:
            cv2.circle(image, center, r, (250, 250, 250), -1, cv2.LINE_AA)
            cv2.circle(image, center, int(r * uniform(0.60, 0.9)), marker, -1, cv2.LINE_AA)
            if rng.random() < 0.55:
                cv2.circle(image, center, int(r * 0.29), outline_color, -1, cv2.LINE_AA)
        else:
            cv2.circle(image, center, r, marker, -1, cv2.LINE_AA)
            cv2.circle(image, center, int(r * 0.74), outline_color, -1, cv2.LINE_AA)
            cv2.circle(image, center, int(r * 0.39), choice((marker, labels)), -1, cv2.LINE_AA)
        if rng.random() < 0.5:
            cv2.circle(prior, center, r, 0, -1)

    if local and rng.random() < 0.65:
        for _ in range(randint(1, 3)):
            center = point()
            r = round(uniform(2, 10) * scale)
            bias = choice([paper, outline_color, shift(paper, [randint(-29, 26)] * 3)])
            cv2.circle(image, center, r, choice([ink, labels]), -1, cv2.LINE_AA)
            cv2.circle(image, center, int(0.76 * r), bias, -1, cv2.LINE_AA)
            cv2.circle(image, center, int(0.51 * r), choice([ink, bias, labels]), -1, cv2.LINE_AA)
            if rng.random() < 0.4:
                cv2.circle(prior, center, r, 0, -1)
    out = (size, size)
    image = cv2.resize(image, out, interpolation=cv2.INTER_AREA)
    truth = cv2.resize(truth, out, interpolation=cv2.INTER_AREA)
    prior = cv2.resize(prior, out, interpolation=cv2.INTER_AREA)
    inside = cv2.resize(inside, out, interpolation=cv2.INTER_AREA)
    child = cv2.resize(child, out, interpolation=cv2.INTER_AREA)
    p = randint(-2, 2) if rng.random() < 0.63 else randint(-5, 5)
    if p:
        op = cv2.dilate if p > 0 else cv2.erode
        prior = op(prior, np.ones((abs(p) + 1,) * 2, np.uint8))
    prior = np.uint8(prior > 125) * 255
    if local and rng.random() < 0.21:
        image = cv2.GaussianBlur(image, (3, 3), uniform(0.45, 0.85))
    if rng.random() < 0.86:
        jpeg = cv2.imencode(".jpg", image[:, :, ::-1], [1, randint(42, 97)])[1]
        image = cv2.imdecode(jpeg, 1)[:, :, ::-1]
    solid = [round(alpha * z + (1 - alpha) * v) for z, v in zip(ink, paper)]
    uncertainty = choice([1, 2, 3, 5, 7]) if occluded else 4
    pair = np.float32([x + randint(-uncertainty, uncertainty) for x in (*paper, *solid)])
    if local and rng.random() < 0.13:
        prior = cv2.erode(prior, np.ones((randint(1, 11), randint(2, 12)), np.uint8))
        for _ in range(randint(1, 3)):
            cv2.line(prior, (0, randint(0, size)), (size, randint(0, size)), 0, randint(2, 6))
    return np.dstack((image, prior, truth, weights, inside, child)), pair


class Scenes(torch.utils.data.Dataset):
    def __init__(self, seed, count, side):
        self.seed, self.count, self.side = seed, count, side

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return sample(self.seed + index, self.side)


def features(input, reference):
    rgb = input[:, :3]
    p = input[:, 3:4] / 255
    back = reference[:, :3, None, None]
    ink = reference[:, 3:, None, None]
    base = rgb - back
    delta = ink - back
    u = delta - delta.mean(1, keepdim=True)
    projection = (base * u).sum(1, keepdim=True) / u.square().sum(1, keepdim=True).clamp(min=50)
    residual = base - projection * delta
    return torch.cat(
        [
            (rgb.mean(1, keepdim=True) - 128) / 100,
            (rgb[:, 0:1] - rgb[:, 1:2]) / 65,
            (rgb[:, 2:3] - rgb[:, 1:2]) / 65,
            projection - 0.5,
            residual.mean(1, keepdim=True) / 42,
            residual.abs().mean(1, keepdim=True) / 32,
            p - 0.5,
            F.avg_pool2d(p, 13, 1, 6, count_include_pad=False) - 0.5,
        ],
        1,
    ).clamp(-2, 2)


def block(i, o, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(i, o, k, stride, 0 if k == 1 else 1, bias=False), nn.BatchNorm2d(o), nn.ReLU()
    )


class Detail(nn.Module):
    def __init__(self, inputs=8):
        super().__init__()
        self.stem = nn.Sequential(block(inputs, 16, 4, 2), block(16, 16))
        self.shallow = nn.Sequential(block(16, 24, 3, 2), block(24, 24), block(24, 24))
        self.middle = nn.Sequential(block(24, 40, 3, 2), block(40, 40), block(40, 40))
        self.context = nn.Sequential(block(40, 56, 3, 2), block(56, 56), block(56, 56))
        self.expand = nn.Sequential(block(96, 40, 1), block(40, 32))
        self.combine = nn.Sequential(block(56, 28, 1), block(28, 24))
        self.output = nn.Sequential(
            block(40, 20, 1), block(20, 20), nn.Conv2d(20, 12, 3, padding=1), nn.PixelShuffle(2)
        )

    def forward(self, x):
        a = self.stem(x)
        b = self.shallow(a)
        c = self.middle(b)
        context = self.context(c)
        c = self.expand(torch.cat([c, F.interpolate(context, scale_factor=2)], dim=1))
        d = self.combine(torch.cat([b, F.interpolate(c, scale_factor=2)], dim=1))
        return self.output(torch.cat([a, F.interpolate(d, scale_factor=2)], dim=1))


def run(args):
    device = args.device
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net = Detail()
    net.to(device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, args.steps, pct_start=0.06)
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    start = 0
    if args.resume:
        data = torch.load(args.resume, map_location="cpu", weights_only=True)
        net.load_state_dict(data["weights"])
        if not args.tune:
            opt.load_state_dict(data["optimizer"])
            schedule.load_state_dict(data["schedule"])
            start = data["step"]
    dataset = Scenes(args.seed + start * args.batch, (args.steps - start) * args.batch, args.side)
    batches = torch.utils.data.DataLoader(dataset, batch_size=args.batch, num_workers=args.workers)
    stamp = time.monotonic()
    metrics = torch.zeros(3, device=device)
    for step, (batch, pair) in enumerate(batches, start + 1):
        data = batch.to(device).permute(0, 3, 1, 2).contiguous().float()
        target = data[:, 4:5].contiguous() / 255.0
        x = features(data[:, :4], pair.to(device))
        predictions = net(x.contiguous())
        logits = predictions[:, :1]
        border = F.max_pool2d(target, 5, 1, 2) + F.max_pool2d(-target, 5, 1, 2)
        errors = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        target_parts = data[:, 6:8] / 255.0
        structure = F.binary_cross_entropy_with_logits(
            predictions[:, 1:], target_parts, reduction="none"
        )
        joint = 0.45 * structure[:, :1] + 0.85 * structure[:, 1:2]
        loss = (
            errors * (1 + 2 * border + 0.54 * data[:, 5:6])
            + joint * (1 + 1.7 * target_parts[:, :1])
        ).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        with torch.no_grad():
            err = ((logits > 0) != (target > 0.5)).float()
            metrics += torch.stack(
                (loss.detach(), err.mean(), (err * border).sum() / border.sum().clamp(min=1))
            )
        if step % 100 == 0 or step == args.steps or step == start + 5:
            period = step % 100 or 100
            if step == start + 100:
                period = 95
            print(
                step,
                "loss / error / border",
                *[round(x / period, 5) for x in metrics.tolist()],
                "elapsed",
                round(time.monotonic() - stamp, 2),
                flush=True,
            )
            metrics.zero_()
        if step % args.save_every == 0 or step == args.steps:
            path = folder / f"{step:06}.pt"
            torch.save(
                {
                    "step": step,
                    "weights": net.state_dict(),
                    "optimizer": opt.state_dict(),
                    "schedule": schedule.state_dict(),
                },
                path.with_suffix(".tmp"),
            )
            path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--side", type=int, default=160)
    parser.add_argument("--steps", type=int, default=24000)
    parser.add_argument("--lr", type=float, default=0.0042)
    parser.add_argument("--seed", type=int, default=140551403)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--save-every", type=int, default=3000)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
