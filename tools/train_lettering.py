"""Learn text-line extents and per-pixel type coverage on generated map fragments."""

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


@lru_cache(maxsize=384)
def font_at(path, size):
    if not path:
        return ImageFont.load_default(size)
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


def lettering(rng):
    count = rng.choice([1, 1, 1, 1, 2, 2, 3])
    if rng.random() < 0.065:
        return str(rng.randint(1, 9999999))
    text = []
    for _ in range(count):
        size = rng.randint(2, 6) if count > 1 else rng.randint(3, 12)
        phrase = "".join(rng.choices("abcdefghijklmnoprstuvwyz" + "aaaeeeioourstnln", k=size))
        if rng.random() < 0.78:
            phrase = phrase.title()
        text.append(phrase)
    phrase = " ".join(text)
    if rng.random() < 0.23:
        phrase = phrase.upper()
    if len(phrase) < 10 and rng.random() < 0.18:
        phrase = " ".join(phrase)
    return phrase


def shift(v, deltas):
    return tuple(min(255, max(0, x + y)) for x, y in zip(v, deltas))


def stamp(rng, image, stroke, tracks, point, ink, halo, size, font, angle):
    rendered = font_at(font, size).getmask(lettering(rng), mode="L")
    word = np.asarray(rendered, np.uint8).reshape(rendered.size[::-1])
    h, w = word.shape
    if h < 4 or w < 6:
        return
    # Place the target inside the visible glyphs. The line reader
    # expands each connected strip by a fraction of its own height.
    pad = round(0.11 * h) + 2
    p = cv2.copyMakeBorder(word, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    line = np.zeros_like(p)
    dx = min(round(0.31 * h), w // 5)
    dy = max(1, round(0.195 * h))
    line[pad + dy : pad + h - dy, pad + dx : pad + w - dx] = 255
    stroke_width = 0 if rng.random() < 0.61 else max(1, round(size * rng.uniform(0.04, 0.145)))
    if angle:
        # Warp the clean layer and its supervision in the same pixel frame.
        x0, y0 = (p.shape[1] - 1) * 0.5, (p.shape[0] - 1) * 0.5
        matrix = cv2.getRotationMatrix2D((x0, y0), angle, 1)
        out_w = math.ceil(2 * (abs(matrix[0, 0]) * x0 + abs(matrix[0, 1]) * y0)) + 1
        out_h = math.ceil(2 * (abs(matrix[1, 0]) * x0 + abs(matrix[1, 1]) * y0)) + 1
        matrix[:, 2] += [(out_w - 1) / 2 - x0, (out_h - 1) / 2 - y0]
        p = cv2.warpAffine(p, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC)
        line = cv2.warpAffine(line, matrix, (out_w, out_h))
    ph, pw = p.shape
    left, top = point[0] - pw // 2, point[1] - ph // 2
    x, y = max(left, 0), max(top, 0)
    right, bottom = min(left + pw, image.shape[1]), min(top + ph, image.shape[0])
    if right <= x or bottom <= y:
        return
    rect = np.s_[y:bottom, x:right]
    local = np.s_[y - top : bottom - top, x - left : right - left]
    alpha = p[local]
    target = line[local]
    # Overlaps are possible, but avoid making most of the annotations
    # unreadable. Preserve both targets for two partial readings.
    if (
        cv2.countNonZero(cv2.bitwise_and(target, tracks[rect])) > 0.19 * cv2.countNonZero(target)
        and rng.random() < 0.87
    ):
        return
    if stroke_width:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * stroke_width + 1,) * 2)
        border = cv2.dilate(p, kernel)[local]
        image[rect] = image[rect] + (np.float32(halo) - image[rect]) * (
            border[:, :, None] / np.float32(255)
        )
    image[rect] = image[rect] + (np.float32(ink) - image[rect]) * (
        alpha[:, :, None] / np.float32(255)
    )
    cv2.max(stroke[rect], alpha, dst=stroke[rect])
    cv2.max(tracks[rect], target, dst=tracks[rect])


def patch(seed, side, fonts):
    rng = random.Random(seed)
    rand = rng.random
    dice = rng.randint
    choice = rng.choice
    uniform = rng.uniform
    factor = choice((1, 1, 1, 1, 1, 2, 2))
    n = side * factor

    def point():
        return dice(0, n), dice(0, n)

    def color(v, spread=7):
        return shift([v] * 3, [dice(-spread, spread) for _ in range(3)])

    light = rand() < 0.57
    level = dice(189, 252) if light else dice(21, 76)
    paper = color(level, 10)
    label = color(dice(15, 77) if light else dice(186, 249), 11)
    halo = color(dice(225, 255) if light else dice(8, 56))
    image = np.full((n, n, 3), paper, np.uint8)
    width = dice(1, 2) * factor
    for _ in range(dice(0, 6)):
        x, y = point()
        a, b = dice(8, 89) * factor, dice(12, 66) * factor
        v = shift(paper, [dice(-60, 44) for _ in range(3)])
        cv2.rectangle(image, (x, y), (x + a, y + b), v, -1)
    for _ in range(dice(0, 3)):
        step = uniform(-0.6, 0.6)
        space = dice(6, 32) * factor
        v = color(dice(level - 49, level + 44))
        for i in range(-n, n, space):
            cv2.line(image, (0, i), (n, i + round(n * step)), v, width, cv2.LINE_AA)
            cv2.line(image, (i, 0), (i - round(n * step), n), v, width, cv2.LINE_AA)
    accent = (dice(0, 255), dice(25, 212), dice(24, 244))
    if rand() < 0.7:
        a = np.int32([point() for _ in range(dice(4, 14))])
        cv2.fillConvexPoly(
            image, cv2.convexHull(a), shift(paper, [dice(-85, 107) for _ in range(3)]), cv2.LINE_AA
        )
    if rand() < 0.42:
        image = cv2.addWeighted(image, 1, np.full_like(image, accent), uniform(0.06, 0.19), -25.0)
    for j in range(dice(1, 35)):
        start, end = point(), point()
        v = color(dice(level - 53, level + 49))
        if rand() < 0.18:
            v = choice([accent, halo, shift(v, [dice(-56, 41) for _ in range(3)])])
        s = factor if rand() < 0.74 else dice(2, 4) * factor
        if rand() < 0.15:
            cv2.line(image, start, end, halo, s + 2, cv2.LINE_AA)
        cv2.line(image, start, end, v, s, cv2.LINE_AA)
    if rand() < 0.4:
        nodes = np.int32([point() for _ in range(dice(3, 7))])
        cv2.polylines(image, [nodes], False, accent, width, cv2.LINE_AA)
    for j in range(dice(0, 5)):
        p = point()
        r = dice(2, 11) * factor
        cv2.circle(image, p, r, choice((label, accent)), -1, cv2.LINE_AA)
        if rand() < 0.72:
            cv2.circle(image, p, round(0.68 * r), halo, -1, cv2.LINE_AA)
        if rand() < 0.5:
            cv2.circle(image, p, round(0.31 * r), accent, -1, cv2.LINE_AA)
    strokes = np.zeros((n, n), np.uint8)
    tracks = np.zeros_like(strokes)
    theta = choice((0.0, 0.0, 0.0, uniform(-5, 5), uniform(-42, 42)))
    weak = rand() < 0.64
    for _ in range(dice(3, 10) if rand() < 0.93 else 0):
        pt = point()
        size = choice([dice(8, 14), dice(10, 19), dice(10, 17), dice(12, 25)]) * factor
        angle = theta if rand() < 0.73 else uniform(-56, 56)
        ink = label
        if weak and rand() < 0.74:
            strength = uniform(0.24, 0.65)
            background = image[min(n - 1, pt[1]), min(n - 1, pt[0])] if rand() < 0.5 else paper
            ink = tuple(
                round(a * strength + int(b) * (1 - strength)) for a, b in zip(ink, background)
            )
        if rand() < 0.13:
            ink = accent
        font = choice(fonts) if fonts and rand() < 0.62 else ""
        stamp(rng, image, strokes, tracks, pt, ink, halo, size, font, angle)
    if factor > 1:
        image = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
        strokes = cv2.resize(strokes, (side, side), interpolation=cv2.INTER_AREA)
        tracks = cv2.resize(tracks, (side, side), interpolation=cv2.INTER_AREA)
    if rand() < 0.18:
        image = cv2.GaussianBlur(image, (3, 3), uniform(0.35, 0.95))
    if rand() < 0.87:
        code = cv2.imencode(".jpg", image[:, :, ::-1], [1, dice(32, 96)])[1]
        image = cv2.imdecode(code, 1)[:, :, ::-1].copy()
    return np.dstack([image, tracks, strokes])


class Fragments(torch.utils.data.Dataset):
    def __init__(self, args):
        self.seed = args.seed
        self.count = args.batch * args.steps
        self.side = args.side
        self.fonts = args.fonts

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return patch(self.seed + index, self.side, self.fonts)


def block(i, o, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(i, o, k, stride, 0 if k == 1 else 1, bias=False), nn.BatchNorm2d(o), nn.ReLU()
    )


class Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(block(3, 16, 4, 2), block(16, 16))
        self.mid = nn.Sequential(block(16, 24, 3, 2), block(24, 24), block(24, 24))
        self.high = nn.Sequential(block(24, 36, 3, 2), block(36, 36), block(36, 36))
        self.merge = nn.Sequential(block(60, 28, 1), block(28, 24))
        self.read = nn.Sequential(
            block(40, 20, 1), block(20, 20), nn.Conv2d(20, 8, 3, padding=1), nn.PixelShuffle(2)
        )

    def forward(self, rgb):
        a = self.stem((rgb - 127.5) / 80)
        b = self.mid(a)
        c = self.high(b)
        d = self.merge(torch.cat([b, F.interpolate(c, scale_factor=2)], dim=1))
        return self.read(torch.cat([a, F.interpolate(d, scale_factor=2)], dim=1))


def fit(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net = Text().to(args.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.004, args.steps, pct_start=0.075)
    args.output.mkdir(parents=True, exist_ok=True)
    batches = torch.utils.data.DataLoader(
        Fragments(args), batch_size=args.batch, num_workers=args.workers
    )
    stamp = time.monotonic()
    total = torch.zeros(3, device=args.device)
    for step, batch in enumerate(batches, 1):
        data = batch.to(args.device).permute(0, 3, 1, 2).contiguous().float()
        logits = net(data[:, :3].contiguous())
        target = data[:, 3:5].contiguous() / 255
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        cost = loss[:, :1] * (1 + 1.9 * target[:, :1]) + 1.5 * loss[:, 1:] * (
            1 + 2.6 * target[:, :1]
        )
        value = cost.mean()
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            err = (logits[:, :1] > 0) != (target[:, :1] > 0.5)
            total += torch.stack(
                (
                    value.detach(),
                    (err * target[:, :1]).sum() / target[:, :1].sum().clamp(min=1),
                    (err * (1 - target[:, :1])).mean(),
                )
            )
        if step % 100 == 0 or step == 5:
            count = 5 if step == 5 else 95 if step == 100 else 100
            print(
                step,
                "loss missed false",
                *[round(v / count, 5) for v in total.tolist()],
                "elapsed",
                round(time.monotonic() - stamp, 2),
                flush=True,
            )
            total.zero_()
        if step % 3000 == 0 or step == args.steps:
            torch.save(net.state_dict(), args.output / f"{step:06}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=130107119)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=14)
    parser.add_argument("--side", type=int, default=160)
    parser.add_argument("--steps", type=int, default=27000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--fonts", nargs="*", default=[])
    fit(parser.parse_args())
