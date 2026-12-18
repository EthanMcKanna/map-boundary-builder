"""Infer support endpoints for two straight sides that meet behind map text."""

import math
import random
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

Y, X = np.mgrid[-4:36, -15.5:16.5].astype(np.float32)
Y *= 0.003
X *= 0.0065


def features(rgb, x, u, v, n, a, b, polarity, front, base, back, night):
    def at(i):
        return np.float32(x[i] + n * (0.5 * (u[i] + v[i]) * Y + 0.5 * (u[i] - v[i]) * X))

    pix = cv2.remap(rgb, at(0), at(1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(
        np.float32
    )
    r, g, d = cv2.split(pix)
    value = polarity * ((pix[:, :, a] - pix[:, :, b]) if a < 3 else 0.30 * r + 0.59 * g + 0.11 * d)
    ridge = (value - base) / max(12.0, front - base)
    dye = (value - back) / max(12.0, base - back) - 0.5
    light = (g - 128) / 105
    saturation = (np.maximum(np.maximum(r, g), d) - np.minimum(np.minimum(r, g), d)) / 82
    return np.stack(
        [ridge, dye, light if night else -light, saturation - (0.6 if a < 3 else 1.4)]
    ).clip(-2, 2)


def net():
    from torch import nn

    def step(inc, out, k=3):
        return [nn.Conv2d(inc, out, (k, 3), (1, 2), (k // 2, 1)), nn.ReLU()]

    return nn.Sequential(
        *step(4, 12),
        *step(12, 16),
        *step(16, 24),
        nn.Conv2d(24, 32, (5, 4), padding=(2, 0)),
        nn.ReLU(),
        nn.Conv2d(32, 24, (5, 1), padding=(2, 0)),
        nn.ReLU(),
        nn.Conv2d(24, 2, (5, 1), padding=(2, 0)),
    )


@lru_cache(256)
def font(px):
    return ImageFont.load_default(size=px)


def sample(seed):
    r = random.Random(seed)
    c = r.random
    f = r.uniform
    ri = r.randint
    choice = r.choice
    n = round(math.exp(f(math.log(235), math.log(1050))))
    k = math.ceil(0.156 * n) + 6
    w = 2 * k + 1

    def gray(t):
        return (t,) * 3

    def vector(t):
        return np.array((math.cos(t), math.sin(t)))

    def jitter(m):
        return np.array([f(-m, m), f(-m, m)])

    def point():
        return ri(0, w), ri(0, w)

    def color(t):
        return tuple(map(int, np.clip(t, 0, 255)))

    night = c() < 0.50
    tone = c() < 0.4
    p = ri(20, 65) if night else ri(207, 250)
    paper = gray(p) if tone else color([p + ri(-12, 12) for _ in range(3)])
    alpha = f(0.135, 0.46)
    if tone:
        ink = gray(ri(186, 251) if night else ri(8, 68))
        a, b = 3, 0
        sign = 1 if night else -1

        def level(v):
            return float(v[1]) * sign
    else:
        a, b = choice([(0, 1), (0, 2), (1, 2), (1, 0), (2, 1), (2, 0)])
        ink = [ri(24, 235)] * 3
        ink[a] = ri(183, 255)
        ink[b] = ri(12, min(105, ink[a] - 101))
        ink[3 - a - b] = ri(ink[b], ink[a])
        ink = tuple(ink)
        sign = 1

        def level(v):
            return float(v[a]) - float(v[b])

    bg = np.full((w, w, 3), paper, np.uint8)
    if c() < 0.78:
        for _ in range(ri(1, 4)):
            t = p + (1 if night else -1) * ri(4, 29)
            park = gray(t) if tone else color([t + ri(-16, 16), t + ri(-3, 19), t + ri(-14, 16)])
            cv2.ellipse(
                bg,
                point(),
                (ri(w // 9, w), ri(w // 10, w)),
                ri(0, 180),
                0,
                360,
                park,
                -1,
                cv2.LINE_AA,
            )
    if c() < 0.77:
        for _ in range(ri(2, 22)):
            t = p + (1 if night else -1) * ri(-45, 91)
            color0 = gray(max(0, min(t, 255)))
            p0, p1 = point(), point()
            cv2.line(bg, p0, p1, color0, 1 if c() < 0.85 else ri(2, 5), cv2.LINE_AA)
    tilt = ri(0, 3) * math.pi / 2
    if c() < 0.66:
        tilt += f(-0.36, 0.36) if c() < 0.64 else f(-0.82, 0.82)
    theta = f(0.33, 1.05)
    orient = choice([-1, 1])
    start = np.array([k, k], float) + jitter(0.8)
    u = vector(tilt + orient * theta) / math.cos(theta)
    v = vector(tilt - orient * theta) / math.cos(theta)
    sharp = c() < 0.42
    reject = c() < 0.105
    t0 = f(0.011, 0.078)
    diff = f(-0.28, 0.28)
    if c() < 0.34:
        diff = 0.0
    d1, d2 = (0.0, 0.0) if sharp else (t0 * (1 + diff), t0 * (1 - diff))
    p1 = start + u * n * d1
    p2 = start + v * n * d2
    points = [start + u * n * 0.32, p1]
    if reject:
        points.extend([start + n * ((u + v) * f(0.006, 0.04) + jitter(0.028))])
    points.extend([p2, start + v * n * 0.32])
    pts = np.int32(np.round(points))
    mask = cv2.fillPoly(np.zeros((w, w), np.uint8), [pts], 1)
    full = cv2.addWeighted(bg, 1 - alpha, np.full_like(bg, ink), alpha, 0)
    cv2.copyTo(full, mask, bg)
    width = max(1, round(n * f(0.001, 0.0051)))
    cv2.polylines(bg, [pts], False, ink, width, cv2.LINE_AA)
    if c() < 0.94:
        anchor = (p1 + p2) / 2
        delta = jitter((0.043 if c() < 0.50 else 0.017) * n)
        height = max(7, round(n * f(0.009, 0.047)))
        pos = tuple(np.int32(np.round(anchor + delta)))
        fg = gray(ri(201, 255) if night else ri(10, 89))
        halo = gray(ri(16, 60) if night else ri(223, 255))
        if c() < 0.94:
            word = choice(
                [
                    "South Beach",
                    "Linden",
                    "Oak Bluffs",
                    "Marine Way",
                    "ALLSTON",
                    "Meadow",
                    "I-10",
                    "2",
                    "Ridge Road",
                    "Old Mill",
                    "Capitol",
                    "Sandgate",
                    "Stone Heights",
                    "North Shore",
                    "Hills",
                    "Wells",
                ]
            )
            frame = Image.fromarray(bg)
            ImageDraw.Draw(frame).text(
                pos,
                word,
                fill=fg,
                font=font(height),
                anchor="mm",
                stroke_width=max(1, round(height * f(0.03, 0.17))),
                stroke_fill=halo,
            )
            bg = np.array(frame)
        else:
            cv2.circle(bg, pos, height // 2, fg, -1, cv2.LINE_AA)
            cv2.circle(bg, pos, height // 2, halo, 2, cv2.LINE_AA)
    if c() < 0.12:
        bg = cv2.GaussianBlur(bg, (3, 3), f(0.35, 1.2))
    if c() < 0.66:
        bg = cv2.imdecode(cv2.imencode(".jpg", bg[:, :, ::-1], [1, ri(42, 97)])[1], 1)[
            :, :, ::-1
        ].copy()
    top = level(ink)
    back = level(paper)
    base = alpha * top + (1 - alpha) * back
    q = top + (base - top) * f(0, 0.38 if width == 1 else 0.11) + f(-6, 5)
    b0 = base + f(-7, 7)
    p0 = back + f(-7, 7)
    err = (0.32 if width == 1 else 0.21) + (0.004 * n if c() < 0.16 else 0.0006 * n)
    pivot = start + jitter(err)
    u2 = u + jitter(0.020)
    v2 = v + jitter(0.020)
    x = features(bg, pivot, u2, v2, n, a, b, sign, q, b0, p0, night)
    y = np.array([d1, d2], np.float32) / 0.003 + 4
    if reject:
        y[:] = 0
    return x, y


class Cases:
    def __init__(self, count, seed):
        self.count = count
        self.seed = seed

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        return sample(self.seed + i)


def train():
    import argparse

    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=308526701)
    parser.add_argument("--batch", type=int, default=40)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rate", type=float, default=0.0026)
    parser.add_argument("--tune", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    model = net()
    if args.tune:
        model.load_state_dict(torch.load(args.tune, map_location="cpu", weights_only=True))
    model.to(args.device)
    loader = torch.utils.data.DataLoader(
        Cases(args.steps * args.batch, args.seed), batch_size=args.batch, num_workers=args.workers
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.rate)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, args.rate, total_steps=args.steps, pct_start=0.056
    )
    rows = torch.arange(40, device=args.device)
    t = time.monotonic()
    print("parameters", sum(v.numel() for v in model.parameters()), time.monotonic(), flush=True)
    for i, (x, y) in enumerate(loader, 1):
        x, y = x.to(args.device), y.to(args.device)
        p = model(x).squeeze(-1)
        label = torch.softmax(-0.5 * ((rows - y[:, :, None]) / 0.66) ** 2, -1)
        opt.zero_grad(set_to_none=True)
        loss = -(label * torch.log_softmax(p, -1)).sum(-1).mean()
        loss.backward()
        opt.step()
        sched.step()
        if i in (1, 10, 50) or i % 250 == 0:
            print(
                i,
                round(time.monotonic() - t, 2),
                round(loss.item(), 3),
                round((p.argmax(-1) - y).abs().mean().item(), 3),
                flush=True,
            )
        if i % 1000 == 0 or i == args.steps:
            torch.save(model.state_dict(), args.output / f"{i:06d}.pt")


if __name__ == "__main__":
    train()
