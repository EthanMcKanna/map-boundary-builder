"""Learn the visibility of a neutral wash under symbols and lettering.

Generate both local views of cutouts and full boundaries. No basemap tiles,
real screenshots, or evaluation fixtures are used. Targets come from the
paint masks before streets, symbols and typography are composed.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from map_boundary_builder.tonal import features
from tools.train_detail import Detail, annotate, outline, shift


def sample(seed, size, tune=False):
    rng = random.Random(seed)
    choose, integer, uniform, draw = rng.choice, rng.randint, rng.uniform, rng.random
    local = draw() < (0.89 if tune else 0.62)
    scale = choose((1, 1, 2, 2, 3, 4) if local else (1, 2, 3, 4, 5, 6))
    n = scale * size

    def coord():
        return integer(0, n - 1), integer(0, n - 1)

    def value(level, spread=0):
        return shift((level,) * 3, [integer(-spread, spread) for _ in range(3)])

    invert = draw() < 0.50
    paper = integer(11, 66)
    ink = integer(181, 252)
    alpha = uniform(0.145, 0.47)
    fill = paper + alpha * (ink - paper)
    base = value(paper, choose([0, 0, 1, 4, 9]))
    x = np.full((n, n, 3), base, np.uint8)
    for _ in range(integer(3, 20)):
        axes = (integer(4, n // 4), integer(3, n // 6))
        cv2.ellipse(
            x,
            coord(),
            axes,
            integer(0, 180),
            0,
            360,
            value(paper + integer(-11, 24), integer(0, 9)),
            -1,
            cv2.LINE_AA,
        )
    # Long regular streets and partial grids, including very light road
    # networks that contain elements brighter than the overlay stroke.
    detailed = tune and local
    for _ in range(integer(1, 4)):
        angle = uniform(0, math.pi)
        a, b = math.cos(angle), math.sin(angle)
        pitch = max(3, round(scale * uniform(2.5, 22 if local else 10)))
        contrast = choose([integer(7, 38), integer(17, 107), integer(67, 245)])
        road = value(paper + contrast, choose([0, 0, 1, 9]))
        weight = max(1, round(scale * uniform(0.14, 1.16)))
        if detailed and draw() < 0.62:
            weight = max(1, round(scale * uniform(0.13, 0.74)))
            road = value(paper + choose([integer(9, 44), integer(98, 236)]), choose([0, 0, 1, 5]))
            pitch = max(5, round(scale * uniform(4.8, 35)))
        for d in range(-int(n * 0.75), int(n * 0.75), pitch):
            if draw() < 0.19:
                continue
            cx = n * 0.5 - d * b
            cy = n * 0.5 + d * a
            start = uniform(-0.85, -0.34)
            end = uniform(0.22, 0.85)
            cv2.line(
                x,
                (round(cx + n * a * start), round(cy + n * b * start)),
                (round(cx + n * a * end), round(cy + n * b * end)),
                road,
                weight,
                cv2.LINE_AA,
            )
    for _ in range(integer(0, 19)):
        cv2.line(
            x,
            coord(),
            coord(),
            value(paper + integer(-26, 95), integer(0, 14)),
            integer(1, scale + 1),
            cv2.LINE_AA,
        )

    radius = uniform(0.85, 1.85) if local else uniform(0.31, 0.64)
    cx, cy = n * uniform(0.42, 0.58), n * uniform(0.42, 0.58)
    shell = outline(rng, cx, cy, radius * n, radius * n * uniform(0.78, 1.11), uniform(0.05, 0.25))
    gap = np.zeros((n, n), np.uint8)
    island = np.zeros_like(gap)
    area = cv2.fillPoly(np.zeros_like(gap), [shell], 255)
    gx = int(cx + uniform(-0.15, 0.15) * n)
    gy = int(cy + uniform(-0.15, 0.15) * n)
    target = uniform(0.104, 0.382) if local else uniform(0.034, 0.146)
    a = target * n
    b = a * uniform(0.52, 1.05)
    coords = [shell]
    if detailed:
        gx = round(n * uniform(0.39, 0.61))
        gy = round(n * uniform(0.39, 0.61))
        a = uniform(0.13, 0.37) * n
        b = a * uniform(0.63, 1.2)
    inside = draw() < (0.85 if detailed else 0.74 if local else 0.64)
    if inside:
        hole = outline(rng, gx, gy, a, b, uniform(0.055, 0.23))
        cv2.fillPoly(gap, [hole], 255)
        gap &= area
        coords.append(hole)
        if draw() < 0.485:
            ratio = uniform(0.17 if detailed else 0.14, 0.53)
            ix = gx + uniform(-0.22, 0.22) * a
            iy = gy + uniform(-0.22, 0.22) * b
            part = outline(
                rng, ix, iy, a * ratio, b * ratio * uniform(0.68, 1.23), uniform(0.035, 0.19)
            )
            cv2.fillPoly(island, [part], 255)
            island &= gap
            coords.append(part)
        area[gap != 0] = 0
        area |= island
    accent = value(ink, integer(0, 5))
    cv2.copyTo(cv2.addWeighted(x, 1 - alpha, np.full_like(x, accent), alpha, 0), area, x)
    pen = max(1, round(scale * uniform(0.42, 4.4 if local else 1.61)))
    paint = coords if draw() < 0.84 else coords[:1]
    if draw() < 0.06:
        paint = []
    if detailed:
        paint = coords if draw() < 0.78 else coords[:1]
        pen = max(1, round(scale * uniform(0.35, 2.6)))
    over = draw() < 0.19
    if not over:
        cv2.polylines(x, paint, True, accent, pen, cv2.LINE_AA)
    pig = value(integer(152, 252), integer(0, 22))
    halo = value(integer(0, 53), integer(0, 13))
    letters = [
        "Barton",
        "Wells",
        "Sierra",
        "Township",
        "Plaza",
        "Crossing",
        "Sunset",
        "Palmas",
        "Rocky",
        "City",
        "Boulevard",
        "Canyon",
        "Bay",
        "Stone",
        "Hill",
        "Palace",
        "College",
        "Farms",
        "Market",
    ]
    for j in range(integer(0, 4) if local else integer(4, 17)):
        xx, yy = coord()
        if j == 0 and draw() < 0.8:
            xx = gx + round(uniform(-0.5, 0.5) * a)
            yy = gy + round(uniform(-0.43, 0.43) * b)
        ht = max(7, round(n * uniform(0.056, 0.207) if local else n * uniform(0.015, 0.067)))
        width = round(uniform(0, 0.16) * ht)
        word = choose(letters)
        annotate(x, xx, yy, word.upper() if draw() < 0.24 else word, ht, width, pig, halo)
    if detailed and draw() < 0.82:
        mark = value(integer(147, 238), integer(0, 24))
        border = value(integer(1, 49), integer(0, 12))
        height = max(8, round(n * uniform(0.055, 0.194)))
        thickness = max(1, round(height * uniform(0.039, 0.166)))
        label = choose(letters)
        annotate(
            x,
            gx + int(a * uniform(-0.35, 0.35)),
            gy + int(b * uniform(-0.41, 0.41)),
            label,
            height,
            thickness,
            mark,
            border,
        )
    if detailed and draw() < 0.36:
        # Opaque targets can be in the same ink as a genuine island.
        # Include haloes, outlines, dots, concentric rings and roundels.
        pos = (gx + int(a * uniform(-0.5, 0.5)), gy + int(b * uniform(-0.5, 0.5)))
        radius = max(4, round(uniform(0.11, 0.48) * min(a, b)))
        body = choose((accent, accent, value(integer(100, 254)), pig))
        white = choose((value(integer(225, 255)), value(integer(0, 28)), halo))
        cv2.circle(x, pos, radius, white, -1, cv2.LINE_AA)
        cv2.circle(x, pos, round(radius * uniform(0.55, 0.94)), body, -1, cv2.LINE_AA)
        if draw() < 0.85:
            cv2.circle(x, pos, round(radius * uniform(0.2, 0.52)), white, -1, cv2.LINE_AA)
        if draw() < 0.32:
            cv2.circle(x, pos, round(radius * 0.14), body, -1, cv2.LINE_AA)
    if draw() < 0.56:
        for j in range(integer(1, 3)):
            center = (gx, gy) if not j and draw() < 0.63 else coord()
            px, py = center
            r = max(3, int(n * uniform(0.013, 0.116 if local else 0.042)))
            color = choose(
                [
                    value(integer(0, 255)),
                    tuple(integer(0, 255) for _ in range(3)),
                    pig,
                    accent,
                    halo,
                ]
            )
            if draw() < 0.5:
                cv2.circle(x, center, r, color, -1, cv2.LINE_AA)
                cv2.circle(x, center, round(uniform(0.45, 0.90) * r), halo, -1, cv2.LINE_AA)
                cv2.circle(
                    x, center, round(uniform(0.16, 0.38) * r), choose([color, pig]), -1, cv2.LINE_AA
                )
            else:
                poly = np.int32(
                    [
                        (px - r, py - r),
                        (px + r, py - r),
                        (px + r, py + r // 2),
                        (px, py + r),
                        (px - r, py + r // 2),
                    ]
                )
                cv2.fillPoly(x, [poly], color, cv2.LINE_AA)
                cv2.polylines(x, [poly], True, pig, max(1, r // 9), cv2.LINE_AA)
                annotate(x, px, py, str(integer(1, 999)), max(6, r), max(1, r // 9), pig, halo)
    if over:
        cv2.polylines(x, paint, True, accent, pen, cv2.LINE_AA)

    y = np.stack([area, gap, island], axis=-1)
    if invert:
        x = 255 - x
        paper, fill = 255 - paper, 255 - fill
    if scale > 1:
        x = cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)
        y = cv2.resize(y, (size, size), interpolation=cv2.INTER_AREA)
    if detailed and draw() < 0.54:
        # The input to local inference may be a resampled thumbnail.
        small = integer(28, size)
        x = cv2.resize(x, (small, small), interpolation=cv2.INTER_AREA)
        if draw() < 0.82:
            q = integer(43, 97)
            x = cv2.imdecode(
                cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR
            )
        x = cv2.resize(x, (size, size), interpolation=choose([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    elif draw() < 0.5:
        q = integer(44, 97)
        x = cv2.imdecode(
            cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR
        )
    error = abs(fill - paper)
    return features(x, paper + uniform(-0.12, 0.12) * error, fill + uniform(-0.19, 0.19) * error), y


class Scenes(torch.utils.data.Dataset):
    def __init__(self, args):
        self.args = args

    def __len__(self):
        return self.args.batch * self.args.steps

    def __getitem__(self, i):
        return sample(self.args.seed + i, self.args.side, self.args.tune is not None)


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    model = Detail(4).to(args.device)
    rate = 0.004
    if args.tune:
        model.load_state_dict(torch.load(args.tune, map_location="cpu", weights_only=True))
        rate = 0.00135
    opt = torch.optim.AdamW(model.parameters(), lr=rate)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, rate, args.steps, pct_start=0.08)
    stream = torch.utils.data.DataLoader(
        Scenes(args), batch_size=args.batch, num_workers=args.workers
    )
    start = time.monotonic()
    average = torch.zeros(3, device=args.device)
    for i, (x, y) in enumerate(stream, 1):
        target = y.to(args.device).float().permute(0, 3, 1, 2).contiguous() / 255
        logits = model(x.to(args.device))
        border = F.max_pool2d(target, 5, 1, 2) + F.max_pool2d(-target, 5, 1, 2)
        error = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        parts = (error * (1 + 2 * border)).mean(dim=(0, 2, 3))
        loss = parts[0] + parts[1] * 0.65 + parts[2] * 1.1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lr.step()
        average += parts.detach()
        if i % 200 == 0:
            print(
                i,
                np.round(average.cpu().numpy() / 200, 4),
                round(time.monotonic() - start, 1),
                flush=True,
            )
            average.zero_()
        if i % args.save_every == 0 or i == args.steps:
            path = args.output / f"{i:06}.pt"
            torch.save(model.state_dict(), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--steps", type=int, default=18000)
    parser.add_argument("--batch", type=int, default=14)
    parser.add_argument("--seed", type=int, default=18435771)
    parser.add_argument("--side", type=int, default=112)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--tune", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    cv2.setNumThreads(1)
    train(parser.parse_args())
