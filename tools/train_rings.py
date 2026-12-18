"""Estimate the hierarchy of outlines on an untinted map."""

import argparse
import math
import random
import string
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from map_boundary_builder.linework import features
from tools.train_linework import Contour, paper


def layer(seed, side):
    """Draw a map and the three nested masks before adding type and compression."""
    randomizer = random.Random(seed)
    noise = np.random.default_rng(seed)
    pick, integer, uniform, chance = (
        randomizer.choice,
        randomizer.randint,
        randomizer.uniform,
        randomizer.random,
    )
    n = round(side * pick([1.0, 1.4, 1.73, 2.1, 2.44, 2.74, 3.0, 3.2, 3.6, 3.8, 4.1]))
    light = chance() < 0.51
    level = integer(185, 255) if light else integer(9, 64)
    polarity = -1 if light else 1

    def hue(y, spread=3):
        return tuple(max(0, min(255, y + integer(-spread, spread))) for _ in range(3))

    def pen():
        return tuple(randomizer.sample([integer(12, 85), integer(64, 195), integer(158, 251)], 3))

    def where():
        return integer(0, n), integer(0, n)

    background = hue(level, pick([0, 0, 1, 5, 13]))
    board = np.full((n, n, 3), background, np.uint8)
    for _ in range(integer(0, 39)):
        axes = (integer(5, n // 6), integer(5, n // 8))
        cv2.ellipse(
            board,
            where(),
            axes,
            integer(0, 180),
            0,
            360,
            hue(level + integer(-9, 40) * polarity, integer(0, 22)),
            -1,
            cv2.LINE_AA,
        )
    if chance() < 0.52:
        tile = paper(integer(0, 149))
        length = integer(210, 608)
        y = integer(0, 608 - length)
        x = integer(0, 912 - length)
        gray = cv2.cvtColor(tile[y : y + length, x : x + length], cv2.COLOR_RGB2GRAY)
        offset = round(float(np.median(gray[::9, ::9])))
        gray = cv2.resize(gray, (n, n))
        weight = pick([1, -1]) * uniform(0.12, 0.84)
        board = cv2.addWeighted(
            board, 1, cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), weight, -offset * weight
        )
    gray = chance() < 0.49
    # Vary the pitch of independent street grids.
    for theta in [uniform(-0.5, 0.5), uniform(0.95, 2.2), uniform(0.2, 2.8)]:
        space = integer(n // 50, n // 5)
        c, s = math.cos(theta), math.sin(theta)
        for i in range(-n, n, space):
            if chance() < 0.2:
                continue
            y = i + integer(-space // 4, space // 4)
            p = [(round(n / 2 + c * x - s * y), round(n / 2 + s * x + c * y)) for x in (-n, n)]
            cv2.line(
                board, *p, hue(level + polarity * integer(-19, 64), 8), integer(1, 3), cv2.LINE_AA
            )
    for _ in range(integer(0, 13)):
        cv2.polylines(
            board,
            [np.int32([where() for _ in range(integer(2, 5))])],
            False,
            hue(level + integer(-43, 145) * polarity, 15),
            integer(1, 6),
            cv2.LINE_AA,
        )
    if gray:
        board = cv2.cvtColor(cv2.cvtColor(board, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    ink = (
        pen()
        if chance() < 0.49
        else hue(integer(0, 105) if light else integer(135, 255), pick([0, 0, 4]))
    )

    def outline(point, radius, arc=True):
        m = integer(7, 26) if arc and chance() < 0.79 else integer(4, 10)
        a = (np.arange(m) + noise.uniform(-0.23, 0.23, m)) * math.tau / m + uniform(0, 6)
        delta = uniform(0.014, 0.19)
        radii = noise.uniform(1 - delta, 1 + delta, m) * radius
        points = np.column_stack([radii * np.cos(a), radii * np.sin(a)])
        if chance() < 0.16:
            points /= np.max(np.abs(points), axis=1, keepdims=True) / radius
        angle = uniform(-3, 3)
        c, s = math.cos(angle), math.sin(angle)
        points = points @ [[c, -s], [s, c]]
        points[:, 0] *= uniform(0.78, 1.12)
        return np.int32(np.rint(point + points))

    mask = np.zeros((n, n, 3), np.uint8)
    center = np.array([uniform(0.375, 0.625), uniform(0.365, 0.635)]) * n
    radius = n * uniform(0.24, 0.47)
    outer = outline(center, radius)
    lines = [outer]
    places = []
    active = chance() > 0.045
    thickness = max(1, round(n * uniform(0.0018, 0.009)))
    # Channels are cumulative. Every island is also inside an opening
    # and the outer shell. This keeps the outer edge a continuous target.
    if active:
        cv2.fillPoly(mask, [outer], (255, 0, 0))
        openings = pick([0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3])
        start = uniform(0, math.tau)
        for i in range(openings):
            angle = start + math.tau * (i + uniform(-0.09, 0.09)) / openings
            r = radius * uniform(0.109, 0.31 if openings < 3 else 0.23)
            distance = radius * uniform(0.04 if openings == 1 else 0.29, 0.54)
            loc = center + distance * np.array([math.cos(angle), math.sin(angle)])
            if cv2.pointPolygonTest(outer, tuple(loc), True) < 1.13 * r:
                continue
            if any(np.linalg.norm(loc - q) < 1.20 * (r + v) for q, v in places):
                continue
            places.append((loc, r))
            inner = outline(loc, r, False)
            lines.append(inner)
            cv2.fillPoly(mask, [inner], (255, 255, 0))
            if chance() < 0.54 and r > max(thickness * 2.8, 9):
                inside = outline(loc + noise.uniform(-0.13, 0.13, 2) * r, r * uniform(0.25, 0.53))
                if (
                    min(cv2.pointPolygonTest(inner, tuple(map(float, v)), True) for v in inside)
                    > thickness
                ):
                    cv2.fillPoly(mask, [inside], (255, 255, 255))
                    lines.append(inside)
        if chance() < 0.20:
            tint = cv2.addWeighted(board, 0.89, np.full_like(board, ink), 0.11, 0)
            cv2.copyTo(tint, mask[:, :, 0] - mask[:, :, 1] + mask[:, :, 2], board)
        cv2.polylines(
            board,
            lines,
            True,
            ink,
            thickness,
            pick([cv2.LINE_AA, cv2.LINE_AA, cv2.LINE_AA, cv2.LINE_8]),
        )
    else:
        cv2.polylines(board, [outer[: len(outer) // 2]], False, ink, thickness, cv2.LINE_AA)
    for _ in range(integer(0, 4)):
        pt = where()
        if chance() < 0.6:
            cv2.circle(board, pt, integer(2, max(4, n // 45)), pen(), integer(1, 3), cv2.LINE_AA)
    # Captions can cross the outer ink or conceal an internal ring.
    positions = [np.float32(where()) for _ in range(integer(0, 9))]
    for q, r in places:
        if chance() < 0.69:
            positions.append(q + noise.uniform(-1.1, 1.1, 2) * r)
    if chance() < 0.61:
        positions.append(center + noise.uniform(-0.24, 0.24, 2) * radius)
    if chance() < 0.22:
        positions.append(pick(outer))
    for q in positions:
        text = "".join(randomizer.choices(string.ascii_letters + " ", k=integer(2, 12)))
        f = pick([0, 0, 2, 3, 5])
        h = round(n * uniform(0.011, 0.036))
        width = max(1, round(h * uniform(0.054, 0.145)))
        scale = cv2.getFontScaleFromHeight(f, max(5, h), width)
        length = cv2.getTextSize(text, f, scale, width)[0][0]
        origin = tuple(np.int32(q + [-length / 2, h / 2]))
        if chance() < 0.74:
            cv2.putText(
                board, text, origin, f, scale, background, width + integer(1, 4), cv2.LINE_AA
            )
        cv2.putText(
            board,
            text,
            origin,
            f,
            scale,
            hue(integer(0, 119) if light else integer(153, 255), 5),
            width,
            cv2.LINE_AA,
        )
    if chance() < 0.18:
        board = cv2.GaussianBlur(board, (3, 3), uniform(0.28, 1.25))
    if chance() < 0.25:
        m = round(uniform(0.60, 1.8) * side)
        board = cv2.resize(board, (m, m), interpolation=cv2.INTER_AREA)
    if chance() < 0.65:
        data = cv2.imencode(".jpg", board[:, :, ::-1], [1, integer(40, 97)])[1]
        board = cv2.imdecode(data, 1)[:, :, ::-1].copy()
    return cv2.resize(board, (side, side), interpolation=cv2.INTER_AREA), cv2.resize(
        mask, (side, side), interpolation=cv2.INTER_AREA
    )


class Samples(torch.utils.data.Dataset):
    def __init__(self, count):
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        rgb, mask = layer(823506463 + index, 192)
        return features(rgb), mask.transpose(2, 0, 1).copy()


def fit(args):
    torch.manual_seed(823506463)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    device = args.device
    rate = 0.0015
    steps = 18000
    batch = 10
    net = Contour()
    net.load_state_dict(torch.load(args.linework, map_location="cpu", weights_only=True))
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=rate)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, rate, steps, pct_start=0.09)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    it = torch.utils.data.DataLoader(
        Samples(steps * batch), batch_size=batch, num_workers=args.workers
    )
    total = torch.zeros(4, device=device)
    # Smaller islands are rare compared to the exterior.
    weights = torch.tensor([1, 4, 9], device=device)
    stamp = time.monotonic()
    for i, (x, y) in enumerate(it, 1):
        x = x.to(device)
        y = y.to(device).float() / 255
        z = net(x)
        edge = F.max_pool2d(y, 5, 1, 2) + F.max_pool2d(-y, 5, 1, 2)
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        p = z.sigmoid()
        dice = 1 - (2 * (p * y).sum((2, 3)) + 1) / ((p + y).sum((2, 3)) + 1)
        err = (bce * (1 + 4 * edge + 3 * y)).mean((0, 2, 3))
        per = err * weights + 0.27 * dice.mean(0)
        loss = per.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        total += torch.cat((loss[None], per)).detach()
        if i == 5 or i % 100 == 0:
            print(
                i,
                *[round(v / (5 if i == 5 else 95 if i == 100 else 100), 5) for v in total.tolist()],
                round(time.monotonic() - stamp, 1),
                flush=True,
            )
            total.zero_()
        if i % 2000 == 0:
            torch.save(net.state_dict(), out / f"{i:06}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linework", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=3)
    fit(parser.parse_args())
