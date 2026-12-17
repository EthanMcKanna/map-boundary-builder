"""Learn local distinctions between overprinting and nested map faces.

The two views of each generated scene have identical lettering, points,
and streets. Only a material change inside the opening differs. No map
screenshots, benchmark fixtures, or catalog geometries are read.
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
from PIL import Image, ImageDraw
from torch.nn import functional as F

from map_boundary_builder.inclusions import features
from tools.train_detail import Detail, font_at, outline, shift


def scene(seed, size, refine=False):
    rng = random.Random(seed)
    choose, draw, uniform, integer = rng.choice, rng.random, rng.uniform, rng.randint
    focus = refine and draw() < 0.76
    tune = focus or draw() < 0.69
    scale = choose([1, 1, 1, 2, 2, 3])
    n = scale * size

    def position():
        return integer(0, n - 1), integer(0, n - 1)

    def neutral(y, spread=0):
        return shift([y] * 3, [integer(-spread, spread) for _ in range(3)])

    color = draw() < 0.62
    paper = integer(12, 66)
    base = neutral(paper, choose([0, 1, 3, 8, 11]) if color else choose([0, 0, 0, 4]))
    ink = neutral(integer(166, 251), integer(0, 4))
    if color:
        ink = tuple(rng.sample([integer(7, 108), integer(68, 210), integer(190, 253)], 3))
    alpha = uniform(0.12, 0.57) if color else uniform(0.145, 0.5)
    board = np.full((n, n, 3), base, np.uint8)
    # Fine background texture and broad parks.
    for _ in range(integer(1, 15)):
        cv2.ellipse(
            board,
            position(),
            (integer(2, n // 4), integer(2, n // 6)),
            integer(0, 180),
            0,
            360,
            neutral(paper + integer(-9, 22), integer(0, 11) if color else 2),
            -1,
            cv2.LINE_AA,
        )
    if focus:
        # The aperture can fall right over a park or a wide major road.
        for _ in range(integer(1, 6)):
            center = (round(n * uniform(0.27, 0.73)), round(n * uniform(0.24, 0.76)))
            axes = (round(n * uniform(0.025, 0.31)), round(n * uniform(0.02, 0.20)))
            bias = integer(-6, 36)
            if color:
                park = shift(
                    base, [bias + integer(-22, 6), bias + integer(-3, 21), bias + integer(-13, 24)]
                )
            else:
                park = neutral(paper + bias, 2)
            cv2.ellipse(board, center, axes, integer(0, 179), 0, 360, park, -1, cv2.LINE_AA)
    pitch = uniform(0.075, 0.31)
    theta = uniform(0, math.pi)
    for j in range(integer(1, 4)):
        angle = theta + j * math.pi / 2 + uniform(-0.19, 0.19)
        c, s = math.cos(angle), math.sin(angle)
        road = neutral(
            paper + choose([integer(3, 41), integer(25, 126), integer(86, 210)]),
            choose([0, 0, 4, 9]) if color else 1,
        )
        weight = max(1, round(scale * uniform(0.15, 1.68)))
        for u in np.arange(-0.71, 0.71, pitch * uniform(0.68, 1.19)):
            if draw() < 0.21:
                continue
            x = n * (0.5 - s * u)
            y = n * (0.5 + c * u)
            a, b = choose([(-1, 1), (-1, 1), (-1, uniform(-0.4, 0.65)), (uniform(-0.65, 0.4), 1)])
            cv2.line(
                board,
                (round(x + a * n * c), round(y + a * n * s)),
                (round(x + b * n * c), round(y + b * n * s)),
                road,
                weight,
                cv2.LINE_AA,
            )
    for _ in range(integer(0, 7)):
        road = neutral(paper + integer(-14, 192), 16 if color else 1)
        cv2.line(board, position(), position(), road, integer(1, scale * 2), cv2.LINE_AA)
    if focus:
        for _ in range(integer(1, 6)):
            path = np.int32([position() for _ in range(integer(2, 5))])
            level = integer(-19, 59)
            road = shift(base, [level + integer(-7, 7) for _ in range(3)])
            cv2.polylines(board, [path], False, road, integer(1, 3 * scale), cv2.LINE_AA)
    # A gap and a displaced fragment of paint inside it.
    aperture = draw() < 0.89
    x, y = round(n * uniform(0.43, 0.57)), round(n * uniform(0.43, 0.57))
    a = uniform(0.173, 0.30) * n
    b = a * uniform(0.6, 1.16)
    if draw() < 0.5:
        a, b = b, a
    hole = outline(rng, x, y, a, b, uniform(0.035, 0.19))
    gap = np.zeros((n, n), np.uint8)
    if aperture:
        cv2.fillPoly(gap, [hole], 255)
    ratio = uniform(0.22, 0.54)
    x1 = x + uniform(-0.33, 0.33) * a
    y1 = y + uniform(-0.33, 0.33) * b
    radius = ratio * math.sqrt(a * b)
    if focus:
        a1 = uniform(-0.23, 0.23)
        b1 = uniform(-0.23, 0.23)
        x1 = x + a1 * a
        y1 = y + b1 * b
        radius = uniform(0.24, 0.49) * math.sqrt(a * b)
    piece = outline(
        rng, x1, y1, radius * uniform(0.76, 1.16), radius * uniform(0.73, 1.15), uniform(0.03, 0.23)
    )
    island = cv2.fillPoly(np.zeros_like(gap), [piece], 255)
    island &= cv2.erode(gap, np.ones((max(2, 2 * scale),) * 2, np.uint8))
    if tune:
        # Parks, relief patches and tinted road casings can occupy the
        # centre of an unpainted hole. They are present in both views.
        if draw() < 0.5:
            center = (x + round(a * uniform(-0.56, 0.56)), y + round(b * uniform(-0.54, 0.54)))
            axes = (round(a * uniform(0.18, 0.71)), round(b * uniform(0.20, 0.66)))
            spread = choose([7, 14, 19, 24, 43]) if color else 1
            park = neutral(paper + integer(-13, 31), spread)
            cv2.ellipse(board, center, axes, integer(0, 179), 0, 360, park, -1, cv2.LINE_AA)
        if color and draw() < 0.52:
            for _ in range(integer(1, 4)):
                angle = uniform(-1.5, 1.5)
                dx, dy = round(0.67 * n * math.cos(angle)), round(0.67 * n * math.sin(angle))
                xx = x + round(a * uniform(-0.73, 0.73))
                yy = y + round(b * uniform(-0.85, 0.85))
                street = choose([ink, neutral(integer(48, 231), 78)])
                cv2.line(
                    board,
                    (xx - dx, yy - dy),
                    (xx + dx, yy + dy),
                    street,
                    integer(1, 4 * scale),
                    cv2.LINE_AA,
                )
    wash = cv2.addWeighted(board, 1 - alpha, np.full_like(board, ink), alpha, 0)
    pin = ink if draw() < 0.74 else neutral(integer(150, 248), integer(0, 6))
    width = max(1, round(scale * uniform(0.32, 4.2)))
    borders = draw() < 0.82
    pen = draw() < 0.89
    if tune:
        pen = borders and draw() < 0.91
        if draw() < 0.6:
            pin = ink
    if focus and draw() < 0.87:
        pin = ink
        pen = draw() < 0.95
        width = max(1, round(scale * uniform(0.4, 2.2)))
        borders = draw() < 0.89
    # Draw all occluding material once.
    typography = Image.new("RGBA", (n, n))
    drawtext = ImageDraw.Draw(typography)
    names = [
        "Oakland",
        "Valley Park",
        "River",
        "Tribune",
        "12",
        "Harbor",
        "Maple",
        "Road",
        "West End",
        "Bay",
        "Pine",
        "Falls",
        "Shore",
        "Downtown",
        "Heath",
        "Village",
        "Grant",
        "Abbey",
        "219",
        "High St",
        "Selby",
        "Springdale",
        "Cherry",
        "Museum",
        "Market",
        "Windsor",
    ]
    invert = draw() < 0.5
    lettering = integer(1, 4) if draw() < 0.87 else 0
    if tune and draw() < 0.55:
        lettering = 1
    if focus and draw() < 0.84:
        lettering = 1
    for j in range(lettering):
        ix, iy = position()
        if not j:
            ix = x + round(a * uniform(-0.5, 0.5))
            iy = y + round(b * uniform(-0.43, 0.43))
        tint = choose((0, 0, 5, 15, 24))
        face = neutral(integer(123, 250), tint)
        halo = neutral(integer(0, 68), choose([0, 0, 8]))
        if draw() < 0.24:
            face, halo = halo, face
        ht = max(8, round(n * uniform(0.052, 0.207)))
        sw = round(ht * uniform(0.012, 0.156))
        if tune and not j and draw() < 0.74:
            ht = max(9, round(uniform(0.27, 0.82) * min(a, b)))
            sw = max(1, round(ht * uniform(0.047, 0.15)))
            ix = x + round(a * uniform(-0.48, 0.48))
            iy = y + round(b * uniform(-0.36, 0.36))
        if focus:
            face = neutral(integer(153, 231), integer(0, 17))
            halo = neutral(integer(0, 39), integer(0, 8))
            ht = max(8, round(uniform(0.22, 0.72) * min(a, b)))
            sw = max(1, round(ht * uniform(0.044, 0.15)))
            ix = x + round(a * uniform(-0.33, 0.33))
            iy = y + round(b * uniform(-0.33, 0.33))
        label = choose(names)
        if draw() < 0.18:
            label = label.upper()
        if draw() < 0.76:
            drawtext.text(
                (ix, iy),
                label,
                fill=face,
                stroke_width=sw,
                stroke_fill=halo,
                anchor="mm",
                font=font_at(ht),
            )
        else:
            mask = np.zeros((n, n), np.uint8)
            font = choose([0, 2, 3])
            weight = max(1, round(ht * uniform(0.047, 0.13)))
            mag = cv2.getFontScaleFromHeight(font, max(4, round(ht * 0.78)), weight)
            (ww, hh), _ = cv2.getTextSize(label, font, mag, weight)
            for tone, bold in ((halo, weight + 2 * sw), (face, weight)):
                mask[:] = 0
                cv2.putText(
                    mask, label, (ix - ww // 2, iy + hh // 2), font, mag, 255, bold, cv2.LINE_AA
                )
                typography.paste(tone, (0, 0, n, n), Image.fromarray(mask))
    if draw() < 0.36:
        px = x + round(a * uniform(-0.74, 0.74))
        py = y + round(b * uniform(-0.64, 0.64))
        body = choose([ink, neutral(integer(140, 251)), tuple(integer(0, 255) for _ in range(3))])
        halo = choose([neutral(251), neutral(13), neutral(46)])
        r = max(3, round(min(a, b) * uniform(0.12, 0.59)))
        if focus and draw() < 0.75:
            px = x + round(a * uniform(-0.23, 0.23))
            py = y + round(b * uniform(-0.23, 0.23))
            r = max(3, round(min(a, b) * uniform(0.14, 0.39)))
            if draw() < 0.5:
                drawtext.polygon(
                    [(px - r, py), (px + r, py), (px, py + integer(r, 2 * r))], fill=body
                )
                drawtext.ellipse((px - r, py - r, px + r, py + r), fill=body)
                u = round(r * uniform(0.26, 0.60))
                drawtext.ellipse((px - u, py - u, px + u, py + u), fill=halo)
            else:
                for mul, tone in [
                    (1, halo),
                    (uniform(0.69, 0.90), body),
                    (uniform(0.25, 0.56), halo),
                ]:
                    u = round(mul * r)
                    drawtext.ellipse((px - u, py - u, px + u, py + u), fill=tone)
        elif draw() < 0.78:
            for mul, tone in [(1, body), (0.73, halo), (0.26, body)][: integer(1, 3)]:
                u = round(mul * r)
                drawtext.ellipse((px - u, py - u, px + u, py + u), fill=tone)
        else:
            drawtext.rounded_rectangle(
                (px - r, py - round(0.83 * r), px + r, py + round(0.83 * r)),
                max(1, r // 4),
                body,
                outline=halo,
                width=max(1, r // 8),
            )
            drawtext.text(
                (px, py), str(integer(0, 99)), fill=halo, font=font_at(max(6, r)), anchor="mm"
            )
    label = np.array(typography)
    mask = np.float32(label[..., 3:4]) / 255
    under = np.float32(label[..., :3]) * mask
    on_top = draw() < 0.18
    reduced = integer(25, size) if draw() < 0.52 else size
    q = integer(38, 97) if draw() < 0.72 else 0
    if focus and draw() < 0.45:
        reduced = integer(37, 79)
    # Estimate the two underlying materials with some measurement
    # error. Both views of the same map receive the exact same prior.
    bg = np.float32(base)
    fg = bg + alpha * (np.float32(ink) - bg)
    if invert:
        bg, fg = 255 - bg, 255 - fg
    for v in (bg, fg):
        v += uniform(-6, 6)
        if color:
            v += np.float32([uniform(-3, 3) for _ in range(3)])
    if draw() < 0.06:
        fg = bg
    items = []
    for active in (False, True):
        pixels = board.copy()
        layer = gap.copy()
        if active:
            layer &= ~island
        cv2.copyTo(wash, cv2.bitwise_not(layer), pixels)
        paths = [hole] if aperture and borders else []
        if active and pen and aperture:
            paths = paths + [piece]
        if not on_top:
            cv2.polylines(pixels, paths, True, pin, width, cv2.LINE_AA)
        pixels = np.uint8(pixels * (1 - mask) + under)
        if on_top:
            cv2.polylines(pixels, paths, True, pin, width, cv2.LINE_AA)
        if invert:
            pixels = 255 - pixels
        if reduced != n:
            pixels = cv2.resize(pixels, (reduced, reduced), interpolation=cv2.INTER_AREA)
        if q:
            pixels = cv2.imdecode(cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
        if reduced != size:
            pixels = cv2.resize(pixels, (size, size), interpolation=cv2.INTER_LINEAR)
        truth = np.stack((gap, island if active else np.zeros_like(island)), axis=2)
        if scale != 1:
            truth = cv2.resize(truth, (size, size), interpolation=cv2.INTER_AREA)
        items.append((features(pixels, bg, fg), truth, int(active and aperture)))
    return tuple(np.stack(q) for q in zip(*items))


class Scenes(torch.utils.data.Dataset):
    def __init__(self, args):
        self.args = args

    def __len__(self):
        return self.args.batch * self.args.steps

    def __getitem__(self, k):
        return scene(self.args.seed + k, self.args.side, self.args.tune is not None)


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    model = Detail(8).to(args.device)
    rate = 0.003
    if args.tune:
        model.load_state_dict(torch.load(args.tune, map_location="cpu", weights_only=True))
        rate = 0.0007
    opt = torch.optim.AdamW(model.parameters(), lr=rate)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, rate, args.steps, pct_start=0.07)
    data = torch.utils.data.DataLoader(
        Scenes(args), batch_size=args.batch, num_workers=args.workers
    )
    start = time.monotonic()
    avg = torch.zeros(4, device=args.device)
    for i, (x, y, c) in enumerate(data, 1):
        x = x.flatten(0, 1).to(args.device)
        target = y.flatten(0, 1).permute(0, 3, 1, 2).to(args.device).float() / 255
        label = c.flatten().float().to(args.device)
        logits = model(x)
        borders = F.max_pool2d(target, 5, 1, 2) + F.max_pool2d(-target, 5, 1, 2)
        err = F.binary_cross_entropy_with_logits(logits[:, :2], target, reduction="none")
        parts = (err * (1 + 2 * borders)).mean((0, 2, 3))
        evidence = logits[:, 2].mean((1, 2))
        classification = F.binary_cross_entropy_with_logits(evidence, label)
        loss = parts[0] + 2 * parts[1] + 0.135 * classification
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lr.step()
        avg += torch.stack(
            [*parts, classification, ((evidence > 0) != label).float().mean()]
        ).detach()
        if i % 200 == 0:
            print(
                i,
                np.round(avg.cpu().numpy() / 200, 4),
                round(time.monotonic() - start, 1),
                flush=True,
            )
            avg.zero_()
        if i % args.save == 0 or i == args.steps:
            torch.save(model.state_dict(), args.output / f"{i:06d}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tune", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=32000)
    parser.add_argument("--side", type=int, default=96)
    parser.add_argument("--seed", type=int, default=2571837609)
    parser.add_argument("--save", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args())
