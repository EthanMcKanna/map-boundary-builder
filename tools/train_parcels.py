"""Recover a layer of tinted parcels from small or compressed maps.

Training draws independent sheets of irregular lots, pavement, lettering,
shading and exclusions. The first two outputs distinguish coverage from
the surface of a lot. A third tests whether this interpretation applies.
No source imagery or evaluation scenes are used for training.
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
import torch.nn.functional as F

from tools.train_detail import Detail, outline


def jpg(rgb, quality):
    buffer = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def sample(seed, size, difficult=False):
    rng = random.Random(seed)
    uniform, coin, dice = rng.uniform, rng.random, rng.randint
    generator = np.random.default_rng(seed)
    scale = rng.choice((1, 1, 1, 2, 2, 2, 3))
    if difficult:
        scale = rng.choice((2, 2, 2, 3, 3, 4))
    extent = size * scale
    day = coin() < 0.5
    level = uniform(207, 246) if day else uniform(27, 62)
    tone = generator.uniform(-9, 9, 3).astype(np.float32)
    paper = level + tone
    pavement = np.clip(
        paper + uniform(10, 27) * (1 if day else -1) + generator.uniform(-4, 4, 3), 0, 255
    )
    tiled = coin() < 0.79
    # Coverage is drawn first. It is independent of the axes and spacing of the streets.
    sheet = np.zeros((extent, extent), np.uint8)
    centers = []
    count = rng.choice((1, 1, 2, 2, 3, 4))
    for j in range(count):
        x, y = dice(0, extent), dice(0, extent)
        if count == 1:
            x, y = dice(extent // 5, 4 * extent // 5), dice(extent // 5, 4 * extent // 5)
        length = uniform(0.12, 0.56) * extent / (count**0.32)
        a, b = length * uniform(0.65, 1.27), length * uniform(0.65, 1.27)
        cv2.fillPoly(sheet, [outline(rng, x, y, a, b, uniform(0.04, 0.32))], j + 1)
        centers.append((x, y, min(a, b)))
    if difficult:
        # Many districts have no uncovered islands at all. When there
        # is a gap it need not lie at a region's centroid.
        if coin() < 0.28:
            centers = []
        for _ in range(dice(0, 3)):
            centers.append((dice(0, extent), dice(0, extent), uniform(0.12, 0.37) * extent))
    for x, y, span in centers:
        if coin() < 0.59 and span >= 13 * scale:
            r = uniform(0.14, 0.56) * span
            if difficult and coin() < 0.67:
                r = uniform(0.027, 0.089) * extent
            pos = (round(x + uniform(-0.34, 0.34) * span), round(y + uniform(-0.34, 0.34) * span))
            if coin() < 0.48:
                cv2.circle(sheet, pos, int(r), 0, -1)
            else:
                cv2.fillPoly(sheet, [outline(rng, *pos, r, r * uniform(0.52, 1.35))], 0)

    def pigment():
        h = dice(0, 179)
        s = dice(132, 255)
        v = dice(170, 255)
        c = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2RGB)[0, 0]
        return (c - paper) * uniform(0.27, 0.82) + paper

    colors = [paper, pigment()]
    for k in range(count - 1):
        colors.append(pigment() if coin() < 0.55 else colors[1])
    palette = np.float32(colors)
    y, x = np.indices(sheet.shape, dtype=np.float32)
    # Map a random oblique grid through local deformations before clipping
    # the sheet. Width and height, setback, blank lots and lighting vary.
    phi = uniform(0, math.pi)
    psi = phi + uniform(1.38, 1.76)
    period = uniform(2.4, 12) * scale
    setback = uniform(0.10, 0.45) * period
    if difficult:
        period = uniform(2.0, 9.5) * scale
        setback = uniform(0.11, 0.42) * period
    su = period * uniform(0.78, 1.82)
    sv = period

    def axis(theta, step):
        u = x * math.cos(theta) + y * math.sin(theta) + uniform(0, step)
        if coin() < 0.36:
            bend = generator.normal(0, 0.22 * step, (4, 4)).astype(np.float32)
            u += cv2.resize(bend, sheet.shape, interpolation=cv2.INTER_CUBIC)
        k = np.floor(u / step).astype(np.int32)
        return k, (u - k * step) >= setback

    u, keep_x = axis(phi, su)
    v, keep_y = axis(psi, sv)
    tiles = generator.uniform(-1, 1, (192, 192)).astype(np.float32)[u, v]
    lots = keep_x & keep_y & (tiles > uniform(-1, -0.84))
    if difficult:
        # Unpainted blocks are informative. Omitted blocks and empty
        # streets have the same colour both inside and outside the region.
        lots = keep_x & keep_y & (tiles > uniform(-1, -0.85))
        if coin() < 0.1:
            lots &= np.abs(tiles) > 0.07
    image = palette[sheet]
    if tiled:
        image[~lots] = pavement
        if difficult and coin() < 0.38:
            # Leave an avenue visible all the way through the layer.
            for _ in range(dice(1, 3)):
                ends = generator.integers(0, extent, (2, 2))
                cv2.line(image, tuple(ends[0]), tuple(ends[1]), tuple(pavement), dice(1, 3 * scale))
    else:
        # Hard negatives include regular street fields under a continuous wash.
        if coin() < 0.6:
            image[~lots] += uniform(-26, 28)
        for k in range(dice(3, 26)):
            start = (dice(0, extent), dice(0, extent))
            end = (dice(0, extent), dice(0, extent))
            cv2.line(image, start, end, tuple(map(float, pavement)), dice(1, 2 * scale))
        if coin() < 0.35:
            image[:] = paper
        if difficult and coin() < 0.21:
            image = palette[sheet]
            # Solid tint over regular streets is not a parcel layer.
            image[~lots] += np.float32(pavement - paper) * 0.56
    field = generator.uniform(-7, 7, (2, 2)).astype(np.float32)
    lighting = cv2.resize(field, sheet.shape) + tiles * uniform(0, 7)
    image = np.clip(image + lighting[:, :, None], 0, 255).astype(np.uint8)
    # A few controls and labels can occlude both types of surface.
    ink = dice(32, 134) if day else dice(126, 247)
    for k in range(dice(0, 6)):
        p = (dice(-extent // 8, extent), dice(0, extent))
        if coin() < 0.15:
            cv2.circle(image, p, dice(1, 6) * scale, tuple(map(float, pigment())), -1, cv2.LINE_AA)
        else:
            text = rng.choice(("43", "Street", "RD", "Square", "Hill", "Glen", "Lake", "Park"))
            cv2.putText(image, text, p, 0, uniform(0.14, 0.46) * scale, (ink,) * 3, 1, cv2.LINE_AA)
    shape = (size, size)
    if coin() < 0.65:
        image = jpg(image, dice(62, 97))
    image = cv2.resize(image, shape, interpolation=cv2.INTER_AREA)
    if coin() < 0.74:
        if difficult and coin() < 0.17:
            image = cv2.GaussianBlur(image, (3, 3), 0.58)
        image = jpg(image, dice(37, 94))
    target = np.stack([sheet > 0, lots], axis=-1).astype(np.uint8) * 255
    if not tiled:
        target[:] = 0
    return image, cv2.resize(target, shape, interpolation=cv2.INTER_AREA), int(tiled)


class Scenes(torch.utils.data.Dataset):
    def __init__(self, args):
        self.args = args

    def __len__(self):
        return self.args.batch * self.args.steps

    def __getitem__(self, k):
        return sample(self.args.seed + k, self.args.side, bool(self.args.tune))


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
        label = c.float().to(args.device)
        logits = model(x)
        a = target[:, :1]
        borders = F.max_pool2d(a, 5, 1, 2) + F.max_pool2d(-a, 5, 1, 2)
        err = F.binary_cross_entropy_with_logits(logits[:, :2], target, reduction="none")
        main = (err[:, :1] * (1 + 2 * borders)).mean()
        cells = err[:, 1].mean()
        evidence = logits[:, 2].mean((1, 2))
        classification = F.binary_cross_entropy_with_logits(evidence, label)
        loss = main + 0.32 * cells + 0.13 * classification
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
    parser.add_argument("--rate", type=float, default=0.004)
    train(parser.parse_args())
