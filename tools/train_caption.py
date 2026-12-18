"""Learn to recognize small Latin labels from synthetic fragments with random text."""

from __future__ import annotations

import argparse
import math
import random
import string
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import ImageFont
from torch import nn

CHARS = "_" + string.ascii_lowercase + string.digits
LETTERS = string.ascii_lowercase + "aaaaeeeeiiiillrmmnossstttnyu"
WIDTH = 224
HEIGHT = 32


@lru_cache(maxsize=512)
def font_at(path, size):
    if not path:
        return ImageFont.load_default(size)
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


def caption(rng):
    if rng.random() < 0.075:
        return str(rng.randint(1, 9999))
    words = []
    caps = rng.random()
    count = rng.choices([1, 2, 3], [7, 5, 1])[0]
    for i in range(count):
        n = rng.randint(3, 10) if count == 1 else rng.randint(1 if i != count - 1 else 3, 6)
        text = "".join(rng.choices(LETTERS, k=n))
        if rng.random() < 0.105:
            text = "".join(rng.choices(string.ascii_lowercase, k=n))
        if caps < 0.68:
            text = text.title()
        elif caps < 0.92:
            text = text.upper()
        words.append(text)
    return " ".join(words)


def wordpatch(seed, fonts, crowded=False):
    rng = random.Random(seed)
    rand, choice, dice, uniform = rng.random, rng.choice, rng.randint, rng.uniform
    text = caption(rng)
    rendered = text
    if len(text) <= 10 and rand() < 0.12:
        rendered = " ".join(text)
    elif " " in text and rand() < 0.18:
        rendered = text.replace(" ", choice(("-", ".", "'", "/")))
    size = dice(9, 21) if rand() < 0.76 else dice(13, 31)
    path = choice(fonts) if fonts and rand() < 0.57 else ""
    hard = crowded and rand() < 0.68
    if hard:
        size = dice(8, 17) if rand() < 0.86 else dice(11, 22)
    glyphs = font_at(path, size).getmask(rendered, mode="L")
    a = np.array(glyphs, np.uint8).reshape(glyphs.size[::-1])
    h, w = a.shape
    pad = math.ceil(h * 0.91) + 5
    n = h + pad * 2
    m = w + pad * 2
    dark = rand() < 0.50
    base = dice(6, 67) if dark else dice(190, 251)
    mid = dice(24, 116) if dark else dice(157, 251)
    alpha = uniform(0.48, 1.0) if rand() < 0.40 else uniform(0.19, 0.56)
    coverage = choice((base, mid, mid))
    ink = round((dice(193, 254) if dark else dice(2, 79)) * alpha + base * (1 - alpha))
    if abs(coverage - ink) < 35:
        ink = max(0, min(255, coverage + (1 if dark else -1) * dice(36, 80)))
    if hard:
        base = dice(13, 64) if dark else dice(218, 251)
        mid = dice(40, 85) if dark else dice(156, 226)
        coverage = choice([base, mid, base, mid])
        ink = int(
            np.clip(
                base + (1 if dark else -1) * choice([dice(53, 116), dice(43, 101), dice(98, 198)]),
                0,
                255,
            )
        )
        if abs(ink - coverage) < 25:
            ink = int(np.clip(coverage + (1 if dark else -1) * dice(25, 85), 0, 255))
    image = np.full((n, m), coverage, np.uint8)
    if rand() < 0.22:
        side = dice(0, m)
        strip = dice(-n, n)
        poly = np.int32([[0, 0], [side, 0], [side + strip, n], [0, n]])
        cv2.fillConvexPoly(image, poly, choice((base, mid)), cv2.LINE_AA)
    if rand() < 0.8:
        road = choice(
            (base + (1 if dark else -1) * dice(17, 52), coverage + dice(-34, 34), mid, base)
        )
        angle = uniform(-0.8, 0.8)
        space = dice(7, 25)
        for x in range(-n, m + n, space):
            if rand() < 0.37:
                continue
            cv2.line(
                image,
                (x, 0),
                (x + round(angle * n), n),
                road,
                choice((1, 1, 1, 2)),
                choice((cv2.LINE_8, cv2.LINE_AA)),
            )
        for j in range(dice(1, 11)):
            x = dice(0, m)
            y = dice(0, n)
            cv2.line(
                image,
                (x - m, y + dice(-n, n)),
                (x + m, y + dice(-n, n)),
                road,
                choice((1, 1, 1, 2)),
                choice((cv2.LINE_8, cv2.LINE_AA)),
            )
    if rand() < 0.23:
        x = choice((pad // 2, m - pad // 2, m // 2)) + dice(-4, 4)
        y = n // 2 if x < pad or x > m - pad else choice((pad // 2, n - pad // 2))
        cv2.circle(image, (x, y), max(2, h // 4), ink, -1, cv2.LINE_AA)
    if hard and rand() < 0.78:
        # A grid of light roads crossing the letters.
        road = base + (1 if dark else -1) * dice(13, 56)
        for _ in range(dice(1, 8)):
            x, y = dice(0, m), dice(0, n)
            cv2.line(
                image,
                (x - dice(10, 120), y - dice(0, 35)),
                (x + dice(30, 110), y + dice(-25, 23)),
                road,
                choice([1, 1, 1, 1, 2]),
                choice([cv2.LINE_8, cv2.LINE_AA]),
            )
    if rand() < (0.13 if hard else 0.36):
        sw = max(1, round(size * uniform(0.037, 0.117)))
        extended = cv2.copyMakeBorder(a, sw, sw, sw, sw, cv2.BORDER_CONSTANT)
        ring = cv2.dilate(extended, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sw * 2 + 1,) * 2))
        region = image[pad - sw : pad + h + sw, pad - sw : pad + w + sw]
        region[:] = region + (float(base) - region) * (ring / np.float32(255))
    region = image[pad : pad + h, pad : pad + w]
    region[:] = region + (float(ink) - region) * (a / np.float32(255))
    if rand() < 0.16:
        # Cut a stroke with the occasional crossing road or callout.
        x = dice(0, m)
        cv2.line(image, (x, 0), (x + dice(-n, n), n), choice((base, ink, coverage)), 1, cv2.LINE_AA)
    if hard and rand() < 0.43:
        # Label, symbol or road shield painted above the target line.
        f = font_at(path if rand() < 0.42 else "", dice(8, 17))
        other = f.getmask(caption(rng)[: dice(3, 7)], mode="L")
        mask = np.array(other, np.uint8).reshape(other.size[::-1])
        hh, ww = mask.shape
        if rand() < 0.38:
            side = choice([0, 1])
            x = pad + round(w * (side + uniform(-0.20, 0.20))) - (ww if not side else 0)
            y = round(n / 2 + uniform(-0.72, 0.72) * h - hh / 2)
        else:
            x = round(pad + w * uniform(0.1, 0.9) - ww / 2)
            y = round(n / 2 + choice([-1, 1]) * uniform(0.55, 1.35) * h - hh / 2)
        x0, y0, x1, y1 = max(x, 0), max(0, y), min(x + ww, m), min(y + hh, n)
        if x1 > x0 and y1 > y0:
            plane = image[y0:y1, x0:x1]
            alpha = mask[y0 - y : y1 - y, x0 - x : x1 - x].astype(np.float32) / 255
            plane[:] = plane + (float(dice(172, 248) if dark else dice(20, 88)) - plane) * alpha
    if hard and rand() < 0.28:
        # A resampled diagonal caption after deskewing.
        center = (m * 0.5, n * 0.5)
        turn = uniform(-38, 38)
        rotated = cv2.warpAffine(
            image,
            cv2.getRotationMatrix2D(center, turn, 1),
            (m, n),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        rotated = cv2.imdecode(cv2.imencode(".jpg", rotated, [1, dice(38, 87)])[1], 0)
        shadow = cv2.warpAffine(
            rotated,
            cv2.getRotationMatrix2D(center, -turn, 1),
            (m, n),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        image = cv2.addWeighted(image, 0.46, shadow, 0.54, 0)
    if rand() < (0.08 if hard else 0.16):
        image = cv2.GaussianBlur(image, (3, 3), uniform(0.38, 0.85))
    if rand() < 0.86:
        image = cv2.imdecode(cv2.imencode(".jpg", image, [1, dice(32, 95)])[1], 0)
    # Approximate crop jitter, arbitrary horizontal placement, mild skew,
    # and text boxes whose corners are too close to the baseline.
    if hard and rand() < 0.35:
        amount = uniform(0.35, 1.2)
        image = cv2.addWeighted(image, 1 + amount, cv2.blur(image, (9, 9)), -amount, 0)
    height = uniform(1.32, 2.19) if hard else uniform(1.32, 2.09)
    sy = HEIGHT / (h * height)
    sx = min((WIDTH - uniform(9, 24)) / w, sy * uniform(0.82, 1.13))
    slope = uniform(-1.0, 1.0) * min(0.047, 5.0 / (sx * w))
    x0 = uniform(3, WIDTH - w * sx - 3)
    y0 = HEIGHT / 2 + uniform(-0.11, 0.11) * HEIGHT
    M = np.float32(
        [
            [sx, 0, x0 - sx * (pad - 0.5)],
            [slope * sx, sy, y0 - sy * (n - 1) / 2 - slope * sx * (m - 1) / 2],
        ]
    )
    output = cv2.warpAffine(
        image, M, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    indices = np.zeros(19, np.int32)
    codes = [CHARS.index(c) for c in text.lower() if c != " "][:19]
    indices[: len(codes)] = codes
    return output, indices, len(codes)


class Fragments(torch.utils.data.Dataset):
    def __init__(self, args):
        self.seed = args.seed
        self.count = args.batch * args.steps
        self.fonts = args.fonts
        self.crowded = args.tune is not None

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return wordpatch(self.seed + index, self.fonts, self.crowded)


def block(a, b, k=3, s=1, p=1):
    return nn.Sequential(nn.Conv2d(a, b, k, s, p, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class Read(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            block(1, 24, 3, 2),
            block(24, 24),
            block(24, 40, 3, 2),
            block(40, 40),
            block(40, 64, 3, (2, 1)),
            block(64, 64),
            block(64, 80, 3, (2, 1)),
            block(80, 96, (2, 3), 1, (0, 1)),
            block(96, 112, (1, 3), 1, (0, 1)),
            nn.Conv2d(112, len(CHARS), 1),
        )

    def forward(self, x):
        y = self.net((x - 127.5) / 80.0)
        return y.squeeze(2).transpose(1, 2)


def fit(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = Read().to(args.device)
    rate = 0.0032
    if args.tune:
        model.load_state_dict(torch.load(args.tune, map_location="cpu", weights_only=True))
        rate = 0.00065
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, args.steps, pct_start=0.061)
    args.output.mkdir(parents=True, exist_ok=True)
    loader = torch.utils.data.DataLoader(
        Fragments(args), batch_size=args.batch, num_workers=args.workers
    )
    lengths = torch.full((args.batch,), WIDTH // 4, dtype=torch.int64)
    start = time.monotonic()
    total = np.zeros(2)
    for step, batch in enumerate(loader, 1):
        x, b, k = batch
        logits = model(x.to(args.device).float().unsqueeze(1)).cpu()
        cost = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1), b, lengths, k, zero_infinity=True)
        optimizer.zero_grad(set_to_none=True)
        cost.backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            y = logits.detach().argmax(-1)
            z = y.clone()
            z[:, 1:] *= y[:, 1:] != y[:, :-1]
            nz = z.nonzero()
            ids = torch.cumsum(z > 0, dim=1)
            batchid, column = nz.T
            prediction = torch.zeros_like(z)
            prediction[batchid, ids[batchid, column] - 1] = z[batchid, column]
            total[0] += cost.item()
            total[1] += ((prediction[:, :19] == b).all(1) & (ids[:, -1] == k)).float().mean().item()
        if step % 100 == 0 or step == 5:
            count = 5 if step == 5 else 95 if step == 100 else 100
            print(
                step,
                "ctc/exact",
                *[round(v / count, 5) for v in total.tolist()],
                "elapsed",
                round(time.monotonic() - start, 2),
                flush=True,
            )
            total.fill(0.0)
        if step % 3000 == 0 or step == args.steps:
            torch.save(model.state_dict(), args.output / f"{step:06}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=410725597)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--tune", type=Path, help="Train the overprint reader from a caption checkpoint"
    )
    parser.add_argument("--fonts", nargs="*", default=[])
    fit(parser.parse_args())
