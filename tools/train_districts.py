"""Learn the location of printed seams using synthetic terrain and cadastral lines."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def patch(seed, size=160):
    rng = np.random.default_rng(seed)
    coin = rng.random
    unit = rng.uniform

    def dice(low, high):
        return int(rng.integers(low, high + 1))

    def random_ink():
        pixel = np.uint8([[[dice(0, 179), dice(158, 255), dice(161, 255)]]])
        return tuple(map(int, cv2.cvtColor(pixel, cv2.COLOR_HSV2RGB)[0, 0]))

    def pts(n):
        return rng.integers(-size // 4, 5 * size // 4, (n, 2), dtype=np.int32)

    def crack(t, amplitude):
        u = np.linspace(0, 1, t)
        x = np.linspace(-8, size + 8, t)
        height = np.interp(u, [0, 0.5, 1], rng.uniform(0.05, 0.95, 3)) * size
        y = height + rng.normal(0, amplitude, t)
        a = np.int32(np.column_stack([x, y]))
        return a if coin() < 0.5 else a[:, ::-1].copy()

    # Relief, property lots, streets and water are rendered before
    # the transparent cadastral layer. They have no target edges.
    light = coin() < 0.92
    level = unit(182, 244) if light else unit(26, 69)
    base = np.full((size, size, 3), level, np.float32) + rng.uniform(-11, 11, (1, 1, 3)).astype(
        np.float32
    )
    for scale in [dice(2, 5), dice(8, 22), dice(29, 85)]:
        field = rng.normal(0, unit(1, 12), (scale, scale)).astype(np.float32)
        base += cv2.resize(field, (size, size), interpolation=cv2.INTER_CUBIC)[:, :, None]
    if coin() < 0.7:
        for _ in range(dice(4, 30)):
            center = pts(1)[0]
            sides = rng.integers(6, 114, (2,))
            p = tuple(map(int, center))
            b = tuple(map(int, center + sides))
            shade = level + unit(-45, 18)
            block = (shade - dice(1, 54), shade, shade - dice(3, 46))
            cv2.rectangle(base, p, b, block, -1)
    if coin() < 0.82:
        for _ in range(dice(3, 32)):
            start, end = pts(2)
            slope = dice(-40, 40)
            if coin() < 0.63:
                end = start + (dice(-160, 160), slope)
            lightness = level + unit(-50, 45)
            road = (lightness + 6, lightness, lightness - 5)
            cv2.line(base, start, end, road, dice(1, 4))
    base = np.uint8(np.clip(base, 0, 255))
    aa = cv2.LINE_AA
    if coin() < 0.72:
        shore = (dice(0, 70), dice(105, 176), dice(195, 255))
        water = (dice(65, 160), dice(144, 205), dice(208, 255))
        lake = crack(dice(7, 45), unit(0.1, 15))
        width = dice(4, 64)
        cv2.polylines(base, [lake], False, shore, width + dice(2, 6), aa)
        cv2.polylines(base, [lake], False, water, width, aa)
        if coin() < 0.49:
            for j in range(dice(3, 32)):
                pt = lake[dice(1, len(lake) - 2)]
                to = pt + rng.integers(-50, 51, (2,))
                width = dice(3, 15)
                cv2.line(base, pt, to, shore, width + 2, aa)
                cv2.line(base, pt, to, water, width, aa)
    for i in range(dice(0, 5)):
        line = crack(dice(5, 27), unit(0.2, 5))
        col = [(246, 240, 207), (241, 241, 238), (145, 145, 145), (95, 141, 210)][dice(0, 3)]
        cv2.polylines(base, [line], False, col, dice(1, 3), aa)
    ink = random_ink()
    overlay = np.full_like(base, ink)
    strokes = []
    # A subdivision may have the same colour as its neighbours. A
    # single stroke can separate two otherwise identical overlays.
    if coin() > 0.09:
        for _ in range(dice(1, 4)):
            if coin() < 0.23:
                center = pts(1)[0]
                angles = np.linspace(0, 2 * np.pi, dice(7, 40), endpoint=False)
                r = unit(12, 65) * rng.uniform(0.7, 1.3, len(angles))
                region = np.int32(np.stack((np.sin(angles) * r, np.cos(angles) * r), 1) + center)
                line = np.vstack((region, region[:1]))
            else:
                line = crack(dice(4, 30), unit(0.3, 7))
                axis = int(line[0, 0] != -8)
                extend = np.zeros(2, int)
                extend[1 - axis] = size * 2
                region = np.int32(np.vstack((line, line[-1] + extend, line[0] + extend)))
            new = ink if coin() < 0.48 else random_ink()
            cv2.fillPoly(overlay, [region], new)
            rim = new if coin() < 0.8 else ink
            strokes.append((line, rim))
            ink = new
    alpha = unit(0.15, 0.50)
    image = cv2.addWeighted(base, 1 - alpha, overlay, alpha, 0)
    edges = np.zeros((size, size), np.uint8)
    width = int(rng.choice([1, 1, 1, 2, 2, 3, 4]))
    for line, col in strokes:
        cv2.polylines(image, [line], False, col, width, aa)
        cv2.polylines(edges, [line], False, 255, 2, aa)
    # A label sitting on the line is harder than one in the field.
    # Draw a mixture of opaque street casings and bare type over the
    # labelled seam. Its geometry persists behind the occluder.
    if strokes and coin() < 0.82:
        for _ in range(dice(1, 4)):
            line, col = strokes[dice(0, len(strokes) - 1)]
            u, v = map(int, line[dice(0, len(line) - 1)])
            name = rng.choice(
                [
                    "Ave",
                    "Central",
                    "Valley",
                    "Station",
                    "Town Hall",
                    "W",
                    "RD",
                    "31",
                    "Oaks",
                    "Lake",
                ]
            )
            scale = unit(0.25, 0.65)
            font = int(rng.choice([0, 0, 0, 1, 2]))
            (tw, th), _ = cv2.getTextSize(name, font, scale, 1)
            origin = (u - tw // 2 + dice(-5, 5), v + th // 2 + dice(-4, 4))
            label = (dice(38, 99),) * 3
            if coin() < 0.23:
                cv2.putText(image, name, origin, font, scale, (237,) * 3, 3, aa)
            cv2.putText(image, name, origin, font, scale, label, 1, aa)
    if coin() < 0.85:
        for _ in range(dice(1, 8)):
            xy = pts(1)[0]
            color = (dice(45, 122),) * 3 if coin() < 0.68 else ink
            name = str(dice(1000, 9999999)) if coin() < 0.42 else "Hill City"
            scale = unit(0.28, 0.65)
            if coin() < 0.2:
                cv2.putText(image, name, xy, 0, scale, (245, 239, 232), 3, aa)
            cv2.putText(image, name, xy, 0, scale, color, 1, aa)
    if coin() < 0.18:
        image = cv2.GaussianBlur(image, (3, 3), unit(0.35, 0.95))
    if coin() < 0.78:
        data = cv2.imencode(".jpg", image[:, :, ::-1], [1, dice(33, 99)])[1]
        image = cv2.imdecode(data, 1)[:, :, ::-1].copy()
    return np.dstack((image, edges))


class Scenes(torch.utils.data.Dataset):
    def __init__(self, count, seed):
        self.count = count
        self.seed = seed

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        return patch(i + self.seed)


def block(i, o, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(i, o, k, stride, 0 if k == 1 else 1, bias=False), nn.BatchNorm2d(o), nn.ReLU()
    )


class Lines(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(block(3, 16, 4, 2), block(16, 16))
        self.middle = nn.Sequential(block(16, 24, 3, 2), block(24, 24), block(24, 24))
        self.context = nn.Sequential(block(24, 32, 3, 2), block(32, 32), block(32, 32))
        self.expand = nn.Sequential(block(56, 24, 1), block(24, 20))
        self.out = nn.Sequential(
            block(36, 16, 1), block(16, 16), nn.Conv2d(16, 4, 3, padding=1), nn.PixelShuffle(2)
        )

    def forward(self, rgb):
        x = (rgb - 150) / 80
        a = self.stem(x)
        b = self.middle(a)
        z = self.context(b)
        b = self.expand(torch.cat([b, F.interpolate(z, scale_factor=2)], dim=1))
        return self.out(torch.cat([a, F.interpolate(b, scale_factor=2)], dim=1))


def fit(args):
    device = args.device
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net = Lines().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0042)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0042, args.steps, pct_start=0.068)
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = Scenes(args.batch * args.steps, args.seed)
    batches = torch.utils.data.DataLoader(dataset, batch_size=args.batch, num_workers=args.workers)
    stamp = time.monotonic()
    total = torch.zeros(3, device=device)
    for step, batch in enumerate(batches, 1):
        data = batch.to(device).permute(0, 3, 1, 2).contiguous().float()
        logits = net(data[:, :3].contiguous())
        y = data[:, 3:4].contiguous() / 255
        cost = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        # Supervise gaps at two scales as well as individual pixels.
        band = F.max_pool2d(y, 5, 1, 2)
        pooled = F.max_pool2d(logits, 5, 1, 2)
        continuity = F.binary_cross_entropy_with_logits(pooled, band, reduction="none")
        loss = (cost * (1 + 0.9 * y) + 0.36 * continuity * (1 + 0.68 * band)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            error = (logits > 0) != (y > 0.5)
            total += torch.stack(
                [loss.detach(), (error * y).sum() / y.sum().clamp(min=1), (error * (1 - y)).mean()]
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
        if step % 2000 == 0 or step == args.steps:
            torch.save(net.state_dict(), args.output / f"{step:06}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=16385297)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=14)
    parser.add_argument("--steps", type=int, default=24000)
    parser.add_argument("--workers", type=int, default=2)
    fit(parser.parse_args())
