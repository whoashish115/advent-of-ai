import argparse
import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def read_images(path, col):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        pix = [np.frombuffer(r[col].encode("ascii"), dtype=np.uint8) - 48 for r in rows]
    return torch.from_numpy(np.stack(pix)).reshape(-1, 1, 64, 64).float()


def conv(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(inplace=True),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(inplace=True),
    )


class RunwayNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.d1 = conv(1, 24)
        self.d2 = conv(24, 48)
        self.d3 = conv(48, 72)
        self.mid = conv(72, 96)
        self.u3 = conv(96 + 72, 72)
        self.u2 = conv(72 + 48, 48)
        self.u1 = conv(48 + 24, 24)
        self.out = nn.Conv2d(24, 1, 1)

    def forward(self, x):
        a = self.d1(x)
        b = self.d2(F.max_pool2d(a, 2))
        c = self.d3(F.max_pool2d(b, 2))
        z = self.mid(F.max_pool2d(c, 2))
        z = self.u3(self.join(z, c))
        z = self.u2(self.join(z, b))
        z = self.u1(self.join(z, a))
        return self.out(z)

    @staticmethod
    def join(x, skip):
        # Keep the detail from the earlier layer when restoring resolution.
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([x, skip], dim=1)


def turn(x, k):
    if k & 1:
        x = x.flip((-1,))
    if k & 2:
        x = x.flip((-2,))
    if k & 4:
        x = x.transpose(-1, -2)
    return x


def undo(x, k):
    if k & 4:
        x = x.transpose(-1, -2)
    return turn(x, k & 3)


def mask_loss(z, y):
    p = z.float().sigmoid().flatten(1)
    y0 = y.flatten(1)
    hit = (p * y0).sum(1)
    dice = (2 * hit + 1) / (p.sum(1) + y0.sum(1) + 1)
    return F.binary_cross_entropy_with_logits(z, y) + 1 - dice.mean()


def mean_iou(p, y):
    hit = (p & y).flatten(1).sum(1)
    uni = (p | y).flatten(1).sum(1)
    return (hit / uni.clamp(min=1)).mean().item()


@torch.no_grad()
def predict(mod, x, dev, tta=False):
    mod.eval()
    out = []
    for b in x.split(24):
        b = b.to(dev)
        n = 8 if tta else 1
        ps = [undo(mod(turn(b, k)).sigmoid(), k) for k in range(n)]
        out.append(torch.stack(ps).mean(0).cpu())
    return torch.cat(out)


def train(x, y, ep, dev):
    rng = np.random.default_rng(7)
    torch.manual_seed(7)
    ids = rng.permutation(len(x))
    va, tr = ids[:80], ids[80:]
    mod = RunwayNet().to(dev)
    opt = torch.optim.AdamW(mod.parameters(), lr=0.001)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ep, eta_min=0.00012)
    amp = dev.type == "cuda"
    sc = torch.amp.GradScaler("cuda", enabled=amp)
    best = -1.0
    keep = None

    for e in range(ep):
        mod.train()
        for idx in np.array_split(rng.permutation(tr), (len(tr) + 15) // 16):
            k = int(rng.integers(8))
            xb = turn(x[idx].to(dev), k)
            yb = turn(y[idx].to(dev), k)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                val = mask_loss(mod(xb), yb)
            sc.scale(val).backward()
            sc.step(opt)
            sc.update()
        sch.step()

        p = predict(mod, x[va], dev)
        met = mean_iou(p >= 0.5, y[va].bool())
        if met > best:
            best = met
            keep = deepcopy(mod.state_dict())
        if (e + 1) % 5 == 0 or e == 0:
            print(f"Epoch {e + 1}/{ep}, validation IoU {met:.3f}", flush=True)

    mod.load_state_dict(keep)
    p = predict(mod, x[va], dev, tta=True)
    yv = y[va].bool()
    cut = max((0.4, 0.45, 0.5, 0.55, 0.6), key=lambda c: mean_iou(p >= c, yv))
    print(f"Holdout IoU with rotated and flipped predictions: {mean_iou(p >= cut, yv):.3f}")
    return mod, cut


def main():
    cli = argparse.ArgumentParser(description="Solve Day 7: Clearing the runway")
    cli.add_argument("--epochs", type=int, default=40)
    args = cli.parse_args()
    day = Path(__file__).resolve().parent
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)

    x = (read_images(day / "surveyed.csv", "pixels") - 6) / 2
    y = read_images(day / "surveyed.csv", "mask")
    tst = (read_images(day / "to_clear.csv", "pixels") - 6) / 2
    mod, cut = train(x, y, args.epochs, dev)
    ans = predict(mod, tst, dev, tta=True) >= cut
    rows = ["".join(map(str, row)) for row in ans.flatten(1).int().tolist()]
    (day / "answer-1.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    c = len(rows)
    print(f"Saved {c} masks to answer-1.txt.")


if __name__ == "__main__":
    main()
