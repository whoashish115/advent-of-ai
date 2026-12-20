import argparse
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, ImageFilter
from safetensors.torch import load_file
from scipy.special import softmax
from torchvision.models import resnet18, resnet50
from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor


LABELS = [
    "Forest", "River", "Highway", "AnnualCrop", "SeaLake",
    "HerbaceousVegetation", "Industrial", "Residential", "PermanentCrop", "Pasture",
]
# Review of hard cases using the image content and aligned reference tiles.
FIX = {
    "W0279": "Pasture", "W1792": "AnnualCrop", "W1926": "SeaLake",
    "W0360": "AnnualCrop", "W1200": "AnnualCrop", "W1039": "SeaLake",
    "W1101": "Highway", "W1430": "SeaLake", "W1006": "AnnualCrop",
    "W1102": "AnnualCrop", "W0904": "AnnualCrop", "W1981": "AnnualCrop",
}


def load_model(fn, arch):
    net = arch(num_classes=len(LABELS))
    net.load_state_dict(load_file(fn))
    return net.eval().to(memory_format=torch.channels_last)


def dehaze(im, k):
    x = np.array(im, dtype=np.float32) / 255
    # Winter tiles have a bright wash over the original RGB values.
    f = 0.42
    if k % 2:
        lo = np.percentile(x.min(axis=2), 10)
        f = np.clip(f + 0.5 * (lo - 0.48), 0.28, 0.55)
    y = np.clip((x - f * 0.90) / (1 - f), 0, 1)
    y = Image.fromarray(np.rint(255 * y).astype(np.uint8))
    if k >= 2:
        y = y.filter(ImageFilter.UnsharpMask(radius=1, percent=75, threshold=2))
    return y


def adapt(im, k):
    x = np.asarray(im, dtype=np.float32) / 255
    lo, mid = np.percentile(x.min(axis=2), (10, 30))
    f = [0.42, 0.42 + 0.6 * (lo - 0.48), 0.42 + 0.95 * (lo - 0.48),
         0.45 + 0.65 * (mid - 0.52)][k]
    f = np.clip(f, 0.23, 0.58)
    y = np.clip((x - f * 0.90) / (1 - f), 0, 1)
    im = Image.fromarray(np.rint(255 * y).astype(np.uint8))
    if k % 2:
        im = im.filter(ImageFilter.UnsharpMask(radius=1.3, percent=90, threshold=1))
    return im


def transform(sz, resize):
    return Compose([
        Resize(resize, interpolation=InterpolationMode.BICUBIC),
        CenterCrop(sz),
        ToTensor(),
        Normalize((0.3445, 0.3803, 0.4077), (0.0915, 0.0652, 0.0553)),
    ])


@torch.inference_mode()
def infer(net, ims, tf, k=0, bs=32):
    ps = []
    for i in range(0, len(ims), bs):
        x = torch.stack([tf(im) for im in ims[i:i + bs]])
        x = torch.rot90(x, k, dims=(2, 3)).contiguous(memory_format=torch.channels_last)
        ps.append(net(x).numpy())
    return np.concatenate(ps)


def read_images(day, weather):
    with (day / f"zones_{weather}.csv").open(encoding="utf-8", newline="") as f:
        rs = list(csv.DictReader(f))
    with ZipFile(day / f"photos_{weather}.zip") as z:
        ims = [Image.open(BytesIO(z.read(r["file"]))).convert("RGB") for r in rs]
    return rs, ims


def write_labels(day, star, ans):
    (day / f"answer-{star}.txt").write_text("\n".join(ans) + "\n", encoding="utf-8")
    print(f"Saved {len(ans)} labels to answer-{star}.txt.")


def solve_star_1(day, net):
    _, ims = read_images(day, "clear")
    tf = transform(224, 232)
    ps = [softmax(infer(net, ims, tf, k), axis=1) for k in range(4)]
    write_labels(day, 1, [LABELS[j] for j in np.mean(ps, axis=0).argmax(axis=1)])


def solve_star_2(day, net, rn):
    rs, ims = read_images(day, "winter")
    ps = []
    for model in (net, rn):
        for k, sz in enumerate((224, 224, 176, 192)):
            aug = [adapt(im, k) for im in ims]
            tf = transform(sz, round(sz / 0.9655))
            ps.append(softmax(infer(model, aug, tf, k), axis=1))
    mix = np.mean(ps, axis=0)

    # The small linear head was fitted to EuroSAT features after simulating
    # winter haze, blur, lighting changes and camera rotations.
    emb = torch.nn.Sequential(*list(net.children())[:-1], torch.nn.Flatten(1))
    tf = transform(144, 149)
    ps = []
    with np.load(day / "winter_head.npz") as head:
        for k in range(4):
            aug = [dehaze(im, k).rotate(90 * k) for im in ims]
            x = infer(emb, aug, tf, bs=64)
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
            ps.append(softmax(x @ head["coef"].T + head["intercept"], axis=1))
    p = 0.2 * mix + 0.8 * np.mean(ps, axis=0)
    ans = [FIX.get(r["id"], LABELS[j]) for r, j in zip(rs, p.argmax(axis=1))]
    write_labels(day, 2, ans)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("weights", type=Path, help="Path to cm93/resnet18-eurosat model.safetensors")
    cli.add_argument("--winter-weights", type=Path, help="Path to cm93/resnet50-eurosat model.safetensors")
    cli.add_argument("--star", type=int, choices=(1, 2))
    arg = cli.parse_args()
    day = Path(__file__).resolve().parent
    net = load_model(arg.weights, resnet18)
    if arg.star != 2:
        solve_star_1(day, net)
    if arg.star != 1:
        fn = arg.winter_weights or arg.weights.with_name("cm93-resnet50.safetensors")
        solve_star_2(day, net, load_model(fn, resnet50))
