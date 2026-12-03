import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from skimage.feature import hog
from sklearn.preprocessing import normalize
from sklearn.svm import SVC


def read_images(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pixels(rows, h, w):
    pix = [np.frombuffer(r["pixels"].encode("ascii"), dtype=np.uint8) - 48 for r in rows]
    return np.array(pix).reshape(-1, h, w)


def key_features(rows):
    return np.array([
        hog(img, pixels_per_cell=(4, 4), cells_per_block=(2, 2))
        for img in pixels(rows, 24, 24)
    ])


def code_features(rows):
    imgs = pixels(rows, 28, 80)
    # A median filter softens the grain. Remove each image's background level.
    imgs = median_filter(imgs, size=(1, 3, 3)).astype(np.float32)
    imgs -= np.median(imgs, axis=(1, 2), keepdims=True) + 0.75
    imgs = imgs.clip(0)

    # Take four overlapping crops centered on the usual character positions.
    cuts = np.stack([imgs[:, :, x - 12:x + 12] for x in (12, 30, 48, 66)], axis=1)
    cuts = cuts.reshape(-1, 28, 24)

    # Combine pooled pixel values with edge directions.
    pool = cuts.reshape(-1, 14, 2, 12, 2).mean(axis=(2, 4)).reshape(len(cuts), -1)
    desc = np.array([
        hog(img, orientations=8, pixels_per_cell=(4, 4), cells_per_block=(2, 2))
        for img in cuts
    ], dtype=np.float32)
    return np.column_stack([normalize(pool), normalize(desc)])


def solve_star_1(day):
    tr = read_images(day / "keys.csv")
    tst = read_images(day / "keys_to_read.csv")
    mod = SVC(C=10)
    mod.fit(key_features(tr), [r["label"] for r in tr])
    return mod.predict(key_features(tst))


def solve_star_2(day):
    tr = read_images(day / "codes.csv")
    tst = read_images(day / "codes_to_read.csv")
    lab = [ch for r in tr for ch in r["label"]]
    mod = SVC(C=12, cache_size=256)
    mod.fit(code_features(tr), lab)
    pred = mod.predict(code_features(tst)).reshape(-1, 4)
    return ["".join(row) for row in pred]


def main():
    cli = argparse.ArgumentParser(description="Solve Day 3: Lab captcha")
    cli.add_argument("--star-2", action="store_true", help="read the four-character codes")
    args = cli.parse_args()
    day = Path(__file__).resolve().parent

    try:
        if args.star_2:
            ans = solve_star_2(day)
            name = "answer-2.txt"
        else:
            ans = solve_star_1(day)
            name = "answer-1.txt"
    except FileNotFoundError as err:
        raise SystemExit(f"Put {Path(err.filename).name} next to this script.") from None

    (day / name).write_text("\n".join(ans) + "\n", encoding="utf-8")
    c = len(ans)
    print(f"Saved {c} lines to {name}.")


if __name__ == "__main__":
    main()
