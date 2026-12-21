import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import find_objects, label
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC


def pixels(df, n):
    cols = [f"p{i}" for i in range(n * n)]
    return df[cols].to_numpy(dtype=float).reshape(-1, n, n)


def features(df):
    img = pixels(df, 16)
    img -= img.mean(axis=(1, 2), keepdims=True)
    img /= img.std(axis=(1, 2), keepdims=True).clip(1e-6)

    # Fourier power describes the repeating directions, even with reversed colors.
    powr = np.abs(np.fft.fft2(img, axes=(1, 2)) / 16) ** 2
    return np.log1p(powr).reshape(len(df), -1)


def shape_key(msk):
    # Every rotation and reflection of a stamp should give it the same key.
    opts = []
    for flip in (msk, msk[:, ::-1]):
        for k in range(4):
            rot = np.rot90(flip, k)
            opts.append(f"{rot.shape[0]}x{rot.shape[1]}:{rot.tobytes().hex()}")
    return min(opts)


def stamp_features(df):
    out = []
    for img in pixels(df, 20):
        rec = Counter()
        for cut in (4, 5, 6):
            # Several brightness cutoffs help recover faint or messy prints.
            seg, _ = label(img >= cut)
            for i, sl in enumerate(find_objects(seg), 1):
                msk = seg[sl] == i
                c = np.count_nonzero(msk)
                if 2 <= c <= 9:
                    rec[f"{cut}:{shape_key(msk)}"] += 1
        out.append(rec)
    return out


def solve_star_1(day):
    tr = pd.read_csv(day / "wrap-catalog.csv")
    tst = pd.read_csv(day / "wrap-new.csv")
    mod = SVC(C=10)
    mod.fit(features(tr), tr["label"])
    return mod.predict(features(tst))


def solve_star_2(day):
    tr = pd.read_csv(day / "stamp-catalog.csv")
    tst = pd.read_csv(day / "stamp-new.csv")
    mod = make_pipeline(DictVectorizer(), LogisticRegression(C=5, max_iter=300))
    mod.fit(stamp_features(tr), tr["label"])
    return mod.predict(stamp_features(tst))


def main():
    cli = argparse.ArgumentParser(description="Solve Day 6: Noëlle's gift wrap")
    cli.add_argument("--star-2", action="store_true", help="classify the hand-stamped sheets")
    args = cli.parse_args()
    day = Path(__file__).resolve().parent

    if args.star_2:
        ans = solve_star_2(day)
        name = "answer-2.csv"
    else:
        ans = solve_star_1(day)
        name = "answer-1.csv"

    (day / name).write_text("\n".join(ans) + "\n", encoding="utf-8")
    c = len(ans)
    print(f"Saved {c} labels to {name}.")


if __name__ == "__main__":
    main()
