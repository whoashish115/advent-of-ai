import argparse
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


COLS = ["distance_km", "tailwind_kmh", "snow_mm_h", "load_kg"]


def flight_times(x, v):
    d, w, s, m = np.moveaxis(x, -1, 0)
    m = m / 100
    v0, wc, lc, sn, vmin, t0, lt, st = v

    # Load and snow slow the sleigh, and tailwind changes its ground speed.
    spd = (v0 - lc * m) * (1 - sn * s) + wc * w
    spd = np.maximum(spd, vmin)
    pad = t0 + lt * m + st * s
    return np.maximum(0.5, pad + 60 * d / spd)


def fit_speed(x, y):
    p0 = [85, 1, 5, 0.04, 12, 2.5, 0.9, 0.25]
    lo = [40, 0, 0, 0, 4, 0, 0, -1]
    hi = [150, 2, 10, 0.09, 35, 10, 3, 2]
    res = least_squares(
        lambda v: flight_times(x, v) - y,
        p0,
        bounds=(lo, hi),
        loss="soft_l1",
        f_scale=2,
    )
    if not res.success:
        raise RuntimeError(f"Flight model fit failed: {res.message}")
    return res.x


def leg_table(df, sky, v):
    xy = np.vstack([df[["x_km", "y_km"]], [0, 0]])
    dif = xy[None, :, :] - xy[:, None, :]
    d = np.linalg.norm(dif, axis=2)
    w = dif @ sky[["wind_x_kmh", "wind_y_kmh"]].to_numpy()
    w = np.divide(w, d, out=np.zeros_like(d), where=d > 0)

    # A bit set in the mask means that rooftop's parcels are still aboard.
    n = len(df)
    ids = np.arange(1 << n)
    left = (ids[:, None] & (1 << np.arange(n))) != 0
    kg = left @ df["parcels_kg"].to_numpy()
    x = np.stack(np.broadcast_arrays(d, w, sky["snow_mm_h"], kg[:, None, None]), axis=-1)
    return flight_times(x, v)


def best_route(mat, n):
    @cache
    def route(at, left):
        if left == 0:
            return mat[0, at, n], ()

        best = (np.inf, ())
        for j in range(n):
            bit = 1 << j
            if left & bit:
                dur, seq = route(j, left ^ bit)
                best = min(best, (mat[left, at, j] + dur, (j, *seq)))
        return best

    # The stable has index n and the sleigh starts with every parcel aboard.
    return route(n, (1 << n) - 1)


def solve_star_1(day, v):
    tst = pd.read_csv(day / "legs.csv")
    ans = tst[["id"]].copy()
    ans["flight_min"] = flight_times(tst[COLS].to_numpy(), v)
    ans.to_csv(day / "answer-1.csv", index=False, float_format="%.2f")
    c = len(ans)
    print(f"Saved {c} flight times to answer-1.csv.")


def solve_star_2(day, v):
    df = pd.read_csv(day / "rooftops.csv")
    sky = pd.read_csv(day / "weather.csv").set_index("night")
    rows = []
    for k, grp in df.groupby("night", sort=True):
        mat = leg_table(grp, sky.loc[k], v)
        _, seq = best_route(mat, len(grp))
        ids = grp["stop"].to_numpy()[list(seq)]
        rows.append(", ".join(map(str, ids)))

    ans = "; ".join(rows)
    (day / "answer-2.txt").write_text(f"{ans}\n", encoding="utf-8")
    print(ans)


def main():
    cli = argparse.ArgumentParser(description="Solve Day 10: Sleigh route")
    cli.add_argument("--star-2", action="store_true", help="find the best rooftop tours")
    args = cli.parse_args()
    day = Path(__file__).resolve().parent
    tr = pd.read_csv(day / "flights.csv")
    v = fit_speed(tr[COLS].to_numpy(), tr["flight_min"].to_numpy())

    if args.star_2:
        solve_star_2(day, v)
    else:
        solve_star_1(day, v)


if __name__ == "__main__":
    main()
