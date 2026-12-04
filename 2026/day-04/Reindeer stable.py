import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr


def sick_reindeer(df):
    cols = ["temperature", "heart_rate", "activity"]

    # Compare with the herd at the same hour to account for training flights.
    med = df.groupby(["day", "hour"])[cols].transform("median")
    dif = df[cols] - med
    dif["reindeer"] = df["reindeer"]

    # Compare each reindeer's last three days with its first five days.
    base = dif[df["day"] <= 5].groupby("reindeer")[cols].median()
    end = dif[df["day"] >= 8].groupby("reindeer")[cols].median()
    chg = (end - base) * [1, 1, -1]

    # Put the three changes on the same scale before averaging them.
    sc = (chg / chg.std()).mean(axis=1)
    return sc.idxmax()


def tail_ratio(z):
    # Slope of the log probability of a reading clipped to either endpoint.
    return np.exp(-0.5 * z**2 - 0.5 * np.log(2 * np.pi) - log_ndtr(z))


def fit_fatigue(x, ag, y):
    n = x.shape[-1]
    c = y.shape[1]
    sd0 = 1.25
    mid = (y > 0) & (y < 100)
    lo = y == 0
    hi = y == 100

    def states(par):
        r = par[0] + par[1] * ag
        add = x @ par[2:n + 2] + sd0 * par[n + 4:]
        # Fatigue carried from yesterday plus the effect of today's flight and sleep.
        h = np.empty_like(y)
        prv = np.full(c, par[n + 3])
        for i in range(len(y)):
            h[i] = r[i] * prv + add[i]
            prv = h[i]
        return h, r

    def loss(par):
        h, r = states(par)
        mu = h + 60
        sd = np.exp(par[n + 2])
        err = (mu[mid] - y[mid]) / sd
        zl = (0.5 - mu[lo]) / sd
        zh = (mu[hi] - 99.5) / sd
        rl, rh = tail_ratio(zl), tail_ratio(zh)
        off = par[n + 4:]

        # An observed 0 or 100 contains less information than an interior score.
        val = 0.5 * (err @ err + off @ off) + mid.sum() * np.log(sd)
        val -= log_ndtr(zl).sum() + log_ndtr(zh).sum()
        g = np.zeros_like(y)
        g[mid], g[lo], g[hi] = err / sd, rl / sd, -rh / sd
        gs = mid.sum() - err @ err + rl @ zl + rh @ zh

        # A change to one day's fatigue also changes the days that follow.
        for i in range(len(y) - 1, 0, -1):
            g[i - 1] += g[i] * r[i]
        prv = np.vstack([np.full(c, par[n + 3]), h[:-1]])
        ga = np.array([(g * prv).sum(), (g * prv * ag).sum()])
        gx = np.einsum("ij,ijk->k", g, x)
        gi = (g[0] * r[0]).sum()
        return val, np.r_[ga, gx, gs, gi, sd0 * g.sum(axis=0) + off]

    # Individual offsets are shrunk toward the herd to avoid fitting noise.
    p0 = np.r_[0.74, 0.06, -10, 2, 2, 19, -8, 5, 0.5, -4, 1, np.log(13), 6, np.zeros(c)]
    bnd = [(0.30, 0.78), (-0.12, 0.15)] + [(None, None)] * n
    bnd += [(1, 4), (-60, 40)] + [(None, None)] * c
    res = minimize(loss, p0, jac=True, method="L-BFGS-B", bounds=bnd)
    h, r = states(res.x)
    return h + 60, r, np.exp(res.x[n + 2])


def predict_fatigue(tr, tst):
    df = pd.concat([tr, tst], ignore_index=True)
    ids = np.sort(df["reindeer"].unique())
    rid = np.searchsorted(ids, df["reindeer"])
    tid = df["day"].to_numpy() - 1
    shp = (tid.max() + 1, len(ids))
    y = np.full(shp, np.nan)
    y[tid, rid] = df["fatigue"]

    d = np.zeros((*shp, 3))
    d[tid, rid] = df[["age", "flight_km", "sleep_h"]]
    ag, km, sl = d.transpose(2, 0, 1)
    ag = (ag - 8) / 5
    km = km / 100
    sl = (sl - 8) / 2
    # Let yesterday's sleep and flight have their own effects.
    sl1 = np.vstack([np.zeros(len(ids)), sl[:-1]])
    km1 = np.vstack([np.zeros(len(ids)), km[:-1]])
    x = np.stack([
        np.ones(shp), ag, np.maximum(ag - 0.4, 0), km, sl,
        sl1, ag * sl1, km1, ag * km1,
    ], axis=-1)
    h, r, sd = fit_fatigue(x, ag, y)

    # Give recent readings a little weight without copying the noisy logbook.
    adj = np.zeros(len(ids))
    for i in range(len(y)):
        adj *= r[i]
        h[i] += adj
        err = y[i] - h[i]
        lo = y[i] == 0
        hi = y[i] == 100
        err[lo] = -sd * tail_ratio((0.5 - h[i, lo]) / sd)
        err[hi] = sd * tail_ratio((h[i, hi] - 99.5) / sd)
        adj += 0.06 * np.nan_to_num(err)

    ans = tst[["reindeer"]].copy()
    ans["fatigue"] = h[tid[-len(tst):], rid[-len(tst):]].clip(0, 100).round(4)
    return ans


def main():
    cli = argparse.ArgumentParser(description="Solve Day 4: Reindeer stable")
    cli.add_argument("--star-2", action="store_true", help="predict tonight's fatigue")
    args = cli.parse_args()
    day = Path(__file__).resolve().parent

    if args.star_2:
        tr = pd.read_csv(day / "stable.csv")
        tst = pd.read_csv(day / "today.csv")
        ans = predict_fatigue(tr, tst)
        ans.to_csv(day / "answer-2.csv", index=False)
        print(f"Saved {len(ans)} predictions to answer-2.csv.")
    else:
        ans = sick_reindeer(pd.read_csv(day / "collars.csv"))
        (day / "answer-1.txt").write_text(f"{ans}\n", encoding="utf-8")
        print(ans)


if __name__ == "__main__":
    main()
