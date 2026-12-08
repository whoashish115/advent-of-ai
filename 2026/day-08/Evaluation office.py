import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import expit, logsumexp


AGES = {
    "ball": (3, 6),
    "board_game": (9, 14),
    "book": (3, 9),
    "building_kit": (4, 8),
    "doll": (7, 13),
    "plush": (6, 12),
    "puzzle": (6, 10),
    "science_kit": (8, 14),
}


def find_leak(rows):
    ret = [r for r in rows if r["returned"] == "1"]
    kept = [r for r in rows if r["returned"] == "0"]

    def gap(col):
        def later(r):
            if col == "refund_coins":
                return float(r[col]) > 0
            return r[col] >= "2026-01-01"

        # Compare how often each group shows evidence from after Christmas.
        a = sum(later(r) for r in ret) / len(ret)
        b = sum(later(r) for r in kept) / len(kept)
        return abs(a - b)

    cols = [col for col in ("refund_coins", "last_edit", "ship_date") if col in rows[0]]
    return max(cols, key=gap)


def gift_features(df):
    age = df["child_age"].to_numpy()
    band = np.array([AGES[k] for k in df["toy_category"]])
    bad = (age < band[:, 0]) | (age > band[:, 1])
    cat = pd.get_dummies(df["toy_category"], dtype=float).to_numpy()[:, :-1]
    rgn = pd.get_dummies(df["region"], dtype=float).to_numpy()[:, :-1]

    # The age bands come from the low-return ages in the 2025 log.
    return np.column_stack([
        np.ones(len(df)),
        df["on_wish_list"],
        df["delivery_delay_h"] > 12,
        (df["price_coins"] - 60) / 40,
        cat,
        rgn,
        bad,
        cat * bad[:, None],
    ])


def fit_families(x, y, fam):
    ix = np.argsort(fam, kind="stable")
    x, y, fam = x[ix], y[ix, None], fam[ix]
    ids, beg, grp = np.unique(fam, return_index=True, return_inverse=True)
    q, w = hermgauss(24)
    q *= np.sqrt(2)
    w = np.log(w / np.sqrt(np.pi))
    reg = np.full(x.shape[1], 0.0005)
    reg[0] = 0

    def logs(v):
        u = q * np.exp(v[-1])
        z = (x @ v[:-1])[:, None] + u
        ll = y * z - np.logaddexp(0, z)
        # Pool past verdicts for the same family at each possible return tendency.
        return np.add.reduceat(ll, beg, axis=0) + w, z, u

    def loss(v):
        ll, z, u = logs(v)
        tot = logsumexp(ll, axis=1, keepdims=True)
        wt = np.exp(ll - tot)[grp]
        err = (y - expit(z)) * wt
        jac = -np.r_[x.T @ err.sum(axis=1), err.sum(axis=0) @ u] / len(y)
        jac[:-1] += reg * v[:-1]
        val = -tot.sum() / len(y) + 0.5 * ((reg * v[:-1]) @ v[:-1])
        return val, jac

    p0 = np.r_[np.zeros(x.shape[1]), 0.2]
    lim = [(None, None)] * x.shape[1] + [(-3, 2)]
    fit = minimize(loss, p0, jac=True, method="L-BFGS-B", bounds=lim, tol=1e-9)
    if not fit.success:
        raise RuntimeError(f"Family model fit failed: {fit.message}")
    ll, _, u = logs(fit.x)
    return fit.x[:-1], u, w, ids, ll


def predict_returns(tr, tst):
    df = pd.concat([tr, tst], ignore_index=True)
    x = gift_features(df)
    fam = pd.factorize(df["family_id"])[0]
    c = len(tr)
    b, u, w, ids, ll = fit_families(x[:c], tr["returned"].to_numpy(), fam[:c])

    # Only 2025 outcomes update a family's tendency for the new gifts.
    post = np.tile(w, (fam.max() + 1, 1))
    post[ids] = ll
    log = post[fam[c:]]
    wt = np.exp(log - logsumexp(log, axis=1, keepdims=True))
    p = expit((x[c:] @ b)[:, None] + u)
    return (wt * p).sum(axis=1)


def solve_star_1(day):
    with (day / "returns_2025.csv").open(encoding="utf-8-sig", newline="") as f:
        ans = find_leak(list(csv.DictReader(f)))
    (day / "answer-1.txt").write_text(f"{ans}\n", encoding="utf-8")
    print(ans)


def solve_star_2(day):
    tr = pd.read_csv(day / "returns_2025.csv")
    fam = pd.read_csv(day / "families_2025.csv")[["id", "family_id"]]
    tr = tr.merge(fam, on="id", validate="one_to_one")
    tst = pd.read_csv(day / "gifts_2026.csv")
    ans = tst[["id"]].copy()
    ans["returned"] = (predict_returns(tr, tst) >= 0.5).astype(int)
    ans.to_csv(day / "answer-2.csv", index=False)
    c = len(ans)
    print(f"Saved {c} verdicts to answer-2.csv.")


def main():
    cli = argparse.ArgumentParser(description="Solve Day 8: Evaluation office")
    cli.add_argument("--star-2", action="store_true", help="predict 2026 returns")
    args = cli.parse_args()
    day = Path(__file__).resolve().parent

    if args.star_2:
        solve_star_2(day)
    else:
        solve_star_1(day)


if __name__ == "__main__":
    main()
