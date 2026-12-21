import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


COLS = ["temperature_c", "heart_rate", "cough_days", "appetite", "nose_redness", "sleep_hours"]
SHR = 0.17


def fever_risk(tr, tst):
    df = pd.concat([tr, tst], ignore_index=True)
    shp = pd.get_dummies(df["workshop"], dtype=float)
    x = np.column_stack([df[COLS], shp])
    c = len(tr)
    mod = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
    mod.fit(x[:c], tr["boreal_fever"])
    return mod.predict_proba(x[c:])[:, 1]


def test_list(p, shr=SHR):
    # Pick the highest risks. Held-out records help set the share to test.
    hi = np.argsort(-p, kind="stable")[:round(shr * len(p))]
    tst = np.zeros(len(p), dtype=int)
    tst[hi] = 1
    return tst


def solve_star_1(day):
    tr = pd.read_csv(day / "records.csv")
    tst = pd.read_csv(day / "new-patients.csv")
    ans = tst[["id"]].copy()
    ans["test"] = test_list(fever_risk(tr, tst))
    ans.to_csv(day / "answer-1.csv", index=False)
    c = int(ans["test"].sum())
    print(f"Saved {len(ans)} decisions, including {c} tests, to answer-1.csv.")


def december_risk(tr, src, tst):
    df = pd.concat([tr, src, tst], ignore_index=True)
    c = len(tr)
    y = tr["boreal_fever"].to_numpy()
    std = StandardScaler().fit(tr[COLS])
    x = np.column_stack([np.ones(len(df)), std.transform(df[COLS]), df["workshop"] == "wrapping"])
    xt = x[:c]
    new = np.arange(len(df)) >= c + len(src)
    old = y.mean()
    wave = 0.15

    # The December queue differs in prevalence, so these two weights describe
    # how its mix of symptoms changes relative to the ordinary queue.
    lo = (1 - wave) / (1 - old)
    hi = wave / old
    mix = len(tst) / (c + len(src))

    def loss(b):
        z = x @ b
        p = expit(z)
        rat = lo + (hi - lo) * p
        dom = np.log(mix * rat)

        sup = np.logaddexp(0, z[:c]) - y * z[:c]
        uns = np.logaddexp(0, dom) - new * dom
        err = (expit(dom) - new) * (hi - lo) * p * (1 - p) / rat
        grad = xt.T @ (p[:c] - y) + x.T @ err
        reg = 0.000015
        grad[1:] = grad[1:] / c + reg * b[1:]
        grad[0] /= c
        val = (sup.sum() + uns.sum()) / c + 0.5 * reg * (b[1:] @ b[1:])
        return val, grad

    p0 = np.r_[-3, np.zeros(x.shape[1] - 1)]
    fit = minimize(loss, p0, jac=True, method="L-BFGS-B", options={"gtol": 1e-8})
    if not fit.success:
        raise RuntimeError(f"December model fit failed: {fit.message}")

    # Prior shift adds the same log-odds change to every elf.
    adj = logit(wave) - logit(old)
    return expit(x[new] @ fit.x + adj)


def solve_star_2(day):
    tr = pd.read_csv(day / "records.csv")
    src = pd.read_csv(day / "new-patients.csv")
    tst = pd.read_csv(day / "december-week.csv")
    p = december_risk(tr, src, tst)

    # Test when 1 - p is cheaper than the expected 30 * p days lost.
    ans = tst[["id"]].copy()
    ans["test"] = (p >= 1 / 31).astype(int)
    ans.to_csv(day / "answer-2.csv", index=False)
    c = int(ans["test"].sum())
    print(f"Saved {len(ans)} decisions, including {c} tests, to answer-2.csv.")


def main():
    cli = argparse.ArgumentParser(description="Solve Day 12: Infirmary")
    cli.add_argument("--star-2", action="store_true", help="plan tests for the December wave")
    args = cli.parse_args()
    day = Path(__file__).resolve().parent

    if args.star_2:
        solve_star_2(day)
    else:
        solve_star_1(day)


if __name__ == "__main__":
    main()
