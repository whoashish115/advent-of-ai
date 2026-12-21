import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.tree import DecisionTreeClassifier


def solve_star_1(day):
    tr = pd.read_csv(day / "bertil-log.csv")
    tst = pd.read_csv(day / "new-batch.csv")
    cols = ["paint_gloss", "wobble_deg", "seam_mm"]

    # A shallow tree learns Bertil's cutoffs from the labeled toys.
    mod = DecisionTreeClassifier(max_depth=3, random_state=0)
    mod.fit(tr[cols], tr["rejected"])

    ans = tst[["id"]].copy()
    ans["rejected"] = mod.predict(tst[cols])
    ans.to_csv(day / "answer-1.csv", index=False)
    c = len(ans)
    print(f"Saved {c} verdicts to answer-1.csv.")


def margins(df):
    # Positive margins support rejection on the three daytime checks.
    gl = (19.5 - df["paint_gloss"]) / 20
    se = (df["seam_mm"] - 1.58) / 0.6
    wo = (df["wobble_deg"] - 5.55) / 2.5
    return np.column_stack([gl, se, wo])


def night_prob(x, hr, v):
    # Larger temperatures flatten the decision as the shift goes on.
    tmp = np.exp(v[6] * hr + v[7] * hr**2)
    z = (x + v[3:6]) * np.exp(v[:3]) / tmp[:, None]

    # Smooth the rule: dull paint OR (wide seam AND too much wobble).
    k = 0.65
    bad = -k * np.logaddexp(-z[:, 1] / k, -z[:, 2] / k)
    raw = expit(k * np.logaddexp(z[:, 0] / k, bad / k))

    # Allow occasional reversals even for toys far from the cutoffs.
    lo = expit(v[8] + v[9] * hr + v[12] * hr**2)
    hi = expit(v[10] + v[11] * hr + v[12] * hr**2)
    return lo * (1 - raw) + (1 - hi) * raw


def cal_inputs(df):
    sz = (df["length_cm"] - 24) / 10
    return np.column_stack([sz, np.minimum(sz + 1, 0), df["color"] == "green"])


def predict_night(tr, tst):
    x = margins(tr)
    hr = tr["hour"].to_numpy() / 9
    y = tr["rejected"].to_numpy()

    def loss(v):
        p = night_prob(x, hr, v)
        err = -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))
        return err + 0.002 * np.dot(v[3:6], v[3:6])

    p0 = [1.6, 1.6, 1.6, 0, 0, 0, 1.6, 0, -4, 2, -5, 3, 0]
    lim = [(0, 5)] * 3 + [(-0.45, 0.45)] * 3 + [(0, 5), (-2, 3)]
    lim += [(-7, 0), (-3, 6), (-7, 0), (-3, 6), (-3, 4)]
    v = minimize(loss, p0, method="L-BFGS-B", bounds=lim, tol=1e-9).x

    # Apply a small, regularized correction for length and color.
    z = cal_inputs(tr)
    log = logit(night_prob(x, hr, v))

    def cal(w):
        t = log + z @ w
        return np.mean(np.logaddexp(0, t) - t * y) + 0.008 * (w @ w)

    w = minimize(cal, np.zeros(z.shape[1]), method="L-BFGS-B").x
    p = night_prob(margins(tst), tst["hour"].to_numpy() / 9, v)
    return expit(logit(p) + cal_inputs(tst) @ w)


def solve_star_2(day):
    tr = pd.read_csv(day / "night-log.csv")
    tst = pd.read_csv(day / "night-batch.csv")
    ans = tst[["id"]].copy()
    ans["p"] = predict_night(tr, tst)
    ans.to_csv(day / "answer-2.csv", index=False, float_format="%.6f")
    c = len(ans)
    print(f"Saved {c} probabilities to answer-2.csv.")


def main():
    cli = argparse.ArgumentParser(description="Solve Day 5: Bertil's quality control")
    cli.add_argument("--star-2", action="store_true", help="predict rejection probabilities")
    args = cli.parse_args()
    day = Path(__file__).resolve().parent

    if args.star_2:
        solve_star_2(day)
    else:
        solve_star_1(day)


if __name__ == "__main__":
    main()
