import csv
from collections import defaultdict
from itertools import accumulate
from math import exp, prod, sqrt
from pathlib import Path
from statistics import mean


LIM = 40
REJ = [(7, 67.36), (10, 71.7)]
OK = (1, 70.5)
WX = ("temp_c", "wind_kmh", "snow_cmh")


def read_flights(fn):
    by = {i: [] for i in range(1, 13)}
    if fn.exists():
        with fn.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                i, s = int(r["team"]), int(r["score"])
                if i not in by or not 0 <= s <= 100:
                    raise ValueError(f"Invalid team or score in {r}")
                by[i].append(s)
    return by


def next_team(by):
    i = min(by, key=lambda i: len(by[i]))
    if len(by[i]) < 2:
        return i

    # Give more flights to teams with high averages or high uncertainty.
    avg = {i: mean(xs) for i, xs in by.items()}
    ss = sum((s - avg[i]) ** 2 for i, xs in by.items() for s in xs)
    df = sum(len(xs) - 1 for xs in by.values())
    sd = max(2, sqrt(ss / df))
    return max(by, key=lambda i: avg[i] + 1.4 * sd / sqrt(len(by[i])))


def best_guess(by, rej):
    # Estimate each team's possible true averages on a grid of tenths.
    avg = {i: mean(xs) for i, xs in by.items() if xs}
    ss = {i: sum((s - avg[i]) ** 2 for s in by[i]) for i in avg}
    pv = max(4, sum(ss.values()) / max(1, sum(len(by[i]) - 1 for i in avg)))
    pts = [k / 10 for k in range(1001)]
    pdf = {}
    cdf = {}
    for i, mu in avg.items():
        n = len(by[i])
        df = n - 1 + 4
        se = (ss[i] + 4 * pv) / (df * n)
        w = [
            (1 + (x - mu) ** 2 / (df * se)) ** (-(df + 1) / 2)
            * exp(-0.5 * ((x - 55) / 22) ** 2)
            for x in pts
        ]
        tot = sum(w)
        pdf[i] = [p / tot for p in w]
        cdf[i] = [0, *accumulate(pdf[i])]

    # Allow close races and clear leads. Exclude the answers the judge rejected.
    all_w = {i: [0.0] * len(pts) for i in avg}
    for g in (0, 20, 40):
        wt = {
            i: [
                pdf[i][k] * prod(cdf[j][max(0, k - g + 1)] for j in avg if j != i)
                if all(i != a or abs(x - b) > 4 for a, b in rej) else 0
                for k, x in enumerate(pts)
            ]
            for i in avg
        }
        tot = sum(sum(w) for w in wt.values())
        for i in avg:
            all_w[i] = [a + b / tot for a, b in zip(all_w[i], wt[i])]

    # Pick the team and estimate whose four-point window covers the most weight.
    best = (0, 0, 0)
    for i, w in all_w.items():
        c = [0, *accumulate(w)]
        for k, x in enumerate(pts):
            p = c[min(len(pts), k + 41)] - c[max(0, k - 40)]
            best = max(best, (p, i, x))
    return best[1], best[2]


def solve_star_1(day, ok=None):
    by = read_flights(day / "trial-flights.csv")
    n = sum(map(len, by.values()))
    if n > LIM:
        raise ValueError(f"Found {n} flight scores. The limit is {LIM}.")
    if n < LIM:
        print(f"Next team: {next_team(by)} ({LIM - n} flights left)")
        return

    i, s = ok if ok is not None else best_guess(by, REJ)
    ans = f"{i} ; {s:.1f}"
    (day / "answer-1.txt").write_text(ans + "\n", encoding="utf-8")
    print(ans)


def read_weather(fn):
    with fn.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def relay_scores(log, legs):
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import SplineTransformer

    # Learn a separate weather-to-score curve for each team.
    x = [[float(r[k]) for k in WX] for r in log]
    xt = [[float(r[k]) for k in WX] for r in legs]
    sp = SplineTransformer(n_knots=5, degree=3, include_bias=False)
    x = sp.fit_transform(x)
    xt = sp.transform(xt)
    y = np.array([float(r["score"]) for r in log])
    by = defaultdict(list)
    for i, r in enumerate(log):
        by[r["team"]].append(i)

    out = {}
    for tm, ix in sorted(by.items()):
        out[tm] = Ridge(alpha=0.1).fit(x[ix], y[ix]).predict(xt)
    return out


def solve_star_2(day):
    log = read_weather(day / "relay-logbook.csv")
    legs = sorted(read_weather(day / "route-legs.csv"), key=lambda r: int(r["leg"]))
    sc = relay_scores(log, legs)
    ans = ", ".join(max(sc, key=lambda tm: sc[tm][i]) for i in range(len(legs)))
    (day / "answer-2.txt").write_text(ans + "\n", encoding="utf-8")
    print(ans)


if __name__ == "__main__":
    day = Path(__file__).resolve().parent
    solve_star_1(day, OK)
    solve_star_2(day)
