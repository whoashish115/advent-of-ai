import csv
from collections import Counter
from math import log, sqrt
from pathlib import Path

import numpy as np

base = Path(__file__).parent


def read(name):
    with (base / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pairs(row):
    act = ["login", *row["actions"].split(), "logout"]
    return list(zip(act, act[1:]))


def star1():
    hist = [pairs(row) for row in read("history.csv")]
    c = Counter(p for ps in hist for p in ps)
    out = Counter()
    for (a, _), n in c.items():
        out[a] += n
    loss = {p: log(out[p[0]] / n) for p, n in c.items()}
    avg = sum(c[p] * loss[p] for p in c) / sum(c.values())

    def score(ps):
        # An unseen pair is suspicious by itself. Adjust other scores for length.
        if any(p not in loss for p in ps):
            return float("inf")
        return (sum(loss[p] for p in ps) - avg * len(ps)) / sqrt(len(ps))

    cut = max(score(ps) for ps in hist)
    ids = [row["session_id"] for row in read("night.csv") if score(pairs(row)) > cut]
    (base / "answer-1.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")


def star2():
    hist = [pairs(row) for row in read("history.csv")]
    week = read("week.csv")
    seq = [pairs(row) for row in week]

    # Store the transition counts for each session.
    ps = sorted({p for v in hist + seq for p in v})
    ix = {p: i for i, p in enumerate(ps)}
    _, a = np.unique([p[0] for p in ps], return_index=True)

    def mat(vs):
        x = np.zeros((len(vs), len(ps)))
        for i, v in enumerate(vs):
            for p in v:
                x[i, ix[p]] += 1
        return x

    def norm(c):
        # The choices following each action must sum to one.
        n = np.diff(np.append(a, len(ps)))
        return c / np.repeat(np.add.reduceat(c, a), n)

    hc = mat(hist).sum(axis=0)
    x = mat(seq)
    tot = x.sum(axis=0)
    ref = norm(hc + 0.15)
    reg = 12 * ref + 0.05
    p0 = norm(hc + tot + 0.15)
    p1 = norm(ref ** 0.65)

    # Fit two transition models. Each week session contributes
    # to each model in proportion to its estimated membership.
    for _ in range(135):
        s = x @ np.log(p1 / p0)
        w = 1 / (1 + 19 * np.exp(-s))  # Prior of one intruder in twenty.
        c = w @ x
        p0 = norm(hc + tot - c + 0.15)
        p1 = norm(c + reg)

    s = x @ np.log(p1 / p0)
    order = np.argsort(-s, kind="stable")
    ids = [week[i]["session_id"] for i in order[:80]]
    # Keep the strongest leads first and group similar scores below them.
    for grp in np.array_split(order[80:], 9):
        ids.extend(sorted(week[i]["session_id"] for i in grp))
    (base / "answer-2.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")


if __name__ == "__main__":
    star1()
    star2()
