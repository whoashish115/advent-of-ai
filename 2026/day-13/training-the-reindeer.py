import csv
import json
from pathlib import Path

import numpy as np


MOVES = "NESW"


def read_log(fn):
    with fn.open(newline="") as f:
        for r in csv.DictReader(f):
            yield (
                int(r["episode"]),
                int(r["state"]),
                MOVES.index(r["action"]),
                int(r["reward"]),
                int(r["next_state"]),
            )


def learn_lake(tr, n):
    hit = np.zeros((n, len(MOVES), n))
    rew = np.zeros((n, len(MOVES)))
    end = set()

    for _, s, a, r, t in tr:
        hit[s, a, t] += 1
        rew[s, a] += r
        if r != -1:
            end.add(t)

    c = hit.sum(axis=2)
    den = np.maximum(c, 1)
    p = hit / den[:, :, None]
    r = rew / den
    # A hole or the stable pays its reward and then ends the trip.
    p[:, :, list(end)] = 0
    return p, r


def best_policy(p, r, g):
    v = np.zeros(len(r))
    while True:
        q = r + g * (p @ v)
        nv = q.max(axis=1)
        if np.max(np.abs(nv - v)) < 1e-9:
            return q.argmax(axis=1), nv
        v = nv


def solve_star_1(day):
    cfg = json.loads((day / "lake.json").read_text())
    n = cfg["rows"] * cfg["cols"]
    tr = read_log(day / "logbook.csv")
    p, r = learn_lake(tr, n)
    pol, v = best_policy(p, r, cfg["gamma"])

    with (day / "answer-1.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["state", "action"])
        w.writerows((s, MOVES[a]) for s, a in enumerate(pol))

    print(f"Saved {n} moves to answer-1.csv.")
    print(f"Estimated return from the start: {v[cfg['start']]:.2f}")


def big_moves(cfg, end):
    nr, nc = cfg["rows"], cfg["cols"]
    xy = np.array([divmod(s, nc) for s in range(nr * nc)])
    dr = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])

    def land(d):
        pt = np.clip(xy[:, None] + d, [0, 0], [nr - 1, nc - 1])
        return pt[:, :, 0] * nc + pt[:, :, 1]

    # The ice can carry the reindeer one or two squares, or push it south.
    a = land(dr)
    b = land(2 * dr)
    c = land(np.tile([1, 0], (len(MOVES), 1)))
    b = np.where(np.isin(a, end), a, b)
    return np.stack([a, b, c], axis=2)


def fit_big_lake(tr, cfg):
    end = np.unique(tr[tr[:, 3] != -1, 4])
    dst = big_moves(cfg, end)
    _, s, a, _, t = tr.T
    ok = dst[s, a] == t[:, None]

    # At an edge, several kinds of move can land on the same square.
    # Share each such observation among its possible moves and refit.
    w = np.full(3, 1 / 3)
    for _ in range(60):
        p = ok * w
        w = (p / p.sum(axis=1, keepdims=True)).mean(axis=0)

    n = len(dst)
    p = ((dst[..., None] == np.arange(n)) * w[:, None]).sum(axis=2)
    return p, end


def add_bell(p, cfg, end):
    n = len(p)
    bl, gl = cfg["bell"], cfg["stable"]
    hl = end[end != gl]
    i = 2 * np.arange(n)

    # Index 2*s is square s without the bell. Index 2*s+1 is with the bell.
    q = np.zeros((2 * n, len(MOVES), 2 * n))
    q[::2, :, ::2] = p
    q[1::2, :, 1::2] = p
    q[::2, :, 2 * bl + 1] = p[:, :, bl]
    q[:, :, 2 * bl] = 0
    q[i, :, i] += p[:, :, gl]

    r = np.repeat(-1 - 99 * p[:, :, hl].sum(axis=2), 2, axis=0)
    r[1::2] += 101 * p[:, :, gl]
    for t in end:
        q[:, :, 2 * t:2 * t + 2] = 0
        q[2 * t:2 * t + 2] = 0
        r[2 * t:2 * t + 2] = 0
    return q, r


def solve_star_2(day):
    cfg = json.loads((day / "big-lake.json").read_text())
    tr = np.array(list(read_log(day / "big-logbook.csv")))
    p, end = fit_big_lake(tr, cfg)
    q, r = add_bell(p, cfg, end)
    pol, v = best_policy(q, r, cfg["gamma"])

    with (day / "answer-2.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["state", "bell", "action"])
        w.writerows((i // 2, i % 2, MOVES[a]) for i, a in enumerate(pol))

    print(f"Saved {len(pol)} moves to answer-2.csv.")
    print(f"Estimated return from the start without the bell: {v[2 * cfg['start']]:.2f}")


if __name__ == "__main__":
    day = Path(__file__).resolve().parent
    solve_star_1(day)
    solve_star_2(day)
