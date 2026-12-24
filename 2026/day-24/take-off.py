import csv
from collections import Counter, defaultdict
from pathlib import Path

base = Path(__file__).parent
act = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}


def read(name):
    with (base / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def best(air, tr):
    # Only sky cells have any future value.
    val = dict.fromkeys(air, 0.0)

    def q(s, a):
        return sum(p * (r + 0.95 * val.get(t, 0)) for t, p, r in tr[s, a])

    while True:
        new = {s: max(q(s, a) for a in act) for s in air}
        gap = max(abs(new[s] - val[s]) for s in air)
        val = new
        if gap < 1e-11:
            return {s: max(act, key=lambda a: q(s, a)) for s in air}


def star1():
    air = [int(r["state"]) for r in read("airfield.csv") if r["kind"] == "air"]
    tr = defaultdict(list)
    for r in read("model.csv"):
        tr[int(r["state"]), r["action"]].append(
            (int(r["next_state"]), float(r["probability"]), int(r["reward"]))
        )

    pol = best(air, tr)
    ids = [28, 33, 11, 17, 7, 21, 3, 39, 8, 5, 19, 20]
    ans = ", ".join(pol[s] for s in ids)
    (base / "answer-1.txt").write_text(ans + "\n", encoding="utf-8")


def star2():
    mp = {}
    pos = {}
    for r in read("approach.csv"):
        s = int(r["state"])
        xy = int(r["row"]), int(r["col"])
        mp[s] = (*xy, r["kind"])
        pos[xy] = s

    def move(s, a):
        i, j, _ = mp[s]
        di, dj = act[a]
        return pos.get((i + di, j + dj), s)

    air = [s for s in mp if mp[s][2] == "air"]
    wnd = {}
    for s in air:
        i, j, _ = mp[s]
        # The log shows west wind across row 4 and three column bands elsewhere.
        a = "W" if i == 4 else ("E", "W", "S")[j // 4]
        wnd[s] = move(s, a)

    c = defaultdict(Counter)
    rw = defaultdict(Counter)
    for r in read("flight-log.csv"):
        s, a, t = int(r["state"]), r["action"], int(r["next_state"])
        rw[t][int(r["reward"])] += 1
        if move(s, a) != wnd[s]:
            c[mp[s][0] == 4][t == wnd[s]] += 1

    pw = {k: v[True] / v.total() for k, v in c.items()}
    turb = [v for v in rw.values() if v[-40]]
    cost = 39 * sum(v[-40] for v in turb) / sum(v.total() for v in turb)
    rew = {"air": -1, "chimney": -30, "runway": 20}
    # Turbulence is tied to the cell reached. Pool its frequency across cells.
    val = {s: rew[k] - cost * bool(rw[s][-40]) for s, (_, _, k) in mp.items()}

    tr = {}
    for s in air:
        p = pw[mp[s][0] == 4]
        for a in act:
            t, w = move(s, a), wnd[s]
            tr[s, a] = [(t, 1 - p, val[t]), (w, p, val[w])]

    pol = best(air, tr)
    with (base / "answer-2.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["state", "action"])
        out.writerows(sorted(pol.items()))


if __name__ == "__main__":
    star1()
    star2()
