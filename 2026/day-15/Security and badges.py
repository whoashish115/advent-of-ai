import csv
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median


def read_log(fn):
    by = defaultdict(list)
    with fn.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            t = datetime.fromisoformat(r["start"])
            hr = t.hour + t.minute / 60
            by[r["badge"]].append(
                (int(r["session_id"]), r["door"], hr, int(r["duration_min"]))
            )
    return by


def wrap(hr):
    return (hr + 12) % 24 - 12


def shift(hrs):
    # Unwrap clock times around their circular mean so midnight stays together.
    ang = [h * math.tau / 24 for h in hrs]
    y = sum(math.sin(a) for a in ang)
    x = sum(math.cos(a) for a in ang)
    mid = math.atan2(y, x) * 24 / math.tau
    return mid + median(wrap(h - mid) for h in hrs)


def flag_sessions(by):
    c = Counter(d for rows in by.values() for d in {r[1] for r in rows})
    pub = {d for d in c if c[d] > len(by) / 2}
    bad = []
    for rows in by.values():
        c = Counter(d for _, d, _, _ in rows if d not in pub)
        ok = pub | {d for d, _ in c.most_common(3)}
        mid = shift([h for _, _, h, _ in rows])
        dur = median(m + 0.5 for _, _, _, m in rows)

        for i, d, h, m in rows:
            k = (m + 0.5) / dur
            if d not in ok or abs(wrap(h - mid)) > 7 or k < 0.25 or k > 4:
                bad.append(i)
    return sorted(bad)


def solve_star_1(day):
    by = read_log(day / "badge_log.csv")
    ans = flag_sessions(by)
    (day / "answer-1.txt").write_text("\n".join(map(str, ans)) + "\n", encoding="utf-8")
    print(f"Saved {len(ans)} flagged sessions to answer-1.txt.")


def read_week(fn):
    rows = []
    with fn.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            t = datetime.fromisoformat(r["start"])
            m = t.toordinal() * 1440 + t.hour * 60 + t.minute
            rows.append((int(r["session_id"]), r["badge"], r["door"], m, int(r["duration_min"])))
    return sorted(rows)


def clock_offsets(rows):
    # The IDs follow the original order. Each adjacent pair bounds the
    # difference between the two reader clocks.
    ds = sorted({r[2] for r in rows})
    lim = {(a, b): 0 if a == b else math.inf for a in ds for b in ds}
    for (_, _, a, t, _), (_, _, b, u, _) in zip(rows, rows[1:]):
        lim[a, b] = min(lim[a, b], u - t)
    for k in ds:
        for a in ds:
            for b in ds:
                lim[a, b] = min(lim[a, b], lim[a, k] + lim[k, b])
    ref = next(iter(ds))
    off = {d: lim[ref, d] for d in ds}
    mid = int(median(off.values()))
    return {d: v - mid for d, v in off.items()}


def week_days(rows, off):
    by = defaultdict(list)
    for i, b, d, t, m in rows:
        by[b].append((i, d, t - off[d], m))

    days = {}
    for b, rs in by.items():
        day = [rs[0]]
        all_days = [day]
        for a, r in zip(rs, rs[1:]):
            if r[2] - a[2] > 430:
                day = []
                all_days.append(day)
            day.append(r)
        days[b] = all_days
    return days


def dist_map(fn):
    with fn.open(encoding="utf-8", newline="") as f:
        xy = {r["door"]: (int(r["x_m"]), int(r["y_m"])) for r in csv.DictReader(f)}
    return {
        (a, b): abs(u - x) + abs(v - y)
        for a, (u, v) in xy.items()
        for b, (x, y) in xy.items()
    }


def gap(a, b):
    return b[2] - a[2] - a[3]


def fits(a, b, ds):
    return a[1] != b[1] and gap(a, b) >= ds[a[1], b[1]] // 90 + 1


def routes(rs, ds, seq=(), pos=0):
    if len(seq) >= 3:
        yield seq
    if len(seq) < 8:
        for j in range(pos, len(rs)):
            if not seq or fits(rs[seq[-1]], rs[j], ds):
                yield from routes(rs, ds, seq + (j,), j + 1)


EDGES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 45, 60, 90, 130, 200, 600)


def hop(a, b, ds):
    d = ds[a[1], b[1]]
    k = gap(a, b) - (d // 90 + 1)
    j = min(bisect_right(EDGES, k), len(EDGES) - 1)
    return d, j


def hop_counts(ok, ds):
    cnt = defaultdict(Counter)
    pool = defaultdict(Counter)
    for days in ok:
        for rs in days:
            for a, b in zip(rs, rs[1:]):
                d, j = hop(a, b, ds)
                cnt[d][j] += 1
                pool[d // 90][j] += 1
    return cnt, pool


def hop_prob(d, j, cnt, pool):
    row = cnt[d]
    grp = pool[d // 90]
    p = (grp[j] + 0.5) / (grp.total() + (len(EDGES) - 1) * 0.5)
    p = (row[j] + 18 * p) / (row.total() + 18)
    return p / (EDGES[j] - EDGES[j - 1])


def route_score(rs, seq, ds, cnt, pool):
    use = [rs[i] for i in seq]
    sc = -3 if seq[0] else 0
    for a, b in zip(use, use[1:]):
        d, j = hop(a, b, ds)
        sc += math.log(hop_prob(d, j, cnt, pool))

    for i, r in enumerate(rs):
        if i in seq:
            continue
        # Copies turn up near sessions of the owner. Allow a little room
        # around a session for trips that conflict during the walk.
        t = r[2]
        p = max(
            math.exp(-max(a[2] - t, t - a[2] - a[3], 0) / 7) / (a[3] + 14)
            for a in use
        )
        sc += math.log(p)
    return sc


def copy_sessions(days, ds):
    ok = []
    sus = []
    for dd in days.values():
        if all(fits(a, b, ds) for rs in dd for a, b in zip(rs, rs[1:])):
            ok.append(dd)
        else:
            sus.extend(dd)

    cnt, pool = hop_counts(ok, ds)
    ans = []
    for rs in sus:
        ps = list(routes(rs, ds))
        n = max(map(len, ps))
        if n == len(rs):
            continue
        best = max(
            (p for p in ps if len(p) == n),
            key=lambda p: route_score(rs, p, ds, cnt, pool),
        )
        ans.extend(r[0] for i, r in enumerate(rs) if i not in best)
    return sorted(ans)


def solve_star_2(day):
    rs = read_week(day / "week_log.csv")
    ds = dist_map(day / "doors.csv")
    off = clock_offsets(rs)
    ans = copy_sessions(week_days(rs, off), ds)
    (day / "answer-2.txt").write_text("\n".join(map(str, ans)) + "\n", encoding="utf-8")
    print(f"Saved {len(ans)} suspected copies to answer-2.txt.")


if __name__ == "__main__":
    day = Path(__file__).resolve().parent
    solve_star_1(day)
    solve_star_2(day)
