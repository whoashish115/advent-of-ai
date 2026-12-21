import csv
from collections import Counter
from math import prod
from pathlib import Path


def read_csv(fn):
    with fn.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(fn, cols, rs):
    with fn.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rs)


def weights(r, ds):
    out = {}
    for d in ds:
        ps = {k[2:]: float(v) for k, v in d.items() if k.startswith("p_")}
        # A blank symptom contributes no evidence either way.
        w = prod(ps[k] if r[k] == "1" else 1 - ps[k] for k in ps if r[k] != "")
        out[d["disease"]] = float(d["prevalence"]) * w
    return out


def diagnosis(r, ds):
    p = weights(r, ds)
    return max(p, key=p.get)


def solve_star_1(day):
    ds = read_csv(day / "diseases.csv")
    rs = read_csv(day / "reindeer.csv")
    ans = [(r["id"], diagnosis(r, ds)) for r in rs]
    write_csv(day / "answer-1.csv", ("id", "disease"), ans)
    print(f"Saved {len(ans)} diagnoses to answer-1.csv.")


def test_draws(cases, names):
    import numpy as np

    rng = np.random.default_rng(18)
    out = {}
    for t in cases[0]:
        if t in {"case", "disease"}:
            continue
        c = Counter((r["disease"], r[t]) for r in cases if r[t])
        vals = sorted({v for _, v in c})
        p = [rng.dirichlet([c[d, v] + 0.5 for v in vals], size=4096) for d in names]
        out[t] = np.stack(p, axis=2)
    return out


def choose_test(r, ds, draws):
    import numpy as np

    w = np.array(list(weights(r, ds).values()))
    w /= w.sum()
    # For each possible result, only the best diagnosis earns credit.
    v = np.stack([(p * w).max(axis=2).sum(axis=1) for p in draws.values()])
    good = (v >= v.max(axis=0) - 0.01).mean(axis=1)
    avg = v.mean(axis=1)
    i = max(range(len(draws)), key=lambda i: (good[i], avg[i]))
    return list(draws)[i], good[i]


def solve_star_2(day):
    ds = read_csv(day / "diseases.csv")
    rs = read_csv(day / "tonight.csv")
    cs = read_csv(day / "past-cases.csv")
    draws = test_draws(cs, [d["disease"] for d in ds])
    ans = [(r["id"], *choose_test(r, ds, draws)) for r in rs]
    write_csv(day / "answer-2.csv", ("id", "test"), ((i, t) for i, t, _ in ans))
    print(f"Saved {len(ans)} test choices to answer-2.csv.")


if __name__ == "__main__":
    day = Path(__file__).resolve().parent
    solve_star_1(day)
    solve_star_2(day)
