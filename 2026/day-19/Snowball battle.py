import csv
from collections import Counter
from pathlib import Path


def read_csv(fn):
    with fn.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def reply(tab, log):
    c = Counter(r["stables_move"] for r in log)
    pts = {
        r["your_move"]: sum(c[m] * int(r[m]) for m in c)
        for r in tab
    }
    m = max(pts, key=pts.get)
    return m, pts[m] / len(log)


def solve_star_1(day):
    tab = read_csv(day / "payoffs.csv")
    log = read_csv(day / "stables_log.csv")
    m, g = reply(tab, log)
    ans = f"{m} ; {g:.4f}"
    (day / "answer-1.txt").write_text(ans + "\n", encoding="utf-8")
    print(ans)


def best_mix(tab):
    import numpy as np
    from scipy.optimize import linprog

    ms = [r["your_move"] for r in tab]
    a = np.array([[int(r[m]) for m in ms] for r in tab])
    n = len(ms)
    # Maximize g subject to every column paying at least g on average.
    fit = linprog(
        [0] * n + [-1],
        A_ub=np.column_stack((-a.T, np.ones(n))),
        b_ub=np.zeros(n),
        A_eq=[[1] * n + [0]],
        b_eq=[1],
        bounds=[(0, 1)] * n + [(None, None)],
        method="highs",
    )
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x[:-1], fit.x[-1]


def solve_star_2(day):
    mix, g = best_mix(read_csv(day / "payoffs.csv"))
    ans = "; ".join(f"{abs(p):.8f}" for p in mix)
    (day / "answer-2.txt").write_text(ans + "\n", encoding="utf-8")
    print(ans)
    print(f"Guaranteed gain: {g:.8f}")


if __name__ == "__main__":
    day = Path(__file__).resolve().parent
    solve_star_1(day)
    solve_star_2(day)
