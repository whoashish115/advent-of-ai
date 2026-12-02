import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


FEAT = [f"f{i}" for i in range(8)]
INGS = ["cinnamon", "cocoa", "mistletoe", "peppermint", "gingerbread", "reindeer_moss"]
ACTS = [f"a{i}" for i in range(16)]


def read_columns(path, cols):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        return np.array([[float(row[col]) for col in cols] for row in rows])


def linear(x, lay):
    return x @ np.array(lay["weight"]).T + np.array(lay["bias"])


def relu(x):
    return np.maximum(x, 0)


def second_layer(x, l1, l2):
    return relu(linear(relu(linear(x, l1)), l2))


def best_recipe(scr, eff, idx, cap):
    oth = np.arange(len(scr)) != idx
    gain = eff[:, idx, None] - eff[:, oth]
    n = len(eff)

    # The last variable is Zelda's smallest lead over any other gift.
    lhs = np.vstack([
        np.column_stack([-gain.T, np.ones(oth.sum())]),
        np.r_[np.ones(n), 0],
    ])
    rhs = np.r_[scr[idx] - scr[oth], cap]
    res = linprog(
        np.r_[np.zeros(n), -1],
        A_ub=lhs,
        b_ub=rhs,
        bounds=[(0, None)] * n + [(None, None)],
    )
    if not res.success:
        raise SystemExit(f"Could not find a recipe: {res.message}")

    # Round down so the printed amounts still fit the budget.
    mix = np.floor(res.x[:n] * 1000) / 1000
    if (scr + mix @ eff).argmax() != idx:
        raise SystemExit("The rounded recipe does not make Zelda win.")
    return ", ".join(f"{amt:g}" for amt in mix)


def solve(day, s2):
    with (day / "brain.json").open(encoding="utf-8-sig") as f:
        net = json.load(f)
    l1, l2, l3 = net["layers"]
    gift = net["outputs"]

    ref = read_columns(day / "reference_letter.csv", FEAT)[0]
    dose = read_columns(day / "lab.csv", INGS)
    obs = read_columns(day / "lab.csv", ACTS)

    base = second_layer(ref, l1, l2)
    # Each spoon shifts the second layer's outputs after its ReLU.
    eff = np.linalg.lstsq(dose, obs - base, rcond=None)[0]
    ge = eff @ np.array(l3["weight"]).T

    if s2:
        let = read_columns(day / "my_letter.csv", FEAT)[0]
        scr = linear(second_layer(let, l1, l2), l3)
        return best_recipe(scr, ge, gift.index("zelda"), cap=1.3)

    rows = read_columns(day / "letters.csv", FEAT)
    mix = {"peppermint": 2, "reindeer_moss": 1}
    pot = np.array([mix.get(ing, 0) for ing in INGS])
    scr = linear(second_layer(rows, l1, l2), l3) + pot @ ge
    c = np.count_nonzero(scr.argmax(axis=1) == gift.index("puzzle"))
    return str(c)


def main():
    cli = argparse.ArgumentParser(description="Solve Day 2: Elf potion")
    cli.add_argument("--star-2", action="store_true", help="find a potion that gets Zelda")
    args = cli.parse_args()
    day = Path(__file__).resolve().parent

    try:
        ans = solve(day, args.star_2)
    except FileNotFoundError as err:
        raise SystemExit(f"Put {Path(err.filename).name} next to this script.") from None

    name = "answer-2.txt" if args.star_2 else "answer-1.txt"
    (day / name).write_text(f"{ans}\n", encoding="utf-8")
    print(ans)


if __name__ == "__main__":
    main()
