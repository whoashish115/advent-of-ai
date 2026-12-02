import argparse
import csv
from pathlib import Path


def read_toys(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def solve_star_1(day):
    c = 0
    for toy in read_toys(day / "logbook.csv"):
        pred = float(toy["weight_g"]) < 500
        real = toy["hollow"] == "1"
        if pred != real:
            c += 1

    (day / "answer-1.txt").write_text(f"{c}\n", encoding="utf-8")
    print(c)


def density(toy):
    l = float(toy["length_cm"])
    w = float(toy["width_cm"])
    h = float(toy["height_cm"])
    vol = l * w * h
    return float(toy["weight_g"]) / vol


def learn_cutoff(rows):
    data = [(density(toy), int(toy["hollow"])) for toy in rows]
    vals = sorted({v for v, _ in data})
    cuts = [(lo + hi) / 2 for lo, hi in zip(vals, vals[1:])]

    # Try the halfway point between each pair of neighboring densities.
    def count_errors(cut):
        return sum((v < cut) != tag for v, tag in data)

    return min(cuts, key=count_errors)


def solve_star_2(day):
    cut = learn_cutoff(read_toys(day / "logbook.csv"))
    rows = read_toys(day / "tonight.csv")
    out = day / "answer-2.csv"

    with out.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["id", "hollow"])
        for toy in rows:
            wr.writerow([toy["id"], int(density(toy) < cut)])

    print(f"Saved {len(rows)} predictions to {out.name}.")


def main():
    cli = argparse.ArgumentParser(description="Solve Day 1: Hollow toys")
    cli.add_argument("--star-2", action="store_true", help="sort tonight's batch")
    args = cli.parse_args()
    day = Path(__file__).resolve().parent

    if args.star_2:
        solve_star_2(day)
    else:
        solve_star_1(day)


if __name__ == "__main__":
    main()
