import argparse
import csv
from pathlib import Path


def read_toys(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def solve_star_1(folder):
    mistakes = 0
    for toy in read_toys(folder / "logbook.csv"):
        predicted_hollow = float(toy["weight_g"]) < 500
        actually_hollow = toy["hollow"] == "1"
        if predicted_hollow != actually_hollow:
            mistakes += 1

    (folder / "answer-1.txt").write_text(f"{mistakes}\n", encoding="utf-8")
    print(mistakes)


def density(toy):
    length = float(toy["length_cm"])
    width = float(toy["width_cm"])
    height = float(toy["height_cm"])
    volume = length * width * height
    return float(toy["weight_g"]) / volume


def learn_cutoff(logbook):
    examples = [(density(toy), int(toy["hollow"])) for toy in logbook]
    values = sorted({value for value, _ in examples})
    cutoffs = [(lower + upper) / 2 for lower, upper in zip(values, values[1:])]

    # Try the halfway point between each pair of neighboring densities.
    def mistakes(cutoff):
        return sum((value < cutoff) != hollow for value, hollow in examples)

    return min(cutoffs, key=mistakes)


def solve_star_2(folder):
    cutoff = learn_cutoff(read_toys(folder / "logbook.csv"))
    tonight = read_toys(folder / "tonight.csv")
    answer = folder / "answer-2.csv"

    with answer.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["id", "hollow"])
        for toy in tonight:
            writer.writerow([toy["id"], int(density(toy) < cutoff)])

    print(f"Saved {len(tonight)} predictions to {answer.name}.")


def main():
    parser = argparse.ArgumentParser(description="Solve Day 1: Hollow toys")
    parser.add_argument("--star-2", action="store_true", help="sort tonight's batch")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent

    if args.star_2:
        solve_star_2(folder)
    else:
        solve_star_1(folder)


if __name__ == "__main__":
    main()
