import csv
from pathlib import Path


def main():
    folder = Path(__file__).resolve().parent
    mistakes = 0

    with (folder / "logbook.csv").open(encoding="utf-8-sig", newline="") as logbook:
        for toy in csv.DictReader(logbook):
            predicted_hollow = float(toy["weight_g"]) < 500
            actually_hollow = toy["hollow"] == "1"

            if predicted_hollow != actually_hollow:
                mistakes += 1

    (folder / "answer.txt").write_text(f"{mistakes}\n", encoding="utf-8")
    print(mistakes)


if __name__ == "__main__":
    main()
