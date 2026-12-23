import csv
from collections import Counter, defaultdict
from pathlib import Path

base = Path(__file__).parent


def read(name):
    with (base / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(n, rows):
    with (base / f"answer-{n}.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["context_id", "next"])
        out.writerows(rows)


def solve():
    c = defaultdict(Counter)
    for row in read("flights.csv"):
        cmd = row["commands"].split()[1:-1]
        for a, b, x in zip(cmd, cmd[1:], cmd[2:]):
            c[a, b][x] += 1

    nxt = {key: val.most_common(1)[0][0] for key, val in c.items()}
    reg = set(nxt.values())
    reg.update(a for a, _ in nxt)
    save(1, [
        (row["context_id"], nxt[tuple(row["commands"].split()[-2:])])
        for row in read("contexts.csv")
    ])

    ck = defaultdict(Counter)
    for row in read("flights-v2.csv"):
        cmd = row["commands"].split()
        mode = ""
        for x, y in zip(cmd, cmd[1:]):
            if x.startswith("MODE_"):
                mode = x
            elif x == "CHECK":
                ck[mode][y] += 1

    ans = []
    for row in read("contexts-v2.csv"):
        cmd = row["commands"].split()
        mem = []
        mode = hold = ""
        for x in cmd:
            if x in reg:
                mem.append(x)
            elif x.startswith("MODE_"):
                mode = x
            elif x == "PAUSE":
                hold = mem[-1]

        if cmd[-1] == "CHECK":
            x = ck[mode].most_common(1)[0][0]
        elif cmd[-1] == "RESUME":
            x = hold
        else:
            x = nxt[tuple(mem[-2:])]
        ans.append((row["context_id"], x))
    save(2, ans)


if __name__ == "__main__":
    solve()
