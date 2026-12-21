import csv
import re
from pathlib import Path


AKA = {
    "teacher": "schoolmaster",
    "kitty": "cat",
    "firearm": "gun",
    "motor vehicle": "car",
    "melody": "song",
    "vessel": "boat",
    "daily paper": "gazette",
    "on the beach": "on the seashore",
    "on the peak": "on the summit",
    "by the brook": "by the creek",
    "without shoes": "shoeless",
}
NIGHT = {
    "attorney": "lawyer", "bread maker": "baker", "chef": "cook", "child": "kid",
    "dentist": "tooth doctor", "doctor": "physician", "huntsman": "hunter",
    "infant": "baby", "instructor": "schoolmaster", "journalist": "reporter",
    "judge": "magistrate", "mariner": "seaman", "monarch": "king",
    "night watchman": "night guard", "policeman": "cop", "postman": "mail carrier",
    "researcher": "scientist", "robber": "thief", "singer": "vocalist",
    "sorcerer": "wizard", "writer": "author",

    "discovered": "found", "mailed": "posted", "misplaced": "lost",
    "purchased": "bought", "scrubbed": "cleaned", "took on loan": "borrowed",

    "aircraft": "plane", "ape": "monkey", "automobile": "car", "bicycle": "bike",
    "boot": "shoe", "bunk": "bed", "clock": "timepiece", "computer": "laptop",
    "cooker": "stove", "couch": "sofa", "feline": "cat", "frog": "toad",
    "heifer": "cow", "horse": "stallion", "mouse": "rat", "movie": "film",
    "necklace": "pendant", "newspaper": "gazette", "pair of trousers": "pair of pants",
    "piece of luggage": "suitcase", "pig": "hog", "pistol": "gun", "rabbit": "bunny",
    "rug": "carpet", "sculpture": "statue", "serpent": "snake", "ship": "boat",
    "sleigh": "sled", "sweeping brush": "broom", "trash bin": "garbage can",
    "trophy": "medal", "tune": "song",

    "at the airport": "at the airfield", "at the animal park": "at the zoo",
    "at the graveyard": "at the cemetery", "at the hospital": "at the clinic",
    "at the movie theatre": "at the cinema", "at the pharmacy": "at the drugstore",
    "at the sports arena": "at the stadium", "at the top of the mountain": "on the summit",
    "at the train depot": "at the railway station", "by the seaside": "on the seashore",
    "by the stream": "by the creek", "in the car park": "in the parking lot",
    "in the cavern": "in the cave", "in the church": "in the chapel",
    "in the classroom": "at school", "in the forest": "in the woods",
    "in the gallery": "in the museum", "in the prison": "in the jail",
    "in the yard": "in the backyard", "on the footpath": "on the path",
    "on the isle": "on the island", "on the staircase": "on the steps",

    "at sunrise": "at dawn", "barefoot": "shoeless", "during a celebration": "during the festivities",
    "during a football match": "during a soccer game", "during a marriage ceremony": "during a wedding",
    "during a snowstorm": "during a blizzard", "during a test": "during an exam",
    "free of charge": "for free", "intoxicated": "drunk",
    "on the night before christmas": "on christmas eve", "riding a horse": "on horseback",
    "two times": "twice", "unintentionally": "by mistake",
    "while singing": "while humming a tune", "while weeping": "while crying",
}
ALT = re.compile(r"\b(?:" + "|".join(map(re.escape, NIGHT)) + r")\b")
ACT = re.compile(r"\b(posted|lost|found|borrowed|cleaned|bought)\b")
WHO = re.compile(r"\b(?:a|an|the) ([a-z]+(?: [a-z]+)?)$")
CUT = re.compile(r"[,.:!?]|\b(?:at|in|on|by|during|while|for|twice|shoeless|drunk)\b")
LOC = (
    "at the airfield", "at the cemetery", "at the cinema", "at the clinic",
    "at the drugstore", "at the railway station", "at the stadium", "at the zoo",
    "at school", "by the creek", "in the backyard", "in the cave", "in the chapel",
    "in the jail", "in the museum", "in the parking lot", "in the woods",
    "on the island", "on the path", "on the seashore", "on the steps", "on the summit",
)
HOW = (
    "at dawn", "by mistake", "drunk", "during a blizzard", "during a soccer game",
    "during a wedding", "during an exam", "during the festivities", "for free",
    "on christmas eve", "on horseback", "shoeless", "twice", "while crying",
    "while humming a tune",
)


def read_csv(fn):
    with fn.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def clues(txt, night=False):
    txt = txt.lower()
    if night:
        txt = ALT.sub(lambda m: NIGHT[m[0]], txt)
    for a, b in AKA.items():
        txt = txt.replace(a, b)

    v = ACT.search(txt)
    who = WHO.search(txt[:v.start()].rstrip())[1]
    obj = CUT.split(txt[v.end():].strip(), maxsplit=1)[0].strip()
    obj = re.sub(r"^(?:a|an|the) ", "", obj)
    loc = next((k for k in LOC if k in txt), None)
    how = next((k for k in HOW if k in txt), None)
    return who, v[0], obj, loc, how


def match(qry, idx):
    return [
        i for i, rec in idx
        if all(a is None or a == b for a, b in zip(qry, rec))
    ]


def solve(day, idx, src, out, night=False):
    ans = []
    for r in read_csv(day / src):
        qry = clues(r["query"], night)
        hit = match(qry, idx)
        if not hit or (not night and len(hit) > 1):
            raise ValueError(f"Query {r['id']} matched {len(hit)} records")
        # A request can omit the clue that distinguishes two records.
        ans.append((r["id"], min(hit, key=int)))

    with (day / out).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "record"])
        w.writerows(ans)
    print(f"Saved {len(ans)} matches to {out}.")


if __name__ == "__main__":
    day = Path(__file__).resolve().parent
    arc = read_csv(day / "archive.csv")
    idx = [(r["id"], clues(r["text"])) for r in arc]
    solve(day, idx, "queries.csv", "answer-1.csv")
    solve(day, idx, "queries-tonight.csv", "answer-2.csv", night=True)
