import csv
from pathlib import Path


# Each row gives the Elvish singular and plural, then the English forms.
NS = (
    ("vindel", "vindelim", "kite", "kites"),
    ("plank", "plankum", "shelf", "shelves"),
    ("silm", "silmim", "fairy", "fairies"),
    ("dorn", "dornum", "hammer", "hammers"),
    ("nen", "nanu", "child", "children"),
    ("tink", "tinkim", "bell", "bells"),
    ("luth", "lathi", "elf", "elves"),
    ("skrin", "skrinim", "letter", "letters"),
    ("lirel", "lirelim", "music box", "music boxes"),
    ("pik", "pikim", "mouse", "mice"),
    ("riv", "rivim", "ribbon", "ribbons"),
    ("wol", "wolum", "scarf", "scarves"),
    ("hul", "hulum", "owl", "owls"),
    ("chuk", "chukum", "train", "trains"),
    ("pom", "pomum", "apple", "apples"),
    ("kor_valen", "kor_valenim", "reindeer", "reindeer"),
    ("ais_valen", "ais_valenim", "sleigh", "sleighs"),
    ("dask", "daskum", "box", "boxes"),
    ("skar", "skarum", "knife", "knives"),
    ("pupet", "pupetim", "doll", "dolls"),
    ("brom", "bromum", "snowman", "snowmen"),
    ("zarg", "zargum", "robot", "robots"),
    ("sukel", "sukelim", "candy", "candies"),
    ("lum", "lumum", "candle", "candles"),
    ("felt", "feltim", "brush", "brushes"),
    ("naral", "naralum", "orange", "oranges"),
    ("bodun", "bodunum", "drum", "drums"),
    ("bumol", "bumolum", "teddy bear", "teddy bears"),
    ("gan", "geni", "gift", "gifts"),
    ("tob", "tobum", "toy", "toys"),
)
NOUN = {}
for s, p, a, b in NS:
    NOUN[s] = (a, b, False)
    NOUN[p] = (a, b, True)

NAMES = {"bertil", "gaspard", "plume", "zip"}
ADJ = {
    "aur": "golden", "bel": "blue", "bosk": "wooden", "eld": "old",
    "glim": "shiny", "grom": "big", "krak": "broken", "nov": "new",
    "rud": "red", "tin": "small", "urg": "ugly", "vak": "empty", "vir": "green",
}
ADJ.update({a + "i": b for a, b in ADJ.copy().items()})
VERB = {
    "bau": ("build", "builds", "built"), "fab": ("make", "makes", "made"),
    "frak": ("polish", "polishes", "polished"), "lat": ("sew", "sews", "sewed"),
    "lav": ("wash", "washes", "washed"), "mal": ("paint", "paints", "painted"),
    "num": ("count", "counts", "counted"), "pak": ("wrap", "wraps", "wrapped"),
    "perd": ("lose", "loses", "lost"), "port": ("bring", "brings", "brought"),
    "pur": ("clean", "cleans", "cleaned"), "rep": ("fix", "fixes", "fixed"),
    "rob": ("weigh", "weighs", "weighed"), "trag": ("carry", "carries", "carried"),
    "trov": ("find", "finds", "found"), "vid": ("see", "sees", "saw"),
}
LOC = {
    "fum": "chimney", "kav": "cellar", "kuz": "kitchen", "labor": "lab",
    "mans": "attic", "stal": "stable", "tolk": "workshop", "wald": "forest",
}
PREP = {"esse": "in", "anu": "near", "opo": "behind", "ami": "in front of"}
PLACE = {a + b: f"{p} the {s}" for a, s in LOC.items() for b, p in PREP.items()}
NUM = {s: i for i, s in enumerate(("mi", "du", "tre", "kar", "pen", "sen"), 1)}
EN = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty", "twenty-one", "twenty-two",
    "twenty-three", "twenty-four",
)


def number(ws):
    if not ws:
        return 0
    if "sen" not in ws:
        return NUM[ws[0]]
    i = ws.index("sen")
    a = NUM[ws[i - 1]] if i else 1
    b = NUM[ws[i + 1]] if i + 1 < len(ws) else 0
    return 6 * a + b


def phrase(ws):
    hd, *rest = ws
    if hd in NAMES:
        return hd, False

    sg, pl, mul = NOUN[hd]
    n = number([w for w in rest if w in NUM])
    mul = mul or n > 1
    txt = " ".join([*(ADJ[w] for w in rest if w in ADJ), pl if mul else sg])
    pre = []
    if "na" in rest:
        pre.append("the")
    if n:
        pre.append(EN[n])
    elif not pre and not mul:
        pre.append("an" if txt[0] in "aeiou" else "a")
    return " ".join([*pre, txt]), mul


def translate(txt):
    ws = txt.replace("kor valen", "kor_valen").replace("ais valen", "ais_valen").split()
    neg = ws[0] == "ne"
    if neg:
        ws.pop(0)
    end = PLACE[ws.pop(0)] if ws[0] in PLACE else ""
    tense = ws.pop() if ws[-1] in {"vo", "ke"} else ""
    base, pres, past = VERB[ws.pop()]
    i = next(i for i, w in enumerate(ws[1:], 1) if w in NOUN or w in NAMES)
    obj, _ = phrase(ws[:i])
    sub, mul = phrase(ws[i:])

    if tense == "vo":
        v = "will not " + base if neg else "will " + base
    elif tense == "ke":
        v = "did not " + base if neg else past
    elif neg:
        v = ("do not " if mul else "does not ") + base
    else:
        v = base if mul else pres
    return " ".join(w for w in (sub, v, obj, end) if w)


def rows(fn):
    with fn.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def solve_star_1(day):
    ans = [translate(r["elvish"]) for r in rows(day / "notes_to_translate.csv")]
    (day / "answer-1.txt").write_text("\n".join(ans) + "\n", encoding="utf-8")
    print(f"Saved {len(ans)} translations to answer-1.txt.")


if __name__ == "__main__":
    solve_star_1(Path(__file__).resolve().parent)
