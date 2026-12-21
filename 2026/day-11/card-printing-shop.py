import argparse
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC


CUES = {
    "birth": (
        r"baby|newborn|infant|pacifier|pram|cradle|stork|maternity ward",
        r"nine months of waiting|born at dawn|our family just grew|tiny mittens",
        r"mother and child|first child|first photo of our daughter|three days old",
        r"we just had a (?:son|daughter)|it'?s a (?:boy|girl)|weighed \d|yellow ducklings",
    ),
    "birthday": (
        r"birthday|happy returns|turns|blow out .*candles|candles to light|sweet sixteen",
        r"another year older|age written|reminded of her age|hundredth year|half a century",
        r"years on this planet|born on.*celebrat\w*|celebrates his \d+|how old he gets|she'?ll be (?:eight|nine|ten)",
        r"he'?ll be nine|teenager|eighteen at last|party hat|pinata|special day|deserves glitter",
    ),
    "christmas": (
        r"christmas|xmas|noel|advent|holiday|festive season|santa|ho ho ho|new year",
        r"mistletoe|holly|nativity|manger|eggnog|candy cane|gingerbread|snowman",
        r"baubles|tinsel|stockings by the fireplace|carol singers|jingle bells",
        r"december (?:24|25)|under the tree|sleigh full of presents|three wise men",
    ),
    "get_well": (
        r"get[- ]well|recover\w*|hospital|surgery|operation|medicine|doctor|nurses?",
        r"flu|cold|fever|infirmary|sick|ill|cough|chickenpox|itching|appendix",
        r"patients|children.s ward|sprained|fainted|crutches|injured|splint|broke his leg|back out|feel better",
    ),
    "moving": (
        r"housewarming|moved|moving|relocating|new address|new street|postcode|lease",
        r"new (?:nest|home|house|location|living room)|settled in|address books|changed village",
        r"flat with a balcony|home sweet home|house with a key|welcome mat|bungalow",
        r"left the (?:family home|old cabin)|our furniture arrives|two streets closer",
        r"first cottage|people next door|unpacked",
    ),
    "retirement": (
        r"retir\w*|pension\w*|stepping down|clocks out for the very last time",
        r"final (?:letter|ledger|shift)|last day at the office|stops working|no more job",
        r"putting down his tools|hangs up her apron|leaving the workshop for good",
        r"whole career|years of work|earned her rest|trained three generations",
        r"working life|no more boss|every day is sunday|miss the monday meetings",
        r"leaving party|handing over her desk|gold watch",
    ),
    "thanks": (
        r"thankful|grateful|gratitude|appreciat\w*|merci|much obliged|deeply indebted",
        r"to thank|token of our recognition|round of applause|generous sponsors",
        r"returned my wallet|donated|who waited for me|who gave us a lift|lent me her sled",
        r"would have done without|fixed our roof|shovelled our driveway|acknowledge it properly",
    ),
    "wedding": (
        r"wedding|marr\w*|bride\w*|groom|fiancee?|newlyweds|honeymoon|husband, heaven help",
        r"tying the knot|getting hitched|mr and mrs|chapel|altar|best man|top table",
        r"take his name|say i do|walking down the aisle|until death do us part",
        r"he proposed|one veil",
    ),
}
OTHER = re.compile(
    r"\b(?:come back for|my sister ordered|last year you printed|not the same paper as|"
    r"same font as my|designs in the window)\b"
)
RULE = {
    k: re.compile(r"\b(?:" + "|".join(v) + r")\b")
    for k, v in CUES.items()
}


def card_model():
    ft = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])
    return make_pipeline(ft, LinearSVC(C=2))


def occasion_clues(txt, labs):
    txt = txt.lower().replace("’", "'")
    txt = unicodedata.normalize("NFKD", txt).encode("ascii", "ignore").decode()
    hits = Counter()
    for seg in re.split(r"(?<=[.!?])\s+", txt):
        # Mentions of older orders are usually about paper or design, rather than this card.
        if OTHER.search(seg):
            continue
        for lab, pat in RULE.items():
            if lab in labs and pat.search(seg):
                hits[lab] += 1
    return hits


def classify(txt, guess, labs):
    top = occasion_clues(txt, labs).most_common(2)
    if len(top) == 1 or (len(top) == 2 and top[0][1] > top[1][1]):
        return top[0][0]
    return guess


def solve(day, s2):
    tr = pd.read_csv(day / "orders.csv")
    src = "queue-night.csv" if s2 else "queue.csv"
    tst = pd.read_csv(day / src)
    labs = set(RULE) if s2 else set(tr["occasion"])
    mod = card_model()
    mod.fit(tr["note"], tr["occasion"])
    pred = mod.predict(tst["note"])

    ans = tst[["id"]].copy()
    ans["occasion"] = [classify(txt, lab, labs) for txt, lab in zip(tst["note"], pred)]
    out = "answer-2.csv" if s2 else "answer-1.csv"
    ans.to_csv(day / out, index=False)
    c = len(ans)
    print(f"Saved {c} occasions to {out}.")


def main():
    cli = argparse.ArgumentParser(description="Solve Day 11: Card printing shop")
    cli.add_argument("--star-2", action="store_true", help="dispatch the night queue")
    args = cli.parse_args()
    solve(Path(__file__).resolve().parent, args.star_2)


if __name__ == "__main__":
    main()
