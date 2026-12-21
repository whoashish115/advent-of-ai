import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize, minimize_scalar
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures


ING = ["butter_g", "sugar_g", "cinnamon_g", "honey_g"]
COLS = ["flour_g", *ING, "bake_min", "oven_c"]
CTR = np.array([120, 140, 10, 60, 13, 190])
SCL = np.array([80, 100, 10, 60, 7, 40])
COST = np.array([0.12, 0.03, 1.2, 0.15, 0, 0])
LIM = np.array([[40, 200], [40, 240], [0, 20], [0, 120], [6, 20], [150, 230]])


def cinnamon_effect(df):
    x = df[ING]
    mod = make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        LinearRegression(),
    )
    mod.fit(x, df["score"])

    # Add one gram of cinnamon to each batch and keep its other amounts fixed.
    more = x.copy()
    more["cinnamon_g"] += 1
    return (mod.predict(more) - mod.predict(x)).mean()


def dough_terms(a):
    fl = a[:, 0]
    # Convert ingredient weights to their equivalent amounts for 300 g of flour.
    rat = a[:, 1:5] * (300 / fl[:, None])
    x = np.column_stack([(fl - 300) / 55, (rat - CTR[:4]) / SCL[:4]])
    return PolynomialFeatures(degree=2).fit_transform(x)


def heat_terms(a, pv):
    h = a[:, -2] * (a[:, -1] - pv) / 1000
    return np.column_stack([h, h**2])


def fit_kitchen(df):
    a = df[COLS].to_numpy(dtype=float)
    x = dough_terms(a)
    y = df["score"].to_numpy()

    def fit(pv):
        z = np.column_stack([x, heat_terms(a, pv)])
        p0 = np.linalg.lstsq(z, y, rcond=None)[0]

        def err(b):
            return (z @ b).clip(0, 100) - y

        def jac(b):
            p = z @ b
            return z * ((p > 0) & (p < 100))[:, None]

        # A few tastings are clipped to the bottom of the score scale.
        return least_squares(err, p0, jac=jac)

    res = minimize_scalar(lambda pv: fit(pv).cost, bounds=(10, 160), method="bounded")
    return fit(res.x).x, res.x


def recipe_scores(a, b, pv):
    z = np.column_stack([dough_terms(a), heat_terms(a, pv)])
    return (z @ b).clip(0, 100)


def best_recipe(b, pv):
    bd = (LIM - CTR[:, None]) / SCL[:, None]

    def score(x):
        a = np.r_[300, CTR + x * SCL][None, :]
        return -recipe_scores(a, b, pv)[0]

    def left(x):
        # Leave 0.02 pennies of room for rounding.
        return 41.28 - 6 - (CTR + x * SCL) @ COST

    res = minimize(
        score,
        np.zeros(6),
        method="SLSQP",
        bounds=bd,
        constraints=[{"type": "ineq", "fun": left}],
        options={"ftol": 1e-9},
    )
    if not res.success:
        raise RuntimeError(f"Recipe optimization failed: {res.message}")
    return (CTR + res.x * SCL).round(2)


def main():
    cli = argparse.ArgumentParser(description="Solve Day 9: North Pole kitchen")
    cli.add_argument("--star-2", action="store_true", help="find the contest recipe")
    args = cli.parse_args()
    day = Path(__file__).resolve().parent
    df = pd.read_csv(day / "daily-batches.csv")

    if args.star_2:
        tst = pd.read_csv(day / "test-kitchen.csv")
        tr = pd.concat([tst, df.assign(bake_min=12, oven_c=180)], ignore_index=True)
        b, pv = fit_kitchen(tr)
        rec = best_recipe(b, pv)
        ans = ", ".join(f"{v:g}" for v in rec)
        name = "answer-2.txt"
    else:
        ans = f"{cinnamon_effect(df):.2f}"
        name = "answer-1.txt"

    (day / name).write_text(f"{ans}\n", encoding="utf-8")
    print(ans)


if __name__ == "__main__":
    main()
