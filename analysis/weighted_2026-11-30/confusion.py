"""Confusion matrices for healthy vs severe on the lateral-scan run (same classifier as scan.py).

  cd pc
  python ../analysis/weighted_2026-11-30/confusion.py --data final_data      # -> fig6_confusion.png, confusion.csv

Classifier: ridge regression (alpha 10) on cos/sin of the phase between recorded discs dr-ul and dl-ul at
11 tones 50-200 Hz (44 numbers per stamp), target 0 = healthy, 1 = severe, call severe if > 0.5.
A row scan's call = mean of its 5 stamps' outputs > 0.5.
Held out:  pass   = train on one pass, test the other (same rows seen, different reseat ~50 min later)
           row    = every stamp of that mold at that y (both passes) left out, i.e. a vertebra never seen
                    (both molds at that y are held out together, so the model never sees that height)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "pc"))
import scan  # noqa: E402


def predict(sc, X, key):
    y = (sc.mold == "severe").to_numpy(float)
    p = np.full(len(sc), np.nan)
    for k in key.unique():
        te = (key == k).to_numpy()
        p[te] = scan.ridge_class(X[~te], y[~te], X[te])
    return y, p


def cm(true, pred):
    return np.array([[np.sum((true == a) & (pred == b)) for b in (0, 1)] for a in (0, 1)])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--data", default="final_data")
    o = a.parse_args()
    t, f = scan.load(o.data)
    sc = t[(t.run == "scan") & t.mold.notna()].reset_index(drop=True)
    X = scan.relphase(f, sc.trial_id)
    res, rows = {}, []
    for scheme, key in [("pass held out", sc["pass"]), ("vertebra row held out", sc.y_mm)]:
        y, p = predict(sc, X, key)
        res[(scheme, "single stamp")] = cm(y > .5, p > .5)
        g = sc.assign(p=p, y=y).groupby(["mold", "y_mm", "pass"]).agg(p=("p", "mean"), y=("y", "first"))
        res[(scheme, "5-stamp row scan")] = cm(g.y > .5, g.p > .5)
        wrong = g[(g.p > .5) != (g.y > .5)]
        if len(wrong):
            print(f"{scheme}, wrong row scans:\n", wrong.round(2).to_string())
    for (s, u), m in res.items():
        rows.append({"held out": s, "unit": u, "healthy->healthy": m[0, 0], "healthy->severe": m[0, 1],
                     "severe->healthy": m[1, 0], "severe->severe": m[1, 1], "accuracy": np.trace(m) / m.sum()})
    R = pd.DataFrame(rows)
    print(R.round(3).to_string(index=False))
    R.round(3).to_csv(HERE / "confusion.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 7.6))
    for ax, ((s, u), m) in zip(axs.ravel(), res.items()):
        frac = m / m.sum(1, keepdims=True)
        ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i, j]}\n({frac[i, j]:.0%})", ha="center", va="center", fontsize=12,
                        color="white" if frac[i, j] > .6 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["healthy", "severe"], yticklabels=["healthy", "severe"],
               xlabel="predicted", ylabel="true")
        ax.set_title(f"{u}, {s}\naccuracy {np.trace(m) / m.sum():.0%} (n = {m.sum()})", fontsize=10)
    fig.suptitle("Healthy vs severe, weighted lateral-scan run 11-30 (discs ul, dr, dl)", fontsize=11)
    fig.tight_layout(); fig.savefig(HERE / "fig6_confusion.png", dpi=150)
    print(f"-> {HERE / 'fig6_confusion.png'}")


if __name__ == "__main__":
    main()
