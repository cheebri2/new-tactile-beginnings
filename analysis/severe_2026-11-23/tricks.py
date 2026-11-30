"""Three no-new-stamp tricks from the 2026-11-28 brainstorm, tested on the stamps we have.

  1. robust Cobb readout   median of pass Cobbs; Huber curve fit; outlier-replaced segment Cobb
  2. pair training         learn from differences between stamps at the same vertebra/session
                           (= ridge on features and labels centred within each session+mold+row)
  3. template matching     per-feature curve vs offset, read a stamp by best match (no shrinkage),
                           with the match distance as a bad-stamp score

Locator inputs: phase between recorded ul and dr only (healthy in every session), 50-200 Hz.
Tests: aligned (11-22) and severe (11-23) molds with each pass held out in turn, moderate (11-25) blind.
Run from pc/ with final_data present: python ../analysis/severe_2026-11-23/tricks.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from piezo import locate  # noqa: E402
from locator import stamps, levels  # noqa: E402
from cobb import fit_segments  # noqa: E402

OUT = Path("../analysis/severe_2026-11-23")
LV = ["T12", "T11", "T10", "T9", "T8"]
MOLD = {"healthy_vertebra": "aligned", "severe_scoliosis": "severe", "mod_scoliosis": "moderate"}


def load(bad):
    tr, fe = locate.load("final_data", "cw90", bad)
    st = stamps(tr, list(MOLD))
    st = st[~((st.object == "severe_scoliosis") & (st.session != "2026-11-23"))].reset_index(drop=True)
    st["mold"] = st.object.map(MOLD)
    lv, dy, sx = levels(st)
    st["level"], st["dy"], st["spine_true"] = lv, dy, sx
    st["label"] = st.x_mm - st.spine_true                      # head minus spine at that vertebra
    X, _, ch, fr = locate.relphase_matrix(fe, st.trial_id)
    return st, X, fe, ch, fr


# ------------------------------------------------------------------ locators

def ridge_model(X, y, g):
    raw = locate.grouped_cv(X, y, g); sl, ic = np.polyfit(y, raw, 1)
    m = locate.ridge_fit(X, y, locate.pick_alpha(X, y, g))
    return lambda Z: (locate.ridge_predict(m, Z) - ic) / sl


def pair_model(X, y, g, cell):
    """Fit on within-cell differences: X and y centred inside each session+mold+row cell, so anything
    a cell shares (session offset, drift, mold edge) cannot be learned. Intercept set globally."""
    Xc, yc = X.astype(float).copy(), y.astype(float).copy()
    for c in np.unique(cell):
        k = cell == c
        Xc[k] -= Xc[k].mean(0); yc[k] -= yc[k].mean()
    keep = np.array([(cell == c).sum() > 1 and np.ptp(y[cell == c]) > 0 for c in cell])
    Xc, yc, gk = Xc[keep], yc[keep], g[keep]
    raw = locate.grouped_cv(Xc, yc, gk); sl, _ = np.polyfit(yc, raw, 1)
    m = locate.ridge_fit(Xc, yc, locate.pick_alpha(Xc, yc, gk))
    w = ((X - m["mu"]) / m["sd"]) @ m["w"] / sl
    b = float(np.mean(y - w))
    return lambda Z: ((Z - m["mu"]) / m["sd"]) @ m["w"] / sl + b


class Template:
    """Each feature as a cubic in the offset; a stamp is read at the offset whose template is closest
    (scaled by each feature's residual SD). min distance / n features = bad-stamp score."""
    GRID = np.linspace(-25, 25, 501)

    def __init__(self, X, y, deg=3):
        self.c = [np.polyfit(y, X[:, j], deg) for j in range(X.shape[1])]
        T = self.table(y)
        self.sd = (X - T).std(0) + 1e-6
        self.G = self.table(self.GRID)

    def table(self, o):
        return np.stack([np.polyval(c, o) for c in self.c], axis=1)

    def read(self, Z):
        d = (((Z[:, None, :] - self.G[None]) / self.sd) ** 2).mean(2)      # stamps x grid
        k = d.argmin(1)
        return self.GRID[k], d[np.arange(len(Z)), k]


# ------------------------------------------------------------------ Cobb readouts

def huber_poly(y, x, deg=3, c=3.0, it=30):
    """Polynomial fit with Huber weights (c in mm); returns coefficients and final weights."""
    w = np.ones_like(x)
    for _ in range(it):
        p = np.polyfit(y, x, deg, w=np.sqrt(w))
        r = x - np.polyval(p, y)
        w = np.where(np.abs(r) <= c, 1.0, c / np.abs(r))
    return p, w


def readouts(cen, mold):
    """cen: centred stamps with columns level, repeat, spine. Returns dict of Cobb estimates."""
    mx, my = locate.mold(mold); Y = dict(zip(locate.LEVELS, my))
    t = cen.pivot_table(index="repeat", columns="level", values="spine", aggfunc="median").reindex(columns=LV)
    t = t.dropna()
    yy = np.array([Y[l] for l in LV])
    per_pass = [fit_segments(yy, t.loc[r].to_numpy())[0] for r in t.index]
    med = t.median().to_numpy()
    out = {"passes": len(t), "pass Cobbs": ", ".join(f"{v:.0f}" for v in per_pass),
           "A median spine": fit_segments(yy, med)[0], "B median of pass Cobbs": float(np.median(per_pass))}
    # C: Huber cubic through every centred stamp; Cobb = segment tilts of the fitted curve at the 5 levels
    pts = cen.assign(yv=cen.level.map(Y))
    p, _ = huber_poly(pts.yv.to_numpy(float), pts.spine.to_numpy(float))
    out["C robust curve"] = fit_segments(yy, np.polyval(p, yy))[0]
    # D: median spine per vertebra, replace a vertebra > 5 mm off the robust curve by the curve
    fitv = np.polyval(p, yy); bad = np.abs(med - fitv) > 5
    out["D outlier-replaced"] = fit_segments(yy, np.where(bad, fitv, med))[0]
    out["replaced"] = ",".join(np.array(LV)[bad]) or "-"
    # design numbers for the same curve methods
    out["design"] = fit_segments(my, mx)[0]
    return out


# ------------------------------------------------------------------ run

def evaluate(st, X, method):
    """Spine estimates for centred stamps: aligned + severe held out by pass, moderate blind."""
    tr_mask = st.mold.isin(["aligned", "severe"]).to_numpy()
    g = (st.mold.str[0] + st.y_mm.astype(int).astype(str)).to_numpy()
    cell = (st.session + st.mold + st.y_mm.astype(str)).to_numpy()
    y = st.label.to_numpy(float)
    res, scores = [], []

    def fit(m):
        if method == "ridge":
            return ridge_model(X[m], y[m], g[m]), None
        if method == "pairs":
            return pair_model(X[m], y[m], g[m], cell[m]), None
        t = Template(X[m], y[m])
        return (lambda Z: t.read(Z)[0]), t

    for mold in ("aligned", "severe"):
        for r in sorted(st[st.mold == mold].repeat.unique()):
            te = ((st.mold == mold) & (st.repeat == r)).to_numpy()
            f, _ = fit(tr_mask & ~te)
            res.append(st[te].assign(pred=f(X[te])))
    te = (st.mold == "moderate").to_numpy()
    f, t = fit(tr_mask)
    res.append(st[te].assign(pred=f(X[te])))
    d = pd.concat(res)
    d["spine"] = d.x_mm - d.pred
    d["err"] = d.spine - d.spine_true
    return d, t


def centred(d, mold):
    """x = 0 stamps; on the aligned raster keep, per vertebra, only the row whose process is nearest."""
    c = d[(d.mold == mold) & (d.x_mm == 0)]
    best = c.assign(a=c.dy.abs()).groupby("level").a.transform("min")
    return c[c.dy.abs() == best]


if __name__ == "__main__":
    BAD = sys.argv[1].split(",") if len(sys.argv) > 1 else ["dl", "ur"]
    TAG = "_" + "-".join(BAD)
    st, X, fe, ch, fr = load(BAD)
    print("left out (recorded):", BAD)
    rows, errs = [], []
    preds = {}
    for method in ("ridge", "pairs", "template"):
        d, tmpl = evaluate(st, X, method)
        preds[method] = d
        for mold in ("aligned", "severe", "moderate"):
            c = centred(d, mold)
            errs.append({"locator": method, "mold": mold, "centred MAE (mm)": c.err.abs().mean(),
                         "all-stamp MAE (mm)": d[d.mold == mold].err.abs().mean(),
                         "worst centred (mm)": c.err.abs().max()})
            rows.append({"locator": method, "mold": mold, **readouts(c, mold)})
    E = pd.DataFrame(errs).round(1)
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("PER-STAMP ERROR (spine position, mm)\n", E.pivot(index="locator", columns="mold",
          values=["centred MAE (mm)", "worst centred (mm)"]).to_string(), "\n")
    print("COBB (deg)\n", R.round(1).to_string(index=False))
    R.round(1).to_csv(OUT / f"tricks_cobb{TAG}.csv", index=False); E.to_csv(OUT / f"tricks_error{TAG}.csv", index=False)
    pd.concat([v.assign(locator=k) for k, v in preds.items()])[
        ["locator", "trial_id", "mold", "session", "x_mm", "y_mm", "repeat", "level", "dy", "spine_true",
         "spine", "err"]].to_csv(OUT / f"tricks_predictions{TAG}.csv", index=False)

    # bad-stamp score: template on 3 discs (incl. recorded ur) trained 11-22/23, scored on every stamp
    st3, X3, *_ = load(["dl"])
    tr = st3.mold.isin(["aligned", "severe"]).to_numpy()
    sc = np.full(len(st3), np.nan)
    g = (st3.mold + st3.repeat.astype(str)).to_numpy()
    for k in np.unique(g[tr]):                      # training stamps scored held out by pass
        te = g == k
        sc[te] = Template(X3[tr & ~te], st3.label.to_numpy(float)[tr & ~te]).read(X3[te])[1]
    t3 = Template(X3[tr], st3.label.to_numpy(float)[tr])
    sc[~tr] = t3.read(X3[~tr])[1]
    st3["score"] = sc
    thr = np.percentile(sc[tr], 99)
    print(f"\nBAD-STAMP SCORE, 3-disc template (recorded ur in): 99th pct of held-out 11-22/23 = {thr:.2f}")
    print(st3.groupby(["session", "mold"]).score.agg(["median", "max", lambda s: f"{(s > thr).mean():.0%} flagged"])
          .round(2).to_string())
    # same score with the ul-dr template, to see whether it flags the bad moderate T12
    d = preds["template"]
    st2 = st.copy(); tr2 = st2.mold.isin(["aligned", "severe"]).to_numpy()
    t2 = Template(X[tr2], st2.label.to_numpy(float)[tr2])
    st2["score"] = t2.read(X)[1]
    sc2 = np.full(len(st2), np.nan); g2 = (st2.mold + st2.repeat.astype(str)).to_numpy()
    for k in np.unique(g2[tr2]):
        te = g2 == k
        sc2[te] = Template(X[tr2 & ~te], st2.label.to_numpy(float)[tr2 & ~te]).read(X[te])[1]
    print(f"\nul-dr template: 99th pct of held-out 11-22/23 scores = {np.nanpercentile(sc2[tr2], 99):.2f}, "
          f"median {np.nanmedian(sc2[tr2]):.2f}")
    st2["err"] = (st2.x_mm - t2.read(X)[0]) - st2.spine_true
    m = st2[st2.mold == "moderate"]
    print("\nul-dr template score on moderate stamps (score vs error):")
    print(m.groupby("level")[["score", "err"]].median().reindex(LV).round(2).to_string())
    st3[["trial_id", "session", "mold", "level", "score"]].to_csv(OUT / "tricks_badstamp_score.csv", index=False)
