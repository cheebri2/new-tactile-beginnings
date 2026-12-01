"""Lateral-scan run, 2026-11-30 evening (plan_scan.py seed 1): healthy + severe molds, rows y = 0/30/60/85/125,
head x = -10/-5/0/+5/+10 in random order, 2 passes, regular weight, head turned cw90.

  cd pc
  python ../analysis/weighted_2026-11-30/scan.py --data final_data

1. quality      SNR per disc; pass-to-pass spread at the same spot (the passes are ~50 min apart, so this
                includes drift), next to the afternoon weighted stamps and the unweighted batches
2. classify     healthy vs severe from one stamp / one whole row scan, held out by pass or by vertebra row
3. locate       spine x at each row from the SHAPE of the 5-stamp scan, vertebra row held out
                (template shift fit, below), against the single-stamp ridge (offset.py) for comparison
4. cobb         segment Cobb from the 5 located rows, per pass, severe (design 47.4) and healthy (7.0)

Template shift fit: every stamp's features (cos/sin of phase between recorded discs ul, dr, dl, 50-200 Hz,
standardised) are modelled as  f(u) + b_scan,  where u = head x - spine x (head-to-spine offset) and b_scan
is a constant per scan (the vertebra's own baseline, which swamped single-stamp readings). f is a cubic in
u per feature, fitted on the training scans with b removed (everything de-meaned within each scan). A
held-out scan is read by sliding the template: the spine x whose f(x - s), de-meaned, best matches the
scan's de-meaned features. Only the change across the 5 head positions is used, never the level.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PC = HERE.parents[1] / "pc"
sys.path.insert(0, str(PC))
from piezo import locate  # noqa: E402
import cobb as cb  # noqa: E402

DISCS = ["ul", "dr", "dl"]          # recorded names; ur weak since 11-25
FMIN, FMAX = 50, 200
GRID = np.linspace(-20, 20, 401)
COL = {"aligned": "#27ae60", "severe": "#c0392b"}
NAME = {"aligned": "healthy", "severe": "severe"}


def load(data):
    t = pd.read_csv(Path(data) / "trials.csv")
    f = pd.read_csv(Path(data) / "features.csv")
    t["session"] = t.session.astype(str)
    t["notes"] = t.notes.fillna("").astype(str)
    ok = (t.timing == "events") & (t.stream_lost_blocks.fillna(0) == 0) & (t.stream_bad_blocks.fillna(0) == 0)
    t = t[ok].copy()
    t["run"] = np.select([t.notes.str.contains("plan_1"), t.session == "2026-11-30"], ["scan", "weighted"],
                         "unweighted " + t.session.str[5:])
    t["pass"] = t.notes.str.extract(r"pass (\d+)")[0].astype(float)
    t["mold"] = t.object.map(locate.OBJECT_MOLD)
    f = f[(f.freq_hz >= FMIN) & (f.freq_hz <= FMAX)]
    return t, f


def relphase(f, ids, discs=DISCS):
    p = f[f.channel.isin(discs)].pivot_table(index="trial_id", columns=["channel", "freq_hz"], values="phase_deg")
    p = p.loc[list(ids)]
    rel = np.hstack([np.radians(p[c].to_numpy() - p["ul"].to_numpy()) for c in discs if c != "ul"])
    return np.hstack([np.cos(rel), np.sin(rel)])


# ------------------------------------------------------------------ 1 quality
def quality(t, f):
    st = t[t.mold.notna()]
    snr = (f.merge(st[["trial_id", "run"]], on="trial_id").groupby(["run", "channel"]).snr_db.median()
           .unstack().round(1))
    rows = []
    for (run, mold, x, y), g in st.groupby(["run", "mold", "x_mm", "y_mm"]):
        if len(g) < 2:
            continue
        ph = f[f.trial_id.isin(g.trial_id)].pivot_table(index="trial_id", columns=["channel", "freq_hz"],
                                                         values="phase_deg")
        amp = f[f.trial_id.isin(g.trial_id)].pivot_table(index="trial_id", columns=["channel", "freq_hz"], values="amp")
        r = {"run": run, "mold": mold, "x": x, "y": y}
        for a, b in [("ul", "dr"), ("dl", "ul"), ("dl", "dr")]:
            if a in ph and b in ph:
                z = np.exp(1j * np.radians(ph[a].to_numpy() - ph[b].to_numpy()))
                r[f"phase {a}-{b} (deg)"] = np.median(np.degrees(np.sqrt(-2 * np.log(np.clip(np.abs(z.mean(0)), 1e-9, 1)))))
        for c in ("ul", "dr", "dl"):
            r[f"amp {c} (dB)"] = np.nanmedian((20 * np.log10(amp[c].clip(lower=1e-3))).std(axis=0, ddof=1))
        rows.append(r)
    R = pd.DataFrame(rows)
    order = ["unweighted 11-22", "unweighted 11-23", "unweighted 11-25", "weighted", "scan"]
    S = R.groupby("run").median(numeric_only=True).drop(columns=["x", "y"]).reindex(order).round(1)
    return snr.reindex(order), S


# ------------------------------------------------------------------ 2 classify
def ridge_class(Xtr, ytr, Xte, alpha=10.0):
    m = locate.ridge_fit(Xtr, ytr, alpha)
    return locate.ridge_predict(m, Xte)


def classify(sc, X):
    y = (sc.mold == "severe").to_numpy(float)
    out = {}
    for scheme, key in [("pass held out", sc["pass"]), ("vertebra row held out", sc.y_mm)]:
        p = np.full(len(sc), np.nan)
        for k in key.unique():
            te = (key == k).to_numpy()
            p[te] = ridge_class(X[~te], y[~te], X[te])
        stamp_acc = ((p > 0.5) == (y > 0.5)).mean()
        g = sc.assign(p=p, y=y).groupby(["mold", "y_mm", "pass"]).agg(p=("p", "mean"), y=("y", "first"))
        out[scheme] = {"single stamp": stamp_acc, "whole row scan (5 stamps)": ((g.p > 0.5) == (g.y > 0.5)).mean(),
                       "n stamps": len(sc), "n scans": len(g)}
    return pd.DataFrame(out).T


# ------------------------------------------------------------------ 3 locate
def basis(u, deg=3):
    u = np.asarray(u, float) / 10
    return np.stack([u ** k for k in range(1, deg + 1)], -1)


def fit_template(Xs, us, scan_ids, deg=3):
    Xd, Bd = [], []
    for s in np.unique(scan_ids):
        m = scan_ids == s
        Xd.append(Xs[m] - Xs[m].mean(0)); B = basis(us[m], deg); Bd.append(B - B.mean(0))
    Xd, Bd = np.vstack(Xd), np.vstack(Bd)
    lam = 1e-2 * np.eye(Bd.shape[1])
    return np.linalg.solve(Bd.T @ Bd + lam, Bd.T @ Xd)          # deg x features


def read_scan(C, Xscan, xs, deg=3):
    Xd = Xscan - Xscan.mean(0)
    err = []
    for s in GRID:
        B = basis(xs - s, deg); B = B - B.mean(0)
        err.append(((Xd - B @ C) ** 2).sum())
    err = np.array(err)
    return GRID[err.argmin()], err


def locate_scans(sc, X):
    """Vertebra row held out: every stamp of that mold at that y (both passes) leaves training."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    scan_id = (sc.mold + "/" + sc.y_mm.astype(str) + "/" + sc["pass"].astype(int).astype(str)).to_numpy()
    row_id = (sc.mold + "/" + sc.y_mm.astype(str)).to_numpy()
    u = (sc.x_mm - sc.spine_true).to_numpy()
    rows = []
    for r in np.unique(row_id):
        tr = row_id != r
        C = fit_template(Z[tr], u[tr], scan_id[tr])
        for s in np.unique(scan_id[~tr]):
            m = scan_id == s
            est, _ = read_scan(C, Z[m], sc.x_mm.to_numpy()[m])
            g = sc[m].iloc[0]
            rows.append({"mold": g.mold, "y_mm": g.y_mm, "pass": int(g["pass"]), "spine_true": g.spine_true,
                         "spine_est": est})
    d = pd.DataFrame(rows)
    d["err"] = d.spine_est - d.spine_true
    return d


def single_stamp(sc, data):
    """offset.py ridge (one stamp -> spine x), same discs, vertebra row held out, for comparison."""
    import offset as off
    st, fe = off.labelled(data, ["ur"])
    st = st[st.trial_id.isin(sc.trial_id)].reset_index(drop=True)
    X = off.features(fe, st.trial_id)[0]
    y = st.label.to_numpy(float)
    row = (st.mold + "/" + st.y_mm.astype(str)).to_numpy()
    est = np.full(len(st), np.nan)
    for r in np.unique(row):
        te = row == r
        m = off.fit(X[~te], y[~te], row[~te])
        est[te] = st.x_mm.to_numpy()[te] - off.offset(m, X[te])
    st["spine_est"] = est
    st["err"] = est - st.spine_true
    return st


# ------------------------------------------------------------------ 4 cobb
def cobbs(d):
    rows = []
    for (mold, p), g in d.groupby(["mold", "pass"]):
        yy = g.y_mm + locate.SENSOR_CENTRE_MM
        rows.append({"mold": NAME[mold], "pass": p, "segment Cobb est": cb.fit_segments(yy, g.spine_est)[0],
                     "segment Cobb design (these rows)": cb.fit_segments(yy, g.spine_true)[0],
                     "c-curve Cobb est": cb.fit_c(yy, g.spine_est)[0]})
    for mold, g in d.groupby("mold"):
        v = g.groupby("y_mm").agg(e=("spine_est", "mean"), t=("spine_true", "first")).reset_index()
        yy = v.y_mm + locate.SENSOR_CENTRE_MM
        rows.append({"mold": NAME[mold], "pass": "mean of 2", "segment Cobb est": cb.fit_segments(yy, v.e)[0],
                     "segment Cobb design (these rows)": cb.fit_segments(yy, v.t)[0],
                     "c-curve Cobb est": cb.fit_c(yy, v.e)[0]})
    return pd.DataFrame(rows)


def plot(d, ss, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, mold in zip(axs, ["aligned", "severe"]):
        g = d[d.mold == mold].sort_values("y_mm")
        v = g.groupby("y_mm").spine_true.first()
        ax.plot(v.index, v.values, "k--", lw=1.4, label="design")
        for p, h in g.groupby("pass"):
            ax.plot(h.y_mm, h.spine_est, "o-", color=COL[mold], alpha=0.5 + 0.4 * (p == 1), ms=6,
                    label=f"lateral scan, pass {p}")
        s = ss[(ss.mold == mold) & (ss.x_mm == 0)].groupby("y_mm").spine_est.median()
        ax.plot(s.index, s.values, "x:", color="0.4", ms=7, label="single centred stamp (median of 2)")
        ax.axhline(0, color="0.85", lw=0.8, zorder=0)
        ax.set(title=f"{NAME[mold]} mold: spine x per row, vertebra row held out", xlabel="stamp y (mm)")
        ax.legend(fontsize=8)
    axs[0].set_ylabel("spine x at sensor centre (mm, + = mold right)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="final_data")
    a = p.parse_args()
    pd.set_option("display.width", 220)
    t, f = load(a.data)
    snr, S = quality(t, f)
    print("1. SNR (dB, median over 50-200 Hz) per recorded disc\n", snr.to_string())
    print("\nSpread between reseats at one spot, median over spots (scan: the two passes ~50 min apart)\n", S.to_string())
    S.to_csv(HERE / "scan_quality.csv")

    sc = t[(t.run == "scan") & t.mold.notna()].reset_index(drop=True)
    sc["spine_true"] = [float(locate.spine_x_at(y, m)) for y, m in zip(sc.y_mm, sc.mold)]
    X = relphase(f, sc.trial_id)
    C = classify(sc, X)
    print("\n2. Healthy vs severe accuracy\n", C.to_string())
    C.to_csv(HERE / "scan_classify.csv")

    d = locate_scans(sc, X)
    ss = single_stamp(sc, a.data)
    d.round(2).to_csv(HERE / "scan_locate.csv", index=False)
    print("\n3. Spine x per row from the lateral scan (vertebra row held out)\n",
          d.pivot_table(index=["mold", "pass"], columns="y_mm", values="spine_est").round(1).to_string())
    print(" design\n", d.groupby(["mold", "y_mm"]).spine_true.first().unstack().round(1).to_string())
    summ = pd.DataFrame({
        "lateral scan, per pass": d.groupby("mold").err.apply(lambda e: e.abs().mean()),
        "lateral scan, mean of 2 passes": d.groupby(["mold", "y_mm"]).agg(e=("spine_est", "mean"), t=("spine_true", "first"))
            .assign(a=lambda v: (v.e - v.t).abs()).groupby("mold").a.mean(),
        "single centred stamp (ridge)": ss[ss.x_mm == 0].groupby("mold").err.apply(lambda e: e.abs().mean()),
        "always answer 0": d.groupby("mold").spine_true.apply(lambda e: e.abs().mean())}).round(1)
    summ.index = summ.index.map(NAME)
    print("\nMAE (mm)\n", summ.to_string())
    summ.to_csv(HERE / "scan_locate_summary.csv")
    sev = d[d.mold == "severe"]
    print("severe: side right where |design| >= 3 mm:",
          f"{(np.sign(sev.spine_est) == np.sign(sev.spine_true))[sev.spine_true.abs() >= 3].mean():.0%}")

    K = cobbs(d)
    print("\n4. Cobb (deg)\n", K.round(1).to_string(index=False))
    K.round(1).to_csv(HERE / "scan_cobb.csv", index=False)
    plot(d, ss, HERE / "fig5_scan_locate.png")
    print(f"\n-> {HERE}")


if __name__ == "__main__":
    main()
