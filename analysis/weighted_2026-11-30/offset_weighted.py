"""Offset model on the 2026-11-30 weighted stamps (head x = -10, 0, +10 on the healthy and severe molds,
rows y = 0, 30, 60, 85, 125, 3 reseats, head turned cw90, regular weight on the head).

  cd pc
  python ../analysis/weighted_2026-11-30/offset_weighted.py --data final_data
  python ../analysis/weighted_2026-11-30/offset_weighted.py --data final_data --save   # also writes models/offset_weighted.json

Same model as pc/offset.py (ridge on cos/sin of the phase between discs, 50-200 Hz, label = head x - spine x).
Held-out schemes, from easiest to hardest:
  reseat held out   all stamps of one reseat number (r1, r2 or r3) out; the other reseats of the same spot stay in
  row held out      every stamp of one mold at one y out (all head x): that vertebra is never seen
  mold held out     the whole other mold is the only training data
Time caveat: bri recorded x = 0 (18:24-19:12), then x = -10 (19:22-19:40), then x = +10 (19:43-20:00). Head x is
therefore tied to time block, and slow drift could pass for head position. The 'severe minus healthy' check
compares the two molds at the same x and y, stamped about 2 minutes apart, so drift cancels: the spine estimate
difference should equal the design difference.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PC = HERE.parents[1] / "pc"
sys.path.insert(0, str(PC))
import offset as off  # noqa: E402

DAY = "2026-11-30"
DISCS = {"ul-dr": ["dl", "ur"], "ul-dr-dl": ["ur"]}     # value = recorded discs left out
COL = {"aligned": "#27ae60", "severe": "#c0392b"}


def run(data, bad, scheme, extra_sessions=()):
    st, fe = off.labelled(data, bad)
    st = st[st.session.astype(str).isin([DAY, *extra_sessions])].reset_index(drop=True)
    X = off.features(fe, st.trial_id)[0]
    y = st.label.to_numpy(float)
    day = (st.session.astype(str) == DAY).to_numpy()
    key = {"reseat held out": st.session.astype(str) + "/r" + st.repeat.astype(str),
           "row held out": st.session.astype(str) + "/" + st.mold + "/" + st.y_mm.astype(str),
           "mold held out": st.mold}[scheme].to_numpy()
    groups = st.pass_id.to_numpy()
    pred = np.full(len(st), np.nan)
    for k in np.unique(key[day]):
        te = key == k
        tr = ~te if scheme != "mold held out" else (~te)
        if scheme == "mold held out":       # never see that mold on any day
            tr = st.mold.to_numpy() != k
        m = off.fit(X[tr], y[tr], groups[tr])
        pred[te & day] = off.offset(m, X[te & day])
    d = st[day].copy()
    d["spine_est"] = d.x_mm - pred[day]
    d["err"] = d.spine_est - d.spine_true
    return d


def summarise(d):
    c = d[d.x_mm == 0]
    r = {"MAE all stamps": d.err.abs().mean(),
         "MAE centred": c.err.abs().mean(),
         "MAE centred healthy": c[c.mold == "aligned"].err.abs().mean(),
         "MAE centred severe": c[c.mold == "severe"].err.abs().mean(),
         "guess 0, centred severe": c[c.mold == "severe"].spine_true.abs().mean()}
    # median of reseats per spot, centred
    v = c.groupby(["mold", "y_mm"]).agg(e=("spine_est", "median"), t=("spine_true", "first"))
    r["centred, median of 3 reseats MAE"] = (v.e - v.t).abs().mean()
    r["side right, severe |true|>=3"] = (np.sign(v.e) == np.sign(v.t))[(v.t.abs() >= 3)].mean()
    # severe minus healthy at same x, y (drift-free)
    g = d.groupby(["x_mm", "y_mm", "mold"]).agg(e=("spine_est", "median"), t=("spine_true", "first")).unstack("mold")
    de, dt = g[("e", "severe")] - g[("e", "aligned")], g[("t", "severe")] - g[("t", "aligned")]
    r["sev-healthy diff MAE"] = (de - dt).abs().mean()
    r["sev-healthy diff r"] = np.corrcoef(de, dt)[0, 1]
    r["sev-healthy diff slope"] = np.polyfit(dt, de, 1)[0]
    return r


def plot(d, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, xv in zip(axs, (-10, 0, 10)):
        h = d[d.x_mm == xv]
        for mo, g in h.groupby("mold"):
            ax.scatter(g.y_mm + (2 if mo == "severe" else -2), g.spine_est, s=16, color=COL[mo], alpha=0.6)
            v = g.groupby("y_mm").agg(t=("spine_true", "first"), e=("spine_est", "median"))
            ax.plot(v.index, v.t, "--", color=COL[mo], lw=1.3,
                    label=f"{'healthy' if mo == 'aligned' else mo} design, MAE {g.err.abs().mean():.1f} mm")
            ax.plot(v.index, v.e, "s-", color=COL[mo], ms=5, lw=0.8, mec="k")
        ax.axhline(0, color="0.85", lw=0.8, zorder=0)
        ax.set(title=f"head x = {xv:+d} mm", xlabel="stamp y (mm)")
        ax.legend(fontsize=7.5)
    axs[0].set_ylabel("spine offset at sensor centre (mm, + right)")
    fig.suptitle(f"{title}  (dashed = design, squares = median of reseats, dots = single stamps)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="final_data")
    p.add_argument("--save", action="store_true", help="train on all 11-30 stamps and save models/offset_weighted.json")
    a = p.parse_args()
    pd.set_option("display.width", 220)
    rows, keep = [], {}
    for discs, bad in DISCS.items():
        for scheme in ("reseat held out", "row held out", "mold held out"):
            for train in ("11-30 only", "11-30 + earlier days"):
                if train != "11-30 only" and scheme == "mold held out":
                    continue
                extra = () if train == "11-30 only" else ("2026-11-22", "2026-11-23", "2026-11-25")
                d = run(a.data, bad, scheme, extra)
                rows.append({"discs": discs, "held out": scheme, "trained on": train, **summarise(d)})
                keep[(discs, scheme, train)] = d
                d.assign(discs=discs, scheme=scheme, trained_on=train)[
                    ["discs", "scheme", "trained_on", "trial_id", "mold", "x_mm", "y_mm", "repeat",
                     "spine_true", "spine_est", "err"]].to_csv(
                    HERE / "offset_weighted_predictions.csv", mode="a" if len(rows) > 1 else "w",
                    header=len(rows) == 1, index=False)
    R = pd.DataFrame(rows)
    R.round(2).to_csv(HERE / "offset_weighted_summary.csv", index=False)
    print(R.round(1).to_string(index=False))
    for discs in DISCS:
        d = keep[(discs, "row held out", "11-30 only")]
        print(f"\n{discs}, row held out, 11-30 only: median of reseats per spot (est / design)")
        v = d.groupby(["mold", "x_mm", "y_mm"]).agg(est=("spine_est", "median"), design=("spine_true", "first"))
        print(v.round(1).unstack("y_mm").to_string())
        plot(d, f"Weighted 11-30, discs {discs}, vertebra row held out, trained on 11-30 only",
             HERE / f"fig4_offset_rowheldout_{discs}.png")
    if a.save:
        class A: pass
        s = A(); s.data, s.bad_discs, s.sessions, s.model = a.data, DISCS["ul-dr-dl"], [DAY], str(PC / "models" / "offset_weighted.json")
        off.train(s)


if __name__ == "__main__":
    main()
