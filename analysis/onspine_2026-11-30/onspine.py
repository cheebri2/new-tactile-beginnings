"""Is the head on the spine, or off it? One stamp -> yes/no.

"On" = spine within 2.5 mm of the sensor centre, "off" = 4 mm or more (stamps in between are
scored but left out of accuracy). Two scores per stamp, both from the ridge models in pc/offset.py:
  |offset|   the calibrated head-to-spine offset model, absolute value
  distance   ridge trained straight on |head - spine|
A stamp is called "on" when its score is below a threshold picked on the training stamps
(best balanced accuracy), so the test stamps never set it.
Tests: each pass held out (same molds in training), and each mold held out.
Run from pc/ with final_data present:
  python ../analysis/onspine_2026-11-30/onspine.py              ul-dr, every session
  python ../analysis/onspine_2026-11-30/onspine.py 3disc        recorded ul, ur, dr; 11-22 + 11-23
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import offset as O  # noqa: E402
from piezo import locate  # noqa: E402

OUT = Path("../analysis/onspine_2026-11-30")
ON, OFF = 2.5, 4.0
three = len(sys.argv) > 1 and sys.argv[1] == "3disc"
tag = "3disc" if three else "uldr"
st, fe = (O.labelled("final_data", ["dl"], ["2026-11-22", "2026-11-23"]) if three
          else O.labelled("final_data"))
X = O.features(fe, st.trial_id)[0]
y = st.label.to_numpy(float)
dist = np.abs(y)
grp = st.pass_id.to_numpy()
cls = np.where(dist <= ON, 1, np.where(dist >= OFF, 0, -1))      # 1 on, 0 off, -1 in between


def best_threshold(score, c):
    k = c >= 0
    ts = np.linspace(0, 15, 301)
    ba = [0.5 * (np.mean(score[k][c[k] == 1] < t) + np.mean(score[k][c[k] == 0] >= t)) for t in ts]
    return ts[int(np.argmax(ba))]


def auc(score, c):
    k = c >= 0
    on, off = score[k][c[k] == 1], score[k][c[k] == 0]
    return float(np.mean(off[:, None] > on[None, :]) + 0.5 * np.mean(off[:, None] == on[None, :]))


rows, preds = [], []
for scheme, key in [("pass held out", st.pass_id), ("mold held out", st.mold)]:
    sc = {"|offset|": np.full(len(st), np.nan), "distance": np.full(len(st), np.nan)}
    thr = {k: np.full(len(st), np.nan) for k in sc}
    for k in key.unique():
        te = (key == k).to_numpy(); trn = ~te
        m = O.fit(X[trn], y[trn], grp[trn])
        # training-set scores for the threshold come from grouped CV inside the training stamps
        cv_off = np.abs(locate.grouped_cv(X[trn], y[trn], grp[trn]) - m["icpt"]) / 1.0
        cv_off = np.abs((locate.grouped_cv(X[trn], y[trn], grp[trn]) - m["icpt"]) / m["slope"])
        sc["|offset|"][te] = np.abs(O.offset(m, X[te]))
        thr["|offset|"][te] = best_threshold(cv_off, cls[trn])
        md = locate.ridge_fit(X[trn], dist[trn], locate.pick_alpha(X[trn], dist[trn], grp[trn]))
        cv_d = locate.grouped_cv(X[trn], dist[trn], grp[trn])
        sc["distance"][te] = locate.ridge_predict(md, X[te])
        thr["distance"][te] = best_threshold(cv_d, cls[trn])
    for name in sc:
        d = st.assign(score=sc[name], thr=thr[name], cls=cls, scheme=scheme, method=name)
        d["call_on"] = d.score < d.thr
        preds.append(d)
        for sub, m in [("all stamps", np.ones(len(st), bool)), ("centred (x = 0)", (st.x_mm == 0).to_numpy())]:
            dd = d[m & (cls >= 0)]
            for mold in ["all"] + sorted(dd.mold.unique()):
                g = dd if mold == "all" else dd[dd.mold == mold]
                on, off = g[g.cls == 1], g[g.cls == 0]
                rows.append({"scheme": scheme, "method": name, "stamps": sub, "mold": mold,
                             "n on": len(on), "n off": len(off),
                             "on called on": on.call_on.mean() if len(on) else np.nan,
                             "off called off": (~off.call_on).mean() if len(off) else np.nan,
                             "AUC": auc(g.score.to_numpy(), g.cls.to_numpy()) if len(on) and len(off) else np.nan,
                             "threshold mm": g.thr.median()})
R = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(f"features: {tag}, {len(st)} stamps ({', '.join(f'{m} {n}' for m, n in st.mold.value_counts().items())})")
print(R.round(2).to_string(index=False))
R.round(3).to_csv(OUT / f"onspine_{tag}.csv", index=False)
P = pd.concat(preds)
P[["scheme", "method", "trial_id", "mold", "session", "x_mm", "y_mm", "label", "cls", "score", "thr",
   "call_on"]].to_csv(OUT / f"onspine_pred_{tag}.csv", index=False)

# accuracy by true head-to-spine distance (pass held out, |offset| score)
p = P[(P.scheme == "pass held out") & (P.method == "|offset|")].copy()
p["dist_bin"] = pd.cut(p.label.abs(), [0, 1, 2.5, 4, 6, 8, 11, 30], include_lowest=True)
print("\ncalled 'on the spine' by true distance (pass held out, |offset|):")
print(p.groupby(["dist_bin"], observed=True).call_on.agg(["mean", "size"]).round(2).to_string())

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
col = {"aligned": "#27ae60", "moderate": "#e67e22", "severe": "#c0392b"}
for ax, scheme in zip(axs, ["pass held out", "mold held out"]):
    q = P[(P.scheme == scheme) & (P.method == "|offset|")]
    rng = np.random.default_rng(0)
    for mold, g in q.groupby("mold"):
        ax.scatter(g.label.abs() + rng.uniform(-0.3, 0.3, len(g)), g.score, s=12, alpha=0.5, color=col[mold], label=mold)
    t = q.thr.median()
    ax.axhline(t, color="k", lw=1); ax.text(14.5, t + 0.4, f"call 'on' below {t:.1f} mm", ha="right", fontsize=8)
    ax.axvspan(ON, OFF, color="0.92", zorder=0)
    r = R[(R.scheme == scheme) & (R.method == "|offset|") & (R.stamps == "all stamps") & (R.mold == "all")].iloc[0]
    ax.set(xlim=(-0.5, 15), ylim=(0, 25), xlabel="true distance head to spine (mm)",
           title=f"{scheme}: on called on {r['on called on']:.0%}, off called off {r['off called off']:.0%}, "
                 f"AUC {r['AUC']:.2f}")
    ax.title.set_fontsize(9); ax.legend(fontsize=8, loc="upper left")
axs[0].set_ylabel("|predicted offset| (mm)")
fig.suptitle(f"On the spine or off it, one stamp ({'3 discs, 11-22/23' if three else 'discs ul-dr, all sessions'})",
             fontsize=10)
fig.tight_layout(); fig.savefig(OUT / f"onspine_{tag}.png", dpi=150)
print(f"-> {OUT}/onspine_{tag}.csv, .png")
