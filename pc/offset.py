"""Spine offset from one centred stamp: place the head at x = 0 (mold centreline) at a known y, and read
how far the spine under the sensor centre is right (+) or left (-) of the centreline.

  python offset.py train    --data final_data          fit on every stamp of every mold, save the model
  python offset.py evaluate --data final_data          honest error on the centred stamps
  python offset.py predict  --data new_data            spine offset for each stamp in new_data

Model: ridge on the phase between recorded discs ul and dr (cos/sin, 50-200 Hz), the only pair that was
healthy in every session so far (11-22, 11-23, 11-25). Head turned cw90 as in all of bri's stamps.
Label = head x - spine x at the stamp's y (mold maps in piezo/locate.py), so stamps at every head spot on
every mold teach the same thing: where the spine is relative to the head. Ridge shrinkage is undone with a
line fitted to held-out predictions. A stamp whose features sit far from anything in training gets a
warning (template distance, see analysis/severe_2026-11-23/tricks.py).
For a stamp at head x: spine offset = head x - predicted head-to-spine offset.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from piezo import locate
from locator import stamps, mold_of

TURN, BAD, FMAX = "cw90", ["dl", "ur"], 200


def labelled(data, bad=BAD, sessions=None):
    tr, fe = locate.load(data, TURN, bad)
    st = stamps(tr, list(locate.OBJECT_MOLD))
    if sessions:
        st = st[st.session.astype(str).isin(sessions)].reset_index(drop=True)
    st["mold"] = mold_of(st)
    st["spine_true"] = [float(locate.spine_x_at(y, m)) for y, m in zip(st.y_mm, st.mold)]
    st["label"] = st.x_mm - st.spine_true
    st["pass_id"] = st.session.astype(str) + "/" + st.mold + "/" + st.repeat.astype(str)
    return st, fe


def fit(X, y, groups):
    raw = locate.grouped_cv(X, y, groups)
    sl, ic = np.polyfit(y, raw, 1)
    m = locate.ridge_fit(X, y, locate.pick_alpha(X, y, groups))
    # template for the bad-stamp warning: each feature as a cubic in the offset
    coef = np.array([np.polyfit(y, X[:, j], 3) for j in range(X.shape[1])])
    resid = X - np.stack([np.polyval(c, y) for c in coef], 1)
    return {"ridge": m, "slope": sl, "icpt": ic, "tcoef": coef, "tsd": resid.std(0) + 1e-6}


def offset(model, X):
    return (locate.ridge_predict(model["ridge"], X) - model["icpt"]) / model["slope"]


def score(model, X):
    grid = np.linspace(-25, 25, 251)
    G = np.stack([np.polyval(c, grid) for c in model["tcoef"]], 1)
    return (((X[:, None, :] - G[None]) / model["tsd"]) ** 2).mean(2).min(1)


def features(fe, ids, chans=None, freqs=None):
    return locate.relphase_matrix(fe, ids, chans, freqs, f_max=FMAX)


def train(a):
    st, fe = labelled(a.data, a.bad_discs, a.sessions)
    X, names, ch, fr = features(fe, st.trial_id)
    m = fit(X, st.label.to_numpy(float), st.pass_id.to_numpy())
    sc = score(m, X)
    out = {"turn": TURN, "bad_discs": a.bad_discs, "channels": ch, "freqs": [float(f) for f in fr],
           "mu": m["ridge"]["mu"].tolist(), "sd": m["ridge"]["sd"].tolist(), "w": m["ridge"]["w"].tolist(),
           "b": m["ridge"]["b"], "alpha": m["ridge"]["alpha"], "slope": m["slope"], "icpt": m["icpt"],
           "tcoef": m["tcoef"].tolist(), "tsd": m["tsd"].tolist(),
           "warn_score": float(np.percentile(sc, 99)),
           "trained_on": st.groupby(["session", "mold"]).size().rename("n").reset_index().to_dict("records")}
    Path(a.model).parent.mkdir(parents=True, exist_ok=True)
    Path(a.model).write_text(json.dumps(out, indent=1))
    print(f"trained on {len(st)} stamps ({', '.join(f'{r['mold']} {r['session']}: {r['n']}' for r in out['trained_on'])})"
          f"\n-> {a.model}")


def load_model(path):
    d = json.loads(Path(path).read_text())
    d["ridge"] = {k: np.asarray(d[k]) if k in ("mu", "sd", "w") else d[k] for k in ("mu", "sd", "w", "b")}
    d["tcoef"], d["tsd"] = np.asarray(d["tcoef"]), np.asarray(d["tsd"])
    return d


def predict(a):
    m = load_model(a.model)
    tr, fe = locate.load(a.data, m["turn"], m["bad_discs"])
    st = stamps(tr, a.objects)
    X = features(fe, st.trial_id, m["channels"], m["freqs"])[0]
    st["pred_offset_mm"] = offset(m, X)
    st["spine_x_mm"] = st.x_mm - st.pred_offset_mm
    st["bad_stamp_score"] = score(m, X)
    st["warning"] = np.where(st.bad_stamp_score > m["warn_score"], "unlike training: check discs/seat", "")
    cols = ["trial_id", "object", "x_mm", "y_mm", "repeat", "spine_x_mm", "bad_stamp_score", "warning"]
    print(st[cols].round(2).to_string(index=False))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    st[cols].to_csv(a.out, index=False)
    print(f"-> {a.out}")


def evaluate(a):
    st, fe = labelled(a.data, a.bad_discs, a.sessions)
    X = features(fe, st.trial_id)[0]
    y = st.label.to_numpy(float)
    rows = []
    centred = (st.x_mm == 0).to_numpy()
    for scheme, key in [("pass held out", st.pass_id), ("mold held out", st.mold)]:
        pred = np.full(len(st), np.nan)
        for k in key[centred].unique():
            te = (key == k).to_numpy()
            m = fit(X[~te], y[~te], st.pass_id.to_numpy()[~te])
            pred[te & centred] = offset(m, X[te & centred])
        d = st[centred].assign(spine_est=-pred[centred])
        d["err"] = d.spine_est - d.spine_true
        d["scheme"] = scheme
        rows.append(d)
    d = pd.concat(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out, index=False)
    zero = (d.spine_true.abs())
    print("Centred stamps (head at x = 0). Spine offset error in mm; 'guess 0' = always answer 0.\n")
    for scheme, g in d.groupby("scheme", sort=False):
        print(f"--- {scheme}")
        t = g.groupby(["mold", "session"]).apply(lambda s: pd.Series({
            "stamps": len(s), "MAE": s.err.abs().mean(), "median AE": s.err.abs().median(),
            "bias": s.err.mean(), "guess 0 MAE": s.spine_true.abs().mean(),
            "r(est,true)": np.corrcoef(s.spine_est, s.spine_true)[0, 1] if s.spine_true.std() > 0 else np.nan,
            "side right (|true|>=3)": (np.sign(s.spine_est) == np.sign(s.spine_true))[s.spine_true.abs() >= 3].mean()}),
            include_groups=False)
        print(t.round(2).to_string(), "\n")
        # median of the passes at each vertebra row
        v = g.groupby(["mold", "session", "y_mm"]).agg(est=("spine_est", "median"), true=("spine_true", "first"),
                                                       n=("spine_est", "size"))
        v["err"] = v.est - v.true
        print("median of passes per row:\n", v.round(1).to_string(), "\n")
    plot(d, Path(a.out).with_suffix(".png"))
    print(f"-> {a.out}, {Path(a.out).with_suffix('.png')}")


def plot(d, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"aligned": "#27ae60", "moderate": "#e67e22", "severe": "#c0392b"}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, (scheme, g) in zip(axs, d.groupby("scheme", sort=False)):
        for mold, h in g.groupby("mold"):
            ax.scatter(h.spine_true, h.spine_est, s=14, alpha=0.35, color=col[mold])
            v = h.groupby(["session", "y_mm"]).agg(e=("spine_est", "median"), t=("spine_true", "first"))
            ax.scatter(v.t, v.e, s=60, marker="s", color=col[mold], edgecolor="k",
                       label=f"{mold}: MAE {h.err.abs().mean():.1f} mm per stamp")
        ax.plot([-15, 15], [-15, 15], "k--", lw=1)
        ax.axhline(0, color="0.85", lw=0.8, zorder=0); ax.axvline(0, color="0.85", lw=0.8, zorder=0)
        ax.set(xlim=(-15, 15), ylim=(-25, 25), xlabel="true spine offset at the sensor centre (mm, + right)",
               title=f"{scheme}: dots = single stamps, squares = median of passes per row")
        ax.title.set_fontsize(9); ax.legend(fontsize=7.5, loc="upper left")
    axs[0].set_ylabel("estimated spine offset (mm)")
    fig.tight_layout(); fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    for name in ("train", "evaluate", "predict"):
        q = s.add_parser(name)
        q.add_argument("--data", default="final_data")
        q.add_argument("--model", default="models/offset.json")
        if name != "predict":
            q.add_argument("--bad-discs", nargs="*", default=BAD, help="recorded names to leave out")
            q.add_argument("--sessions", nargs="*", default=None, help="only these sessions (default: all)")
    s.choices["evaluate"].add_argument("--out", default="training/results/offset/evaluate.csv")
    s.choices["predict"].add_argument("--out", default="training/results/offset/predictions.csv")
    s.choices["predict"].add_argument("--objects", nargs="*", default=None)
    a = p.parse_args()
    {"train": train, "evaluate": evaluate, "predict": predict}[a.cmd](a)


if __name__ == "__main__":
    main()
