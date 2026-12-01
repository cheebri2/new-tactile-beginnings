"""Is the 2026-11-30 weighted batch better than the earlier stamp batches?

bri, 2026-11-30: centred stamps (head at x = 0), alternating the healthy (aligned) and severe molds at
y = 0, 30, 60, 85, 125 mm, 3 reseats each, pressed with a regular weight. Compared with the centred
stamps of 11-22 (aligned), 11-23 (severe) and 11-25 (aligned / moderate / severe).

  cd pc
  python ../analysis/weighted_2026-11-30/compare.py --data final_data

Writes next to this script:
  disc_health.csv        median amplitude / SNR per disc, session, mold (50-200 Hz)
  reseat_spread.csv      spread between reseats at one spot: amplitude (dB) and phase between discs (deg)
  separation.csv         healthy vs severe at the same row, in units of the reseat spread
  offset_readout.csv     spine offset read from each 11-30 stamp, three ways
  fig1_reseat_spread.png, fig2_rows_11-30.png, fig3_offset_readout.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "pc"))
from piezo import locate  # noqa: E402

TODAY = "2026-11-30"
FMIN, FMAX = 50, 200
PAIRS = [("ul", "dr"), ("ul", "ur"), ("dr", "ur"), ("dl", "ul"), ("dl", "dr"), ("dl", "ur")]  # recorded names
MOLD_COL = {"aligned": "#27ae60", "moderate": "#e67e22", "severe": "#c0392b"}


def load(data):
    t = pd.read_csv(Path(data) / "trials.csv")
    f = pd.read_csv(Path(data) / "features.csv")
    t = t[(t.x_mm == 0) & (t.object.fillna("none") != "none")].copy()
    t["mold"] = t.object.map(locate.OBJECT_MOLD)
    t["session"] = t.session.astype(str)
    f = f[(f.freq_hz >= FMIN) & (f.freq_hz <= FMAX)].merge(
        t[["trial_id", "session", "mold", "y_mm", "repeat"]], on="trial_id")
    return t, f


def disc_health(f):
    return (f.groupby(["session", "mold", "channel"])
            .agg(amp=("amp", "median"), snr_db=("snr_db", "median")).unstack("channel").round(1))


def cube(f, value):
    p = f.pivot_table(index=["session", "mold", "y_mm", "trial_id"], columns=["channel", "freq_hz"], values=value)
    return p


def reseat_spread(f):
    ph, amp = cube(f, "phase_deg"), cube(f, "amp")
    db = 20 * np.log10(amp.clip(lower=1e-3))
    rows = []
    for (s, m, y), g in ph.groupby(level=["session", "mold", "y_mm"]):
        if len(g) < 2:
            continue
        r = {"session": s, "mold": m, "y_mm": y, "reseats": len(g)}
        for a, b in PAIRS:
            z = np.exp(1j * np.radians(g[a].to_numpy() - g[b].to_numpy()))
            R = np.clip(np.abs(z.mean(0)), 1e-9, 1)
            r[f"phase {a}-{b} (deg)"] = float(np.median(np.degrees(np.sqrt(-2 * np.log(R)))))  # circular SD
        d = db.loc[g.index]
        for ch in ("ul", "dr", "dl", "ur"):
            r[f"amp {ch} (dB)"] = float(np.nanmedian(d[ch].std(axis=0, ddof=1)))
        rows.append(r)
    return pd.DataFrame(rows)


def relphase(f, ids, discs):
    """cos/sin of each disc's phase minus recorded ul's phase, 50-200 Hz (recorded disc names)."""
    p = f[f.channel.isin(discs)].pivot_table(index="trial_id", columns=["channel", "freq_hz"], values="phase_deg")
    p = p.loc[list(ids)]
    ref = p["ul"].to_numpy()
    out = [np.radians(p[c].to_numpy() - ref) for c in discs if c != "ul"]
    rel = np.hstack(out)
    return np.hstack([np.cos(rel), np.sin(rel)])


def separation(t, f, discs):
    """Per row: distance between the healthy and severe mean feature vectors divided by the RMS distance
    of a stamp from its own mold's mean (reseat spread). Pairs rows that are in the same session, or the
    nearest rows across 11-22 (aligned) and 11-23 (severe)."""
    pairs = []
    for s in (TODAY, "2026-11-25"):
        d = t[t.session == s]
        for y in sorted(set(d[d.mold == "aligned"].y_mm) & set(d[d.mold == "severe"].y_mm)):
            pairs.append((f"{s} (same day)", d[(d.y_mm == y) & (d.mold == "aligned")].trial_id,
                          d[(d.y_mm == y) & (d.mold == "severe")].trial_id, y, y))
    a, s_ = t[t.session == "2026-11-22"], t[t.session == "2026-11-23"]
    for ya, ys in [(0, 0), (60, 60), (120, 125)]:
        pairs.append(("11-22 vs 11-23 (two days)", a[a.y_mm == ya].trial_id, s_[s_.y_mm == ys].trial_id, ya, ys))
    rows = []
    for name, ia, is_, ya, ys in pairs:
        if len(ia) < 1 or len(is_) < 1:
            continue
        Xa, Xs = relphase(f, ia, discs), relphase(f, is_, discs)
        within = np.concatenate([((Xa - Xa.mean(0)) ** 2).sum(1), ((Xs - Xs.mean(0)) ** 2).sum(1)])
        dof = max(len(Xa) - 1, 0) + max(len(Xs) - 1, 0)
        spread = np.sqrt(within.sum() / dof) if dof else np.nan
        gap = np.linalg.norm(Xa.mean(0) - Xs.mean(0))
        rows.append({"comparison": name, "y_aligned": ya, "y_severe": ys, "n_aligned": len(Xa),
                     "n_severe": len(Xs), "gap": gap, "reseat_spread": spread, "gap/spread": gap / spread})
    return pd.DataFrame(rows)


def offset_readout(data):
    """Spine offset under the sensor centre from each 11-30 stamp:
    A  the saved model pc/models/offset.json (ul-dr, trained on 11-22/23/25 only),
    B  same features, retrained on all earlier stamps + the 11-30 stamps with the whole row held out
       (both reseats-sets of that mold and y never seen),
    C  as B but with recorded dl added (dl works on 11-30 and on 11-22/23 it was the bad one, so B only)."""
    sys.path.insert(0, str(HERE.parents[1] / "pc"))
    import offset as off
    out = []
    # A
    m = off.load_model(HERE.parents[1] / "pc" / "models" / "offset.json")
    st, fe = off.labelled(data, m["bad_discs"])
    td = st.session.astype(str) == TODAY
    X = off.features(fe, st.trial_id, m["channels"], m["freqs"])[0]
    out.append(st[td].assign(method="A saved model (ul-dr, earlier days)",
                             spine_est=st.x_mm[td] - off.offset(m, X[td.to_numpy()])))
    # B: retrain with each 11-30 row held out
    X, *_ = off.features(fe, st.trial_id)
    y = st.label.to_numpy(float)
    row = st.session.astype(str) + "/" + st.mold + "/" + st.y_mm.astype(str)
    est = np.full(len(st), np.nan)
    for r in row[td].unique():
        te = (row == r).to_numpy()
        mm = off.fit(X[~te], y[~te], st.pass_id.to_numpy()[~te])
        est[te] = st.x_mm.to_numpy()[te] - off.offset(mm, X[te])
    out.append(st[td].assign(method="B retrained incl. 11-30, row held out", spine_est=est[td.to_numpy()]))
    d = pd.concat(out)
    d["err"] = d.spine_est - d.spine_true
    return d


def plots(R, rows_f, t, O, sep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # fig 1: reseat spread per session
    g = R.groupby(["session", "mold"]).median(numeric_only=True)
    lab = [f"{s[5:]}\n{m}" for s, m in g.index]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    cols = ["phase ul-dr (deg)", "phase dl-ul (deg)", "phase dl-dr (deg)", "phase ul-ur (deg)"]
    w = 0.2
    for k, c in enumerate(cols):
        axs[0].bar(np.arange(len(g)) + (k - 1.5) * w, g[c], w, label=c.replace(" (deg)", ""))
    axs[0].set(xticks=range(len(g)), xticklabels=lab, ylabel="reseat-to-reseat SD (deg)",
               title="Phase between discs: spread between reseats at one spot (lower = better)")
    axs[0].legend(fontsize=8)
    for k, c in enumerate(["amp ul (dB)", "amp dr (dB)", "amp dl (dB)", "amp ur (dB)"]):
        axs[1].bar(np.arange(len(g)) + (k - 1.5) * w, g[c], w, label=c.replace(" (dB)", ""))
    axs[1].set(xticks=range(len(g)), xticklabels=lab, ylabel="reseat-to-reseat SD (dB)",
               title="Amplitude: spread between reseats (lower = better)")
    axs[1].legend(fontsize=8)
    for ax in axs:
        ax.title.set_fontsize(9); ax.tick_params(labelsize=8)
    fig.tight_layout(); fig.savefig(HERE / "fig1_reseat_spread.png", dpi=150); plt.close(fig)

    # fig 2: phase dr-ul and dl-ul vs frequency, each 11-30 row, healthy vs severe
    d = rows_f[rows_f.session == TODAY]
    ph = d.pivot_table(index=["mold", "y_mm", "trial_id"], columns=["channel", "freq_hz"], values="phase_deg")
    ys = sorted(d.y_mm.unique())
    fig, axs = plt.subplots(2, len(ys), figsize=(3 * len(ys), 5.6), sharex=True, sharey="row")
    for j, yv in enumerate(ys):
        for i, c in enumerate(["dr", "dl"]):
            ax = axs[i, j]
            for (mo, yy, tid), r in ph.iterrows():
                if yy != yv:
                    continue
                fr = r[c].index.to_numpy()
                v = (r[c].to_numpy() - r["ul"].to_numpy() + 180) % 360 - 180
                ax.plot(fr, np.unwrap(v, period=360), color=MOLD_COL[mo], lw=1, alpha=0.8)
            ax.set_title(f"y = {yv:g} mm" if i == 0 else "", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"phase {c} - ul (deg)")
            if i == 1:
                ax.set_xlabel("Hz")
    axs[0, 0].plot([], [], color=MOLD_COL["aligned"], label="healthy"); axs[0, 0].plot([], [], color=MOLD_COL["severe"], label="severe")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle("11-30 weighted stamps: each line is one reseat (recorded disc names)", fontsize=10)
    fig.tight_layout(); fig.savefig(HERE / "fig2_rows_11-30.png", dpi=150); plt.close(fig)

    # fig 3: offset readout per row
    fig, axs = plt.subplots(1, O.method.nunique(), figsize=(5.5 * O.method.nunique(), 4.4), sharey=True)
    for ax, (meth, g) in zip(np.atleast_1d(axs), O.groupby("method", sort=False)):
        for mo, h in g.groupby("mold"):
            ax.scatter(h.y_mm + (2 if mo == "severe" else -2), h.spine_est, s=18, color=MOLD_COL[mo], alpha=0.6)
            v = h.groupby("y_mm").agg(t=("spine_true", "first"))
            ax.plot(v.index, v.t, "--", color=MOLD_COL[mo], label=f"{'healthy' if mo == 'aligned' else mo} design "
                    f"(MAE {h.err.abs().mean():.1f} mm)")
        ax.axhline(0, color="0.85", lw=0.8, zorder=0)
        ax.set(xlabel="stamp y (mm)", title=meth)
        ax.title.set_fontsize(9); ax.legend(fontsize=8)
    np.atleast_1d(axs)[0].set_ylabel("spine offset at sensor centre (mm, + right)")
    fig.tight_layout(); fig.savefig(HERE / "fig3_offset_readout.png", dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="final_data")
    a = p.parse_args()
    t, f = load(a.data)
    pd.set_option("display.width", 200)

    H = disc_health(f)
    H.to_csv(HERE / "disc_health.csv")
    print("Median amplitude and SNR per disc, centred stamps, 50-200 Hz (recorded disc names)\n", H.to_string(), "\n")

    R = reseat_spread(f)
    R.to_csv(HERE / "reseat_spread.csv", index=False)
    print("Reseat spread, median over rows (deg / dB)\n",
          R.groupby(["session", "mold"]).median(numeric_only=True).drop(columns=["y_mm"]).round(1).to_string(), "\n")

    S = pd.concat([separation(t, f, ["ul", "dr"]).assign(discs="ul-dr"),
                   separation(t, f, ["ul", "dr", "dl"]).assign(discs="ul-dr-dl")])
    S.to_csv(HERE / "separation.csv", index=False)
    print("Healthy vs severe at the same row (gap / reseat spread; >2 = clearly apart)\n", S.round(2).to_string(index=False), "\n")

    O = offset_readout(a.data)
    O[["method", "trial_id", "mold", "y_mm", "repeat", "spine_true", "spine_est", "err"]].to_csv(
        HERE / "offset_readout.csv", index=False)
    print("Spine offset read from each 11-30 stamp (median of reseats per row)\n",
          O.groupby(["method", "mold", "y_mm"], sort=False)
          .agg(design=("spine_true", "first"), median=("spine_est", "median"), sd=("spine_est", "std"),
               n=("err", "size")).round(1).to_string())
    print(O.groupby(["method", "mold"], sort=False).err.apply(lambda e: e.abs().mean()).round(1).rename("MAE mm").to_string())
    plots(R, f, t, O, S)
    print(f"\n-> {HERE}")


if __name__ == "__main__":
    main()
