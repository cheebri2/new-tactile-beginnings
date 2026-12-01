"""Random stamp plan for the weighted lateral-scan run (see README section 4).

  python plan_scan.py                      # default plan, seed 1
  python plan_scan.py --seed 7 --passes 3 --molds healthy severe moderate
  python plan_scan.py --port COM3          # print ready-to-paste capture.py commands too

Layout: for every vertebra row (y), stamp both molds at head x = -10, -5, 0, +5, +10 mm.
Why it is shuffled the way it is:
  - row order is random, so no vertebra is always early or late in the session
  - within a row, the molds alternate (healthy block, severe block, ...) a couple of minutes apart,
    so the healthy-vs-severe comparison is drift-free
  - within each mold block, the x order is random, so drift can't line up with head x
    (on 11-30 all x=0 came first, then all x=-10, then all x=+10)
  - reseats are separate passes over the whole plan, not back-to-back, so a reseat is a real reseat
    and holding out a pass is an honest test
  - a blank every few rows to check the discs (dl was noisy at the start of 11-30: do 2 blanks first)
Writes the plan to plan_<seed>.csv so you can tick stamps off and the analysis can read the order.
"""
import argparse
import csv
import random

# Short mold name used in the printed plan -> object name capture.py logs (same names as all earlier data).
# "severe" and "severe_scoliosis" are the same mold; either spelling works on the command line.
OBJECT = {"healthy": "healthy", "severe": "severe_scoliosis", "moderate": "mod_scoliosis"}
ALIAS = {"severe_scoliosis": "severe", "mod_scoliosis": "moderate", "healthy_vertebra": "healthy", "aligned": "healthy"}
ROWS = [0, 30, 60, 85, 125]
XS = [-10, -5, 0, 5, 10]


def make_plan(seed, molds, passes, rows, xs, blank_every):
    rng = random.Random(seed)
    plan = [("blank", None, None, None)] * 2
    for p in range(1, passes + 1):
        order = rows[:]
        rng.shuffle(order)
        for k, y in enumerate(order):
            ms = molds[:]
            rng.shuffle(ms)
            for m in ms:
                xo = xs[:]
                rng.shuffle(xo)
                plan += [(m, y, x, p) for x in xo]
            if blank_every and (k + 1) % blank_every == 0:
                plan.append(("blank", None, None, p))
    return plan


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--molds", nargs="+", default=["healthy", "severe"],
                   choices=list(OBJECT) + list(ALIAS))
    a.add_argument("--passes", type=int, default=2, help="reseats of every spot (default 2)")
    a.add_argument("--rows", nargs="+", type=float, default=ROWS, help="stamp y (mm)")
    a.add_argument("--xs", nargs="+", type=float, default=XS, help="head x (mm, + right)")
    a.add_argument("--blank-every", type=int, default=2, help="a blank after every N rows (0 = none)")
    a.add_argument("--port", help="also print capture.py commands for this serial port")
    a.add_argument("--session", default="", help="session name for the capture commands (default today)")
    o = a.parse_args()
    o.molds = list(dict.fromkeys(ALIAS.get(m, m) for m in o.molds))

    plan = make_plan(o.seed, o.molds, o.passes, o.rows, o.xs, o.blank_every)
    n = sum(1 for s in plan if s[0] != "blank")
    print(f"Seed {o.seed}: {n} stamps + {len(plan) - n} blanks, about {len(plan) * 0.7:.0f} min at ~40 s per stamp.")
    print("Head turned cw90 as usual, weight on, depth 15. Lift and reseat the head for EVERY stamp.")
    print("Mold names: " + ", ".join(f"{m} = {OBJECT[m]}" for m in o.molds) + " (same mold, the long name is what capture.py logs)\n")
    print(f"{'#':>4}  {'mold':9} {'y mm':>5} {'x mm':>5}  pass")
    rows_out, last = [], None
    for i, (m, y, x, p) in enumerate(plan, 1):
        if m != "blank" and (m, y) != last and last is not None:
            print()
        if m == "blank":
            print(f"{i:>4}  BLANK (head on plain silicone)")
        else:
            print(f"{i:>4}  {m:9} {y:>5g} {x:>+5g}  {p}")
        last = (m, y) if m != "blank" else None
        rows_out.append({"order": i, "mold": m, "object": OBJECT.get(m, "none"),
                         "y_mm": y if y is not None else "", "x_mm": x if x is not None else "",
                         "pass": p or "", "done": ""})
    path = f"plan_{o.seed}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader(); w.writerows(rows_out)
    print(f"\n-> {path}")

    if o.port:
        sess = f" --session {o.session}" if o.session else ""
        print("\ncapture.py commands (run from pc/, one per stamp; pass and order go in --notes):")
        for r in rows_out:
            if r["mold"] == "blank":
                print(f"python capture.py --port {o.port} --test blank --depth 15 --repeats 1{sess} "
                      f"--notes \"order {r['order']}\"")
            else:
                print(f"python capture.py --port {o.port} --test object --object {r['object']} --x {r['x_mm']:g} "
                      f"--y {r['y_mm']:g} --depth 15 --repeats 1{sess} --notes \"pass {r['pass']} order {r['order']}\"")


if __name__ == "__main__":
    main()
