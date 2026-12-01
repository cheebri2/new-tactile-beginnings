# Weighted centred stamps, healthy vs severe, 2026-11-30

Data: `pc/final_data`, session 2026-11-30. Head at x = 0 on the mold centreline, rows y = 0, 30, 60, 85,
125 mm, healthy (aligned) and severe molds alternating row by row, 3 reseats each, pressed with a regular
weight. 28 stamps (healthy y = 0 has only 1 reseat) + 1 blank. Compared with the centred stamps of
11-22 (aligned), 11-23 (severe) and 11-25 (aligned, moderate, severe). Head assumed turned cw90 as before.

```
cd pc
python ../analysis/weighted_2026-11-30/compare.py --data final_data      # tables in output.txt, CSVs, 3 figures
```

## 1. Repeatability: much better (2-5x tighter between reseats)

Median over rows of the reseat-to-reseat SD at one spot, 50-200 Hz (recorded disc names):

| | phase ul-dr | phase dl-ul | phase dl-dr | amp ul | amp dr | amp dl |
|---|---|---|---|---|---|---|
| 11-22 aligned | 8.0° | 13.5° | 27.1° | 2.5 dB | 2.1 dB | 5.5 dB |
| 11-23 severe | 5.5° | 6.8° | 10.2° | 1.3 dB | 1.1 dB | 1.2 dB |
| 11-25 (3 molds) | 5-10° | 5-10° | 7-15° | 0.5-1.1 dB | 1.5-5.8 dB | 0.8-4.8 dB |
| **11-30 aligned, weighted** | **3.8°** | **2.6°** | **2.7°** | **0.3 dB** | **0.4 dB** | **0.3 dB** |
| **11-30 severe, weighted** | **1.4°** | **1.3°** | **2.1°** | **0.2 dB** | **0.3 dB** | **0.3 dB** |

Amplitude spread fell from 1-5 dB to about 0.3 dB, so pressure / seating was the main source of the old
scatter and the weight fixes it. SNR per disc is the same as before (about 45-55 dB), so the gain is from
steadier contact, not less electrical noise.

![reseat spread](fig1_reseat_spread.png)

Disc health on 11-30:
- **dl works** (reseat spread as tight as ul and dr) except at the start of the session: the blank and the
  first two stamps (healthy y0, severe y0 r02) have dl noisy or with no noise estimate.
- **ur still weak**: amplitude 50-90 vs 280-370 on 11-22/23 (same drop as since 11-25), and its phase
  scatters on healthy y125 (20°). Still left out.
- One noisy stamp: severe y60 r03 (SNR down 10-15 dB on every disc).

## 2. Healthy vs severe at the same row: clearly apart on the same day

Gap between the healthy and severe mean phase-between-discs vectors, divided by the reseat spread
(`separation.csv`; > 2 means the molds don't overlap):

| | y0 | y30 | y60 | y85 | y125 |
|---|---|---|---|---|---|
| 11-30, ul-dr | 5.7 | 5.2 | 9.1 | 1.4 | 4.3 |
| 11-30, ul-dr-dl | 8.5 | 8.4 | 9.1 | 3.9 | 8.7 |
| 11-25 same day (y0, y20), ul-dr-dl | 2.1 | 2.1 (y20) | | | |
| 11-22 vs 11-23 (two days), ul-dr-dl | 2.4 | | 2.2 | | 1.3 (y120/125) |

Every row separates by 4-9 reseat spreads with three discs, against about 2 before. y85 is the weakest row,
which fits the design: the severe spine there is only 2.7 mm from the healthy one.

![rows](fig2_rows_11-30.png)

Caveat: the two molds also differ in vertebra heights (~10 mm) and are different castings, so "separable"
shows the sensor sees a difference between molds, not yet that it reads the spine position.

## 3. Reading the spine offset: not yet

`offset_readout.csv`, `fig3_offset_readout.png`:

| method | healthy MAE | severe MAE |
|---|---|---|
| A: saved `models/offset.json` (ul-dr, trained on unweighted 11-22/23/25) | 6.5 mm | 12.6 mm |
| B: same, retrained with 11-30 added, the 11-30 row being read held out | 4.3 mm | 8.0 mm |
| always answering 0 | 0.9 mm | 7.0 mm |

The old model reads 11-30 with a large rightward bias (rows repeat within ~1 mm but sit 5-18 mm off). The
weighted stamps are a new regime that the unweighted training doesn't cover. Training on 11-30 alone (row
held out) doesn't work either (MAE 5-6 mm), because 9 centred rows aren't enough to learn from.

## 4. Off-centre weighted stamps (head x = -10, 0, +10), offset model retrained

bri added x = -10 and +10 on both molds at every row, 3 reseats, same weight, head turned cw90 (89 stamps
in total, 1 dropped for a lost USB block). Run:

```
cd pc
python ../analysis/weighted_2026-11-30/offset_weighted.py --data final_data
```

Same model as `pc/offset.py` (ridge on phase between discs, 50-200 Hz). Spine offset error, mm
(`offset_weighted_summary.csv`; always answering 0 on centred severe = 7.0 mm):

| discs | held out | trained on | MAE centred healthy | MAE centred severe | severe minus healthy, r with design |
|---|---|---|---|---|---|
| ul-dr-dl | reseat (other reseats of the same spot in training) | 11-30 | 2.9 | **2.5** | **1.0** |
| ul-dr-dl | **vertebra row** (that mold + y never seen) | 11-30 | 5.6 | 9.2 | -0.4 |
| ul-dr-dl | vertebra row | 11-30 + earlier days | 4.5 | 11.6 | -0.2 |
| ul-dr-dl | whole mold | 11-30 | 4.6 | 9.0 | 0.0 |
| ul-dr | vertebra row | 11-30 | 11.3 | 10.3 | -0.4 |

- With a reseat held out it looks excellent (2.5 mm on severe, side right every time). That is only
  because the weighted signature of each spot is now so repeatable that the model recognises the spot.
- When the vertebra being read was never in training, it fails: worse than answering 0, and the
  severe-minus-healthy differences (drift-free, molds stamped 2 min apart) don't follow the design.
- What does carry over: **within a row, the model follows the head moving -10 → 0 → +10**
  (slope 0.95, r 0.78 with that row held out; 0.94 / 0.85 with the whole mold held out). So it reads
  *relative* lateral movement on a new vertebra, but each vertebra has its own baseline, and that
  baseline swamps the absolute spine offset.
- Caveat on that: bri stamped all x = 0, then all x = -10, then all x = +10 (20-40 min blocks), so slow
  drift lines up with head x and could explain part of the within-row tracking.
- Three discs beat two everywhere; keep dl in when it's healthy.

![row held out, 3 discs](fig4_offset_rowheldout_ul-dr-dl.png)

## What this means / next data

The weight is a clear improvement: reseat scatter is down 2-5x and every spot gives a fingerprint that
repeats. But a single stamp still can't say where the spine is on a vertebra it hasn't seen, because
vertebra-to-vertebra differences are bigger than the offset signal. The part that generalises is how
the signal changes as the head moves sideways, which points to a scan instead of one stamp:

1. At each row, stamp a lateral scan (x = -10, -5, 0, +5, +10) and locate the spine from the shape of
   the scan (e.g. where the left/right disc phase difference crosses zero), not from one stamp's level.
2. Randomise the x order within each row (or interleave), so drift can't line up with head x.
3. Start with a blank or two until dl settles, and leave out ur.

## Plan for the lateral-scan run

```
python analysis/weighted_2026-11-30/plan_scan.py              # prints the order, writes plan_1.csv
python analysis/weighted_2026-11-30/plan_scan.py --port COM3  # adds paste-ready capture.py commands
```

Default: healthy + severe, rows 0/30/60/85/125, x = -10/-5/0/+5/+10, 2 passes = 100 stamps + 6 blanks.
Row order is random, molds alternate within a row, x order is random within each block, and the second
reseat is a whole second pass. `--seed`, `--passes`, `--molds` (add `moderate`), `--rows`, `--xs` change it.
