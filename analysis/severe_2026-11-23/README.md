# Severe scoliosis phantom, 2026-11-23: validation

Data: `pc/final_data` (object `severe_scoliosis`, session 2026-11-23), 75 stamps: stamp rows
y = 0, 30, 60, 85, 125 mm × head x = -10, -5, 0, +5, +10 mm **from the mold centreline** × 3 reseats.
Head turned cw90 as on 11-22.

Mold map (bri, 2026-11-24; `MOLDS` in `pc/piezo/locate.py`): process x from the centreline =
(distance to left edge - distance to right edge) / 2; height above the mold bottom from the gaps.

| | T12 | T11 | T10 | T9 | T8 | design Cobb (segment / c-curve) |
|---|---|---|---|---|---|---|
| severe x (mm) | -9.3 | +3.9 | +8.9 | +2.5 | -11.9 | **47.4°** / 54.8° |
| moderate x (mm) | -3.75 | +3.9 | +7.4 | +3.3 | -6.3 | **30.8°** / 36.3° |
| aligned x (mm) | +1.1 | +0.3 | +1.4 | +1.0 | -1.5 | **7.0°** / 4.4° |
| severe/moderate height (mm) | 48.1 | 81.3 | 109.3 | 133.4 | 163.3 | |
| aligned height (mm) | 38.6 | 70.3 | 98.2 | 122.3 | 152.2 | |

The severe rows put a process 1-9 mm from the sensor centre (y = 0 → T12, 30 → T11, 60 → T10,
85 → T9, 125 → T8). On the aligned mold, the 11-22 rows were 4-15 mm off a process. The aligned
mold reads 7° by segment tilts because its vertebrae sit within ±1.5 mm of the centreline.

## Result: the healthy-trained locator does not see the scoliosis

Reproduce from `pc/`: `python ../analysis/severe_2026-11-23/validate_severe.py`.

| vertebra (stamp row) | 0 | 30 | 60 | 85 | 125 |
|---|---|---|---|---|---|
| design spine x (mm) | -9.3 | +3.9 | +8.9 | +2.5 | -11.9 |
| measured (median of 15 stamps) | -6.4 | +3.2 | +0.9 | +3.5 | +1.9 |
| mean abs error per stamp (mm) | 5.8 | 5.3 | 7.8 | 1.9 | 14.2 |

**Cobb (segment tilts): measured 20.9° (± 6.9° bootstrap) vs design 47.4°.** Rows 0, 30 and 85 are
right. Rows 60 and 125, where the spine is 9-12 mm off the centreline, read as if it were near 0.

Why (`what.py`): regressing the healthy model's prediction on the head's position in the mold (x) and
the spine's (S) gives **prediction = 0.72·x - 0.27·S**. A true spine reader would be 1·x - 1·S. So most
of what the model learned on the healthy mold tracks where the head sits *in the mold*, and only about
a third tracks the spine. On a straight mold those are the same thing, so the healthy CV couldn't show
it. A likely cause is the mold's side walls: the 107 mm mold is barely wider than the head, so ±10 mm
moves the outer discs much closer to an edge. With 5 rows this is suggestive, not proven.

## Phase between discs instead of amplitude (2026-11-24)

`phase_vs_amplitude.py`: same ridge model, trained on the healthy mold only, different features.

| features (50-190 Hz) | healthy CV MAE | severe MAE | prediction = a·x + b·S (spine reader: 1, -1) | severe Cobb (design 47.4°) |
|---|---|---|---|---|
| amplitude shares | 3.7 mm | 7.0 mm | 0.72 x - 0.27 S | 20.9° |
| phase vs drive | 3.2 mm | 5.3 mm | 0.76 x - 0.51 S | 25.8° |
| **phase between discs** | 3.8 mm | **4.7 mm** | **0.92 x - 0.70 S** | **34.6° (± 5.7°)** |
| resonance peak frequency | 7.1 mm | 13 mm | no signal | |

bri's hunch holds: amplitude follows contact pressure and the head's place in the mold. The phase of
each disc *relative to another disc* cancels whatever shifts all discs together, and it follows the
spine about 2.5 times better. Per vertebra (bottom to top) it reads -7.2, +0.6, +8.0, -0.7, -7.5 mm vs
design -9.3, +3.9, +8.9, +2.5, -11.9: right shape, about 70 % of the size, so the Cobb still under-reads.
It is now the default (`locator.py train --features phase-rel`, model `pc/models/locator_phase_2026-11-22.json`).

Honesty note: the feature set was picked after seeing the severe results, so the severe mold is no
longer a clean test. The moderate mold (design 30.8°) is: stamp it with the same layout and run
`validate_severe.py --mold moderate --model models/locator_phase_2026-11-22.json` (object name
`moderate_scoliosis`). With 50-400 Hz the severe Cobb read 43.5 ± 7.4° but the per-stamp error was
worse (5.8 mm), so 50-190 Hz stays the default.

## Screening (scoliosis yes/no) from stamps only on the centreline

Stamping only at x = 0 down the spine, then either the Cobb from those points or the spread (SD) of
the 5 spine positions:

| | healthy | severe |
|---|---|---|
| Cobb, 1 stamp per vertebra (phase) | 39.8 ± 11.7° | 41.6 ± 8.4° |
| spread SD, 1 stamp per vertebra (phase) | 4.8 ± 1.5 mm | 6.3 ± 0.9 mm (AUC 0.82) |
| spread SD, 3 stamps per vertebra (phase) | 4.1 ± 0.5 mm | 5.8 mm (one scan) |
| design spread SD | 1.0 mm | 7.9 mm (moderate 5.0) |

The Cobb from centreline-only stamps is useless (healthy reads ~40°): x = 0 is the model's noisiest
spot and segment tilts amplify that. The spread is more promising: with 3 centreline stamps per
vertebra the one severe scan sits above every resampled healthy scan. But that's one severe scan,
taken on a different day than the healthy ones, and the moderate mold's design spread (5.0 mm) would
sit right at the healthy noise floor (about 4 mm). So: probably yes for severe, unknown for moderate.

### Centred stamps only, one pass = one x = 0 stamp per vertebra (`centred_only.py`)

![centred](centred_only.png)

| | spread SD | C-bow (half-sine fit, + = middle bows right) | segment Cobb |
|---|---|---|---|
| severe pass 1 / 2 / 3 | 7.2 / 5.8 / 5.7 mm | **+13.4 / +13.4 / +12.5 mm** | 54 / 31 / 33° |
| healthy pass 1-5 | 2.3-7.5 mm | **-2.7 to +5.0 mm** | 23-53° |
| design severe / moderate / aligned | 8.0 / - / 1.0 mm | +19.0 / +12.0 / +1.4 mm | 47 / 31 / 7° |

The C-bow is the useful number: it asks "do the 5 points make one smooth curve", so a single noisy
vertebra (healthy pass 1 reads T9 at -17 mm) barely moves it, while it inflates the spread and the
segment Cobb. Every single severe pass reads 12.5-13.4 mm; every healthy pass reads -2.7 to +5.0 mm.
A threshold around 8 mm splits all 8 passes correctly. Limits: one severe mold scanned on one day,
a C-shaped curve only (an S-curve needs a different shape fit), the phase features were picked after
seeing severe, and the model reads about 70 % of the true bow, so the moderate mold (design bow 12 mm,
expected reading ~8.4 mm) would land right on that threshold.

## Drift correction as a preprocessing step (2026-11-25, `drift_correction.py`)

Within one stamp, drift is already handled: each tone's sine fit includes a slow quadratic drift term,
so baseline creep during the 0.4 s window doesn't leak into amplitude or phase. Across stamps, the
phase-between-discs features were tested with five corrections (healthy mold only for training):

| correction | healthy CV MAE | severe MAE | follows spine (b in a·x + b·S) | severe Cobb (47.4°) | centred C-bow severe / healthy |
|---|---|---|---|---|---|
| **none** | 3.75 | **4.66** | -0.70 | 34.6° | 12.5-13.4 / -2.7-5.0 mm |
| previous blank | 5.30 | 11.7 | -0.37 | 34.6° | 9.8-12.6 / -1.5-7.0 |
| blanks interpolated in time | 5.42 | 14.8 | -0.88 | 53.1° | 21-25 / 8.4-16.6 |
| blank trend (line through the session's blanks) | 3.93 | 5.38 | -0.63 | 24.6° | 14.1-16.1 / -0.9-6.9 |
| session mean removed | 3.71 | 4.96 | -0.66 | 40.1° | 11.9-15.5 / -0.9-5.1 |
| time trend of all stamps removed | 3.27 | 5.81 | -0.50 | 25.8° | 9.8-13.2 / -0.9-3.8 |

- Blank-based corrections hurt: each blank is its own reseat, so a blank is noisier than the drift it
  would remove, and the severe day had only 2 blanks.
- Removing a time trend fitted to the stamps themselves helps the healthy CV but removes real spine
  signal, because the rows were stamped in order (y, and so the spine shift, changes with time).
- Removing each session's mean is a wash: Cobb closer (40° vs 35°), per-stamp error slightly worse.
  Available as `locator.py train --drift session-mean`, off by default. It needs the whole session
  before it can predict, and the session must be balanced left/right of the spine.
- The phase between discs already cancels most drift, which is why the uncorrected version holds up.

The better fix for drift is in the protocol: stamp rows and x positions in random order, so drift
averages out instead of lining up with y.

## Phase-only model trained on healthy + severe (2026-11-25, `mixed_phase.py`)

Labels: head offset from the spine (severe: typed x - mold-map spine x). Design: spine -9.3, +3.9,
+8.9, +2.5, -11.9 mm; Cobb 47.4°; C-bow 19.0 mm.

| test | severe MAE | prediction = a·x + b·S | severe spine (median per vertebra) | Cobb | centred C-bow per pass |
|---|---|---|---|---|---|
| healthy only | 4.7 mm | 0.92 x - 0.70 S | -7.2, +0.6, +8.0, -0.7, -7.5 | 34.6° | 12.5-13.4 mm |
| + other 4 severe rows → held-out row | 7.0 mm | 1.03 x - 0.64 S | -7.7, +3.3, +8.7, -0.9, -2.4 | 40.1° | 10.9-12.0 mm |
| **+ other 2 severe passes → held-out pass** | **5.2 mm** | **1.14 x - 1.04 S** | **-11.6, +2.9, +9.9, +0.9, -10.5** | **44.4°** | **18.9-21.3 mm** |
| + severe pass 1 → passes 2, 3 | 4.3 mm | 1.12 x - 0.79 S | -7.2, +5.5, +8.3, +2.2, -6.5 | 37.3° | 15.3-15.7 mm |
| + severe pass 2 → passes 1, 3 | 5.2 mm | 1.01 x - 1.06 S | -16.1, +3.3, +9.0, -0.1, -8.6 | 50.9° | 19.1-20.1 mm |
| + severe pass 3 → passes 1, 2 | 4.8 mm | 0.92 x - 0.91 S | -11.2, +0.2, +9.2, -0.9, -9.8 | 41.7° | 17.3-17.6 mm |

Healthy rows held out, with all severe stamps in training: MAE 5.4 mm (4.9 without severe), centred
C-bows -2.2 to +3.7 mm. So adding severe barely costs the healthy mold, and the screening gap widens:
healthy ≤ 3.7 mm vs severe 15-21 mm.

- With severe passes in training, the model reads the full spine shift (b ≈ -1) and the Cobb lands
  within about 3-10° of design. That is the "train on some, test on the rest" result.
- But a held-out pass shares the day, the rows and the exact spine positions with training, so it
  shows the model *can* read the spine, not that it will on a new mold. Holding out a whole row (spine
  positions not seen in training) gives 40°. The moderate mold, never trained on, is the real test.
- The segment Cobb of healthy medians reads 53°: segment tilts magnify noise, so use the C-bow for
  yes/no and the full 5-spot layout for an angle.

## Blind test: moderate mold Cobb from centred stamps (2026-11-25, `moderate_blind.py`)

Trained the phase-between-discs model on healthy (11-22) + severe (11-23), then read the moderate mold
from its 15 centred stamps (x = 0, rows y = 2, 45, 73, 97, 127, 3 passes) without using any moderate label.

**Recorded ur went bad on 11-25.** Its phase vs drive scatters 24-39 deg between reseats (4-6 deg
on 11-22/23) and its amplitude dropped about 10x (SNR 41 dB vs 57). Recorded dl, left out before, is
clean again that day. With ur in the model every 11-25 stamp read tens of mm off (moderate
[-4.5, -46.3, -6.6, -21.1, -53.3] mm, same-day healthy controls -24 to -30 mm). Only recorded ul and
dr are healthy in all three sessions, so the model below uses just the phase between those two
(`python ../analysis/severe_2026-11-23/moderate_blind.py dl,ur`). CV MAE on healthy+severe 6.7 mm.

| vertebra (row) | pass 1 | pass 2 | pass 3 | median | design |
|---|---|---|---|---|---|
| T12 (y 2) | 12.1 | 18.2 | 17.6 | 17.6 | -3.8 |
| T11 (y 45) | 4.6 | 4.3 | 5.6 | 4.6 | 3.9 |
| T10 (y 73) | 12.3 | 9.2 | 8.8 | 9.2 | 7.4 |
| T9 (y 97) | 1.9 | 5.2 | 6.1 | 5.2 | 3.3 |
| T8 (y 127) | -12.9 | -6.4 | -2.8 | -6.4 | -6.3 |

- **T11 to T8 are within 2 mm of the design** (median of 3 passes). T12 reads 21 mm too far right.
- Segment Cobb, median of 3: **30.6 deg vs design 30.8**, but partly by luck: the T12-T11 tilt has the
  wrong sign (-21 vs +13 deg). Over the top four vertebrae: 30.6 vs design 25.0. Single passes: 41.7,
  32.6, 26.3 deg (5 vertebrae).
- The C-curve fit fails here (5 deg) because the wrong T12 flattens the bow.
- Same-day controls at y = 0 and 20 also read 6-20 mm right (healthy +7, +17; severe +4, +19 vs design
  +1, 0, -9, -2), so the bottom of the mold read right-biased on 11-25. Upper rows have no controls.
- **Middle three vertebrae only (T11, T10, T9).** By design these span only the curve's apex, so they
  read about half the full Cobb on every mold (aligned 3.2/7.0, moderate 16.8/30.8, severe 25.0/47.4
  deg). Read: median 18.7 deg (passes 38.6, 19.3, 12.9). Scaled by the molds' 1/0.54: 34.6 vs 30.8 deg,
  but this assumes a single C-curve centred at T10, and 1 mm of error moves the result about 4-5 deg.
- Reseat spread per row 0.7-5 mm SD, smaller than on 11-22 (about 5 mm).

## Three no-new-stamp tricks (2026-11-30, `tricks.py`)

Aligned and severe held out one pass at a time, moderate blind. `tricks.py` = ul-dr discs (all
sessions); `tricks.py dl` = 3 discs (fine on 11-22/23, broken on 11-25). Centred stamps only.

**Noise floor first.** The healthy mold (design 7.0 deg) reads 37-51 deg by segment Cobb from centred
stamps (single passes 18-113). Noise of ~5 mm on points 25-30 mm apart inflates max-minus-min tilt, so a
centred-stamp segment Cobb does not separate healthy from moderate. The earlier 30.6 vs 30.8 moderate
match means little on its own.

| Cobb (deg), ul-dr ridge | aligned (7.0) | severe (47.4) | moderate (30.8) |
|---|---|---|---|
| A segment Cobb of median spine | 50.7 | 46.8 | 32.1 |
| B median of pass Cobbs | 59.6 | 57.7 | 32.4 |
| C Huber cubic through all centred stamps | 30.2 | 52.1 | 25.1 |
| D median spine, >5 mm outliers replaced by C | 32.1 | 47.4 | 32.1 |

1. **Robust readout.** The robust curve (C) cuts the healthy false reading most (51 to 30 deg; 37 to 27
   with 3 discs) and keeps the curved molds near design. The median of pass Cobbs (B) is worse: every
   pass is inflated by noise. Still not enough to call healthy healthy.
2. **Pair training** (ridge on features and labels centred within session+mold+row). Lower per-stamp
   error on healthy (centred MAE 8.3 to 6.6 mm, 3 discs 5.2 to 4.2) and moderate (5.4 to 4.5, worst 20.6
   to 15.6), healthy Cobb 51 to 25. But the severe mold reads 28-37 deg and its C-bow 11 vs 19 mm: within a
   row the head moves relative to the spine and to the mold walls together, so pairs learn the mold-wall
   cue again. Cross-mold pairs (same head spot and row, different mold) would isolate the spine.
3. **Template matching.** As a locator it is worse (severe centred MAE 7.5 vs 3.8 mm) and fails on 11-25
   (moderate reads at the grid edge): it is too sensitive to small day-to-day phase shifts. As a
   bad-stamp score it works: with 3 discs it flags 100 % of 11-25 stamps (bad ur), 0 % of 11-22 and 4 % of
   11-23 (99th-percentile threshold). With ul-dr, 11-25 moderate stamps score 7-9 vs a training median of
   0.36. It does not single out the bad moderate T12.

C-bow (half-sine amplitude) per pass, 3 discs: healthy -3.9..+4.3 mm, severe 20.8-21.7 (design 1.4 and
19.0). That screen still separates healthy from severe; on the moderate it fails because of T12.

## Training on the middle three vertebrae only (2026-11-27, `middle_three.py`)

Same ul-dr phase model, trained either on all 5 vertebrae or only on stamps whose nearest process is
T11, T10 or T9 (healthy + severe). Severe: each of the 3 passes held out in turn. Moderate: blind,
centred stamps. Cobb from centred stamps (segment tilts); "mid3" uses T11-T9 only.

| | severe Cobb (design 47.4, mid3 24.6) | moderate Cobb (design 30.8, mid3 16.6) |
|---|---|---|
| trained on all 5, passes | 57.1, 51.8, 46.8 (mid3 55.9, 27.5, 22.9) | 41.7, 32.6, 26.3 (mid3 38.6, 19.3, 12.9) |
| trained on all 5, median spine | 40.4 (mid3 37.1) | 30.6 (mid3 18.7) |
| trained on middle 3, passes | 45.7, 33.6, 25.6 (mid3 45.7, 15.1, 7.7) | 30.2, 18.3, 19.2 (mid3 26.8, 7.7, 7.9) |
| trained on middle 3, median spine | 29.1 (mid3 25.3) | 19.6 (mid3 9.2) |

- Training on the middle three does not help. Per-stamp error barely changes (severe middle-row MAE
  5.8 vs 6.8 mm, moderate centred middle 1.8 vs 1.9 mm), but the model has seen fewer large offsets,
  so it pulls every reading toward the centreline and both molds read flatter (moderate mid3 9° vs 17°).
- On the moderate T12, the middle-3 model is less wrong (+9.3 vs +17.6 mm, design -3.8). Neither
  fixes it, which fits a bad stamp or session bias rather than a model limit.
- Keep training on all 5. Using only the middle three for the Cobb fit is a choice made at read time.

![middle three](middle_three.png)

## Trained on all 5, read out on the middle three (2026-11-27, `middle_three_readout.py`)

Centred stamps at T11, T10, T9 only. Middle-3 Cobb scaled by 1.86 (the mold maps give mid3 / full =
0.53 severe, 0.55 moderate; fitted on the same molds, so the scale is not independent).

| | T11 | T10 | T9 | centred err | all-stamp MAE | mid3 Cobb | scaled |
|---|---|---|---|---|---|---|---|
| severe design (full 47.4) | 3.9 | 8.9 | 2.5 | | | 25.0 | 46.6 |
| severe pass 1 / 2 / 3 | -0.2 / -4.6 / 5.0 | 11.1 / 8.5 / 7.5 | -5.1 / 7.4 / -0.2 | 4.6 / 4.6 / 1.7 | 7.0 / 7.8 / 5.7 | 55.9 / 27.5 / 22.9 | 104 / 51 / 43 |
| moderate design (full 30.8) | 3.9 | 7.4 | 3.3 | | | 16.8 | 31.3 |
| moderate pass 1 / 2 / 3 | 4.6 / 4.3 / 5.6 | 12.3 / 9.2 / 8.8 | 1.9 / 5.2 / 6.1 | 2.3 / 1.4 / 2.0 | | 38.6 / 19.3 / 12.9 | 72 / 36 / 24 |

Median of the 3 pass Cobbs (scaled): severe 51 (design 47), moderate 36 (design 31). The median
spine reads 69 and 35: on the severe, the median puts T11 and T9 at the same x, which inflates it.
One bad pass (pass 1 on both molds) doubles the Cobb, so take the median of pass Cobbs.

![middle three readout](middle_three_readout.png)

## Training on the severe stamps too (amplitude features, 2026-11-24) (bri's suggestion)

`mix.py`: healthy + severe stamps, labels = head offset from the spine (x - S).

| test | MAE (mm) | Cobb (design 47.4°) |
|---|---|---|
| healthy only | 7.0 | 20.9° |
| healthy + 4 severe rows, test the 5th row | 7.4 | 38.9° |
| healthy + severe reseat 1+2, test reseat 3 | 6.7 | 52.7° |
| healthy + severe reseat 3, test reseats 1+2 | 6.8 | 20.4° |
| healthy + severe reseat 1, test reseats 2+3 | 6.1 | 28.2° |

It doesn't fix it. Holding out a row leaves no training stamps at that row's offsets (row 125 is the
only one with the head 2-22 mm right of the spine). Splitting by reseat keeps every row in training but
the answer swings from 20° to 53° with the split, so it isn't learning the spine reliably either.
Reseat splits also share each row's drift between train and test, so they flatter the model.

## What data would fix it

The model needs stamps where the head's place in the mold and the spine's place vary **independently**.
1. **Edge check (cheap, ~15 min):** blank mold (no vertebrae), head at x = -10, -5, 0, +5, +10, 3 reseats.
   If the locator's prediction tracks x there, it's reading the mold edges.
2. **Train across molds:** stamp the aligned, moderate and severe molds with the same fixed head spots
   (x = -10..+10 from the centreline, every vertebra row, 2-3 reseats, rows in random order). Then
   train on two molds and test on the third. That's the honest version of "train on some, test on
   the rest": the test mold's Cobb is never seen in training.
3. If the edges matter, a wider mold (or a stop that keeps the head centred and only the vertebrae
   moving) removes the confound at the source.
