# Spine offset from one centred stamp (2026-11-29)

Use: put the head at x = 0 on the mold centreline at a known y, take one sweep, and read how far the
spine under the sensor centre is right (+) or left (-) of the centreline.

```
cd pc
python offset.py train    --data final_data         # fit on every stamp of every mold -> models/offset.json
python offset.py predict  --data new_data           # spine_x_mm per stamp + bad-stamp warning
python offset.py evaluate --data final_data         # the numbers below
```

Model: ridge on the phase between recorded discs ul and dr (50-200 Hz, head turned cw90). That is
the only disc pair healthy in every session so far. Trained on all 274 stamps: aligned 11-22 (176),
severe 11-23 (75), and 11-25 aligned (4), severe (4) and moderate (15). Label = head x minus the
mold-map spine x at that y, so every head spot on every mold counts. `predict` also flags a stamp whose
features are unlike anything in training (it flagged every 11-25 stamp when the bad ur disc was in).

## How accurate (centred stamps only)

| | aligned 11-22 | moderate 11-25 | severe 11-23 |
|---|---|---|---|
| true offsets at the stamps (mm) | -1.5 to +1.4 | -6.3 to +5.6 | -11.9 to +8.5 |
| **pass held out**: MAE per stamp (mm) | 5.9 | 5.4 | 3.2 |
| always answering 0 (mm) | 1.0 | 4.2 | 7.0 |
| correct side when 3 mm or more off | - | 50 % | 100 % |
| median of 3-5 passes per row, error (mm) | -3.2 to +8.3 | -8.1 to +8.1 | -3.7 to +3.8 |
| **mold held out** (never saw that mold): MAE (mm) | 9.0 | 8.2 | 5.1 |

- A single stamp is good to about 3-6 mm. On the severe mold (offsets about 10 mm) it gets the side
  right every time, and the median of 3 passes is within 4 mm at every vertebra.
- Offsets of 5 mm or less are inside the noise. On the moderate mold the model does worse than
  answering 0, and on the aligned mold it reads up to 8 mm off a straight spine.
- On a mold it has never seen, errors grow by about half and pick up a bias. Every mold you want to
  measure should have some stamps in training, or at least the same day's stamps.
- Same-day matters: the 11-25 severe stamps read 9.8 mm off (pass held out) vs 3.2 on 11-23.

![offset](offset_eval.png)

## What would make it better, in order

1. Fix recorded ur (and keep dl working). With 3 discs on 11-22/23 data, centred error fell from 8.3
   to 5.2 mm on the aligned mold and 3.8 to 3.0 on severe (`tricks.py dl`).
2. 3-5 centred passes per position and take the median.
3. A few stamps at -5 and +5 mm on the moderate mold, so the model learns small offsets on a curved mold.
