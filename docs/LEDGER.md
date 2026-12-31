# rusty_esp_sense — ledger

## W6: the home computer's model, measured on real ESP32 data — 2026-09-24

### What the plan said, and why the first step did not happen

`espino/docs/plans/ruview-function.md` W6 began: *run RuView's released
Candle weights on our stream.* Their model card and study rule that out:

| | RuView's released model | a Janus device |
|---|---|---|
| input | `[3 antennas, 114 subcarriers, 10 frames]`, 100 Hz | 1 antenna, 52 (LLTF) or 56 (C6 HT20) subcarriers, 50 Hz |
| file | `pose_mmfi_best.pt` (pickle) | — |
| licence | **CC BY-NC 4.0** | espino has a commercial backend |

And their own evidence says it would not have transferred anyway:
cross-environment zero-shot ~10 %, and a random frozen encoder within 2–4
points of a trained one (§7 of their MM-Fi study). What transfers is the
method — fixed features, a readout fitted per room — so that is what was
built.

### The dataset

Universidad de Cuenca, Zenodo 10.5281/zenodo.21148028 (CC BY 4.0): two
ESP32-C6, 50 Hz injected frames, 60 s captures, C6 natural HT20 order (56
live subcarriers). Downloaded to a scratch folder, not committed.

| scenario | the room | captures | recorded |
|---|---|---:|---|
| E1 | empty, still | 15 | 2026-05-13 |
| E2 | a person walking across the line of sight | 20 | 2026-05-20 |
| E3 | empty, UDP at 2 / 5 / 10 Mbps | 45 | 2026-05-20 |
| E4 | walking + bursty traffic | 20 | 2026-06-17 |

E3 is the hard negative (does traffic look like a person?) and the day
control (empty, on the walking day). E4 rows carry a per-frame time, which
the parser reads.

### Protocol

Non-overlapping one-second windows (50 frames); five folds of **whole
captures**, round-robin within each scenario over sorted names; every capture
scored by a fit that never saw it. Plus the **confound test**: fit on every
E1 and E2 capture, score E3 and E4 — traffic it never saw, on days it never
saw. The encoder and readout defaults (1024 features, seed `"JANUS"`,
alpha 0.01) were fixed before any score existed and not changed. The window
input was changed after the first run, and every configuration is reported.

### Results (window-level; balanced = mean over scenarios)

| input → readout | model file | held out | E1 | E2 | E3 | E4 | confound: E3 false alarms | confound: E4 caught |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **wander → 1024 random features → ridge** (default) | 17,470 B | **99.4 %** | 100.0 | 99.8 | 99.9 | 97.8 | 9.8 % | **98.4 %** |
| wander → ridge | 1,966 B | 96.6 % | 96.6 | 99.7 | 99.8 | 90.2 | **0.1 %** | 74.4 % |
| wander → ridge, 2-s windows | 1,966 B | 98.4 % | 99.1 | 100.0 | 100.0 | 94.5 | 0.0 % | 78.4 % |
| on-chip detector (W1b thresholds, no training) | — | 80.0 % | 100.0 | 59.3 | 99.7 | 61.2 | — | — |
| raw centred window → 1024 RF → ridge | 39,438 B | 72.8 % | 94.3 | 53.8 | 87.1 | 56.1 | 39.4 % | 69.3 % |
| raw centred window → 4096 RF → ridge | 88,590 B | 70.2 % | 85.4 | 58.8 | 74.6 | 62.0 | 42.3 % | 71.8 % |
| raw centred window → ridge (linear) | 67,854 B | 49.5 % | 60.6 | 39.1 | 59.4 | 38.8 | 51.0 % | 53.3 % |
| raw **uncentred** window → 1024 RF → ridge | 39,438 B | 99.8 % | 100.0 | 99.6 | 100.0 | 99.7 | **100.0 %** | 100.0 % |

Captures by majority of windows, the default: 15/15, 20/20, 45/45, 20/20
held out; 45/45 and 20/20 in the confound test.

### What it says

1. **A readout calibrated on the chip's own statistic beats the chip's
   fixed thresholds** — 99.4 % vs 80.0 % — and the whole gain is catching
   the walker (99.8 % of E2 windows vs 59.3 %), not refusing traffic, which
   the chip already does. The on-chip detector's thresholds are conservative
   by design; a per-room fit is where the sensitivity comes from.
2. **Presence is second-order.** A linear readout of centred amplitudes is
   chance (49.5 %): a body makes the channel move, and motion averages out
   linearly. Random ReLU features recover part of it (72.8 %); giving the
   readout the variability directly recovers all of it.
3. **The uncentred window is the trap.** 99.8 % held out, and it calls
   **every** empty-with-traffic capture occupied when it never saw traffic:
   it learned each recording session's static channel shape. Captures a
   minute apart share a session even when folds hold out whole captures.
   This is RuView's "distribution-locked" finding, reproduced on our data,
   and the reason the confound test is part of the benchmark and not an
   afterthought.
4. **The two wander variants trade.** Random features catch the person
   under traffic (98.4 % vs 74.4 %); the linear readout refuses traffic it
   never saw (0.1 % vs 9.8 %). The default is the first; `--features 0` is
   the second, and a 2 KB model.

### The workflow, end to end

`fit` on four one-minute captures (two empty, two walking; 240 windows;
17 KB), `run` on captures it never saw: empty 60/60, walking 59/59 — and a
10 Mbps traffic capture **13/60 occupied**. Calibration without traffic
does not refuse traffic; calibrate with the room's normal traffic running.

### What is not claimed

- Anything on our own hardware: our rig is LLTF (52 subcarriers), this is
  C6 HT20 (56); a model is per room and per layout by construction.
- Accuracy against per-frame truth: the labels are per capture.
- Pose: the regression readout and torso-PCK@20 are in `metrics`, tested;
  no pose number exists until a labelled rig does.
- "No C": `candle-core` 0.11 takes `tokenizers` → `onig_sys`, compiled at
  build time on a native target.

### Gates

21 unit tests; `cargo clippy --all-targets -D warnings` with and without
`--features live`; fmt. `watch` (the live subscriber) compiles against the
W5 branches (`rusty_esp_iroh` #4, `rusty_esp_signal` #9) through the
umbrella patch; it has not run against a device.

---

## W7: falls and nights — 2026-09-24

### Fall (`bench-fall`; the detector is `rusty_esp_signal-core::radar::fall`)

No labelled ESP32 fall recording under a usable licence exists that we
found: the three GitHub candidates carry no licence, and the one with a
`data/raw` folder names its files `sample_synth_…`. So the Cuenca captures
were split in halves within each scenario — tuning and test — and the
thresholds set on the tuning half only.

| tuning half, highest one-second wander | ‰ |
|---|---:|
| E1 empty | 28 |
| E2 walking | 178 |
| E3 empty + traffic | 35 |
| E4 walking + traffic | 138 |

Defaults: burst 232 ‰ (1.3 × 178), still 30 ‰ (above 28), active 32 ‰.

| test half | result |
|---|---|
| 0.84 h of channel state, no falls in it | **0 false events** (95 %: < ~3.6 / h) |
| first false event, walking the threshold down | at **114 ‰** |
| SYNTHETIC splices: the capture's most active 10 s → 0.5 s burst → 20 s empty room | **10 / 10** raised |
| SYNTHETIC splices: most active 10 s → empty room, no burst (leaving) | **0 / 10** raised |

Three corrections on the way, all visible in the code's history: motion
ended on the first dip between steps (1 / 10 splices caught); "still" first
reused the presence detector's 23 ‰, below the tuning half's empty ceiling
(the default moved to 30 ‰ from the tuning half); and the splices took each
walking capture's FIRST 10 s, one of which held no frame of motion — a burst
out of stillness, correctly refused. Instrumenting the misses, not moving a
threshold, is what found the third.

### Night (`night`, `bench-night`)

30 s epochs: the fraction of frames the on-chip detector calls moving, and
the breathing estimator's accepted rate if any. Awake when Cole–Kripke's
weighted motion (their relative weights, four epochs back and two ahead)
is at least 2 %; otherwise asleep when a breath was accepted within three
epochs either side, empty when not. The 2 % is a parameter, not a
validated figure; Cole–Kripke fitted wrist accelerometers.

`bench-night`, each scenario's captures played end to end:

| scenario | epochs | empty | awake | asleep |
|---|---:|---:|---:|---:|
| E1 empty | 31 | 31 | 0 | 0 |
| E2 walking | 41 | 0 | 41 | 0 |
| E3 empty + traffic | 91 | 91 | 0 | 0 |
| E4 walking + traffic | 40 | 0 | 40 | 0 |

The first rule (empty = motion exactly zero, no breath) scored **2 of 91**
traffic epochs asleep: traffic peaks at 35 ‰, just over the motion
threshold. Asking for the absence of motion was the wrong question; asking
for the presence of a breath is the right one. That correction is judged on
the same data that exposed it.

Not claimed: the asleep path on real data (no breath was accepted in any
scenario — none of them has a still, breathing person), and any sleep stage.

### Gates

27 unit tests; clippy `-D warnings` with and without `live`; fmt;
`cargo deny`.

---

## Instruction counts: fifteen byte-identical wins, three bugs — 2026-12-27

Counted with callgrind (x86-64 baseline, one thread) in the profile this
workspace ships: `opt-level = 3`, thin LTO, unwinding. Work inside a toggled
region, an FNV of every output printed beside each count. **No anchor moved at
any step.** The instruments are the commands themselves over the Cuenca
captures, plus damaged text, a night in another layout at half the rate with
minutes missing, and three single stages. These are instructions, not seconds:
no wall time was taken.

The commit messages quote the same steps from an earlier rig with fat LTO and
`panic = "abort"`. Both profiles agree on every win; the figures here are the
ones to use.

| instrument | before | after | |
|---|---:|---:|---:|
| `bench-cuenca`, 12 captures | 2,622,905,798 | 2,184,075,911 | **-16.7 %** |
| `fit`, 4 captures | 702,707,814 | 504,578,823 | **-28.2 %** |
| `run`, one capture | 63,771,065 | 22,386,158 | **-64.9 %** |
| parse, two real files | 73,783,740 | 22,253,482 | **-69.8 %** |
| `bench-fall`, 10 captures | 309,089,802 | 95,143,064 | **-69.2 %** |
| `night`, 4 captures | 896,377,258 | 191,274,427 | **-78.7 %** |
| `fit` + classify, raw windows | 1,579,103,304 | 1,039,627,319 | **-34.2 %** |
| parse, awkward text | 12,406,970 | 10,514,641 | **-15.3 %** |
| windows only | 30,789,936 | 12,041,091 | **-60.9 %** |
| encoder generation | 17,119,674 | 7,229,416 | **-57.8 %** |
| `bench-cuenca --features 0` | 378,584,319 | 126,141,487 | **-66.7 %** |
| night, 25 Hz, LLTF, gaps | 1,333,750,965 | 279,461,963 | **-79.0 %** |

### By vein

| vein | win | on | instructions | also |
|---|---|---|---:|---:|
| Chip arithmetic on a vector unit (`chip.rs`) | square roots | windows only | 30,789,936 → 16,009,013 (-48.0 %) | `run`, one capture: -12.0 % |
|  | normalisation | windows only | 16,009,013 → 12,041,091 (-24.8 %) | `run`, one capture: -3.4 % |
| The presence detector (`detector.rs`) | eight subcarriers at a time | `bench-fall`, 10 captures | 211,243,872 → 111,928,994 (-47.0 %) | `bench-cuenca --features 0`: -43.7 % |
|  | f64 sums, one product | `bench-fall`, 10 captures | 111,928,994 → 95,143,064 (-15.0 %) | `bench-cuenca --features 0`: -13.6 % |
| Reading a capture (`capture.rs`) | one pass | parse, two real files | 73,783,740 → 36,926,937 (-50.0 %) | `run`, one capture: -32.7 % |
|  | the time by one exact division | parse, two real files | 36,926,937 → 36,296,486 (-1.7 %) | `run`, one capture: -1.7 % |
|  | a way out per number length | parse, two real files | 36,296,486 → 22,253,482 (-38.7 %) | `fit`, 4 captures: -5.0 % |
| The Cholesky factor (`readout.rs`) | four columns a trip | `bench-cuenca`, 12 captures | 2,370,579,317 → 2,238,071,637 (-5.6 %) | `fit`, 4 captures: -6.0 % |
|  | rows below a panel in lanes | `bench-cuenca`, 12 captures | 2,238,071,637 → 2,190,827,735 (-2.1 %) | `fit`, 4 captures: -2.3 % |
| Breathing (`breathing.rs`) | 32-bit sums | `night`, 4 captures | 810,801,381 → 400,262,594 (-50.6 %) | night, 25 Hz, LLTF, gaps: -51.7 % |
|  | ring by subcarrier | `night`, 4 captures | 400,262,594 → 375,812,668 (-6.1 %) | night, 25 Hz, LLTF, gaps: -7.1 % |
|  | groups the compiler pairs | `night`, 4 captures | 375,812,668 → 199,948,924 (-46.8 %) | night, 25 Hz, LLTF, gaps: -48.8 % |
|  | only the overlap | `night`, 4 captures | 199,948,924 → 191,227,057 (-4.4 %) | night, 25 Hz, LLTF, gaps: -4.7 % |
| Encoder weights (`encoder.rs`) | `ln` and `cos` in lanes | encoder generation | 17,119,674 → 7,693,864 (-55.1 %) | `run`, one capture: -22.1 % |
|  | fitted polynomials | encoder generation | 7,693,864 → 7,229,416 (-6.0 %) | `run`, one capture: -1.4 % |

The principle of each:

- **Chip arithmetic on a vector unit (`chip.rs`)**: an integer root and a division per subcarrier are how a microcontroller does it; correctly rounded float gives the same integers in lanes.
- **The presence detector (`detector.rs`)**: the same, for the sliding window; state kept in the type it is read in.
- **Reading a capture (`capture.rs`)**: a plain row is walked once, and anything else goes to the old reader.
- **The Cholesky factor (`readout.rs`)**: independent rows side by side; loop control paid once for four columns.
- **Breathing (`breathing.rs`)**: sums no wider than Cauchy–Schwarz allows, over no more pairs than overlap.
- **Encoder weights (`encoder.rs`)**: libm is asked only where an approximation cannot decide the f32.

The chip's own functions stay the definition: each host twin is held to
`rusty_esp_signal-core`'s, value for value, in its tests, and the float
kernels to the old code bit for bit.

### Other optimisation levels

This crate ships at `opt-level = 3`. At `s` and `z` rustc does not vectorise
loops, and there (fat LTO, abort: the earlier rig):

| instrument | `s` before → after | `z` |
|---|---:|---:|
| `bench-cuenca`, 12 captures | 7,475,881,730 → 7,407,769,630 (-0.91 %) | -0.21 % |
| `fit`, 4 captures | 1,948,840,023 → 1,800,850,220 (-7.6 %) | -4.6 % |
| `run`, one capture | 79,482,209 → 31,156,872 (-60.8 %) | -49.6 % |
| parse, two real files | 93,130,555 → 22,793,903 (-75.5 %) | -58.4 % |
| `bench-fall`, 10 captures | 361,471,668 → 169,677,539 (-53.1 %) | -53.2 % |
| `night`, 4 captures | 918,779,793 → 911,696,493 (-0.77 %) | +2.1 % |
| `fit` + classify, raw windows | 2,861,250,767 → 2,442,655,980 (-14.6 %) | -10.5 % |
| windows only | 40,600,778 → 23,427,587 (-42.3 %) | -42.5 % |
| encoder generation | 17,351,808 → 9,556,738 (-44.9 %) | -37.0 % |

The two Cholesky steps cost +1.4 % and +0.82 % of `bench-cuenca` at `s`. The first
breathing step alone is +57 % there; the last one, whose products are written
four a trip, wins it back and leaves the count at `opt-level = 3` as it was.

A step can also depend on the kind of build. With thin LTO **and**
`panic = "abort"`, which nothing here uses, the row-time division taken alone
costs about 3 % on `run`; the next step takes it back.

### Refuted

(Counts from the earlier rig, against the step before.)

- The energy of a series as two 16-bit halves in 32-bit lanes instead of a
  64-bit sum: **+2.1 %** on the night (229,654,209 → 234,577,498). Dropped.
- A second form of the row solver under the Cholesky panel: +1.7 % on
  `bench-cuenca` against the step before it (2,236,182,784 → 2,273,377,934).
  Replaced by the one above.
- Products in groups of 16 instead of 32, to waste fewer pairs past the
  overlap: +22 % on the kernel (1,139,324 → 1,392,924).

### Bugs

- **A model file with a short tensor loaded.** `Model::load` compared two of
  seven shapes with the header; with a short `input.std` the columns past its
  end were never scaled and the scores were wrong without a word. All shapes
  are compared, before the encoder is generated from them.
- **One row stamped at the end of time hung `night`.** The epoch builder
  walked a gap 30 s at a time. A gap is one step.
- **The committed lock file did not fit the repo.** It had been written inside an
  umbrella checkout, with six sibling crates that had no source:
  `cargo test --locked` refused it in a plain clone, and any other build
  rewrote it. It now names the published siblings.

The first two have tests, and both were seen to fail without the fix (the
second: to still be running after 60 s).

### Gates

Run on 2026-12-30, on the branch as committed:

- 51 unit tests (3 ignored), `cargo clippy --workspace --all-targets -- -D
  warnings`, both with `--locked`; `cargo fmt --all --check`.
- `tools/golden.sh`: all ten outputs over the Cuenca captures identical to
  the code before this section.
- `cargo deny check`: bans, licences and sources pass. **Advisories fail**, with
  the same twelve on the code before this section: none comes from here.
- Not run: a build with the `live` feature.

A trap met on the way: two copies of this workspace that share a target
folder also share cargo's crate names, so the older tree can be handed the
newer copy's test binary. The copy without the fixes needs its own folder.

### Fixed 2026-12-30: a gap counts by the clock

`night`'s minutes are epochs times 30 s, and an epoch without a frame is not
in the list: a night with a gap reports less time in the room than the clock
between its first and last epoch. Measured: 120 epochs asleep with an hour
missing in the middle reported 60 minutes in the room where the clock says 120.
The minutes and the scoring now go by the clock; `unrecorded_min` names the
gap, and efficiency is over the recorded time. Nights without a gap read the
same as before.
