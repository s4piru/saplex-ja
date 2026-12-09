# M7-B2 the ear: four arms of stage 1a (plan v2, amendment 1, step 1)

Start `M4-03/20261208T005124Z`; data, shares, seed and order as the B2 run (first examples `9da82eed2b54` in every
arm); 16 windows an update; N = 800, measured at 400 and 800; one seed. **No arm clears the owner's bar of step 2.**
The decision (0098) is the lead's. No human listened.

| Fact | Value |
|---|---|
| Teacher | the thinker's own ear, frozen: `get_audio_features(...).last_hidden_state` (mel at 16 kHz, hop 10 ms, 32 layers, projection to 2048), on the fly without gradient, never stored |
| Rate | 13 vectors a second (the audio is cut in pieces of 1 s, each convolved alone) against 12.5 frames; 1, 12, 13, 25, 345 frames give 1, 12, 14, 26, 359 vectors |
| Pairing, lag 0 | frame t (starts at 80·t ms) with the vector `t + t // 25`: centred at the start of the frame in an even second, 40 ms before it in an odd one; a vector sees ±82.5 ms; the 13th vector of an odd second is unused |
| Padding | none: the audio is the 1,280 samples a frame of the window; the mel floor follows the loudest frame of the whole window |
| Teacher's attention | both ways inside blocks of 8 s (104 vectors) from the start of the window, none across: a target holds up to 8 s of what comes later |
| Shift measured | audio later by 80 ms moves the vectors by 1 place (cosine 0.960; 0.588, 0.583 one place off), by 2 s by 26 (0.956; 0.569, 0.572). Muting 10 ms at the start of a frame: 3 of 6 responses at the paired vector, 3 a single far vector (the mel floor) |
| Frame loss (B, D) | `NLL + 1.0 × [mean(1 − cos) + 0.1 × Σ|s − t|² / Σ|t|²]` at the output of the ear. Step 0: NLL 2.21, frame part 14.5; adapter gradient norm 2.3 (NLL), 3.0 (frame part); norm of the student 7.94, of the teacher 0.654, cosine 0.132 |
| Coverage | J-CHAT alone keeps audio: 75% of the draws (14 of 16 windows of the first update); Common Voice, ReazonSpeech and the user-turn folders train on the transcript alone |
| New layers (C, D) | `saplex.model.ear.Layers`: 4 causal blocks, width 1,024, 8 heads, the last 125 frames (10 s), 58,780,672 weights, added to the summed embeddings; rate 1e-3, last projection alone at zero, no scale (the owner's rerun); adapter and LoRA 1e-4 as A |

## The table (CER in %, facts of 28; the start: 66.0, 86.6, 23)

| Arm, run under `M7-B2/` | Updates | cer-common-voice-dev | cer-jchat-dev | Facts | NLL (last 200) | Frame part | Layers / sum | s per update |
|---|---|---|---|---|---|---|---|---|
| A `20261209T102009Z` | 400 / 800 | 64.6 / **58.6** | 65.4 / 69.7 | 22 / 21 | 1.703 / 1.631 | | | 0.93 / 0.95 |
| B `20261209T102015Z` | 400 / 800 | 73.6 / 67.5 | 67.5 / 71.7 | 22 / 21 | 1.791 / 1.679 | 3.04 / 2.03 | | 1.18 / 1.17 |
| C `20261209T111859Z` | 400 / 800 | 176.0 / 141.0 | 191.4 / 119.7 | 0 / 0 | 3.538 / 3.508 | | 129.7 / 175.7 | 1.02 / 1.02 |
| D `20261209T111904Z` | 400 / 800 | 72.4 / 63.4 | 70.2 / 71.0 | 24 / 23 | 1.884 / 1.729 | 3.87 / 2.26 | 0.38 / 0.35 | 1.34 / 1.31 |

Second less first in points, 95% interval (paired bootstrap over the clips, 2,000 draws), at 400 / 800:

| Pair | cer-common-voice-dev | cer-jchat-dev | Facts |
|---|---|---|---|
| B − A | +8.9 [+1.1, +19.7] / +8.9 [+0.2, +21.9] | +2.1 [−2.0, +6.3] / +2.0 [−3.8, +7.6] | 0 / 0 |
| C − A | +111.4 [+88.2, +136.5] / +82.3 [+58.1, +109.4] | +126.0 [+115.1, +137.4] / +50.1 [+41.4, +58.4] | −22 / −21 |
| D − A | +7.7 [−8.2, +23.3] / +4.8 [+0.3, +9.3] | +4.9 [−0.3, +9.5] / +1.3 [−5.9, +8.0] | +2 / +2 |
| D − B | −1.2 [−16.5, +11.6] / −4.1 [−17.1, +4.5] | +2.7 [−3.0, +8.2] / −0.6 [−7.9, +6.3] | +2 / +2 |
| A − start (800) | −7.4 [−18.0, −0.2] | −16.9 [−25.0, −9.2] | −2 |

- **The bar.** B, C and D are each worse than A on cer-common-voice-dev at 800, B and D with the interval off zero:
  none is effective. D is 4.1 points under B, with zero inside the interval.
- **C diverged** under the rerun settings: the layers grew to 77, 130, 162, 176 times the summed embeddings. In D the
  frame loss held them (0.43 to 0.35) after a burst (frame part 112.8 over the first 200 updates), so D at 800 is
  still catching up (NLL −0.052 over the last 200 updates, A −0.029). The extension to 1,600 was not run (the
  owner: no further work on this ear).
- **The first C and D** (`20261209T102010Z`, `20261209T102016Z`: output scale 0.03, the adapter's rate) were replaced
  because the layers added 5% and 21% of the summed embeddings; at 800, C − A +0.6 [−2.1, +3.3] and D − A +6.6
  [+1.1, +12.6] on cer-common-voice-dev; facts 23 / 21 and 21 / 22.
- **Reading of B.** B asks a lookup of one frame to match a target made with up to 8 s of context on both sides, so
  it is no fair test of distillation; D is. The stored numbers show it neither way: the frame part at the end is
  2.03 (B), 2.02 (first D), 2.26 (D, still falling), and most of it is the length term, not the direction.
- **Facts.** A loses items 7 (二匹) and 9 (二十分) at 400, the same and 2 (五階) at 800, and gains 10 (三枚): numbers
  with counters, no name. B loses 9, 16 (田中), 23 (パリ), then 1, 2, 9; D 1, 2, 9, then 2, 9, 16, and gains 5, 6,
  10, 28, then 6, 10, 28. A fact counts when the written text contains it.

## The full B2 run (`M7-B2/20261209T083402Z`, the ear as A), same driver

| Updates | cer-common-voice-dev | cer-jchat-dev | Facts | NLL (last 2,000) | Less the start: cer-common-voice-dev | cer-jchat-dev | Less A at 800: cer-common-voice-dev |
|---|---|---|---|---|---|---|---|
| 4,000 | 58.7 | 67.1 | 21 | 1.527 | −7.3 [−18.2, +0.5] | −19.5 [−27.9, −11.1] | +0.1 [−3.3, +3.7] |
| 8,000 | 60.6 | 59.2 | 25 | 1.450 | −5.4 [−17.8, +5.4] | −27.4 [−35.1, −20.4] | +2.0 [−4.1, +10.0] |
| 12,000 | 58.0 | 57.5 | 21 | 1.409 | −8.0 [−20.3, +2.8] | −29.2 [−36.6, −22.3] | −0.6 [−6.9, +7.4] |
| 16,000, the end | 58.8 | 59.3 | 25 | 1.360 | −7.2 [−20.5, +5.6] | −27.3 [−35.0, −20.0] | +0.2 [−7.5, +10.7] |

cer-common-voice-dev stands where A stood after 800 updates; cer-jchat-dev falls until 8,000 to 12,000 and then
stands (16,000 less 12,000: +0.8 [−8.0, +11.2] and +1.9 [−2.8, +7.2]). Facts lost against the start: 7, 9, 23;
9; 2, 9, 11, 25; 9, 14. **Lowest cer-common-voice-dev of every Mimi ear measured: the B2 run at 12,000** (58.0,
57.5, facts 21; rows `M7-B2/20261209T083402Z/measure-012000.json`); the end of the run is inside its interval.

## Rows, cost, doubts

- Rows per clip with the ids of the clips (`ids`, `rows`, `answers`): `measure-<step>.json` in the folder of each
  run above; the start: `M4-03/20261208T005124Z/measure.json`. Files older than the ids got them from the index of
  the set, after a check of every reference.
- Commands: `modal run --detach scripts/ear_arms.py::measure --models <run>/model-<step>.pt,...`, then
  `modal run scripts/ear_arms.py::table --models label=<file>,... --pairs first:second,...`.
- Cost at list price (H200, wall time of the apps): probe and smoke runs $1.82, the four arms $6.87, the rerun
  $3.90, measurements and tables $4.80, an extension stopped after 50 s $0.17: **$17.56** of the $40 of step 1;
  the measurement of the B2 run $1.91 of its own $6.
- Doubts: one seed and 800 updates, with intervals of ±10 points on cer-common-voice-dev (a few clips with long
  insertions carry them); cer-jchat-dev rose from 400 to 800 in every arm; neither C tests the thicker ear fairly
  (one barely used, one diverged); the frame loss pulls the ear to a twelfth of the length the LoRA was trained
  on, which alone may cost B and D their CER; half of the mute tests were not local.
