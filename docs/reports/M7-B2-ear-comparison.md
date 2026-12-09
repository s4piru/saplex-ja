# M7-B2 the ear: four arms of stage 1a (plan v2, amendment 1, step 1)

Start `M4-03/20261208T005124Z`; data, shares, seed and order as the B2 run (the same first examples in every arm);
16 windows an update; 800 updates, measured at 400 and 800; one seed. **No arm clears the owner's bar**: decision
0098. The arms' code is on the branch `exp/M7-B2-ear-comparison` only. No human listened.

| Fact | Value |
|---|---|
| Teacher | the thinker's own ear, frozen: `get_audio_features(...).last_hidden_state`, made on the fly from the 1,280 samples a frame of the window (no padding), never stored; 13 vectors a second (the audio is cut in pieces of 1 s, each convolved alone) against 12.5 frames |
| Pairing, lag 0 | frame t (starts at 80·t ms) with the vector `t + t // 25`: centred at the start of the frame in an even second, 40 ms before it in an odd one; a vector sees ±82.5 ms |
| Teacher's attention | both ways inside blocks of 8 s (104 vectors) from the start of the window, none across blocks |
| Shift measured | audio later by 80 ms moves the vectors by 1 place (cosine 0.960; 0.588, 0.583 one place off), by 2 s by 26 (0.956; 0.569, 0.572). 10 ms muted at the start of a frame: 3 of 6 responses at the paired vector, 3 a single far vector |
| Frame loss (B, D) | `NLL + 1.0 × [mean(1 − cos) + 0.1 × Σ|s − t|² / Σ|t|²]` at the output of the ear. Step 0: NLL 2.21, frame part 14.5; adapter gradient norm 2.3 and 3.0; norm of the student 7.94, of the teacher 0.654, cosine 0.132. Coverage: J-CHAT alone keeps audio, 75% of the draws; the other sources train on the transcript alone |
| New layers (C, D) | 4 causal blocks, width 1,024, 8 heads, the last 125 frames, 58,780,672 weights, added to the summed embeddings; rate 1e-3, last projection alone at zero, no scale (the owner's rerun); adapter and LoRA 1e-4 as A |

## The table at 400 / 800 updates (CER in %, facts of 28; the start: 66.0, 86.6, 23)

| Arm, run under `M7-B2/` | cer-common-voice-dev | cer-jchat-dev | Facts | NLL (last 200) | Frame part | Layers / sum | s per update |
|---|---|---|---|---|---|---|---|
| A, control `20261209T102009Z` | 64.6 / **58.6** | 65.4 / 69.7 | 22 / 21 | 1.703 / 1.631 | | | 0.93 / 0.95 |
| B, distillation `20261209T102015Z` | 73.6 / 67.5 | 67.5 / 71.7 | 22 / 21 | 1.791 / 1.679 | 3.04 / 2.03 | | 1.18 / 1.17 |
| C, layers `20261209T111859Z` | 176.0 / 141.0 | 191.4 / 119.7 | 0 / 0 | 3.538 / 3.508 | | 129.7 / 175.7 | 1.02 / 1.02 |
| D, both `20261209T111904Z` | 72.4 / 63.4 | 70.2 / 71.0 | 24 / 23 | 1.884 / 1.729 | 3.87 / 2.26 | 0.38 / 0.35 | 1.34 / 1.31 |

Second less first in points with the 95% interval (paired bootstrap over the clips, 2,000 draws), at 400 / 800:

| Pair | cer-common-voice-dev | cer-jchat-dev | Facts |
|---|---|---|---|
| B − A | +8.9 [+1.1, +19.7] / +8.9 [+0.2, +21.9] | +2.1 [−2.0, +6.3] / +2.0 [−3.8, +7.6] | 0 / 0 |
| C − A | +111.4 [+88.2, +136.5] / +82.3 [+58.1, +109.4] | +126.0 [+115.1, +137.4] / +50.1 [+41.4, +58.4] | −22 / −21 |
| D − A | +7.7 [−8.2, +23.3] / +4.8 [+0.3, +9.3] | +4.9 [−0.3, +9.5] / +1.3 [−5.9, +8.0] | +2 / +2 |
| D − B | −1.2 [−16.5, +11.6] / −4.1 [−17.1, +4.5] | +2.7 [−3.0, +8.2] / −0.6 [−7.9, +6.3] | +2 / +2 |
| A − start (800) | −7.4 [−18.0, −0.2] | −16.9 [−25.0, −9.2] | −2 |

- **Neither C tests the thicker ear fairly.** The first (`20261209T102010Z`: output scale 0.03, the adapter's rate)
  barely used its layers (5% of the summed embeddings; C − A +0.6 [−2.1, +3.3] at 800, facts 23 / 21); the rerun
  diverged at 1e-3 (layers 77, 130, 162, 176 times the sum). The first D (`20261209T102016Z`, 21% of the sum):
  D − A +6.6 [+1.1, +12.6], facts 21 / 22.
- **Reading of B** (a reading: the stored numbers neither confirm nor contradict it; the frame part at the end is
  2.03 in B, 2.02 in the first D, 2.26 in D and still falling, most of it the length term). B is not a fair test
  of distillation: the thin ear is a lookup of one frame that cannot see its neighbours, while the teacher's vector
  of a frame comes from up to 8 s of context on both sides, so the pull drives it toward a blurred average. D was
  the fairer test, and its layers were used (0.35 to 0.43 of the sum) without clearing the bar.
- **Facts lost against the start.** A: 7 (二匹), 9 (二十分) at 400, the same and 2 (五階) at 800, all number facts;
  it gains 10 (三枚). B: 9, 16 (田中), 23 (パリ), then 1, 2, 9. D: 1, 2, 9, then 2, 9, 16; it gains 5, 6, 10, 28,
  then 6, 10, 28. A fact counts when the written text has one of its spellings, katakana as hiragana (`sets.right`).

## The full B2 run (`M7-B2/20261209T083402Z`, the ear as A), same measurement

| Updates | cer-common-voice-dev | cer-jchat-dev | Facts | NLL (last 2,000) | Less the start: cer-common-voice-dev | cer-jchat-dev | Less A at 800: cer-common-voice-dev |
|---|---|---|---|---|---|---|---|
| 4,000 | 58.7 | 67.1 | 22 | 1.527 | −7.3 [−18.2, +0.5] | −19.5 [−27.9, −11.1] | +0.1 [−3.3, +3.7] |
| 8,000 | 60.6 | 59.2 | 26 | 1.450 | −5.4 [−17.8, +5.4] | −27.4 [−35.1, −20.4] | +2.0 [−4.1, +10.0] |
| **12,000** | **58.0** | 57.5 | 21 | 1.409 | −8.0 [−20.3, +2.8] | −29.2 [−36.6, −22.3] | −0.6 [−6.9, +7.4] |
| 16,000, the end | 58.8 | 59.3 | 25 | 1.360 | −7.2 [−20.5, +5.6] | −27.3 [−35.0, −20.0] | +0.2 [−7.5, +10.7] |

cer-common-voice-dev stands where A stood after 800 updates, cer-jchat-dev from 8,000 on (16,000 less 12,000: +0.8
[−8.0, +11.2] and +1.9 [−2.8, +7.2]); the run at 12,000 is the lowest of every Mimi ear measured.

The cer-jchat-dev intervals treat the clips as independent; neighbouring clips are dependent, and blocks of 10 clips
widen them by about 1.2 to 1.4 times (16,000 less 12,000: [−3.8, +9.9]); no interval changes side.

- Rows per clip (`ids`, `rows`, `answers`): `measure-<step>.json` in the folder of each run above, the start in
  `M4-03/20261208T005124Z/measure.json`; written and read by `scripts/measure_ear.py` (`measure`, `table`).
- Cost at list price (H200): the comparison $17.56 of its $40 (arms 6.87, rerun 3.90, measurements 4.80, probe
  and smoke 1.82, an extension stopped after 50 s 0.17); the measurement of the B2 run $1.91.
- Doubts: one seed and 800 updates, with intervals of ±10 points on cer-common-voice-dev; no extension was run,
  though D was still catching up (NLL −0.052 over the last 200 updates, A −0.029); the frame loss pulls the ear to
  a twelfth of the length the LoRA was trained on, which alone may cost B and D their CER; the facts move by ±2
  between checkpoints of one run, and cer-jchat-dev rose from 400 to 800 in every arm.
