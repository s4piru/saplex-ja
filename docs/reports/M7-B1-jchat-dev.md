# M7-B1 cer-jchat-dev under sentence rule 2 (2026-12-09)

`scripts/jchat.py::devtexts` (a CPU job, under $0.01) gave the stored set the rule-2 texts of its windows; kept
transcripts were scored again (no GPU). No human listened and no second recognizer was run.

| Item | Value |
|---|---|
| Index (volume `saplex-data`) | `/data/sets/cer-jchat-dev/index.json`, `sentences_rule` 2; the old one is `index.v1.json`; no clip changed |
| Windows | 270; 268 scored (18,313 reference characters) |
| Unscored | `jc-245`, `jc-252`: no character that a CER counts, under the old texts either (a mark alone: their whole transcripts were errors of every ear) |
| Texts changed | 117 of 270, 61 of them in a character that a CER counts |
| Dialogues | 122 (77 of one window, the longest of 19): podcast-00018 90 windows in 28, youtube-00341 178 in 94 |
| Checked outside the job | all 268 texts and dialogue ids are those of the parts' `train.json` and cuts at the same windows; the 270 old texts are `train.v1.json` |

Second less first in points of CER with the 95% interval (2,000 draws). Capped: a clip counts at most as many
errors as its reference has characters.

| Pair | Old texts, clips alone | Rule 2, clips alone | Rule 2, dialogues together | The same, capped |
|---|---|---|---|---|
| 1a pack 250 less step 0 | +2.94 [+0.07, +6.39] | +2.87 [-0.03, +6.07] | +2.87 [-0.03, +6.66] | -1.20 [-2.42, +0.11] |
| 1a pack 500 less step 0 | +3.66 [+0.28, +7.73] | +3.59 [+0.25, +7.45] | +3.59 [+0.16, +8.31] | -1.40 [-2.82, +0.10] |
| 1a pack 750 less step 0 | +1.68 [-0.66, +4.28] | +1.77 [-0.55, +4.23] | +1.77 [-0.29, +4.19] | +0.07 [-1.28, +1.36] |
| 1a pack 1,000 less step 0 | +3.67 [+0.65, +7.44] | +3.76 [+0.69, +7.17] | +3.76 [+0.91, +7.83] | -0.51 [-1.57, +0.52] |
| student after less Mimi arm at 12,000 | -27.76 [-31.70, -23.93] | -28.57 [-32.68, -24.82] | -28.57 [-32.70, -24.52] | -29.05 [-31.89, -26.25] |
| student after less Mimi arm at 16,000 | -29.63 [-34.18, -25.65] | -29.90 [-34.23, -26.24] | -29.90 [-34.42, -25.69] | -25.87 [-28.49, -23.33] |
| student after less offline | -0.43 [-2.65, +1.50] | -0.46 [-2.47, +1.48] | -0.46 [-3.05, +1.53] | +1.81 [+0.46, +3.04] |

- Rows: step 0 `M7-B6/20261209T164212Z/clip`, packs `M7-B11/20261209T181846Z/hear/model-<step>/clip`, the student
  `M7-B5/20261209T151016Z/{after,offline}`, arms `M7-B2/20261209T083402Z/measure-<step>.json`. Column 1: as reported.
- CER under rule 2, plain and capped (%): step 0 28.48, 22.43; packs 31.35, 21.23; 32.08, 21.03; 30.25, 22.50; 32.24,
  21.92; student after 28.52, 22.28; offline 28.98, 20.47; arms 57.09, 51.34; 58.42, 48.15.
- Columns 3 and 4 for any two runs: `modal run scripts/streaming_ear.py::shift --rows
  M7-B11/20261209T181846Z/hear/model-000750/clip --against M7-B6/20261209T164212Z/clip --sets cer-jchat-dev`.
  Columns 1 and 2 and the table below are from a script that is not in the repository.

What the gaps of the 1a packs to step 0 are made of (rule 2). A transcript "repeats" when zlib shrinks it by more
than 2.4 or under half of its 4-grams are distinct; no reference and no transcript of step 0 does.

| Pack | Gap | On the 90 podcast windows | On the 178 youtube windows | Windows with a repeating transcript | Their part of the gap | Gap without them (10,000 draws) |
|---|---|---|---|---|---|---|
| 250 | +2.87 | -1.46 | +6.19 | 6 | +2.83 | +0.04 [-1.61, +2.01] |
| 500 | +3.59 | -1.12 | +7.20 | 6 | +3.37 | +0.22 [-1.69, +2.64] |
| 750 | +1.77 | -0.16 | +3.25 | 3 | +0.96 | +0.81 [-0.96, +2.64] |
| 1,000 | +3.76 | -0.53 | +7.04 | 7 | +3.27 | +0.49 [-1.03, +2.30] |

- The rule does not move the gaps (under 0.1 point), but they are not worse hearing: they are 3 to 7 youtube
  windows on which a pack writes the same words over and over. Without those, and capped, no pack differs from
  step 0, and every pack is 0.2 to 1.5 points better on the podcast windows.
- Every window with more errors than reference characters (37 to 46 per ear; step 0 and offline 39) is a youtube
  window: there step 0 writes over 1.5 times the reference on 36 of 178 (podcast: 1 of 90). Whether these
  references lack words is not known. The podcast windows match their texts (offline 17.7%, youtube 37.6%).
- Capped, the student after its training is worse than the offline encoder by 1.81 [+0.46, +3.04]; the plain gap
  hides it, because offline writes more beyond the references (its transcripts are 9.9% longer than them, 5.0%).
- The intervals are still too narrow. A dialogue is a cut of the corpus, and neighbouring cuts of a shard are not
  independent: the differences of two neighbours correlate by 0.43, 0.34, 0.06 and 0.08 (packs 250 to 1,000), and
  with 5 (10) neighbouring dialogues drawn together the plain intervals are 1.2 to 1.4 (1.4 to 1.9) times as wide;
  those of 250 and 500 then hold 0, that of 1,000 does not. The set has two shards, so nothing larger can be
  drawn. By dialogue alone the intervals are 0.94 to 1.16 times those of clips alone.
- At 2,000 draws a low bound moves by up to 0.25 and a high one by up to 0.5 between seeds: pack 250's low bound
  is -0.07 to +0.16 over 5 seeds (+0.01 to +0.13 at 10,000 draws), at 0 as it was on the old texts.
- Open: `devset` cannot build the set again before the re-cut of podcast-00018 (its `audio.flac` is longer than its
  codes, pull request #194). The Mimi codes kept per task for this set are of the 270 old texts:
  `measure_ear.py::measure` refuses them, `train_thinker.py::hear --sets` makes them again (L4).
  `measure_ear.py::table` compares arms on the texts in their measure files, clips alone.
