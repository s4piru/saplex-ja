# M7-A1 Synthetic evaluation sets

Texts in `configs/eval/` (spec 06, "Stored sets"); built by `scripts/build_sets.py` (app `saplex-build-sets`) into
`saplex-runs:/M7-A1/sets/<name>/` from run `M7-A1/20261209T033801Z`. No human listened: the gates are the recognizer
(Qwen3-ASR), `quality.check_clip`, and "a clip that states a fact is heard to state it". An item with a clip that
never passed (3 tries designed, 1 try Open JTalk) is left out.

| Set | Items (of) | Clips | Voices | Min |
|---|---|---|---|---|
| e11-dev-voices | 37 (40) | 185 | 10 | 9.8 |
| e11-ojt-dev | 33 (40) | 165 | 1 | 8.6 |
| e11-sealed-voices | 37 (40) | 185 | 31 | 9.3 |
| e11-ojt-sealed | 35 (40) | 175 | 1 | 9.1 |
| facts-dev-voices | 120 (120) | 279 | 10 | 15.8 |
| facts-ojt-dev | 111 (120) | 246 | 1 | 13.6 |
| facts-sealed-voices | 115 (120) | 262 | 33 | 14.4 |
| facts-ojt-sealed | 117 (120) | 264 | 1 | 14.6 |
| e4-dev-voices | 60 (60) | 120 | 10 | 7.7 |
| e4-ojt-dev | 58 (60) | 116 | 1 | 7.4 |
| e4-sealed-voices | 56 (60) | 112 | 33 | 6.9 |
| e4-ojt-sealed | 56 (60) | 112 | 1 | 7.2 |
| e2-dev-voices | 36 (40) | 36 | 10 | 8.8 |
| e2-ojt-dev | 32 (40) | 32 | 1 | 7.3 |
| e2-sealed-voices | 38 (40) | 38 | 31 | 8.8 |
| e2-ojt-sealed | 39 (40) | 39 | 1 | 9.0 |

The volume also holds `e11-ojt-m6` (task M6-06, not this task). Voices of a set: 10 dev, 33 sealed (31 where
an item was dropped); the 43 reference clips of the registry are the ones of the run.

## Cost (list price)

| Run | What | Cost |
|---|---|---|
| earlier engineer: pilot (`M7-A1/pilot`) and tries 1 to 4 of the run (85 clips kept) | not recorded | about $3 by estimate |
| `ap-R0Lpotv08cmrvFZtCESTgL` (tries 5 to 7 and pack) | 5769 s L4, 435 s CPU | $1.73 |

## Decisions and gaps

- Dropped items: the sets are smaller than the texts (up to 10 percent), mostly clips the gate rejects for sound
  before the first word (Open JTalk says a text one way, so it is not retried). Item ids keep the text index.
- Fact test v2 answers list a kanji, a digit and a kana form for numbers and times (test in `test_factsets.py`);
  scoring is `saplex.eval.native.right`.
- The writer module is `saplex.eval.factsets`; the reader `saplex.eval.sets` belongs to task M7-A2.
- Held-out check: `saplex.datagen.heldout.check` in `records.record` and in the trainer loaders (decision 0073).
