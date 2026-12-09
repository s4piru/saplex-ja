# M7-A1 Synthetic evaluation sets

Texts in `configs/eval/` (spec 06, "Stored sets"); built by `scripts/build_sets.py` (app `saplex-build-sets`) into
`saplex-runs:/M7-A1/sets/<name>/` from run `M7-A1/20261209T033801Z`. No human listened: the gates are the recognizer
(Qwen3-ASR), `quality.check_clip`, and "a clip that states a fact is heard to state it". An item with a clip that
never passed is left out; the top-up below made every set complete.

| Set | Items | Clips | Voices | Min |
|---|---|---|---|---|
| e11-dev-voices | 40 (all) | 200 | 10 | 10.6 |
| e11-ojt-dev | 40 (all) | 200 | 1 | 10.3 |
| e11-sealed-voices | 40 (all) | 200 | 33 | 10.2 |
| e11-ojt-sealed | 40 (all) | 200 | 1 | 10.4 |
| facts-dev-voices | 120 (all) | 279 | 10 | 15.8 |
| facts-ojt-dev | 120 (all) | 279 | 1 | 15.1 |
| facts-sealed-voices | 120 (all) | 279 | 33 | 15.2 |
| facts-ojt-sealed | 120 (all) | 279 | 1 | 15.3 |
| e4-dev-voices | 60 (all) | 120 | 10 | 7.7 |
| e4-ojt-dev | 60 (all) | 120 | 1 | 7.6 |
| e4-sealed-voices | 60 (all) | 120 | 33 | 7.4 |
| e4-ojt-sealed | 60 (all) | 120 | 1 | 7.7 |
| e2-dev-voices | 40 (all) | 40 | 10 | 9.8 |
| e2-ojt-dev | 40 (all) | 40 | 1 | 9.2 |
| e2-sealed-voices | 40 (all) | 40 | 33 | 9.3 |
| e2-ojt-sealed | 40 (all) | 40 | 1 | 9.2 |

The volume also holds `e11-ojt-m6` (task M6-06, not this task). Voices of a set: 10 dev, 33 sealed; the 43 reference clips of the registry are the ones of the run.

## Cost (list price)

| Run | What | Cost |
|---|---|---|
| earlier engineer: pilot (`M7-A1/pilot`) and tries 1 to 4 of the run (85 clips kept) | not recorded | about $3 by estimate |
| `ap-R0Lpotv08cmrvFZtCESTgL` (tries 5 to 7 and pack) | 5769 s L4, 435 s CPU | $1.73 |
| top-up, try 8 (`--out diag`: which clips fail and why) | 647 s L4, 21 s CPU | $0.19 |
| three probes of the aligner on the failed Open JTalk clips (not kept) | L4, a few minutes each | at most $0.15 |
| top-up, tries 9 to 16 (`--out topup`) | 1975 s L4, 27 s CPU | $0.58 |
| top-up, tries 17 and the replaced clause, then `--out sets` | 215 s L4, 26 s CPU | $0.06 |
| top-up total | | at most $1.0 |
| remake of facts-dev-027-0 and facts-dev-051-0 of `facts-ojt-dev` (`--out recheck`, twice; not kept) | 926 s L4, 38 s CPU | $0.27 |

## Top-up (decision 0083)

Why a clip failed: not the voice and not Open JTalk, but the gate "sound before its first word". The recognizer
heard the text right, and speech began at 0.2 to 0.35 s, yet the aligner (Qwen3-ForcedAligner) timed the first word at
0.56 to 0.80 s, for a given text whatever the voice (a designed clip failed eight seeds in a row). The aligner's start
of the first word depends on the form of the text it is given: of 41 failed Open JTalk clips, katakana timed 12 of 16
tested right where the written text and hiragana did not, and a comma behind the fourth kana or hiragana for the
first two kana timed the three left of those. Fix (`saplex.eval.factsets.retry`, `scripts/build_sets.py --tries`): from the fourth
try on, a failed clip is aligned in one of three readings in turn. Open JTalk spoke the dictionary's katakana on
those tries until decision 0096; Open JTalk reads 冬眠, 潮干狩り and 三百四号室 right from the text, and the katakana
read two fact clips wrong (facts-dev-027 シオヒカリ, facts-dev-051 サンビャクシゴーシツ), so Open JTalk now always
speaks the text. The recognizer's "gate on the kana CER" is unchanged. Of the 58 rows left (20 designed, 38 Open JTalk), every one passed within 8 more tries but
one: 一周して of Open JTalk, which the recognizer heard as 位置所. That clause of dev monologue 27 is now
いつもの公園をぐるりと回って、 (a new text of the same kind; the item `e2-dev-027` of the dev voices was made again
with it, the one existing item that changed). Every other item and clip of the sets is byte-identical to before
(checked by hash against the sets as they were), the added items are appended after them in id order.

Remake of the two Open JTalk clips spoken from katakana (runs `ap-qk019ll9ZdhDF35J15rk17`, `ap-qoN5AG83gPnTSClOd3bJDx`,
6 tries each): neither passed the fact gate, the same way at every try. 潮干狩り is heard as 塩ひがり/塩ひき and the
reading route reads the answer as シオヒカリ; 三百四号室 is heard as 三泊四号室. `M7-A1/sets/facts-ojt-dev` keeps the old
clips (state.json restored, `recheck` deleted). No human listened. The baseline rows of facts-dev-027 and facts-dev-051
in `M7-A2/20261209T071122Z` were scored on the old clips (both wrong, replies off the content).

## Variants (`scripts/make_variants.py`, `saplex.eval.variants`)

For each of the 12 sets e11 and facts, dev and sealed, in the dev voices, the sealed voices, Open JTalk and Common Voice
(the last four stay on `saplex-data`), `<name>-opus16` and `<name>-ns` were written beside the set: 24 sets with the
items, ids, checks and clip lengths of the set (test `tests/eval/test_variants.py`). One CPU job, 1287 s, $0.11; a
first, detached run of the same job was stopped after about 30 minutes, without output, to add progress lines: at most
$0.16 lost. `ns` = room tone at -60 dBFS plus the gate of `augment.gated` at -20 dB; no clip was listened to.

## Decisions and gaps

- Item ids keep the text index. Fact test v2 answers list a kanji, a digit and a kana form for numbers and times
  (test in `test_factsets.py`); scoring is `saplex.eval.sets.right`.
- The writer module is `saplex.eval.factsets`; the reader `saplex.eval.sets` belongs to task M7-A2.
- Held-out check: `saplex.datagen.heldout.check` in `records.record` and in the trainer loaders (decision 0073).
- Browser-path variants: `saplex.eval.variants`, see "Variants" above.
