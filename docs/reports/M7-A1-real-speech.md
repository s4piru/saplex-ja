# M7-A1 real-speech evaluation sets (Common Voice)

Built by `scripts/build_real_sets.py` (app `saplex-build-real-sets`, CPU 4 cores / 16 GiB, no GPU) with the helpers of
`saplex.cloud.real_sets`; stored with `saplex.eval.sets.write` on the private volume `saplex-data` at `sets/<name>/`.
Group `common-voice`, variant `plain`. Voices are opaque counters (`cv-d000`, `cv-s000`); no speaker id is stored.

| Set | Items | Clips | Seconds | Questions | Notes |
|---|---|---|---|---|---|
| e11-common-voice-dev | 40 | 200 | 646.6 | 146 (73%) | 5 clips of one speaker, 40 speakers |
| e11-common-voice-sealed | 40 | 200 | 663.8 | 86 (43%) | same |
| cer-common-voice-dev | 200 | 200 | 551.2 | - | at most 2 per speaker |
| cer-common-voice-sealed | 200 | 200 | 559.0 | - | same |
| facts-common-voice-dev | 60 | 90 | 443.5 | 30 | number 25, time 10, name 25; 30 `same`, 30 `next` |
| facts-common-voice-sealed | 60 | 90 | 468.6 | 30 | number 29, time 3, name 28; 30 `same`, 30 `next` |

`sets.check` passes for every set (`modal run scripts/build_real_sets.py::check`: 0 wrong clips). The e11 "questions"
column counts clips whose sentence ends in a question form. "fast" clips (more than the allowed morae a second, a
sign of a wrong transcript) were 7 to 8 of 200 in e11 and cer, 0 in facts.

## Hold-out of speakers
- dev = speakers of `dev.tsv` (1,142 speakers with 12,754 usable clips; 1,105 have five); sealed = speakers of `test.tsv`
  (1,977; 594 with five) without the speakers of the 200 probe clips (`references.json`) and without any speaker of the
  dev sets. Training (`saplex.cloud.commonvoice.windows`, `user_side`) already drops both tsv files.
- The stored clips of a speaker are never in the other split. Sentences that a training speaker also says: e11 dev 189 and
  sealed 181 of 200, facts 25 and 31 of 60, cer 0 and 0 (cer avoids them; Common Voice sentences repeat across speakers,
  so e11 cannot, and the voice is the held-out part).
- Facts (second build, after a first run of the native model showed faults): a number item needs a counter of
  `real_sets.COUNTERS` (人, 日, 時, 円, 年, メートル, ...), so idioms such as 四重の非常線 or 相四つ are out, and its answers
  also hold the bare numeral (七 for 七日). A name item is a proper name of a person or a place by the tokenizer
  (`名詞,固有名詞,人名` or `地名`; companies and the like are out). The question is one of the three of each type in
  `real_questions` of `configs/eval/facts_v2.json` (they name their subject: いまの文に出てきた人や場所の名前を教えてください,
  いまの文に出てきた数を教えてください). `same` = clip, 0.4 s, question in one clip; `next` = two clips; the distance
  alternates inside each type and in all (dev: number 13/12, time 5/5, name 12/13).

## Recheck of the fact items (prune in place, no rebuild)
- `details(sentence, sure=True)`, used by `chosen` and `pruned`, gives no detail when one is in doubt: a numeral that may be
  a word (十分, 二度と, 万年筆), a name piece in katakana, a name followed by a kanji outside `ENDINGS` (日本 of 日本語, 鈴木詩
  of 鈴木詩万), or one name beside other katakana of three characters or more (a second name the tagger does not know).
- `modal run scripts/build_real_sets.py::prune` keeps the old index as `index-<run>.json`, deletes no clip, keeps ids;
  same drops in the `-opus16` and `-ns` variants. Not run yet: `saplex-run-paper` was reading the sets (the lead runs it).

| Set | Dropped ids | Left | By type | By distance |
|---|---|---|---|---|
| facts-common-voice-dev | 008 018 026 031 034 047 053 055 057 | 51 | number 23, time 10, name 18 | same 24, next 27 |
| facts-common-voice-sealed | 002 005 008 010 011 012 013 014 030 035 036 038 040 048 052 | 45 | number 26, time 3, name 16 | same 21, next 24 |

- Seven valid items go with the rules (dev 026 047 055 057, sealed 014 035 040). Sealed 018 (孟宗, taken as a person by
  the dictionary) is a known flawed item that stays. Stored results are counted over the ids left: native run
  M7-A7/20261209T070833Z becomes 39/51 (number 20/23, time 8/10, name 11/18).
- The cer sets keep bracketed readings in a few references (`fits` refuses them in a later build only): the CER of
  cer-common-voice-dev reads about 0.3 points and sealed about 0.4 points too high, the same in every run.

## Hold-out of ReazonSpeech archives
None. The owner's rule of 2026-12-07 (spec 08) allows `medium` (archives 0 to 115) and more only by that rule, whose
text for "more" is not in the repository. `build_real_sets.py::archives` read the runs of M2-05 and M4-03: the folders of
windows that ear D trained on hold at least 91% of the sentences of each of the 116 archives, at most 17% of any of the
3,980 others. No archive of `medium` is unread, so no set is built and `reazon.HELD = ()` (the one source of truth;
`user_side` and the `reazonspeech` entry point of `train_thinker.py` refuse archives in it). Decision 0075.

## Runs (list price)
| Run | What | Seconds | USD |
|---|---|---|---|
| `archives` | which archives training read | not recorded, 30 min cap | at most 0.17 |
| common_voice 20261209T033916Z | first full build (superseded: cer reused 130 and 164 training sentences) | 262 | 0.02 |
| common_voice 20261209T035250Z | first final build (name items could be a company, the question named no subject) | 310 | 0.03 |
| common_voice 20261209T053706Z | facts with counters, names of persons and places, `real_questions`; superseded by the next (distance 20/5 per type) | 287 | 0.03 |
| common_voice (detached, after the above) | the build on the volume now | 266 | 0.02 |
| check | read back | seconds | 0.00 |

Total at most $0.27, no GPU. Four Common Voice downloads were used on 2026-12-09 (two of the first build, two of the facts).
