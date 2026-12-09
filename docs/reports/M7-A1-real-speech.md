# M7-A1 real-speech evaluation sets (Common Voice)

Built by `scripts/build_real_sets.py` (app `saplex-build-real-sets`, CPU 4 cores / 16 GiB, no GPU) with the helpers of
`saplex.cloud.real_sets`; stored with `saplex.eval.sets.write` on the private volume `saplex-data` at `sets/<name>/`.
Group `common-voice`, variant `plain`. Voices are opaque counters (`cv-d000`, `cv-s000`); no speaker id is stored.

| Set | Items | Clips | Seconds | Questions | Notes |
|---|---|---|---|---|---|
| e11-common-voice-dev | 40 | 200 | 646.6 | 146 (73%) | 5 clips of one speaker, 40 speakers |
| e11-common-voice-sealed | 40 | 200 | 663.8 | 86 (43%) | same |
| cer-common-voice-dev | 200 | 200 | 549.3 | - | at most 2 per speaker |
| cer-common-voice-sealed | 200 | 200 | 555.3 | - | same |
| facts-common-voice-dev | 60 | 89 | 414.2 | 29 | number 25, time 10, name 25; 30 `same`, 30 `next` |
| facts-common-voice-sealed | 60 | 89 | 424.6 | 29 | number 29, time 3, name 28; 30 `same`, 30 `next` |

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
- Facts: the real clip holds a number, a time or a name (found by pattern and with fugashi); the question that asks it back
  is one of three generic questions per type in `saplex.cloud.real_sets.QUESTIONS` (Open JTalk), to be replaced by
  `real_questions` of `configs/eval/facts_v2.json` when track EV has it on main. `same` = clip, 0.4 s, question in one
  clip; `next` = two clips.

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
| common_voice 20261209T035250Z | final build, on the volume | 310 | 0.03 |
| check | read back | seconds | 0.00 |

Total at most $0.22, no GPU. Two Common Voice downloads were used on 2026-12-09.
