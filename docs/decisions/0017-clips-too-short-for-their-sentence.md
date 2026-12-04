# 0017 Seven clips that are too short for their sentence leave the reference set of stage 1a

## Context

- The original ear has a character error rate of 20.52% on the 200 Common Voice clips of M0-12, and a few clips
  make much of it. Issue #43 asked the owner to listen to seven of them before the rate becomes the reference of
  stage 1a (spec 04). The owner delegated the question on 2026-12-04 and asked for automatic evidence. Nobody
  listened.
- Evidence, from five runs without a GPU that returned numbers per clip and no text
  (`docs/reports/M0-12-japanese.md`, "The clips that are too short, and a second recognizer"):
  - The decoded length of every clip is the duration of the manifest. Seven sentences need 10.95 to 33.95 morae
    for each second of their clip; the 193 others need at most 9.96, median 4.39.
  - A second recognizer, Qwen3-ASR-1.7B, fails on the same seven: 82.8% against 78.6% for the thinker, and no
    clip of the seven below 50%. On the 193 others it has 16.74% against 15.89%. For 101 of the 200 clips the two
    write the same text.
  - Five of the seven clips that the report named are among them. The two others (`35862289`, `36041296`) need
    8.85 and 8.19 morae a second, a rate at which other clips are heard with few errors (3 and 1 wrong characters
    of 64 at 8.92, 5 and 9 of 105 at 9.63; no clip above 6.79 is heard without an error); both recognizers miss
    them.

## Options

1. Keep all 200. The reference holds recordings that cannot contain their sentence, and its rate says less about
   the ear.
2. Exclude by length alone: a sentence that needs more than 10 morae for each second of its clip.
3. Exclude also where both recognizers fail. That drops clips because recognizers are wrong on them, in a set
   that exists to measure recognizers.

## Decision

Option 2. The rule looks at the sentence and the clip only, never at a transcript, so it cannot favour an ear. The
limit lies in the gap of the data (9.96 kept, 10.95 excluded) and above the 9.5 morae a second of the fastest
voices in design-plan 5.3. With the limit at 8 the rate would be 12.58% on 183 clips, at 9 16.11% on 191. The
seven clips: `common_voice_ja_36068739.mp3`, `38826886`, `38851738`, `38869302`, `38971231`, `44937849`,
`45136647`.

## Consequences

- `docs/reports/M0-12-clips.json` names them under `excluded`, with the rule. The reference set of stage 1a is
  the 193 other clips; spec 04 gives its rate, 15.89% (613 of 3,858 characters; 9.53% over kana). The files stay
  on the volume `saplex-data`.
- The rate comes from the run on all 200 clips. A transcript depends on its batch, so stage 1a runs both ears
  again on the 193.
- Six kept clips that both recognizers miss, two of them named in the report, are on the listening backlog.
  Without them the rate would be 13.01%.

## How to undo

Remove `excluded` from the manifest and `test_the_excluded_clips_are_the_seven_of_decision_0017` from
`tests/test_probe_inputs.py` (with the imports `json` and `re`, which nothing else there uses), and put 20.52% on
200 clips back into the gate of stage 1a in spec 04 and where the report gives 15.89% as the reference. Or widen
it: add a clip name to the list of the manifest and to the Decision above, change the count in that test and
recompute the rate; the report has the numbers per clip for the clips of its two tables only, any other clip
needs the transcripts again.

## Status

Decided on 2026-12-04 by the coding agent under the owner's delegation of that day; the owner can overturn it.
