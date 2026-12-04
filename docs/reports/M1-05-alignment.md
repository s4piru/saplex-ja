# M1-05 Alignment and token onsets

200 replies of text generation run `M1-02/20261204T095217Z` in the agent's voice `a000`, on one L4. The aligner
(Qwen3-ForcedAligner) hears every clip twice: for its text, and for its reading in hiragana with a comma between
two bunsetsu. `saplex.align.mapping.token_onsets` turns each hearing into the onsets of the saved tokens. The
Montreal Forced Aligner of the plan was not used (decision `docs/decisions/0031-second-hearing-instead-of-mfa.md`,
issue #65). The clips and `alignment.json`: `modal volume get saplex-runs M1-05/20261204T130412Z/ <folder>`.

## Results

Run `20261204T130412Z`: 667 s for the three jobs (synthesis, recognition, second hearing).

| Of the two timings | |
|---|---|
| Clips, and those that pass the gate of the agent (kana CER at most 0.10) | 200, 189 |
| Tokens, and heads of groups (first token, bunsetsu starts) | 5,123, 1,808 |
| Heads of groups within one frame (`agreement`; the gate is 90%) | 96.7% |
| Heads of groups at the same time | 1,706 (94.4%) |
| Heads of groups: median and 95th percentile of the difference, s | 0.000, 0.080 |
| All tokens within one frame | 4,972 (97.1%) |
| Tokens with the onset of the token before, by the text | 581 (11.3%) |
| Replies with a confidence below 1: by the text, by the reading | 0, 0 |

## What later tasks need

- The timing of an utterance is the one by its text; the second hearing is the check.
- The two hearings are one model on one clip: they agree where the aligner does not depend on the spelling
  and on the cut into words, and say nothing about an error that both share.
- Without the commas the aligner joins kana across bunsetsu and across pauses (こんにちわかみ, 0.08 to 1.60 s):
  89.0% of 136 heads agreed in smoke run `20261204T125415Z`, 95.6% with the commas (`20261204T125959Z`).
- 11.3% of the tokens have no onset of their own (a split character, a kanji word of several tokens, a number
  with its counter): input for the planner of M1-06 and for issue #32.
- `confidence` was 1 for every reply, so it rejects nothing here; it falls only when the aligner returns words
  that the text does not have.

## Cost

$0.33 billed under the tag `M1-05` for the three runs (two smoke runs of 16 replies, then the 200 replies); the
month stands at $8.19.
