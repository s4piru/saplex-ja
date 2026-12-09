# M7-B8 The student once more, with read speech

Code: spec 04, "Streaming ear". No human listened. Rule fixed beforehand: a file becomes the base only if its
cer-common-voice-dev is lower than run `M7-B5/20261209T151016Z` (paired 95% interval below zero) and its cer-jchat-dev
not higher.

## Run `M7-B8/20261209T193655Z` (one L40S)
| Fact | Value |
|---|---|
| Start | the base student `M7-B5/20261209T122543Z/model.pt`, new AdamW state, running floor (`ear.causal`) |
| Data | 108.6 h, 64,417 windows: ReazonSpeech archives 001-00c 81.5 h (all of it; 8 archives built by M7-B7 for this, 54.6 h, $0.04) and J-CHAT 27.2 h of B5's 121 parts with seed 0; leak checks (`jchat.parts`, `heldout.check_clips`) before the first update: none |
| Updates | 10,000 of 4, 31 min, $1.37; files `model-005000.pt` and `model.pt` (= 10,000) |
| Memory | longest batch with backward and AdamW 11.0 GiB, peak 11.05 GiB of 44.4; no batch skipped |
| Distance train / dev (base at 30,000: 0.362 / 0.363) | 1,000: 0.364 / 0.364; 5,000: 0.362 / 0.363; 10,000: 0.360 / 0.363 |

## Measure (`streaming_ear.py::measure --model`, one H200 each, mel of a stream; table `--other M7-B5/20261209T151016Z`)
| File | run | CER cv-dev | less base [95%] | CER jchat-dev | facts of 51 | probe of 28 | cost |
|---|---|---|---|---|---|---|---|
| base (30,000, J-CHAT) | `M7-B5/20261209T151016Z` | 19.8% | | 29.7% (270 clips) | 28 | 22 | |
| 5,000 | `M7-B8/m5k-20261209T202516Z` | 21.6% | +1.7 [-0.9, +5.1] | 31.2% (268) | 31 | 24 | $0.97 |
| 10,000 | `M7-B8/m10k-20261209T202521Z` | 23.0% | +3.1 [0.0, +7.1] | 29.4% (268) | 26 | 25 | $0.95 |

- Offline encoder in both runs: cv-dev 12.9%, jchat-dev 28.9% (268 clips; 30.1% on the 270 of the base run), facts 39, probe 27.
- cer-jchat-dev on the volume had changed to 268 items when these runs read it (the rule-2 rebuild): not paired here;
  the lead re-scores it from the stored transcripts (`<run>/<ear>/cer-jchat-dev.json`).

## Result
By the cv-dev half alone, which is unchanged, **no file passes**: both are higher than the base on cv-dev, neither
interval lies below zero. The cer-jchat-dev half is left to the lead's re-scoring and cannot change this. The base stays
`M7-B5/20261209T122543Z/model.pt`; no code for packs that name their base; 1b starts from `M7-B6/20261209T163937Z`.
Cost of M7-B8: $3.29 at list price (+ tables, cents); M7-B7 windows $0.04.
