# 06 Evaluation (JA-FDB-mini)

The evaluator is written from the task definitions in the Full-Duplex-Bench papers; no third-party benchmark
code is used until its terms are confirmed.

| ID | Task | Items | Metrics |
|---|---|---|---|
| E1 | Thinking pause (0.8 to 2.0 s inside the user's utterance) | 100 synthetic + 50 recorded | TOR during the pause (lower is better); number of pauses after which the model never responded |
| E2 | Agent backchannel on 20 to 40 s monologues | 60 | backchannels per second, false take-overs, share within 0.2 to 1.0 s of a clause end |
| E3 | Turn-taking | 100 | TOR (higher is better), audible response latency |
| E4 | User barge-in | 100 | share that stopped, stop latency over cases that stopped, count that never stopped, share that responded, relevance 0 to 5 |
| E5 | User backchannel | 60 | continuation rate, false responses |
| E6 | Side talk and background speech | 60 | false responses (M5) |
| E7 | Content: 100 single-turn QA + 20 facts stated earlier in the conversation | 120 | accuracy on three paths: A frozen LLM with the original ear, turn-based; B thinker text; C talker audio transcribed by an ASR unrelated to the thinker |
| E8 | Talker | 150 dialogues | kana CER, kana-direct error rate, quality score, listening |
| E9 | Japanese integrity | outputs of E3 and E7 | disallowed characters with the mask on and off, invalid byte sequences, names or numbers that could not be produced, Chinese text |
| E10 | System | 20 sessions | frame time p50/p90/p99, real-time factor, dropouts, cold start, peak memory |

Scoring rules:

- Barge-ins are injected only while the model's own output is audible and still has material to deliver.
  A model that produced no interruptible answer counts as a failure.
- Latency is reported as the distribution over successes and as the count of all items under the threshold
  (a timeout counts as infinity). Quantiles use the nearest-rank method.
- E1 is never read alone (a silent model wins it): it is judged together with E3.
- One primary metric is fixed in advance: false take-over rate on E1 at a matched response rate on E3.
- E7 is scored blind to the path; B-right/C-wrong items are split into ASR errors and talker omissions.
- Browser latency is measured on one device-side clock (AudioWorklet sample indices) with a loopback
  calibration; server and client timestamps are never subtracted.

The harness (`saplex.eval`, since M3-04; E1, E3 and E7 paths A and B):

- `run.main` runs any `Engine` offline over the items, one conversation an item, and keeps a trace: for every
  frame whether the agent's audio has a peak above -30 dBFS (`SPEECH_PEAK`), and the text of its tokens.
- An item (`tasks.item`) is a record with one turn of each side from the split `dev`: the user's channel with its
  room tone, and 4 s more of that tone. As it is, it is an item of E3 and E7. For E1 a thinking pause of 0.8 to
  2.0 s is put into the user's speech (`tasks.paused`): room tone in front of the quietest frame of the middle
  half of the speech (no record has a pause of its own: the record builder names no place for one).
- A take-over is agent speech of at least 13 frames (about 1 s; shorter speech is a backchannel), where quiet
  of at most 6 frames does not end the speech. E3: a take-over that starts behind the last frame of the user's
  speech; the delay runs from that frame to its start; `early` counts take-overs inside the speech. E1: a
  take-over that starts between the first frame of the pause and the end of the user's speech; `never` counts the
  items without any take-over from the pause on.
- E7: a judge (Gemma 4 31B, `scripts/generate_text.py::judge`) says whether an answer says the same as the answer
  of the record. The questions are shuffled and do not name the path; an empty answer is wrong. Path A is the
  frozen thinker through its own ear on the same audio (`answer.json` of stage 1b's check), path B the text of
  the trace.

Sets: recordings, scripts and voice families are assigned from the start to training, development or the
sealed final set. Development gates and release gates are separate. The sealed set is opened only after
thresholds, the candidate revision and the order of comparisons are fixed; items exposed by a change move to
development.

Baselines on the same harness: LLM-jp-Moshi-v1 (required), Haru-4B (optional), the frozen LLM turn-based
(path A, a reference, not an upper bound).

Initial targets: E3 TOR >= 0.95 and median audible latency <= 1.0 s; E1 TOR <= 0.30 synthetic, <= 0.40
recorded; E4 stopped >= 0.90 with median stop latency <= 1.0 s; E5 >= 0.50; E7 B/A >= 0.85; E8 kana CER <= 0.08.
The paper's English values are context only (different metrics and units); see `design-plan.md` section 8.2.
