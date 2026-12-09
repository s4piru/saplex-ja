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
| E11 | Conversation of several turns: 5 questions of one voice, one after the other | 20 conversations | share of the questions answered, by turn (first to fifth); audible response latency |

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

- Overlap (`saplex.eval.overlap`, since M4-04). E4 and E5 run an item of E3 once more with a clip that the user
  speaks into the answer: it begins when the agent's speech behind the user's turn has lasted 13 frames and is
  audible, and only for items whose answer in the run without a clip lasted 19 frames (1.5 s) longer than that.
  The other items have no interruptible answer and are failures. E4: the clip is the question of another item
  of the same voice; the agent stopped if its speech ends before the clip does and more than 6 frames before
  the answer ended in the run without a clip, the stop latency runs from the first frame of the clip, and a
  take-over behind the clip is a response. E5: the answer continued if it goes on
  for 13 frames behind the clip without an end. E2: backchannels are agent speech shorter than a take-over that
  starts inside the user's speech; one is well placed 0.2 to 1.0 s behind the end of a clause. The clip of an
  item of E5 is a backchannel of the user's bank (`configs/backchannels.json`, the first clip of each of its 14
  lines that have one, in turn, where it sounds), in an answer that lasts 13 frames behind it in the run
  without a clip: the bank has voices of `train` alone, so the clip is not in the voice of the question. An item of E2 is the monologue of a record of stage 4b of `dev` (`tasks.monologue`): the user's
  channel from the end of the agent's turn before it, at most 12 frames before the monologue; the three variants
  of a dialogue are three items with other silences. `run_paper.py::evaluate --backs` and `--monologues` run
  them. The relevance of E4 is not judged yet.
- E11 (`saplex.eval.chain`, since M6-06): a conversation is 5 questions of one voice of `dev`, the clean clips of
  records with one turn of each side, with digital silence around them, which is what a browser behind a noise
  suppression sends. The engine is the one that is served (`profile_ja_live.yaml`: it lays its room tone under
  them). The next question starts 1.5 s behind the last audible frame of the agent since the question began, 7 s
  behind a question without one, 20 s behind it at the latest (the closed loop). A question is answered if a
  take-over starts behind its last frame and before the next question; the delay is that of E3. The traces keep
  a log of every frame (`saplex.serve.engines.paper_ja.FRAME`). `run_paper.py::evaluate --chains` runs it. It is
  run twice: in the `dev` voices, and in a voice that the model has not heard, the audio files of a folder
  (`--how '[{"data": "<folder>"}]'`; for M6 the 40 questions in Open JTalk of `M6-06/inputs/ojt` on the runs
  volume, which are not in the repository). The dev voices alone do not show a thinker that is silent to other
  voices (`docs/reports/M6-06-turns.md`). Target of the release: 0.9 at every turn, delay p50 at most 1.0 s.
  `scripts/check_live.py` holds the same conversations with the stack as it is served, in one container without a
  deployment: a client of the worker sends the mic packets of a visitor in real time (`saplex.eval.live`), and
  the page of `web/site` runs in headless Chromium with a fake microphone, through a gateway on the loopback
  interface. Both are scored from the debug recording of the worker, which has what the engine heard.

Native mode (`saplex.eval.native`, `scripts/native_facts.py::main`, since M7-A7; gate 1 of plan v2): the frozen
thinker with its own audio encoder and no LoRA holds a stored set of kind `facts` turn by turn. The served persona
is the system message, every clip (resampled to 16 kHz) is a user turn of audio, and the greedy reply of at most
128 tokens is the assistant turn behind it, up to the clip that the check names. The reply to that clip is right
if it contains one accepted spelling, both folded by `saplex.text.canon.fold`. A set of kind `cer` is transcribed
with the prompt of the model card and scored by `saplex.text.cer`. One container loads the model once for all
sets given; `/runs/M7-A7/<run id>/result.json` has one row per item under the id of the item, which pairs it with
the engine's row. A set of split `sealed` is refused unless `--gate 3` or `--gate 4` is given.

Sets: recordings, scripts and voice families are assigned from the start to training, development or the
sealed final set. Development gates and release gates are separate. The sealed set is opened only after
thresholds, the candidate revision and the order of comparisons are fixed; items exposed by a change move to
development.

Baselines on the same harness: LLM-jp-Moshi-v1 (required), Haru-4B (optional), the frozen LLM turn-based
(path A, a reference, not an upper bound).

Initial targets: E3 TOR >= 0.95 and median audible latency <= 1.0 s; E1 TOR <= 0.30 synthetic, <= 0.40
recorded; E4 stopped >= 0.90 with median stop latency <= 1.0 s; E5 >= 0.50; E7 B/A >= 0.85; E8 kana CER <= 0.08.
The paper's English values are context only (different metrics and units); see `design-plan.md` section 8.2.

## Stored sets (task M7-A1)

The evaluation sets are stored (index.json and clips/, mono 24 kHz WAV) on the volume of the runs, below
`M7-A1/sets/<kind>-<group>`: `kind` is e11, facts, e4 or e2, `group` is `dev-voices`, `sealed-voices` or `ojt-dev`,
`ojt-sealed`. The texts are `configs/eval/{questions,facts_v2,long_questions,monologues}.json`, each with `dev` and
`sealed`; the two never share a text, a voice or a fact. Dev sets decide during the plan, sealed sets are used only
at gates 3 and 4 (building one is allowed, scoring on it is not). `scripts/build_sets.py` builds them: designed
voices through the synthesis and recognizer gates of the training data (a clip that states a fact must be heard to
state it), Open JTalk through pyopenjtalk. A fact is right when the agent's text has one accepted spelling after
`saplex.text.canon.fold`; numbers and times list a kanji and a digit form. `saplex.eval.factsets.overlap` says what a
training text shares with fact test v2 (a name, a number set or a template).
