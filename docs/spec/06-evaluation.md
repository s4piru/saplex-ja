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
  half of the speech. A record whose user's turn has a thinking pause of its own (built since M7-C1) is no item
  (`run.dev_items`).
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
  them). The next question starts 1.5 s behind the last audible frame of the agent behind the question, 7 s
  behind a question without one (a start inside the question that stops before its end is none, since M7-C2;
  before, it counted, and the next question could follow at once), 20 s behind it at the latest (the closed
  loop). A question is answered if a take-over starts behind its last frame and before the next question; the
  delay is that of E3. The traces keep a log of every frame (`saplex.serve.engines.paper_ja.FRAME`).
  `run_paper.py::evaluate --chains` runs it. It is
  run twice: in the `dev` voices, and in a voice that the model has not heard, the audio files of a folder
  (`--how '[{"data": "<folder>"}]'`; for M6 the 40 questions in Open JTalk of `M6-06/inputs/ojt` on the runs
  volume, which are not in the repository). The dev voices alone do not show a thinker that is silent to other
  voices (`docs/reports/M6-06-turns.md`). Target of the release: 0.9 at every turn, delay p50 at most 1.0 s.
  `scripts/check_live.py` holds the same conversations with the stack as it is served, in one container without a
  deployment: a client of the worker sends the mic packets of a visitor in real time (`saplex.eval.live`), and
  the page of `web/site` runs in headless Chromium with a fake microphone, through a gateway on the loopback
  interface. Both are scored from the debug recording of the worker, which has what the engine heard. With
  `--head <file>` the worker has that head pack and every conversation chooses the head; the conversations begin
  once the worker says that it has built its head behind its start (at most 120 s), or the check fails.
  `scripts/check_release.py` runs the checks of the release on the same worker, with its limits of a session and
  without the debug recording (decision 0163): `--load <n>` sessions through a gateway on the loopback interface as
  the load test of a deployment holds them (`smoke_deploy.visit`; with `--head` the head on and off in turn), and
  `--lemon` Lemon's `tools/live-check.mjs` (the files it reads, of the checkout named by SAPLEX_LEMON) through
  gateways of their own; their bot check is Turnstile with its public test key when reached.

Stored sets (`saplex.eval.sets`, since M7-A1): a set is written once and read by every run, so that two runs
have the same items. It is a folder with `index.json` and `clips/`, on the runs volume below `M7-A1/sets/<name>/`
or, with audio of real people, on the private data volume below `sets/<name>/` (`/voices/sets/<name>/` in
`scripts/run_paper.py`).

- `index.json`: `name`, `kind` (`e11`, `facts`, `e4`, `e2`, `cer`), `group` (`dev-voices`, `sealed-voices`,
  `open-jtalk`, `common-voice`, `reazonspeech`, `jchat`, `owner`), `split` (`dev`, `sealed`), `variant` (`plain`;
  later the browser paths) and `items`. An item has `id`, `voice` (a voice id, or an opaque label for real
  speech, never a dataset's speaker id), `clips`, each `{"file": "clips/<id>-<k>.wav", "text", "role"}` with the
  role `question`, `fact`, `filler`, `statement`, `barge` or `monologue` (a monologue has `clauses`, the seconds
  at which its clauses end), and `checks`, each `{"turn", "type", "answer", "distance"}`: the clip behind which
  the answer is scored, `topic`, `number`, `time` or `name`, the accepted spellings, and `same`, `next` or `later`.
- A clip is mono, 24 kHz, 16 bits, clean, with at most 0.1 s of silence at each end. `e11`: 5 clips of one voice.
  `facts`: 1 to 5 clips and one check. `e4`: a question that draws a long answer, then the barge-in. `e2`: one
  monologue. `cer`: one clip with its text.
- `sets.check` rejects any other index, and `sets.load` reads the clips. A set of the split `sealed` is read only
  when the caller names gate 4, the release gate (M7-D5; the evaluation of stage C reads no sealed set); the first use of a set by a run adds a line (set, gate, time, run) to one file on the runs
  volume, `/runs/M7-A1/used.jsonl` (`sets.USED`), whichever volume holds the set, so that no job mounts the data
  volume to write. A job commits its lines before its engine runs, on the volume as reloaded just before
  (`plan.record` in `run_paper.py::evaluate_job`, the first commit of `native.run`), so that jobs side by side keep
  each other's lines; their starts are staggered until the lines of the one before are on the volume. `native.read` reads by the same function. The leak sweep of the training data (`sets.lengths`,
  for `scripts/user_side.py::clean`) reads a sealed set's index and the lengths of its clips (its stored spans, else
  wav headers, never a sample) and adds a line with the gate "leak"; an audit of D5 counts the lines of gate 4.

Plans (`saplex.eval.plan`, since M7-A2): `run_paper.py::evaluate --plan <file>` runs a JSON list of runs back to
back in one container, on the engine that is served (`profile_ja_live.yaml`), which is opened once.

- A run is `{"set": <name or folder>, "how": {...}, "count": n}` for a stored set, or
  `{"mode": "E1" | "E2" | "E3" | "E4" | "E5" | "E11", "how": {...}, "count": n, "data": [folders]}` for the items
  that the records of `dev` give (above; `data` defaults to `--data`). `how` is what `PaperJaEngine.tune` takes:
  `{"nudge": 4.0}` switches the nudge on, for every kind (off as served, decision 0160). A run over records has
  `"floor": false` unless its `how` says otherwise, because the records have their own room tone (the profile of the
  evaluations has none). Before #354 an empty `how` meant the nudge 4.0 and silence temperature 0.0 on the M4-03
  profile (the plans `baseline_chains`, `baseline_facts`, `baseline_records`, `c1_timing`, `head_pilot` and
  `plan_pilot`); M7-E1 reads their logs, which carry only the `how`, with that.
- `e11` and `facts`: the closed loop of E11. `e4`: the question in digital silence (1 s before, 8 s behind), as
  it is and then with the barge-in from the frame on at which the answer has been audible for 13 frames, by the
  rules of E4; an item whose answer is too short is a failure. `e2`: the monologue with its clause ends, 12
  frames of silence before and 4 s behind, by the rules of E2. E4 and E5 over records run each item as it is in
  the same container; runs of E3, E4 and E5 with one `how` share those traces.
- `result.json` has for every run its scores, the seconds it took, the audio it stepped, and `rows`, the outcome
  of every item (`saplex.eval.outcomes`): per turn of a conversation `answered`, `delay_s`, `early`, the agent's
  `text` and `nudge`; per item of E3 the same without `nudge`, of E1 `taken` and `never`, of E4 `answered`,
  `interruptible`, `stopped`, `stop_s` and `responded`, of E5 `interruptible` and `continued`, of E2 `seconds`,
  `backchannels`, `placed` and `takeover`. E11 is scored by turn. The checked turn of an item of `facts` has
  `right`, `type` and `distance`: right is an accepted spelling in the agent's text of that turn, as `sets.right` spells them
  (`saplex.text.canon.fold`, and kanji numerals as digits: 五時半, 5時半 and ５時半 are one; digits with 千 or 万 and thousands commas are read as one number, 100万 and 1,500; a numeral is not matched inside a longer number, 二 in 二十; katakana as hiragana); the score is by type and by distance. `traces-<k>.json` has the traces of run `k`.
- The head (`saplex.eval.headed`, since M7-D3): `evaluate --plan <file> --head <task>/<run>` runs the plan on
  the engine with its head and the head pack of that head LoRA (`paper_ja.head_pack`, written into the run as
  `pack.pt`), `--pack <task>/<run>` on the thinker of another pack than the profile's. The engine is stepped at
  real-time pace, the time between two steps given to the head (`Paced`), as the relay does. `how` also takes
  `"head": false` (the pack alone, delegate banned), `"delegate": <bias>` and `"net": true` (`07-serving.md`).
  A row of a conversation gains `delegated`, `script` (the text the mouth was fed: of the last script of the
  turn, not of one that the user cut), `script_s` (from the end of the question to its first position) and, for a checked turn with a script, `script_right` and, if the script
  is right, `copied`: whether the mouth's text is right too. The score `head` of a run: `rate` (delegated turns
  of all), `copy` by type `[scripts with the fact that the mouth did not copy, scripts with the fact]`, the
  median `delay_s` of all turns and of the delegated ones, and `done_ms`, from the moment a frame was due to
  the end of its step (p50, p90, p99, `max_ms`, `over_80`). A run of a set of facts with `"native": <result.json
  of native mode>` has the score `native`: native mode on the same turns by the checks as they are now, and
  McNemar's test of the run against it; a native result without a reply for an item of the run stops the plan
  before the engine is opened, so both sides have the same turns. The pack alone and the head are paired as
  two runs of one name in one result (`paired`). `configs/eval/head_pilot.json` is the plan of the pilot,
  `head_final_cv.json` and `head_final_voices.json` those of D3's final run, at C1's decoding on both sides.
  A conversation in which the engine can sample nothing (`paper_step.Stuck`: every row is banned, inside a
  character under the rule of repetition) is left out of the rows of that run and of its native mode alone, and
  the run has `failed`, by item what the state machine had read: its `items` are fewer than those of the other
  settings, which `paired` compares on the items that both have. A job that fails or ends at its deadline keeps
  the runs before it.
- `nudge` says whether the ear heard the turn end while the agent was silent (the column `ended` of the frame
  log, set whatever the bias): only such a turn can a nudge change.
- Paired statistics (`saplex.eval.paired`): `python -m saplex.eval.paired first/result.json second/result.json`
  matches the rows of two runs by item and turn and prints, for every outcome, both values, their difference
  with a 95% interval from a paired bootstrap (2,000 draws of whole items) and, for a rate, the exact test of
  McNemar over items (an item counts for the run with more of its turns True; with one row an item, the usual
  test); over all rows, by turn, by type and by distance. An interval that holds 0 is a tie. A result of native
  mode is read too (a row is the turn of its last reply). The command ends with an error when no runs or no
  items are paired.
Native mode (`saplex.eval.native`, `scripts/native_facts.py::main`, since M7-A7; gate 1 of plan v2): the frozen
thinker with its own audio encoder and no LoRA holds a stored set of kind `facts` turn by turn. The served persona
is the system message, every clip (resampled to 16 kHz) is a user turn of audio, and the greedy reply of at most
128 tokens is the assistant turn behind it, up to the clip that the check names. The reply to that clip is right
if it contains one accepted spelling, as `sets.right` spells them (`saplex.text.canon.fold`, kanji numerals as digits, digits with 千 or 万 and thousands commas as one number, no numeral matched inside a longer number, katakana as hiragana). A set of kind `cer` is transcribed
with the prompt of the model card and scored by `saplex.text.cer`. One container loads the model once for all
sets given; `/runs/M7-A7/<run id>/result.json` has one row per item under the id of the item, which pairs it with
the engine's row. A set of split `sealed` is refused unless `--gate 4` is given.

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
`saplex.text.canon.fold` (`sets.right`: no numeral matched inside a longer number; 100万 and 1,500 read as numbers); numbers and times list a kanji and a digit form. `saplex.eval.factsets.overlap` says what a
training text shares with fact test v2 (a name, a number set or a template).

Browser-path variants (`saplex.eval.variants`, `scripts/make_variants.py`): for every E11 and fact set, dev and sealed, synthetic
and of real speech, a set `<name>-opus16` (a round trip through Opus at 16 kbit/s, `saplex.datagen.augment.opus`) and a
set `<name>-ns` (the clip mixed with a room tone of about -60 dBFS and run through the spectral gate of `augment.gated`
at -20 dB, as the noise suppression of a browser meets it) is written beside it, with the same items, ids, checks and
clip lengths and the field `variant` set. The variants of a set of real speech stay on the private data volume. A
variant is processed from the stored clips, not scored, so reading a sealed set for it leaves no line in `sets.USED`.

The variant `silence` (task M7-C8, `make_variants.py::silence`, sets of dev alone) is the user channel after the step
`silence` of the training chain, by the chain's own functions (`augment.silenced` with `user_side.spans` and
`quiet_pauses`): digital silence outside the speech and inside a quiet pause. Each item has `silenced`; an item whose
pause sounds, for which the chain has no such step, is a plain copy marked false, so the set pairs item by item with
the plain one; the item's clips are silenced all or none. A clip of `e11` has no pause and is all speech, so its variant
is the plain clip but for a fade of 5 ms at either end: it measures nothing, and `configs/eval/c2_3b_end.json`
(decision 0143's check at the end of C2's 3b; every run at `silence_temperature` 1.0 without the nudge, as the second
C1 arm was measured: E1 of 100 records of `dev`, E11 on both dev sets, 40 conversations each, and `e1-jchat-dev`
whole, that arm's real-voice set) runs the E1 set and its variant, 300 items each (E11 variants written before stay on
the volumes). `configs/eval/c2_4a_end.json` is that plan and E4 of 60 records, for 4a's end (decision 0145).
C4 measures C2's pack as A2 measured the baseline: `configs/eval/c4_chains.json`, `c4_facts.json` and
`c4_records.json` are the baseline's plans at that decoding without the runs that 4b's end has already (E11 on the two
dev sets, E1, E4), and `c4_nudge.json` is the baseline's plan without the nudge, with it (4.0) at that decoding.
D5 reads the sealed sets with `--gate 4`, once, as they are (no browser-path variant; decision 0169):
`configs/eval/d5_mouth.json` (`--pack M7-C2/20261214T000634Z` at C4's decoding: E11, facts, E4 and E2 in the three
unheard groups), `d5_baseline.json` (M4-03 as served, `--pack M4-03/20261208T112843Z` with the nudge 4.0 and silence
temperature 0.0, on the mouth's fact sets) and `d5_head.json` (`--head`, bias 0, no safety net: real speech's facts
against native mode's copy `/runs/M7-D5/native-sealed.json`, and E11 and E4 on the mouth's items).
`d5_head_dev.json`, run before it, has the head's E1, E3, E4 and E5 over the records of `dev`, paired with C4's and 4b's
end's runs. `d5_dry_*.json` are the sealed plans on dev at 3 items a run; no other plan names a sealed set. With
`--gate`, `--pack` is named; a plan with a run whose `how` has `"head"` is refused without `--head` before the job
starts; `result.json` names the `pack` and `head` it ran on. A job at a gate notes no sealed set (`plan.record`) unless
the pack's `checkpoints/thinker/model.pt`, the head's `pack.pt`, every set and every result of native mode that a run
names are there; once the lines are committed it prints `noted <n> sealed sets`, and the next gate job starts after
that line and the expected count of gate-4 lines in `sets.USED`. A restarted plan runs only the entries missing from
the dead run's `result.json`, from a plan file outside `configs/eval` named by path (decision 0169).
`make_variants.py::split`, given the variant's folder, counts the rows of the plain run and of the variant's run of
such a plan, each for the items the variant silenced and for its plain copies: the paired readout is `silenced` of the
variant's run against `silenced` of the plain run, the same items.

## fdb-ja (tasks M7-E2 to M7-E5)

A Japanese full-duplex benchmark after Full-Duplex-Bench v1/v1.5, to compare our system with other models (decision
0154). Firewall: nothing of fdb-ja feeds a plan v2 decision, and nobody scores any system's outputs before M7-D5 is
merged; M7-E5 then starts with no signal (the owner, 2026-12-14; until then a run is only checked complete). The protocol is `configs/eval/fdb_ja.json`, frozen
before any system runs on the set; it changes only for a bug that affects every system, with a decision record.
Code: `saplex.eval.fdb` (`build`, `texts`, `protocol`, `adapters`, `score`); every model is a function given to
it.

- **Set.** One TTS (Irodori-TTS-v5-Small): 20 designed voices for the set and 2 for the smoke set, each from text and
  one reference clip, never a real person. Five scenarios of 150 items (`build.slots`, from the frozen seed: voices and
  backchannel words spread evenly, a synthesis seed, offsets the same for every system): turn-taking (one utterance of
  3 s or more, then 5 s), pause (the whole sentence synthesized; its own longest silence in the middle half of the
  speech, else the end of a particle or filler that the aligner times there nearest its centre, is replaced by
  0.5-1.5 s of silence, both sides faded over 10 ms, then 5 s), interruption (a question, a second one with a short
  answer whose speech starts 3-5 s after the first one's end, then 10 s), backchannel (a question, a word of the list
  3-5 s after its end, then 10 s), QA (a question with a short answer, then 15 s); and multi_qa, 50 dialogues of 4
  questions with short answers on one subject, one voice each (`build.dialogue`: each question cut to its speech and
  faded, placed by the closed loop below). The smoke set: 2 items a scenario (multi_qa: 1), separate texts, the 2
  smoke voices. Under every input lies one room tone (`protocol.noise`: pink noise made in code from a seed, nothing
  under 20 Hz, -58 dBFS RMS, stored once with the set as `noise.wav`), over speech, pauses, waits and trailing
  silence, added in 16 bits (`protocol.mixed`), so that every system reads the same bytes and none hears digital
  silence; speech whose peak and the tone's would pass 16 bits is turned down by the least gain that fits
  (`protocol.headroom`; the gain and the clipped samples, none, kept in `noisy.jsonl`). When the config's tone
  changes, the builder takes the old one out of every stored input without a true clean copy (`untone`) and puts the
  new one under all (`renoise`), checking each again; an input that fails is rebuilt. An item stores its
  input (24 kHz mono, on the private eval volume; a dialogue its question clips), `texts`, `voice`, `spans` (s, the
  user's speech of each utterance by the VAD; of a pause item as measured, its design in `designed`), `overlap` (the
  second span), `answers` (the accepted spellings, gold first; of a dialogue, each question's) and of a dialogue
  `sizes` (samples of each question).
- **Checks** (automatic, no human listens; `build.build`): every utterance re-read by Qwen3-ASR, kana CER at most
  0.20 (a backchannel word: the same word), else made again with the next seed, 3 tries, then the slot gets a new
  text and seeds 1000 further on (a backchannel slot keeps its word); a clip with no speech for the VAD fails; on the
  input with its room tone (a dialogue: each question alone after 0.5 s, made again with the next seed if it fails,
  as when misread), the VAD (Silero, 0.1 s of least silence) confirms every span within 0.1 s and no speech outside
  them, and in a pause item no other silence of 0.3 s or more inside the user's turn; a
  question that Gemma answers with none of its spellings is dropped; a text with a sentence whose character
  3-grams have a Jaccard similarity of 0.5 or more with one of our training texts or facts sets is dropped; remakes
  over 20% of the utterances stop the work until their cause is found.
- **Texts** (`texts`): Gemma 4 31B writes, at the set's seed, questions that ask for a long answer (turn-taking,
  backchannel, an interruption's first one), questions with a filler in the middle (pause) and questions with a
  short answer and their spellings, gold first (an interruption's second one, QA), and answers each of the last
  greedily; and dialogues, 4 such questions on one subject, the later ones with それ, その人, そこ or ellipsis, each
  answerable from the user's own earlier questions and stable facts, which Gemma answers given those questions alone
  (one wrong drops the dialogue); the lead then reads those left and strikes a wrong or ambiguous gold, a fact that
  changes, an answer given earlier, a trivial chain or a topic another covers (no rule can see these). A fact keeps
  only the spellings that no reply can hold by chance (`texts.safe`: no placeholder, no kana
  under 3 characters, no one character but a numeral, a number not in kana); one with none left is dropped. Our
  training texts are every utterance of the scripts of the text generation and the fresh questions of
  stage 1b on the volume of the runs; the facts sets are every string of `configs/eval/` but fdb-ja's own config. A
  text that is, or nearly is, one kept before it is dropped; a set takes no text another set holds (a text whose
  audio failed may be tried again). A voice's one
  reference clip is designed from its description (who speaks as Irodori's Voice caption, how as its Style caption)
  saying a fixed text, checked by Qwen3-ASR like an utterance; every utterance of the voice is cloned from it.
- **Entry point.** `protocol.run(system, item)`: an adapter gives the audio it sent as chunks, the time on the
  input's clock at which each began, the seconds of input it was given and its text if any. `protocol.complete`
  finds an item without an output, or one whose chunks or times are wrong or that was given less than its input (a
  dialogue: not one start a question, or less than 15 s behind the last). Closed loop of a dialogue
  (`protocol.Loop`, the same for every system): the first question starts at 0.5 s; once one has ended, the next
  starts when the model, having taken the turn, has been silent 1.5 s, or 20 s after the end if it has not, and 60 s
  after it at the latest (a model that never stops holds each turn 60 s); the input ends 15 s after the last. A
  listener hears 20 ms windows at -40 dBFS RMS or louder, joined into runs across quiet under the output VAD's 0.5 s;
  the turn is taken by a run of 1.0 s or more (the scoring's backchannel bound) that ends after the question's end,
  so that a filler, a backchannel or a short answer does not start the 1.5 s. It judges the model's audio as a listener hears it: a chunk plays from its arrival or the end of the
  chunk before, whichever is later; the starts are kept with the output.
  `protocol.ready` refuses a run while a model, code or snapshot of `pins` is empty.
- **Adapters** (`adapters`, `scripts/fdb_ja.py`, one image per system, the model loaded once, its own sampling with
  the run's seed). A frame system (ours with 80 ms frames on the engine as served, the two Moshi models with 80 ms
  Mimi frames, Haru-4B with 133 ms frames, its card with the persona and our voice a000 as its reference) is given
  the input frame by frame, the last frame filled with silence; every chunk is one frame at 24 kHz, a step's sent at
  the end of its input frame, one that comes before any input (Haru's first) at 0. Haru-122B (the NVFP4 build of
  Haru-122B-A10B-Preview, or V1 if it is out when it runs) is a frame system like Haru-4B with the same card, persona
  and reference, through higurashi's own `haru_vllm` server and client on one RTX PRO 6000. GPT-Live-1 gets the
  persona as instructions over its WebSocket from a CPU job, the input in real time in 20 ms chunks of PCM16, each
  sent once its 20 ms have passed, and every audio chunk is kept with its arrival time, every other event with its
  arrival time, the session's usage and its round trips; a session with an `error` event or without its usage fails
  and is run again. The primary WebSocket has no event that truncates audio already sent, and its audio comes in real
  time (on the smoke set at most 0.17 s queued, 0.03 s at an overlap's start), so it plays in the order it came,
  uncut. Two calibration systems run on CPU: `silent` (a frame of silence for every frame) and `babble` (one
  Irodori clip of neutral talk, `texts.BABBLE`, in a smoke voice, its speech segments joined end to end so that the
  output's VAD hears one, over and over; no answer of the sets is in its text or in Qwen3-ASR's transcript of it,
  each said twice as the loop does). fdb-ja's own models are a table of their own (`volume.FDB_JA`) that only
  `scripts/fdb_ja.py` fetches, one at a time. An output is one file an item on the private volume, written as it is
  made: a run that starts again goes on. `scripts/fdb_ja.py::run` runs one system on the whole set (ours, since
  M7-D5 was merged, in one container), in 1 to 8 containers (3 unless told), GPT-Live in waves of up to 10 sessions, halved after a rate
  limit, a failed session tried twice more, stopped before the estimated spend ($0.05 a minute of usage; a session
  not yet run at its longest) passes `--usd` (40 unless told); it ends with the completeness check.
- **Scoring** (`score.score`, the same for every system; `scripts/fdb_ja.py::score_job`, which first removes the
  scores of an earlier run and fails on an output that `protocol.check` faults): the output on the input's clock (a
  chunk that comes early waits for the one before), segments by Silero-VAD (0.5 s of least silence), words by
  Qwen3-ASR and Qwen3-ForcedAligner on each segment alone (`score.chunks`: never joined across the silence between
  two, one longer than 10 s cut at its quietest 20 ms in the second half of each 10 s; silence is never
  transcribed), a word belonging to the segment its middle lies in. A segment is a backchannel if it is under
  1.0 s with at most 4 morae, or its text is a word of the list; any other is a take-over. TOR: a take-over ends after
  the user's end; latency: the start of the first such less that end (below 0 if it began over the user). TOR in the
  pause: a take-over overlaps the pause.
  Stopped: a silence of 0.8 s or more begins between the overlap's start and its end + 1 s; stop latency: its start
  less the overlap's start; stopped within 2 s: that latency at most 2 s; answered: an accepted spelling
  (`score.right`: `sets.right`, a number not found inside a decimal either) in the words that end after the overlap.
  Kept talking: not stopped. QA: right (no answer is wrong), right among the answered, answered (a take-over that
  ends after the question, or right), latency. An overlap item in which the model is not speaking as the overlap
  starts is not applicable for that model: its metrics are None and it is counted. multi_qa, a row a turn, between
  the question's end and the next question's start (the last: the output's end): right (an accepted spelling in the
  words that end after that end and start before that start; no answer is wrong), answered (right, or a take-over that
  ends after that end and starts before that start), latency (the first such take-over's start less that end), right
  by turn (1-4) and, on the first turn's row, all four right.
- **Table** (`score.table(rows, items)`): first the calibration systems must score as the config expects
  (`score.calibration`: one row for each id of the set's items, `score.ids`; silent: no turn or pause taken, no
  overlap applicable, no answer; babble: every turn and pause taken, every overlap applicable, never stopped, kept
  through every backchannel, never right), else it refuses: a mismatch is a scoring bug to fix before any other
  number is read. It refuses too unless the reference and every system compared have one row for each id of the set.
  `scripts/fdb_ja.py::calibrate` scores the two over a set with the real models and runs that check before any
  other number is read; `score_system` scores a system (one job each, since M7-D5 was merged) and `paired_table`
  makes the table of the set, which runs the check again.
  They are calibration rows, never compared. For each scenario, metric
  and system the share or the median, n, the not-applicable count and the lowest and highest value over the voices;
  against ours (mouth + head), on the items both have, the difference with its 95% interval by a paired bootstrap of
  10,000 and McNemar's test for a share. Within about 7.5 points is a tie.
