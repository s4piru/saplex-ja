# M7-D1 The head beside the mouth: a delegated turn, end to end

Engine as served (pack `M4-03/20261208T112843Z`, `profile_ja_live.yaml`) with its head, one H200, job
`scripts/delegate.py`, real-time pace, whole clips of the dev sets `e11-dev-voices` and `facts-dev-voices`. The
mouth is not trained to delegate: the job delegates each turn 0.4 s behind its last loud frame. What the mouth
says behind a script is not judged. No human listened.

## A delegated turn (run `M7-B10/20261209T195120Z`, the code of M7-B10; s from the turn's last loud frame; 4 turns a row; prefill / none)

| turn | first script token, s | CONFIRMED, s: median (range) | tokens | mouth step p50 / p90 / p99 (max), ms | steps >= 80 ms |
|---|---|---|---|---|---|
| 2.6 to 3.2 s | 0.71 / 0.71 | 3.27 (3.11 to 5.51) / 3.91 | 18 to 40 | 49.7 / 51.5 / 52.8 (54.7) | 0 of 624 |
| 7.0 to 10.7 s | 0.71 / 0.71 to 1.11 | 4.55 (2.71 to 5.59) / 5.11 | 15 to 40 | 50.4 / 53.5 / 60.9 (66.7) | 0 of 934 |
| 14.5 to 16.4 s | 0.71 to 0.79 / 0.71 to 1.19 | 4.31 (3.43 to 5.59) / 4.63 | 22 to 40 | 49.8 / 51.0 / 52.0 (52.8) | 0 of 1,247 |
| 31.5, 31.5, 20, 31.5 s: the head's cache full | 0.71 | 3.75 (2.79 to 3.75) | 17 to 25 | 50.3 / 51.8 / 53.4 (54.9) | 0 of 1,905 |
| a fact of the turn before (8 items) | 0.71 | 2.63 (1.67 to 3.35) | 8 to 22 | 49.2 / 51.9 / 54.3 (57.1) | 0 of 1,936 |
| a fact 2 to 4 turns back (4 items) | 0.71 | 2.87 (1.99 to 3.03) | 11 to 19 | 48.7 / 49.6 / 51.9 (53.1) | 0 of 1,794 |
| all, both ways | | 3.35 (1.67 to 7.35) | | 49.8 / 52.2 / 54.4 (66.7); done p99 55.0 (67.3) | 0 of 11,245 |
| this run: the mouth alone / head off / head never asked | | | | 50.0 / 53.4 / 59.4 (63.2), 48.8 / 52.7 / 55.4 (64.8), 51.0 / 53.0 / 54.7 (58.8) | 0 of 2,250 each |
| M7-A6: the mouth alone / with slices | | | | 49.5 / 51.4 / 52.8 and 48.9 / 50.4 / 52.7 | 1 and 0 of 2,250 |

- **CONFIRMED comes 0.56 s + 0.136 s a token behind the turn** (fit over the 40 scripts): 1.8 s for 9 tokens,
  3.3 s for 20, 6.0 s for 40; none within the plan's 0.3 to 1.5 s. The run before the last fixes, on a faster
  container, gave 0.7 s + 0.12 s (`M7-D1/20261209T162705Z`). SCRIPT is fed at 0.64 s (the turn has ended), the
  first token at 0.71 s, then a position every 1.5 to 1.7 frames: the 30 ms behind a step hold two token steps
  of the head or one position, not one of each (budgets 15.6 + 21.5 ms).
- **Prefill** gives the first token 0.40 s earlier on 4 of the 8 turns over 7 s, nothing to a shorter one. Its
  cost: a window's features are scaled on that window alone, not on the turn. The ids are the same with and
  without on 9 of 12 turns; in the row of 7 to 11 s turn 2 (6.96 s, shorter than a window) differs from its
  first token, and turns 3 and 4 behind it from tokens 18 and 12 (in the run before the fixes none did; why turn 2
  does was not looked at, and the run does not say); hearing the whole turn at once was not compared.
- **History**: the fact is in the script for 8 of 8 items a turn back and 4 of 4 items 2 to 4 turns back. The
  cache holds about 12 turns of 5 s with scripts of 20 tokens, 5 of 15 s, 3 of 32 s; then all but the persona
  (298 of 2,048 slots) is forgotten at once.
- **Steps of 80 ms or more, all runs**: none of 20,245 in the table's run; before it, with scripts 1 of 13,774 (80.1 ms, run `165915Z`); a head that is never
  asked 3 of 6,750 (to 100.7 ms, all in run `174707Z`); the mouth alone 1 of 4,500 (96.6 ms, the same run) and 1
  of 2,250 in M7-A6. They come with the container: none is shown to be the head's.
- **The mouth's outputs** (the table's run; the 3 x 60 s conversations of M7-A5: fed, kinds, sampled, codes,
  words, PCM): the mouth alone, before the head is built, leaves what M7-A5 stored; without the head
  (`start(head=False)`), with a head that hears, writes and is never asked, and without the head behind the
  full cache it leaves the same. Every row of the table starts and ends its conversations through `Head.clear`.
  Runs before the last fix of the mask (`162705Z`, `165915Z`) did not: other tokens from frame 122 on.
- **Slices**, ms at `open` p50 / budget / most in a conversation: `mel` (features of a window, on the host) 5.7 /
  11.2 / 8.5; `hear` (a window of the ear) 13.2 / 19.3 / 19.3; `read` (12 layers) 12.8 / 19.8 / 22.3; `step` (a
  token of the script) 11.3 / 15.6 / 16.0; `feed` (a position in the mouth's cache) 16.0 / 21.5 / 19.9.
- **Memory**: 84.3 GB allocated at open (the mouth alone 82.3; 1.8 GB are the merged projections), peak 111.2 GB
  reserved behind the full cache, 38.1 of 150.1 GB free; `open` takes 273 to 325 s (the mouth alone 150 s). A
  position leaves the keys and values of the mouth's own graph at cosine 0.97 to 0.99, least over the layers
  (the mouth's graph against its own tree: 0.93 to 0.97; bfloat16).

## M7-A6's open points, and what D2 and D3 need

- Closed: the relay gives the head its time (`Engine.rest`); a turn is heard while spoken, in whole windows; the
  cache holds the conversation; a turn is capped at 32 s (a longer one gets no script); `mel` is timed on a window.
- Left: on a 54 ms container (run `155042Z`) a frame leaves 25 ms, about the budget of a position: the merged
  position was not measured there; why a position takes 16 ms and a token of the head 11 ms; any frame above
  -42 dBFS is speech to the rule (a click throws a script away); the relay's hook was tested locally, not deployed.
- **Frame layout (D3).** The mouth's stream is as today. Delegate is its content token 151657 (`<tool_call>`),
  sampled where the turn may end and fed back as any content token; the talker must get PAD for it (D3 adds it
  to `c1` of `data/talker_canon_ja.json`). A script is positions of text between two frames, at most one in a
  gap: `embed_tokens(id)` alone, no user frame, no label, no talker step, the LoRA on. 151665 (`<tool_response>`)
  in the first gap where the turn has ended (8 quiet frames) and is delegated; the tokens, about two gaps in
  three; 151666 (`</tool_response>`) behind the last. At most 40 tokens. While it waits the mouth fills.
- **Latencies to imitate (D2).** The first bullet's fit, 0.12 to 0.14 s a token by the container (medians 3.2
  to 3.8 s), never later than 8 s (`LATE`). Also: a script cut by the user (no CONFIRMED; the next starts with a
  new 151665), no script (head failed, turn over 32 s), a delegate while the user speaks. Shorter waits: shorter
  scripts, reading from the first tokens, a second GPU.

Cost at list price: 8 runs, $13.86 (three pilots and the slow container, the first table's run, four for the
outputs); the table's run, under M7-B10, $3.45.

## A stopped script in the history (run `M7-D1/20261210T052200Z`, `scripts/delegate.py::stopped`, $4.02 billed)

The engine as served with its head, real-time pace: all 29 items of `facts-dev-voices` (25) and
`facts-common-voice-dev` (4) with a pause of 0.64 s or more inside a turn, and 16 without; the checked turn is
delegated 0.4 s behind its end. Before: the user who goes on opens a new turn, the stopped script stays as the turn
before. After: the turn goes on, the next script is of both parts. No human listened.

| the checked turn's script | before | after |
|---|---|---|
| 29 with a pause: 3 tokens or fewer / with the checked fact | 0 / 27 | 0 / 27 |
| tokens; first token and CONFIRMED behind the turn, s (medians) | 9; 0.71, 1.83 | 14; 0.71, 2.39 |
| s a token (CONFIRMED less first token) | 0.124 | 0.121 |
| 16 without a pause: 3 tokens or fewer | 3 | 3 |

- The same script both ways: 16 of 16 without a pause, 2 of 29 with one (16 and 17 quiet frames: a whole first script).
- **No fragment comes from the stopped script on the served head** (0 of 27); hearing both parts as one turn changes
  no fact, and the script answers the statement too: 5 tokens and 0.56 s more at the median.
- **The scripts of 3 tokens or fewer are the head's own**: the numeral alone, with the fact, to 3 of 4 questions about
  a number in real-speech items without a pause (M7-D3's 七, 百), the same both ways.
- **M7-D2's fragments stand behind a script that its builder cut to 1 to 4 tokens**: in its plans 0 of 3,331 scripts
  with no stopped one before have 3 tokens or fewer, 429 of 3,028 right behind one. Its pace (`WRITES`, 1.6 frames a
  token) is of a script that is fed; before the turn has ended a frame holds two token steps: about 2 tokens behind
  8 quiet frames, 6 behind 10, 10 behind 12 (from the budgets above, not measured).
