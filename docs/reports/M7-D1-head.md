# M7-D1 The head beside the mouth: a delegated turn, end to end

Engine as served (pack `M4-03/20261208T112843Z`, `profile_ja_live.yaml`) with its head, one H200, job
`scripts/delegate.py`, real-time pace, whole clips of the dev sets `e11-dev-voices` and `facts-dev-voices`. The
mouth is not trained to delegate: the job delegates each turn 0.4 s behind its last loud frame. What the mouth
says behind a script is not judged. No human listened.

## A delegated turn (run `M7-D1/20261209T162705Z`; s from the turn's last loud frame; 4 turns a row; prefill / none)

| turn | first script token, s | CONFIRMED, s: median (range) | tokens | mouth step p50 / p90 / p99 (max), ms | steps >= 80 ms |
|---|---|---|---|---|---|
| 2.6 to 3.2 s | 0.71 / 0.71 | 3.15 (2.87 to 5.67) / 3.23 | 18 to 40 | 49.5 / 50.4 / 52.8 (54.4) | 0 of 624 |
| 7.0 to 10.7 s | 0.71 / 0.71 to 1.11 | 3.47 (1.83 to 5.51) / 3.63 | 9 to 40 | 49.5 / 50.9 / 52.7 (55.7) | 0 of 934 |
| 14.5 to 16.4 s | 0.71 / 0.71 to 1.11 | 4.15 (3.43 to 5.59) / 4.19 | 22 to 40 | 49.4 / 50.0 / 50.6 (54.0) | 0 of 1,247 |
| 31.5, 31.5, 20, 31.5 s: the head's cache full | 0.71 | 3.47 (2.79 to 3.83) | 17 to 25 | 49.8 / 52.4 / 54.5 (57.1) | 0 of 1,905 |
| a fact of the turn before (8 items) | 0.71 | 2.47 (1.67 to 3.35) | 8 to 22 | 49.5 / 50.1 / 51.6 (52.6) | 0 of 1,936 |
| a fact 2 to 4 turns back (4 items) | 0.71 | 2.59 (1.83 to 3.03) | 9 to 19 | 49.4 / 50.0 / 51.1 (52.6) | 0 of 1,794 |
| all, both ways | | 3.19 (1.67 to 5.91) | | 49.4 / 50.4 / 53.1 (61.1); done p99 53.8 (62.2) | 0 of 11,245 |
| M7-A6: the mouth alone / with slices | | | | 49.5 / 51.4 / 52.8 and 48.9 / 50.4 / 52.7 | 1 and 0 of 2,250 |

- **CONFIRMED comes 0.7 s + 0.12 s a token behind the turn** (fit over the 40 scripts): 1.8 s for 9 tokens, 3.1 s
  for 20, 5.6 s for 40; none within the plan's 0.3 to 1.5 s (that is 6 tokens). SCRIPT is fed at 0.64 s (the turn
  has ended), the first token at 0.71 s, then a position every 1.5 frames: the 30 ms behind a step hold two
  token steps of the head or one position, not one of each (budgets 16.3 + 22.2 ms).
- **Prefill** gives 0.40 s to a turn that has a whole 8 s window left to hear, nothing to a shorter one. Its
  cost: a window's features are scaled on that window alone, not on the turn. The ids are the same with and
  without (12 of 12: both hear in windows); hearing the whole turn at once was not compared.
- **History**: the fact is in the script for 8 of 8 items a turn back and 4 of 4 items 2 to 4 turns back. The
  cache holds about 12 turns of 5 s with scripts of 20 tokens, 5 of 15 s, 3 of 32 s; then all but the persona
  (298 of 2,048 slots) is forgotten at once.
- **Steps of 80 ms or more, all runs**: with scripts 1 of 13,774 (80.1 ms, run `165915Z`); a head that is never
  asked 3 of 6,750 (to 100.7 ms, all in run `174707Z`); the mouth alone 1 of 4,500 (96.6 ms, the same run) and 1
  of 2,250 in M7-A6. They come with the container: none is shown to be the head's.
- **The mouth's outputs** (run `174707Z`; the 3 x 60 s conversations of M7-A5: fed, kinds, sampled, codes, words,
  PCM): the mouth alone, before the head is built, leaves what M7-A5 stored; conversations without the head
  (`start(head=False)`) and with a head that hears, writes and is never asked leave what the mouth alone leaves.
  Before the last fix they did not: one tensor more on the device before the thinker is compiled (the mask's
  delegate row), and the mouth sampled other tokens from frame 122 on (runs `162705Z`, `165915Z`; main and this
  branch without a head: the stored ones, `172308Z`, `173558Z`). The table is from before that fix; its times do
  not depend on it (run `174707Z`: 3 s turns, CONFIRMED at 3.5 s).

## Slices (ms; run `162705Z`: at `open` on noise, then in the conversations) and memory

| kind | what | at open p50 (p99) | budget | in conversations p50 (max) |
|---|---|---|---|---|
| `mel` | features of one window, 24 -> 16 kHz, on the host | 5.7 (8.3) | 10.4 | 2.7 to 5.3 (9.3) |
| `hear` | one window of the ear, 8 s or less | 15.3 (16.2) | 20.3 | 15.5 to 16.6 (17.7) |
| `read` | 12 layers over a window or the rest of the turn | 15.0 (16.2) | 20.3 | 15.4 to 15.9 (23.7) |
| `step` | one token of the script | 11.3 (13.0) | 16.3 | 11.4 to 11.5 (13.2) |
| `feed` | one position of text in the mouth's cache | 16.1 (17.7) | 22.2 | 16.5 (19.9) |

84.3 GB allocated at open (the mouth alone 82.3; 1.8 GB are the merged projections), peak 106.8 GB allocated and
111.2 GB reserved behind the full cache, 38.1 of 150.1 GB free; `open` takes 279 to 325 s (the mouth alone 150 s).
A position leaves the keys and values of the mouth's own graph at cosine 0.97 to 0.99, least over the layers (the
mouth's graph against its own tree: 0.93 to 0.97; bfloat16). The earlier runs and what they changed:
`docs/logs/M7-D1.md`.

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
- **Latencies to imitate (D2).** First token 0.7 s behind the turn, CONFIRMED at 0.7 + 0.12 x tokens s (median
  3.2 s), never later than 8 s (`LATE`). Also: a script cut by the user speaking again (no CONFIRMED; the next
  starts with a new 151665), a turn with no script (head failed, turn over 32 s), a delegate while the user
  speaks. Shorter waits: shorter scripts (the head's prompt), reading from the first tokens, or a second GPU.

Cost at list price: 8 runs, $13.86 (three pilots and the slow container, the table's run, four runs for the
mouth's outputs).
