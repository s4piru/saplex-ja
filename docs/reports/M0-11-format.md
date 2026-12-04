# M0-11 Format diagnosis on the released model

Status: both steps are measured. Step 1 (the tabulations) ran on six sessions without a GPU on 2026-12-03 and again
on 2026-12-04; step 2 (the round trip) ran on an L4 on 2026-12-04. Nobody listened to the audio: every statement
about sound below comes from the level of `agent.wav` or from the forced aligner.

| Convention | Where it is stated | Measured on the six sessions | Verdict |
|---|---|---|---|
| A pause is declared after a word piece | spec 02, "One turn" | 510 of 512 pauses follow a word piece; 2 follow another pause; none follows an SE | confirmed |
| A gap of at most 13 frames is one `pause_(G-1)` | spec 02, "One turn" | 505 of 507 gaps inside a turn are one pause; 2 are two pauses in a row (8 and 2 frames) | confirmed |
| A gap above 13 frames inside an utterance: `SS ... SE` or chained pauses (`long_gap`) | spec 02, "One turn" ([Inferred]) | no event: the longest of 507 gaps has 11 frames. The 3 silences above 13 frames that the agent ended by itself are `SS ... SE`, each after the end of a sentence | undetermined; the default stays `"ss_se"` (decision 0022) |
| The first word piece follows the SE after one forced EPAD (2 frames) | spec 02, "State machine" | 2 frames in 39 of 39 turns | confirmed |
| An SS follows the last word piece directly | spec 02, "One turn" | 33 of 33 SS after frame 0 follow a word piece, none follows a pause | confirmed |
| A group starts where a word starts, never inside one | spec 02, "Group planning" | 0 of 63 pieces inside a word head a group; 415 of 529 later word starts do | confirmed |
| Punctuation never starts a group | spec 02, "Group planning" | 92 of 93 marks head a group, after a gap of 1 to 11 frames | contradicted for the authors' English stream; our format keeps its rule (decision 0023) |
| A token is placed 3 frames before its sound | spec 02, "Where the text lead is applied" | from the seventh word of a turn on: median 3, mean 3.40, 220 of 300 heads within one frame of 3. First piece of a turn: 4 to 8 frames, median 6, by the level and by the aligner | confirmed inside a turn to within one frame; contradicted at the start of a turn. Our lead stays 3 (decision 0023) |
| Frames from the user's end to the SE (`se_offset`) | spec 03: median 2 (0 to 6) after a clear ending, median 6 (3 to 12) after a trailing one | 24 turns after the user stopped, in our six replays: 8 to 11 frames, median 10. In the authors' own recordings of the same conversations the agent's first word ends a median 7.5 frames earlier at the same 12 places | contradicted in the replays of M0-10; undetermined for the released model in general; our starting values stay (decision 0023) |
| Our builder puts the group heads where the model put them (within 1 frame) | the task; design-plan P0-5 expects about 90% | 225 of 546 heads (41.2%; 28.7% to 54.8% by session) | not reached, and no convention reaches it: "Why the heads differ" |

## Purpose

Spec 02 describes the stream of the authors' model from their paper and their engine, and several of its
conventions are inferred, because the code that built their training streams is not published. This task reads
the conventions off streams that the released model itself produced: where it declares pauses, how it encodes a
long silence, how long it waits before and after an SE, and how far a token lies before its sound. It then builds
every turn again with `saplex.stream.build_agent_turn` from the tokens and a forced alignment of the agent's
audio, and compares where the groups start.

## Environment

- Provider: Modal, client 1.7.0, the owner's one workspace, environment `main`. App `saplex-format-diag`, tag
  `task=M0-11`. `modal run` only: no deployment, no web endpoint. No secret is attached to any function.
- Image: `debian_slim` with Python 3.12, `qwen-asr==0.0.6` and `torch==2.8.0` (the extra `align` of
  `pyproject.toml`; qwen-asr brings transformers 4.57.6), `HF_HOME=/models/huggingface`, `HF_HUB_OFFLINE=1`, the
  packages `saplex` and `replay`, and `locks/models.json`. The layer with the packages was built once, in 61 s.
- `tabulate_job`: 1 core, 2 GiB, the volume `saplex-runs` read-only, `retries=0`, timeout 10 minutes.
- `roundtrip_job`: 4 cores, 16 GiB, the volume `saplex-models` read-only and `saplex-runs`, `retries=0`,
  `single_use_containers=True`, timeout 10 minutes, no region, preemptible. The entry point adds the GPU: one L4
  by default. List price (`locks/prices.json`): $1.0572 an hour with the L4, $0.3172 an hour without a GPU.
- For both jobs the request of cores and memory is also the limit (`cpu=(n, n)`, `memory=(m, m)`). Modal bills the
  larger of request and use, and a plain number leaves the limit at 16 cores above the request and the memory
  without one. The limits were added after the six checks below, which ran with those defaults; the three runs of
  2026-12-04 ran under the limits.
- Why an L4: it is the cheapest GPU of the price list ($0.74 an hour; the A10 costs $0.99) and has 24 GB for an
  aligner of 1.84 GB of weights. The check on the CPU below shows that no GPU is needed for the speed (9 s for a
  session of 46 s with a request of 4 cores and Modal's default limit, so up to 20 could be used). The L4 is
  planned because the task asks for a GPU and the examples of qwen-asr load the aligner in bf16 on one; float32 on
  the CPU may round a word to another frame. `--sessions 6 --gpu ""` runs the full round trip without a GPU, for
  about $0.006: the 72 to 75 s estimated from those checks at the price of the request. A round trip on the CPU
  under the limit of 4 cores has not been timed.
- Models: `Qwen/Qwen3-ForcedAligner-0.6B`, and the tokenizer of `Qwen/Qwen3-Omni-30B-A3B-Instruct` to spell the
  word pieces. The job hashes the files it reads against `locks/models.json` before it loads them (the aligner,
  and of the thinker everything but its weights): 2.6 to 7.2 s.
- Code: this branch at `8f08d6f` for checks 5 and 6 of 2026-12-03 (checks 1 to 4 ran the working copy before that
  commit; the rows of 1 and 3 say what it still did differently) and at `20f2517` for the three runs of
  2026-12-04. The authors' repository at `a83ed751d316e8d94302dd6e8b4362f341399e91` for the cards of the
  recordings (`third_party/awaken/assets/demos/*.card.json`).

## Sessions

The six sessions that the full run of M0-10 left on the volume `saplex-runs` under `M0-10/20261203T162915Z/`:
`start<k>/offline` and `start<k>/server` for k = 0, 1, 2. Start k heard the k-th demo recording of the authors in
the order of the file names. The offline session reads the recording through the authors' offline entry point; the
server session streams the same recording through their server at real-time pace. The model, the decode settings
and the voice are the authors' defaults; M0-10 changed nothing.

| Session | Frames | Seconds | Seed of the thinker | How it ended |
|---|---|---|---|---|
| start0/offline | 570 | 45.6 | 1618414649 | end of the input |
| start0/server | 568 | 45.4 | 949707000 | stopped by the client |
| start1/offline | 551 | 44.1 | 1618414649 | end of the input |
| start1/server | 550 | 44.0 | 2602360052 | stopped by the client |
| start2/offline | 594 | 47.5 | 1618414649 | end of the input |
| start2/server | 592 | 47.4 | 3514247387 | stopped by the client |

Together 3,425 frames (274 s), 39 turns, 724 word pieces and 512 declared pauses. The two sessions of one start
hear the same user at the same frames, so they are two samples of the model's choices and one sample of the user's
timing. The three offline sessions share one seed.

The recordings have no stated license apart from the repository. Audio and codes stay on the volume. The JSON and
text files of the sessions were read in a folder outside the repository; this report holds counts only.

## Method

A session leaves `stream.json` with, per frame, the token fed back (`fed`), the token sampled (`sampled`) and the
kind of the frame (`kinds`): `content` for a word piece, `pause`, `ss`, `se`, `pad`, and `pend` for a forced
frame. A word piece is any token that is not a control token, so a comma or a full stop counts. `(label, fed)` of
spec 02 is `label[t] = IGNORE` on frame 0 and on forced frames, else `sampled[t]`. A turn is an SE with the word
pieces up to the next SS.

Step 1, `saplex.cloud.format_diag.tabulate`, per session:

- `replay`: whether `saplex.stream.replay` accepts the stream. A session that was stopped inside a pause ends
  inside a forced run; that is reported as "cut in a pause" and is no violation. "Authors' check" is the count of
  violations that their own engine wrote to `meta.json`.
- The size of every pause, and the last decision before every pause and before every SS after frame 0. Forced
  frames are no decisions, so the decision before a pause is a word piece, another pause (the model chained two)
  or an SE.
- Gaps: for two successive word pieces of one turn that are not on successive frames, the frames between them.
- Silences between an SS and the next SE, with the count of the user's words that touch the interval. A silence
  without a word of the user is one that the agent ended by itself. Whether the text after it continues a sentence
  was read by hand from `transcript.txt` (offline) and `client.json` (server).
- Frames from an SE to the first word piece of its turn.
- Frames from the user's end to the SE: the frame of the SE minus the last frame of the last word that the user
  ended before it. The words come from the cards of the recordings (`words.user`, in frames of 80 ms). `none`
  where the user ended no word since the SE before.
- Frames from the first word piece of a turn to the first sounding frame of `agent.wav` after the SE. `none` if
  the turn before still sounds on the frame of the SE, or nothing sounds after it.

When a frame sounds: `agent.wav` holds agent frame j at the samples from j x 1,920 (the authors' `session.py`), on
the clock of the stream; a listener hears each frame one tick later. The level of a frame is the RMS of its 1,920
samples in dBFS, and a frame sounds above -60 dBFS. The threshold lies in the valley of the level table below:
1,527 of 3,443 frames lie between -80 and -70 dBFS (the talker's silence, near -73), 77 between -70 and -60, 50
between -60 and -50, and speech lies mostly between -40 and -10. The brief of the task proposed another criterion,
the eight codes that the authors' engine calls silence; it does not work, because only 36 frames of the six
sessions carry exactly those codes, against 1,604 at or below -60 dBFS.

Step 2, `saplex.cloud.format_diag.align`, per session:

1. Every turn with a word is aligned by itself, on the audio from its SE to the SE of the next turn, with the
   text of its word pieces. The aligner reads English as words split at spaces, cleaned to letters, digits and
   apostrophes; the job fails if it returns other words than it was given. One alignment over a whole session was
   tried first and placed the first word of a turn 37 frames early, at the end of the turn before.
2. `wanted` gives every token the frame it wants: `round(onset / 0.08) - 3`, where the onset of a token lies as
   far into the time of its word as its first character lies in the word. A mark after a word sounds at its end.
   The token with the first character of a word is a tier-1 candidate, and a silence precedes it if 0.6 s or more
   lie between the two words.
3. `build_agent_turn(tokens, real, cand, sil_before, spec)` with its defaults (`long_gap = "ss_se"`) builds the
   turn. The SE is free: the built turn is not held to the SE of the stream.
4. A group head is a token that follows an EPAD. Counted: the heads of the stream ("observed"), those on the first
   token of a word, those on a token without a letter or digit ("on punctuation"), the heads of the built turns,
   the tokens that head a group in both, and for these the built frame minus the observed frame. "Within 1 frame"
   is the share of the observed heads that are also built heads at most one frame away.
5. For the observed heads on a word start, the frames from the token to the start of its word in the audio, apart
   for the first token of a turn and for the others. This is the lead as the aligner sees it.

"Start off the grid" counts the words whose start is no multiple of 80 ms. The aligner works on a grid of 80 ms
and rewrites times that ran backwards, so the count is a lower bound of the times it rewrote: it copies a
neighbour's time for a run of one or two such times, which stays on the grid, and only interpolates longer runs;
ends are not counted. In run 3 of the checks below, 6 of 96 words have no duration and none has a start off the
grid.

## Commands

```
git submodule update --init third_party/awaken          # once: the cards of the recordings
modal run scripts/format_diag.py::tabulate              # step 1, no GPU
modal run scripts/format_diag.py::roundtrip             # step 2, smoke run: one session on the L4
modal run scripts/format_diag.py::roundtrip --sessions 6    # step 2, full run: the six sessions on the L4
```

| Command | Expected time in the job | Expected list price | At most (timeout of 10 minutes) | Success |
|---|---|---|---|---|
| `tabulate` | under 10 s | under $0.001 | $0.011 | prints the tables of step 1, the first of them with six lines |
| `roundtrip` (smoke) | 30 to 60 s | $0.01 to $0.02 | $0.18 | prints `run <id>: 1.06 USD an hour at list price, at most 0.18 USD`, a line `Run ... on <name of the GPU>`, a table with the line `start0/offline`, and a last line with the time and price of six sessions |
| `roundtrip --sessions 6` | 1 to 2 minutes | $0.02 to $0.04 | $0.18 | the same with six lines in every table and no last line |

"At most" is the list price of the request over the timeout; the request is the limit, so a job cannot use more.
It counts the timeout of the function and not the start of the container before it (the pull of the image and the
boot), which is billed too. `--sessions` takes 1 to 6.

The expected times were written before the L4 had run, from the check on the CPU (27 to 30 s in the job for one
session, 72 to 75 s estimated for six), which could use up to 20 cores. "Runs of 2026-12-04" has what the runs
took: about half of the lower figure. The smoke run takes the same path as the full run with one session in the
place of six. `roundtrip` writes `/runs/M0-11/<run id>/attempt` before it loads anything and
`/runs/M0-11/<run id>/result.json` at its end (the counts, and the time of every word); a run id is attempted
once. A job checks its deadline, `--minutes` after the command started (10 by default), before the load and
before every session. `modal run scripts/format_diag.py::roundtrip --gpu ""` is the smoke run on the CPU.

## Checks without a GPU (2026-12-03)

Six function runs, none with a GPU, each with a timeout of 10 minutes. About $0.01 at list price together. That is
the price of the requests and a lower bound: the checks ran before the limits, and Modal bills the larger of
request and use. With the 20 cores they could use, the three round trips (85.6 s in the job) would be $0.026 in
the place of $0.008.

| # | Started (UTC) | Command | Result | Wall time |
|---|---|---|---|---|
| 1 | 18:12:28 | `tabulate` | built the image (61 s). All six streams read; no turn had a measurable "first sounding frame" with the codes of silence as the criterion, which showed that the criterion is wrong | 80 s |
| 2 | 18:14:52 | `tabulate` | the tables of step 1 with the level as the criterion | 8.5 s |
| 3 | 18:15:29 | `roundtrip --gpu ""` | run `20261203T181531Z`: hashes 4.1 s, load 16.4 s, aligner 7.8 s for 45.8 s of audio, 28.4 s in the job. One alignment for the session: a first word 37 frames early | 45.9 s |
| 4 | 18:19:20 | `roundtrip --gpu ""` | run `20261203T181923Z`: one alignment per turn, 30.4 s in the job, aligner 8.9 s. No word far from its token at a turn start | 43.4 s |
| 5 | 18:22:02 | `roundtrip --gpu ""` | run `20261203T182204Z`: the code of `8f08d6f`, 26.8 s in the job, aligner 9.1 s | 37.7 s |
| 6 | 18:23:36 | `tabulate` | from `8f08d6f`: the tables below, equal to those of run 2 | 7.5 s |

What run 5 printed for `start0/offline`, on the CPU in float32. It is a check of the code path and of one session,
not the result of step 2: 96 words, no word with a start off the 80 ms grid, 8 turns, all built; 91 observed
heads, 70 of them on a word start and 21 on punctuation; 66 built heads; 53 tokens head a group in both, and 31
of the 91 observed heads (34.1%) are built within one frame. Built minus observed frame: -1: 2, 0: 9, 1: 20,
2: 8, 3: 8, 4: 4, 5: 1, 15: 1. First token of a turn to the start of its word: 5: 2, 6: 3, 7: 2, 8: 1. Other heads
on a word start: -3: 1, 2: 3, 3: 12, 4: 24, 5: 9, 6: 7, 7: 2, 8: 1, 10: 2, 18: 1.

## Runs of 2026-12-04

Three runs from `20f2517`, in the workspace of the owner, each with exit status 0. Afterwards no app of the task
was running.

| Started (UTC) | Command | Run | Hashes | Load | In the job | List price | Wall time |
|---|---|---|---|---|---|---|---|
| 02:09:51 | `roundtrip` (smoke) | `20261204T020953Z`, NVIDIA L4 | 2.6 s | 11.4 s | 16.1 s | $0.005 | 26 s |
| 02:10:21 | `roundtrip --sessions 6` | `20261204T021023Z`, NVIDIA L4 | 7.2 s | 17.2 s | 30.9 s | $0.009 | 43 s |
| after it | `tabulate` | no GPU | | | | under $0.001 | |

- The smoke run built its one session (`start0/offline`) with the counts that the full run has for it, and ended
  with `A run with 6 sessions takes about 26 s: $0.008.` The full run took 30.9 s and $0.009: 19% longer than the
  estimate and a tenth of a cent more. The estimate keeps what a run spends outside the aligner and multiplies the
  aligner's seconds; both parts were off, in opposite directions. The hashes and the load took 24.4 s where the
  smoke run had 14.0 s (the same files; the two containers differ), and the aligner took 5.1 s for the six
  sessions where the estimate had 12.3 s, because the first session of a container carries the warm-up (2.1 and
  2.9 s) and the others take 0.3 to 0.6 s for about 46 s of audio.
- Both runs stayed under what "Commands" expected (30 to 60 s and 1 to 2 minutes): the L4 aligns a session in
  under 3 s where the checks on the CPU (a request of 4 cores, up to 20 usable) took 7.8 to 9.1 s.
- The L4 in bf16 and the CPU in float32 (run 5 of the checks) give the same counts for `start0/offline` in every
  table of step 2. The aligner is still not repeatable to the frame: between the smoke run and the full run, both
  on an L4, the border between two of the 96 words of that session moved by one frame (80 ms).
- `tabulate` printed the tables of run 6 again, character for character. It was the first run of `tabulate_job`
  under the limit of 1 core and 2 GiB.

## Step 1: the tabulations

From run 6, and again from the run of 2026-12-04. All six streams are legal for `replay` and for the authors' own
check.

| Session | Frames | Turns | Word pieces | Pauses | Forced frames | `replay` | Authors' check |
| --- | --- | --- | --- | --- | --- | --- | --- |
| start0/offline | 570 | 8 | 127 | 84 | 132 | legal | 0 |
| start0/server | 568 | 9 | 116 | 86 | 119 | legal, cut in a pause | 0 |
| start1/offline | 551 | 5 | 123 | 91 | 102 | legal | 0 |
| start1/server | 550 | 5 | 119 | 87 | 112 | legal | 0 |
| start2/offline | 594 | 7 | 118 | 84 | 154 | legal | 0 |
| start2/server | 592 | 5 | 121 | 80 | 136 | legal, cut in a pause | 0 |

### Pauses

The size m of every declared `pause_m`:

| Session | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| start0/offline | 43 | 12 | 6 | 9 | 3 | 5 | 6 | 0 | 0 |
| start0/server | 46 | 12 | 10 | 6 | 4 | 4 | 3 | 1 | 0 |
| start1/offline | 53 | 18 | 5 | 4 | 3 | 3 | 5 | 0 | 0 |
| start1/server | 51 | 11 | 5 | 9 | 4 | 3 | 0 | 4 | 0 |
| start2/offline | 36 | 16 | 6 | 11 | 2 | 6 | 4 | 2 | 1 |
| start2/server | 34 | 17 | 7 | 8 | 3 | 1 | 9 | 1 | 0 |
| all | 263 | 86 | 39 | 47 | 19 | 22 | 27 | 8 | 1 |

263 of the 512 pauses (51.4%) are `pause_0`, a gap of one frame. `pause_8`, `pause_9`, `pause_11` and `pause_12`
do not occur. With 724 word pieces in 546 groups (507 gaps and 39 turn starts), a group has 1.3 word pieces on
average.

The last decision before a pause:

| Session | Word piece | Pause | SE |
| --- | --- | --- | --- |
| start0/offline | 83 | 1 | 0 |
| start0/server | 86 | 0 | 0 |
| start1/offline | 90 | 1 | 0 |
| start1/server | 87 | 0 | 0 |
| start2/offline | 84 | 0 | 0 |
| start2/server | 80 | 0 | 0 |
| all | 510 | 2 | 0 |

The two chained pauses: `pause_3` and again `pause_3` (a gap of 8 frames, which one `pause_7` would encode), and
`pause_0` and again `pause_0` (2 frames, one `pause_1`). Neither is a gap above 13 frames.

The last decision before an SS after frame 0 is a word piece in 33 of 33 cases (7, 8, 4, 4, 6 and 4 per session):
the model never declares a pause and then ends the turn.

### Gaps inside a turn

Frames without a word piece between two word pieces of one turn:

| Session | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 11 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| start0/offline | 43 | 12 | 6 | 7 | 3 | 5 | 6 | 1 | 0 |
| start0/server | 46 | 12 | 10 | 6 | 4 | 4 | 2 | 1 | 0 |
| start1/offline | 50 | 19 | 5 | 4 | 3 | 3 | 5 | 0 | 0 |
| start1/server | 51 | 11 | 5 | 9 | 4 | 3 | 0 | 4 | 0 |
| start2/offline | 36 | 16 | 6 | 11 | 2 | 6 | 4 | 2 | 1 |
| start2/server | 34 | 17 | 6 | 8 | 3 | 1 | 9 | 1 | 0 |
| all | 260 | 87 | 38 | 45 | 19 | 22 | 26 | 9 | 1 |

507 gaps, the longest of 11 frames (0.88 s). Ten gaps have 8 frames or more (0.64 s or more) and are pauses, not
`SS ... SE`. No gap exceeds 13 frames, so the question of `long_gap` meets no event in these sessions.

### Silences between an SS and the next SE

| Session | SS ... SE silences | With words of the user | Without: frames from the SS to the SE |
| --- | --- | --- | --- |
| start0/offline | 7 | 6 | 24 |
| start0/server | 8 | 6 | 14, 17 |
| start1/offline | 4 | 4 | - |
| start1/server | 4 | 4 | - |
| start2/offline | 6 | 6 | - |
| start2/server | 4 | 4 | - |

33 silences; in 30 the user speaks. In the 3 others the agent starts again by itself after 14, 17 and 24 frames
(1.1 to 1.9 s). Read by hand: in all 3 the turn before ends with a question mark or a full stop, and the turn
after begins a new sentence. They are new turns after the user stayed silent, and none is a silence inside an
utterance. The 3 lie in the two sessions of one recording, at the same place of the user's audio.

### Frames from an SE to the first word piece

2 frames in 39 of 39 turns (8, 9, 5, 5, 7 and 5 per session): the SE, the forced EPAD, the word piece.

### Frames from the user's end to the SE

| Session | 7 | 8 | 9 | 10 | 11 | 12 | none |
| --- | --- | --- | --- | --- | --- | --- | --- |
| start0/offline | 2 | 0 | 1 | 2 | 1 | 1 | 1 |
| start0/server | 2 | 0 | 1 | 2 | 1 | 1 | 2 |
| start1/offline | 0 | 0 | 0 | 2 | 3 | 0 | 0 |
| start1/server | 0 | 0 | 0 | 3 | 2 | 0 | 0 |
| start2/offline | 0 | 3 | 0 | 4 | 0 | 0 | 0 |
| start2/server | 0 | 0 | 2 | 1 | 1 | 1 | 0 |
| all | 4 | 3 | 4 | 14 | 8 | 3 | 3 |

36 SEs follow a word of the user: 7 to 12 frames (0.56 to 0.96 s), median 10, mode 10 (14 of 36). The 3 `none` are
the turns that the agent started by itself. Read by hand from `stream.json` and the cards, the 36 are of two
kinds:

- 24 come after the user stopped (the user's next word starts 20 frames or more after the SE, or never): 8 to 11
  frames, median 10 (8: 2, 9: 4, 10: 12, 11: 6).
- 12 are short turns of 2 to 6 word pieces begun in a pause of the user, who goes on 0 to 4 frames after the SE
  (in 6 the SE lies on a frame of the user's next word); the agent yields with an SS 4 to 14 frames after its SE.
  They take 7 to 12 frames (7: 4, 8: 1, 10: 2, 11: 2, 12: 3) and hold every 7 and every 12 of the table. They are
  start0 SE 125, 172 and 222 (both sessions), start1 SE 262 (both sessions), start2/offline SE 152, 193 and 282,
  and start2/server SE 195.

The cards flag a backchannel only on words of the agent of the authors' own session (4, 4 and 3 words) and on no
word of the user, so the flag cannot separate the two kinds. The count does not say whether an ending was clear or
trailing.

The cards also hold the words of the agent in the authors' own recordings of the three conversations
(`words.agent`; `third_party/awaken/index.html` calls each sample one continuous stereo recording, the user on the
left channel and the agent on the right). The sessions of M0-10 heard the left channel of these recordings, so at
the 12 user ends behind the 24 turns the model answers the same audio once there and twice here. Frames after the
user's end, computed outside the repository from the cards, the six `stream.json` and `result.json` of the full
run:

| | Authors' recordings (cards, 12 places) | Sessions of M0-10 (`result.json`, 24 turns) |
|---|---|---|
| The agent's first word starts | 3 to 10, median 6 | 15 to 21, median 18 |
| The agent's first word ends | 11 to 15, median 13 | 17 to 24, median 20 |
| The agent's second word starts | 11 to 19, median 13 | 17 to 24, median 20 |

Card: the words of the agent that start after the user's end, without those flagged as a backchannel; a word ends
on the frame after its last. Session: the words of the aligner from the SE on, their times rounded to frames.

- The end of the first word in a session minus the same in its card is 5 to 10 frames in 24 of 24 turns (5: 6,
  6: 3, 7: 3, 8: 5, 9: 5, 10: 2), median 7.5. On the same user audio the agent of the authors' recordings speaks
  0.4 to 0.8 s earlier than the sessions of M0-10; the SE of a session comes 0 to 6 frames (median 4) after the
  frame on which the agent of the card starts its first word.
- The 6 frames of the cards (0.48 s) are near the latency of 0.44 s that the authors publish
  (`third_party/awaken/README.md`), and near the 0.64 s that the design plan computes for a clear ending with the
  starting `se_offset` of spec 03 (median 2).
- No shift of the input explains the difference: `saplex.cloud.upstream.convert` only takes the left channel, and
  `meta.json` of the offline sessions has 532, 513 and 556 input frames against 531, 512 and 555 in the cards.
- The values of the table at the top of this section are tight, but that does not show that the frames of the
  cards fit the audio of the sessions: a constant difference keeps values tight. The fit was not checked against
  the audio.

So 8 to 11 frames is what the released model did in these six replays. Whether it describes the released model in
general is undetermined ("What remains unknown").

### Frames from the first word piece of a turn to its first sounding frame

| Session | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- |
| start0/offline | 0 | 2 | 5 | 1 | 0 |
| start0/server | 2 | 4 | 2 | 1 | 0 |
| start1/offline | 0 | 0 | 4 | 0 | 1 |
| start1/server | 0 | 1 | 1 | 2 | 1 |
| start2/offline | 1 | 3 | 3 | 0 | 0 |
| start2/server | 2 | 2 | 1 | 0 | 0 |
| all | 5 | 12 | 16 | 4 | 2 |

39 of 39 turns are measurable: 4 to 8 frames, median 6, and never 3. With the SE two frames before the first word
piece, the first sound lies 6 to 10 frames after the SE on the clock of the stream, and one tick later for the
listener; spec 02 computes the audible delay with 6. The measure is the first frame above -60 dBFS, which can lie
before the start of the first word (a breath) or after it (a soft onset). Step 2 measures the same distance with
the aligner, and for the words inside a turn.

### Level of the agent's audio

Frames of `agent.wav` by their level in dBFS (the column -80: from -80 up to -70):

| Session | -80 | -70 | -60 | -50 | -40 | -30 | -20 | -10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| start0/offline | 240 | 19 | 14 | 8 | 37 | 108 | 141 | 6 |
| start0/server | 254 | 11 | 3 | 7 | 10 | 90 | 181 | 15 |
| start1/offline | 265 | 4 | 7 | 6 | 26 | 94 | 136 | 16 |
| start1/server | 258 | 14 | 12 | 17 | 42 | 138 | 72 | 0 |
| start2/offline | 245 | 21 | 4 | 8 | 34 | 158 | 114 | 13 |
| start2/server | 265 | 8 | 10 | 4 | 39 | 188 | 76 | 5 |
| all | 1527 | 77 | 50 | 50 | 188 | 776 | 720 | 55 |

| Session | Frames of `agent.wav` | At or below -60 dBFS | With the codes of silence |
| --- | --- | --- | --- |
| start0/offline | 573 | 259 | 7 |
| start0/server | 571 | 265 | 8 |
| start1/offline | 554 | 269 | 3 |
| start1/server | 553 | 272 | 3 |
| start2/offline | 597 | 266 | 12 |
| start2/server | 595 | 273 | 3 |

`agent.wav` has three frames more than the stream: the engine voices four more frames after the input stops, and
its first tick emits a frame that is never played.

## Step 2: the round trip

What the full run printed (`20261204T021023Z`; the result with the time of every word is
`M0-11/20261204T021023Z/result.json` on the volume `saplex-runs`):

Run `20261204T021023Z` on `NVIDIA L4` with torch 2.8.0, transformers 4.57.6 and qwen-asr 0.0.6: 7.2 s for the hashes, 17.2 s for the load, 30.9 s in the job, $0.009 at list price.

| Session | Audio s | Aligner s | Words | Start off the grid | Turns | Not built | Observed heads | On a word start | On punctuation | Built heads | Heads in both | Within 1 frame |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| start0/offline | 45.8 | 2.9 | 96 | 0 | 8 | 0 | 91 | 70 | 21 | 66 | 53 | 31 (34.1%) |
| start0/server | 45.7 | 0.6 | 97 | 0 | 9 | 0 | 94 | 80 | 14 | 66 | 60 | 38 (40.4%) |
| start1/offline | 44.3 | 0.4 | 98 | 0 | 5 | 0 | 94 | 81 | 13 | 65 | 57 | 27 (28.7%) |
| start1/server | 44.2 | 0.4 | 91 | 0 | 5 | 0 | 92 | 76 | 16 | 70 | 61 | 37 (40.2%) |
| start2/offline | 47.8 | 0.5 | 92 | 0 | 7 | 0 | 91 | 79 | 12 | 76 | 70 | 46 (50.5%) |
| start2/server | 47.6 | 0.3 | 94 | 0 | 5 | 0 | 84 | 68 | 16 | 74 | 61 | 46 (54.8%) |

Built frame minus observed frame, over the tokens that head a group in both:

| Session | -8 | -5 | -4 | -3 | -2 | -1 | 0 | 1 | 2 | 3 | 4 | 5 | 15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| start0/offline | 0 | 0 | 0 | 0 | 0 | 2 | 9 | 20 | 8 | 8 | 4 | 1 | 1 |
| start0/server | 0 | 1 | 2 | 1 | 1 | 4 | 14 | 20 | 7 | 8 | 2 | 0 | 0 |
| start1/offline | 0 | 0 | 2 | 0 | 0 | 8 | 8 | 11 | 15 | 10 | 2 | 1 | 0 |
| start1/server | 0 | 1 | 1 | 0 | 2 | 8 | 11 | 18 | 11 | 3 | 4 | 2 | 0 |
| start2/offline | 0 | 0 | 0 | 0 | 2 | 16 | 16 | 14 | 11 | 9 | 1 | 1 | 0 |
| start2/server | 1 | 0 | 0 | 0 | 4 | 17 | 14 | 15 | 8 | 2 | 0 | 0 | 0 |
| all | 1 | 2 | 5 | 1 | 9 | 55 | 72 | 98 | 60 | 40 | 13 | 5 | 1 |

Frames from the first token of a turn to the start of its word in the audio:

| Session | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- |
| start0/offline | 0 | 2 | 3 | 2 | 1 |
| start0/server | 2 | 2 | 3 | 2 | 0 |
| start1/offline | 0 | 0 | 4 | 0 | 1 |
| start1/server | 0 | 1 | 1 | 2 | 1 |
| start2/offline | 0 | 3 | 3 | 1 | 0 |
| start2/server | 0 | 4 | 1 | 0 | 0 |
| all | 2 | 12 | 15 | 7 | 3 |

The same for the other observed heads on a word start:

| Session | -5 | -3 | -2 | -1 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 18 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| start0/offline | 0 | 1 | 0 | 0 | 0 | 0 | 3 | 12 | 24 | 9 | 7 | 2 | 1 | 0 | 2 | 1 |
| start0/server | 0 | 0 | 1 | 2 | 2 | 2 | 9 | 18 | 21 | 9 | 7 | 0 | 0 | 0 | 0 | 0 |
| start1/offline | 1 | 0 | 0 | 2 | 0 | 0 | 9 | 13 | 19 | 19 | 8 | 4 | 1 | 0 | 0 | 0 |
| start1/server | 0 | 0 | 1 | 1 | 1 | 2 | 8 | 15 | 19 | 13 | 6 | 4 | 1 | 0 | 0 | 0 |
| start2/offline | 0 | 0 | 0 | 0 | 0 | 2 | 18 | 18 | 14 | 10 | 7 | 0 | 2 | 1 | 0 | 0 |
| start2/server | 1 | 0 | 0 | 1 | 0 | 4 | 20 | 17 | 15 | 4 | 1 | 0 | 0 | 0 | 0 | 0 |
| all | 2 | 1 | 2 | 6 | 3 | 10 | 67 | 93 | 112 | 64 | 36 | 10 | 5 | 1 | 2 | 1 |

In sum: 546 observed heads in 39 turns, every turn built; 454 heads on a word start and 92 on punctuation; 417
built heads, 362 tokens that head a group in both; 225 of the 546 observed heads (41.2%) are built within one
frame, 72 of them on the same frame. The difference has its mode at +1 (98 of 362): the builder is one frame late
more often than on time. No word has a start off the grid of 80 ms; 28 of the 568 words (4.9%) have no duration
in `result.json` (4, 3, 9, 6, 3 and 3 by session), which is the aligner giving two words one time.

## Why the heads differ

The design plan expected about 90% (P0-5) and the run has 41.2%. This section asks which convention explains the
difference. The answer is that no convention does: two conventions of the authors' stream differ from ours and
explain a part, and the rest is that the distance from a token to its sound is not a constant in what the
released model writes and says.

Method. Everything here was computed on this machine, with scripts outside the repository, from files that hold no
audio: `result.json` of the full run (the start and end of every word), the six `stream.json`, the three cards,
and `vocab.json` of the pinned thinker (from the model volume) to spell the pieces. The same round trip, run here
with the builder of this branch, gives every count of the tables above for all six sessions; the variants below
change one thing at a time in it. A "word start" is the piece with the first character of a word, a "mark" a
piece without a letter or digit, and the "distance" of a piece is the frame in which the aligner lets its word
start minus the frame of the piece. Frames are counted on the clock of the stream.

The inputs, fetched into a folder outside the repository, one command per file (k = 0, 1, 2):

```
modal volume get saplex-runs M0-11/20261204T021023Z/result.json <folder>/result.json
modal volume get saplex-runs M0-10/20261203T162915Z/start<k>/offline/stream.json <folder>/start<k>-offline.json
modal volume get saplex-runs M0-10/20261203T162915Z/start<k>/server/stream.json <folder>/start<k>-server.json
modal volume get saplex-models huggingface/hub/models--Qwen--Qwen3-Omni-30B-A3B-Instruct/blobs/4783fe10ac3adce15ac8f358ef5462739852c569 <folder>/vocab.json
```

`vocab.json` is fetched by its blob (2,776,833 bytes, SHA-256 `ca10d7e9...`, the record of `vocab.json` of the
thinker in `locks/models.json`): its path below `snapshots/` is a link and fetches nothing. The cards are
`third_party/awaken/assets/demos/*.card.json`. The counts are `to_label_fed`, `turns`, `clean`, `wanted`, `heads`,
`round_trip` and `user_end_to_se` of `saplex.cloud.format_diag`, `token_bytes` of `saplex.text.mask` and
`build_agent_turn` of `saplex.stream`, all at `20f2517`, applied to these files with the definitions above. The
one-off scripts around them are not kept, so no command of the repository prints the numbers of this section.

### 1. Which pieces head a group

| Piece | Pieces | Head a group | By session |
|---|---|---|---|
| First piece of a turn | 39 | 39 | 8, 9, 5, 5, 7, 5 |
| Later word start | 529 | 415 (78.4%) | 62 of 88, 71 of 88, 76 of 93, 71 of 86, 72 of 85, 63 of 89 |
| Mark (`,` 31, `.` 28, `?` 12, `—` 10, `!` 8, others 4) | 93 | 92 (98.9%) | 21 of 22, 14 of 14, 13 of 13, 16 of 16, 12 of 12, 16 of 16 |
| Piece inside a word (it begins with an apostrophe, or is a later piece of a split word) | 63 | 0 | 0 of 9, 5, 12, 12, 14, 11 |

- The unit of the authors' stream is the word: a group never starts inside one, and four of five words start one
  (a word that follows on the next frame needs none). That is the 1.3 word pieces per group of step 1.
- A mark is a unit of its own, and it comes at the end of the silence, not at its start. 92 of 93 marks follow a
  declared pause: a gap of 1 to 11 frames, median 5 (7 is the most frequent: 22). The piece after a mark follows
  on the next frame (34 of 83) or after one frame of gap (49 of 83), never later. A sentence border therefore
  reads word, `pause_4`, `.`, `pause_0`, word. Our builder writes the mark on the frame after its word and
  declares the pause after the mark, because `candidates` never lets a mark start a group; in the round trip a
  mark is no candidate either. These 92 heads (16.8% of the 546) cannot be built.
- The same holds at the end of a turn. 10 of the 39 turns end on a mark; in all 10 the SS is on the frame after
  the mark, and the mark comes after a gap of 3 to 7 frames. The SS lies 5 to 9 frames after the first piece of
  the last word, and between 3 frames before and 4 frames after the end of that word's sound. The 23 other turns
  with an SS end on a word (cut short or yielded); there the SS is on the frame after the last piece, 2 to 14
  frames before the end of the sound. The 6 turns without an SS are those in which a session ended. In our format
  the SS follows the last mark, which follows its word: about the length of the last group earlier than in the
  authors' stream.

### 2. The distance from a token to its sound

Group heads on a word start, by the place of their word in the turn:

| Word of the turn | Heads | Mean | Median | Distances (frames: count) |
|---|---|---|---|---|
| 1 | 39 | 5.92 | 6 | 4: 2, 5: 12, 6: 15, 7: 7, 8: 3 |
| 2 | 31 | 5.48 | 6 | 0: 1, 3: 2, 4: 2, 5: 8, 6: 12, 7: 4, 8: 2 |
| 3 | 19 | 5.11 | 5 | 4: 8, 5: 6, 6: 1, 7: 3, 8: 1 |
| 4 | 24 | 4.17 | 4 | 2: 2, 3: 5, 4: 7, 5: 7, 6: 3 |
| 5 | 18 | 4.11 | 4 | -1: 1, 2: 1, 3: 4, 4: 4, 5: 4, 6: 3, 7: 1 |
| 6 | 23 | 3.52 | 4 | -3: 1, 2: 2, 3: 6, 4: 9, 5: 4, 6: 1 |
| 7 and later | 300 | 3.40 | 3 | 1 and less: 21, 2: 62, 3: 76, 4: 82, 5: 35, 6: 16, 7 and more: 8 |

- A turn starts with the sound 6 frames behind its first piece, and the distance falls to about 3 over the first
  six words. By time: 5.66 frames for the heads in the first 5 frames after the first piece, 4.88 in the next 5,
  then 4.26 and 3.96, and 2.5 to 3.6 from frame 20 (1.6 s) on.
- The 6 frames at the start are no artefact of the aligner. Step 1 measured the same distance without it, as the
  first frame above -60 dBFS: 4 to 8 frames, median 6, mean 5.64 (the aligner: mean 5.92).
- From the seventh word on the median is 3, the lead that the paper and the authors' `talker.yaml` state. 220 of
  the 300 heads (73.3%) lie within one frame of 3, 193 (64.3%) within one frame of 4. By session the median is 4,
  3, 4, 4, 3, 3 and the mean 4.76, 2.87, 3.61, 3.48, 3.28, 2.52: an aligner on a grid of 80 ms cannot tell 3 from
  4, and a session can run a frame behind another.
- The distance is not a constant with noise around it. It follows the density of the stream: 2.36 frames for a
  head with no piece in the six frames before it (14 heads), 3.31 with one (132), 3.76 with two (144), 4.16 with
  three (106) and 4.63 with four (19). And two successive words are alike: the correlation of their distances is
  0.41 over 491 pairs (0.40 from the seventh word on, 347 pairs), where errors of the aligner that are
  independent from word to word would give about 0.
- The standard deviation over the 415 later heads is 1.94 frames. No single lead puts more than 272 of them
  (65.5%) within one frame (a lead of 3: 272; of 4: 269), and 34 of the 39 first pieces lie within one frame of 6.

So the sound runs behind the text by a distance that is long at the start of a turn, grows where the pieces come
fast and shrinks in the pauses. That is what a talker does that voices the pieces at its own pace as they arrive.
The other reading, that the authors' training streams themselves put the first words of a turn early, cannot be
excluded from output alone; the first reading explains the density and the correlation as well, the second only
the start.

### 3. What each convention buys

The round trip again, with the same times and one change each. "In both": tokens that head a group in the stream
and in the built turns.

| Round trip | Built heads | In both | Within 1 frame, of 546 | Most frequent difference |
|---|---|---|---|---|
| As run: a lead of 3 for every piece | 417 | 362 | 225 (41.2%) | +1 |
| A lead of 2 | 417 | 362 | 136 (24.9%) | +2 |
| A lead of 4 | 417 | 362 | 230 (42.1%) | 0 |
| A lead of 5 | 417 | 362 | 198 (36.3%) | -1 |
| A lead of 6 | 417 | 362 | 113 (20.7%) | -2 |
| 6 for the first word of a turn, 3 for the others | 434 | 374 | 260 (47.6%) | +1 |
| 6 for the first word, 4 for the others | 433 | 374 | 255 (46.7%) | 0 |
| By the place of the word: 6, 5, 5, 4, 4, 4, then 3 | 443 | 381 | 293 (53.7%) | 0 |
| Marks may head a group, a lead of 3 | 429 | 398 | 236 (43.2%) | +1 |
| Marks may head, 6 for the first word, 4 for the others | 445 | 412 | 276 (50.5%) | 0 |
| Marks may head, leads by the place of the word | 455 | 418 | 306 (56.0%) | 0 |

"Marks may head a group": a mark is a candidate and wants the frame before the piece after it (the last mark of a
turn: the end of its word minus the lead).

- A constant shift is not the explanation. One frame more lead moves the most frequent difference from +1 to 0
  and the share from 41.2% to 42.1%.
- As run, by kind of head: of the 39 first pieces 2 are built within one frame (the builder puts them 3 frames
  before the word, the model 4 to 8); of the 415 later word starts 323 are built as heads and 223 within one
  frame; of the 92 marks none. 55 built heads are no heads in the stream.
- Every convention that the six sessions show, taken together, reaches 56.0%. The leads by place are read off
  the same sessions, so this is an upper estimate and no prediction.
- The one difference of +15 and the one `SS ... SE` that the builder wrote inside a turn come from one word:
  the aligner lets one word of `start0/offline`, the last of its sentence, start 13 frames after the end of the
  word before it (frames 342 and 355, 27.4 s and 28.4 s of the audio), at the start of the next sentence. 12 of
  the 529 later word starts have 0.6 s or more of silence before them by the aligner.

### 4. Reading

- The round trip assumes that a stream can be read back from its audio: every word starts a fixed number of
  frames after its token. That holds for streams that are built from audio, as ours will be. A session of the
  released model is the other direction: the thinker writes the stream first, with the pauses it expects, and the
  talker then voices it. The share within one frame measures how tightly that talker follows the text, together
  with the aligner; it does not measure the builder. The plan already said that the agreement "diagnoses the
  alignment" and "does not uniquely determine the unpublished training format"; its 90% assumed that the scatter
  stays within a frame, and the scatter is about two frames.
- How much of the scatter is the aligner and how much the talker is not separated. For the talker speak the
  density, the correlation and the fall over the first words; for the aligner the 28 words without a duration,
  the word that it put 13 frames late, and the border of two words that moved by a frame between two runs.
- What the round trip does show about the format is structure, and that part is clear: the place of the marks,
  the word as the unit, the long start of a turn.

## English data and the Japanese format

| What the sessions show | Kind | In our Japanese format |
|---|---|---|
| The stream is legal for `replay` (6 of 6, two of them cut in a pause) and for the authors' check (0 violations) | grammar | the same grammar: our streams run through the authors' `EventFeed` at inference |
| SE, one forced EPAD, the first piece (39 of 39) | grammar | the same |
| A pause follows a piece (510 of 512); a gap up to 13 frames is one pause (505 of 507); SS follows a piece (33 of 33) | grammar as the model uses it | the same; the builder never chains two pauses for a gap up to 13 frames, the model did in 2 of 507 |
| A group never starts inside a word (0 of 63) | convention | the same idea with other units: a group starts at a bunsetsu, or at a morpheme where those are not enough, and never inside a morpheme |
| A group per word: 1.3 pieces per group, 51.4% of the pauses are `pause_0` | English data | not copied: bunsetsu are the candidates, morphemes where those are not enough (design-plan 4.3.2). A Japanese group has several tokens, so fewer and longer pauses are expected |
| A mark heads a group at the end of the silence (92 of 93) | English data | not copied: the mark stays with the unit before it (decision 0023) |
| The first sound of a turn 6 frames after its first piece | the released talker, or the authors' data | not copied: a lead of 3 for every piece (decision 0023); measured again on talker v0 |
| A lead of 3 inside a turn | the paper, confirmed to within a frame | the same |
| The SE 8 to 11 frames after the user's end in our replays; the agent of the authors' recordings of the same conversations is a median 7.5 frames earlier | the released thinker on three recordings, replayed; the cause of the difference is unknown | not copied: the starting values of spec 03 stay, tuned in M3 (decision 0023) |
| A silence above 13 frames inside an utterance | not seen | `"ss_se"` (decision 0022) |

## Response delay of the released model in the replays

For the 24 turns after the user stopped, in the six replays of M0-10, on the clock of the stream: 8 to 11 frames
from the user's end to the SE
(median 10), 2 frames to the first piece, and 6 to 10 frames from the SE to the start of the first word by the
aligner (median 8). From the user's end to the start of the first word: 15 to 21 frames, median 18 (1.44 s); the
listener hears it one tick later. Spec 02 computes `(se_offset + 6) x 80 ms`, which is 1.28 s for a `se_offset`
of 10, with 3 frames from the first piece to its sound; the released model takes 6, so its formula is
`(se_offset + 9) x 80 ms`. The user's end comes from the cards (see "What remains unknown"). The authors' own
recordings of the same conversations have the agent's first word 3 to 10 frames after the user's end (median 6,
0.48 s; "Frames from the user's end to the SE"), so the 1.44 s describe these replays and not the released model
in general.

## Whether more sessions are needed

- For `long_gap`: the six sessions hold no silence above 13 frames inside an utterance, in either encoding. With
  0 events in 507 gaps, such a gap is rarer than about 1 in 170 gaps (the bound of three events), and more
  sessions of the same three recordings would most likely add none. What would show the convention is a session
  in which the agent stops for more than a second in the middle of a sentence and goes on. The authors' repository
  has three recordings and `scripts/run_upstream.py` plays exactly these: one more run of it gives three new
  server sessions (their seeds differ) and repeats the three offline sessions (their seed is fixed), for $0.56 to
  $0.74 a start at list price on the H200 (M0-10), about $1.90 for the three. `scripts/format_diag.py` reads the
  run of M0-10 by its fixed name, so new sessions also need a change of that script. A recording of another
  speaker needs a change of `run_upstream.py` and a recording whose use is allowed. None is asked for.
- For the user's end to the SE: 36 values come from three recordings, twice each. More recordings would widen
  the sample; the cards of other recordings would be needed for the user's words. None is asked for.
- For the round trip: 546 observed heads are enough for the shares above. More sessions would not change the
  reading, because all six show the same picture (28.7% to 54.8%). What would separate the aligner from the
  talker is a second measure of the word starts on the same audio (the level per frame after a pause, or a second
  aligner); no command of this branch prints one.

## What this changes

- Spec 02, "One turn": `long_gap` is no longer "checked in M0-11". It says what was found (no event), that the
  convention is still unknown, and that the default stays `"ss_se"` (decision 0022).
- Spec 02, new section "What the released model's streams show": the counts of this report next to each
  convention, and the three places where our format does not follow the authors' stream (decision 0023).
- Spec 02, "Where the text lead is applied": the audible delay of `(se_offset + 6) x 80 ms` is ours by
  construction; the released model has `(se_offset + 9) x 80 ms`.
- Spec 03, "Timeline rules": the row of `se_offset` names its values as starting values and gives the measured
  8 to 11 frames of the replays of M0-10, next to the earlier agent of the authors' recordings.
- Design plan 4.3.2, 4.3.3 and P0-5: a line "[Measured]" each. The 90% of P0-5 was not reached and is no
  criterion for the format.
- No default of the code changes, so no test changes. `build_agent_turn` keeps `long_gap="ss_se"`, the lead
  stays 3, and `candidates` keeps marks out of the group starts.
- For M1-05 and M1-06 (alignment and stream building on real timings): Qwen3-ForcedAligner works on a grid of
  80 ms, gave 4.9% of the English words no duration, and placed a first word 37 frames early when a whole session
  was aligned in one call; align every utterance by itself and count the words without a duration.
- Spec 05, "Evaluation": talker v0 (M1-14) is also measured by the frames from the first token of a turn to its
  first sound. If our talker starts later than the lead as well, the composed waveform is not what the user
  hears, and the delay formula of spec 02 changes.

## What remains unknown

- How the model encodes a silence above 13 frames inside an utterance: no event.
- Why the first sound of a turn comes 6 frames after its first piece: the talker starting slowly, or streams
  that were built that way. Output alone does not tell, and the code that built the authors' streams is not
  published.
- How much of the two frames of scatter is the aligner. Its word starts were not compared with a second measure
  inside a turn; at the start of a turn the level agrees with it to 0.3 frames on average.
- Whether the frames of the cards fit the audio of the sessions to the frame; the user's words were not aligned
  again. Every number "from the user's end" rests on them.
- Why the sessions of M0-10 answer 5 to 10 frames later than the agent of the authors' own recordings of the same
  conversations: another checkpoint or profile behind the published samples, an effect of replaying the decoded
  left channel (digital silence between the user's words: `mic_dbfs_p50` is -180 in `meta.json` of the server
  sessions), or how the agent's times of the cards were made. No run of this task can settle it, so the response
  delay of the released model in general is undetermined.
- Whether a clear ending and a trailing one differ in the released model: the cards do not mark the kind of an
  ending, and 24 values from 12 places of three recordings are too few to split.
- Nobody listened. Whether the first words of a turn sound hurried, whether a question sounds like one although
  its mark reaches the talker after the word, and whether there is a pause between 27.4 s and 28.4 s of
  `agent.wav` of `start0/offline` are things a listener would hear at once.
- English only, three recordings, one voice, the authors' decode settings (greedy while silent, temperature 0.2
  while speaking). What the Japanese talker does with a lead of 3 is measured on talker v0.

## Spend

Planned: $10 (`docs/reports/costs.md`). At list price: about $0.01 for the six checks and the image build of
2026-12-03 (the price of their requests, a lower bound: "Checks without a GPU"), $0.005 for the smoke run, $0.009
for the full run and under $0.001 for `tabulate` on 2026-12-04: about $0.03 for the seconds in the jobs, not
counting the starts of the containers. Both GPU runs could have cost at most $0.18 each. The billed amount is in
the ledger.

## For the gate review

Spec 02 has one item marked [Inferred]. The other rows are conventions that spec 02 states without the mark and
that this task checked on the released model.

| Item of spec 02 | Verdict | Value now in the spec |
|---|---|---|
| [Inferred] How a gap above 13 frames inside an utterance is encoded (`long_gap`) | still unknown: 0 events in 507 gaps of six sessions | default `"ss_se"`, kept by decision 0022; `"chain"` stays available |
| A pause is declared after a word piece | confirmed: 510 of 512 | unchanged |
| A gap of at most 13 frames is one `pause_(G-1)` | confirmed: 505 of 507 | unchanged |
| SE, forced EPAD, first word piece | confirmed: 39 of 39 | unchanged |
| SS on the frame after the last word piece | confirmed: 33 of 33 | unchanged |
| A group starts at the start of a unit, never inside one | confirmed: 0 of 63 pieces inside a word | unchanged |
| Punctuation never starts a group | contradicted for the authors' stream: 92 of 93 marks head a group | unchanged for our format, by decision 0023 |
| A token lies 3 frames before its sound (LEAD) | confirmed inside a turn to within one frame (median 3 from the seventh word on); contradicted at the start of a turn (median 6) | LEAD 3 for every piece, by decision 0023 |
| Audible response delay `(se_offset + 6) x 80 ms` | ours by construction; the released model: `(se_offset + 9) x 80 ms` | unchanged, with the measured value next to it |
| `se_offset` (spec 03; [Inferred] in design-plan 4.3.3) | 8 to 11 frames, median 10, over 24 turns of our six replays; undetermined for the released model in general, because the authors' own recordings of the same conversations have the agent's first word ending a median 7.5 frames earlier at the same 12 places | starting values unchanged (clear: median 2; trailing: median 6), by decision 0023 |
| Group heads rebuilt within one frame (design-plan P0-5: about 90% expected) | 41.2% (225 of 546); at most 56.0% with every convention of the sessions | recorded; no criterion for the format |

Some of these figures are printed by no command of the repository. "0 of 63 pieces inside a word", the 93 marks
(the run prints the 92 heads on punctuation), "median 3 from the seventh word on" and "at most 56.0%" rest on
the offline computation of "Why the heads differ", whose inputs and code are named there. "24 turns" and "a
median 7.5 frames earlier" were read from the same files and the cards ("Frames from the user's end to the SE").
