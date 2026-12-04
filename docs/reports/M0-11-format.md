# M0-11 Format diagnosis on the released model

Status: first pass, 2026-12-03. Step 1 (the tabulations) is measured on six sessions without a GPU and its tables
are filled. Step 2 (the round trip) has its code, its commands and one check on the CPU; its result tables are
empty until the runs under "Commands" are made. No verdict is written yet: the column "Verdict" below is filled by
the second pass, together with the default of `long_gap` and any change of spec 02.

| Convention | Where it is stated | What step 1 shows | Verdict |
|---|---|---|---|
| A pause is declared after a word piece | spec 02, "One turn" | 510 of 512 pauses follow a word piece; 2 follow another pause; none follows an SE | |
| A gap of at most 13 frames is one `pause_(G-1)` | spec 02, "One turn" | 505 of 507 gaps inside a turn are one pause; 2 are two pauses in a row (8 and 2 frames); the longest gap has 11 frames | |
| A gap above 13 frames inside an utterance: `SS ... SE` or chained pauses (`long_gap`) | spec 02, "One turn" (unknown, [Inferred]) | no event: 0 of 507 gaps exceed 11 frames, and the 3 silences that the agent ended by itself each begin a new sentence | |
| The first word piece follows the SE after one forced EPAD (2 frames) | spec 02, "State machine" | 2 frames in 39 of 39 turns | |
| An SS follows the last word piece directly | spec 02, "One turn" | 33 of 33 SS after frame 0 follow a word piece, none follows a pause | |
| Frames from the user's end to the SE (`se_offset`) | spec 03: median 2 (0 to 6) after a clear ending, median 6 (3 to 12) after a trailing one | 24 turns after the user stopped: 8 to 11 frames, median 10; 12 short turns begun in a pause of the user, who goes on within 4 frames: 7 to 12 frames (3 recordings) | |
| A token is placed 3 frames before its sound | spec 02, "Where the text lead is applied" | first word piece of a turn to the first sounding frame: 4 to 8 frames, median 6, over 39 turns; the round trip measures the words inside a turn | |
| Punctuation never starts a group | spec 02, "Group planning" | not a tabulation of step 1; the round trip counts it | |
| Our builder puts the group heads where the model put them (within 1 frame) | the task | step 2 | |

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
  without one. The limits were added after the checks below, which ran with those defaults: the service accepted
  the two functions with the limits on 2026-12-04 at 02:06 UTC (the app was created and no function was called),
  and no function has run under them yet.
- Why an L4: it is the cheapest GPU of the price list ($0.74 an hour; the A10 costs $0.99) and has 24 GB for an
  aligner of 1.84 GB of weights. The check on the CPU below shows that no GPU is needed for the speed (9 s for a
  session of 46 s on 4 cores). The L4 is planned because the task asks for a GPU and the examples of qwen-asr load
  the aligner in bf16 on one; float32 on the CPU may round a word to another frame. `--sessions 6 --gpu ""` runs
  the full round trip without a GPU, for about $0.006.
- Models: `Qwen/Qwen3-ForcedAligner-0.6B`, and the tokenizer of `Qwen/Qwen3-Omni-30B-A3B-Instruct` to spell the
  word pieces. The job hashes the files it reads against `locks/models.json` before it loads them (the aligner,
  and of the thinker everything but its weights): 2.8 to 4.1 s.
- Code: this branch at `8f08d6f`. The authors' repository at `a83ed751d316e8d94302dd6e8b4362f341399e91` for the
  cards of the recordings (`third_party/awaken/assets/demos/*.card.json`).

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

The expected times come from the check on the CPU (27 to 30 s in the job for one session, 72 to 75 s estimated for
six), which could use up to 20 cores; the L4 has not been run. The smoke run takes the same path as the full run with one session in the place of
six. `roundtrip` writes `/runs/M0-11/<run id>/attempt` before it loads anything and
`/runs/M0-11/<run id>/result.json` at its end (the counts, and the time of every word); a run id is attempted
once. A job checks its deadline, `--minutes` after the command started (10 by default), before the load and
before every session. `modal run scripts/format_diag.py::roundtrip --gpu ""` is the smoke run on the CPU.

## Checks without a GPU (2026-12-03)

Six function runs, none with a GPU, each with a timeout of 10 minutes. About $0.01 at list price together.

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

## Step 1: the tabulations

From run 6. All six streams are legal for `replay` and for the authors' own check.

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

The values are tight, which also says that the frames of the cards fit the audio that the sessions heard; the fit
itself was not checked against the audio. The cards flag a backchannel only on words of the agent of the authors'
own session (4, 4 and 3 words) and on no word of the user, so the flag cannot separate the two kinds. The count
does not say whether an ending was clear or trailing.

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

Not run on the GPU yet. The second pass fills these tables from what the full run prints.

Run: (id, GPU, versions, seconds for the hashes, the load and the job, list price)

| Session | Audio s | Aligner s | Words | Start off the grid | Turns | Not built | Observed heads | On a word start | On punctuation | Built heads | Heads in both | Within 1 frame |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| start0/offline | | | | | | | | | | | | |
| start0/server | | | | | | | | | | | | |
| start1/offline | | | | | | | | | | | | |
| start1/server | | | | | | | | | | | | |
| start2/offline | | | | | | | | | | | | |
| start2/server | | | | | | | | | | | | |

Built frame minus observed frame, over the tokens that head a group in both (one column per value):

| Session | |
| --- | --- |
| all | |

Frames from the first token of a turn to the start of its word in the audio:

| Session | |
| --- | --- |
| all | |

The same for the other observed heads on a word start:

| Session | |
| --- | --- |
| all | |

## Whether more sessions are needed

- For `long_gap`: the six sessions hold no silence above 13 frames inside an utterance, in either encoding. With
  0 events in 507 gaps, such a gap is rarer than about 1 in 170 gaps (the bound of three events), and more
  sessions of the same three recordings would most likely add none. What would show the convention is a session
  in which the agent stops for more than a second in the middle of a sentence and goes on. The authors' repository
  has three recordings and `scripts/run_upstream.py` plays exactly these: one more run of it gives three new
  server sessions (their seeds differ) and repeats the three offline sessions (their seed is fixed), for $0.56 to
  $0.74 a start at list price on the H200 (M0-10), about $1.90 for the three. A recording of another speaker
  needs a change of that script and a recording whose use is allowed.
- For the user's end to the SE: 36 values come from three recordings, twice each. More recordings would widen
  the sample; the cards of other recordings would be needed for the user's words. None is asked for by this pass.
- For the round trip: the six sessions hold about 550 observed group heads (91 in the one session of the check),
  enough for a share within one frame.

## What this changes

Nothing yet. The second pass writes the verdicts, the default of `long_gap`, and the changes of spec 02 where a
convention is contradicted. Spec 01 already names `saplex.cloud.format_diag` in the package map and the extra
`align`.

## What remains unknown

- Everything of step 2 on the GPU: the L4 has not been run, so that the image finds the GPU and loads the aligner
  in bf16 is not checked. The check on the CPU ran the same code in float32.
- How the model encodes a silence above 13 frames inside an utterance: no event.
- Whether the frames of the cards fit the audio of the sessions to the frame; the user's words were not aligned
  again.
- How much of the 4 to 8 frames from the first word piece to the first sound is the talker and how much the
  threshold of -60 dBFS; nobody listened.
- Whether the aligner's word starts lie where the authors' own alignment put them: their training alignment is
  not published, and a constant shift of one frame between the two would move every difference of step 2 by one.
- The times of a word inside a turn come from an aligner on a grid of 80 ms; a word can get no duration at all
  (seen in the check on the CPU).
- English only. What the Japanese talker and the Japanese stream builder need is not measured here.

## Spend

Planned: $10 (`docs/reports/costs.md`). Used by this pass: six CPU-only function runs and one image build, about
$0.01 at list price. The two GPU runs of step 2 are expected to cost under $0.10 together at list price, and at
most $0.36 if both run into their timeout, not counting the start of their containers. The billed amount is written to the ledger by the second pass.
