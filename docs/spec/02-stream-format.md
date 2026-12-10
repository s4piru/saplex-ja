# 02 Agent stream format

This is the contract everything else depends on. The package `saplex.stream` implements it; its tests are in
`tests/stream/`.

## Tokens

17 tokens added to the Qwen tokenizer, in this order, first ID 151676 [Code]:
`PAD, EPAD, pause_0 ... pause_12, SS, SE`. All other IDs are ordinary word pieces of the frozen LLM.

```python
@dataclass(frozen=True)
class Spec:
    pad: int
    epad: int
    ss: int
    se: int
    pause: tuple[int, ...]  # pause[m] is the id of pause_m, m = 0..12


IGNORE = -100  # label value that carries no loss
PMAX = 12
```

`Spec.from_first_id(first=151676)` returns the spec with the 17 IDs in the order above.

## Two sequences per frame

- `label[t]`: what the thinker should emit at frame t. Loss target.
- `fed[t]`: what is fed back at t+1 and handed to the talker at t.

| Situation | label[t] | fed[t] |
|---|---|---|
| Listening in silence | PAD | PAD |
| Take the floor | SE | SE (next frame is a forced EPAD) |
| Forced frame (after SE, inside a pause) | IGNORE | PAD or EPAD |
| Word piece | the piece | the piece |
| Next group after 1 gap frame | pause_0 | EPAD |
| Next group after m+1 gap frames, m = 1..12 | pause_m | PAD, then PAD x (m-1), then EPAD |
| Yield or finish | SS | SS |
| Frame 0 | IGNORE (SS is forced) | SS |

The model input at frame t is `fuse(user_codes[t], embed(fed[t-1]))`; for t = 0 the previous token is SS.
The user's first audio frame is consumed at frame 0 as usual.

## State machine

```mermaid
stateDiagram-v2
    [*] --> SILENCE: frame 0, forced SS
    SILENCE --> SILENCE: PAD
    SILENCE --> ONSET: SE
    ONSET --> SPEECH: forced EPAD
    SPEECH --> SPEECH: word piece
    SPEECH --> SPEECH: pause_0 (fed EPAD)
    SPEECH --> QUEUE: pause_m, m >= 1 (fed PAD)
    QUEUE --> QUEUE: forced PAD
    QUEUE --> SPEECH: forced EPAD
    SPEECH --> SILENCE: SS
```

Legal samples: SILENCE {PAD, SE}; SPEECH everything except {PAD, EPAD, SE}; ONSET and QUEUE sample nothing.

## One turn

```
SE, EPAD, [group 1 tokens], gap, [group 2 tokens], gap, ..., [group n tokens], SS
```

- A group's k tokens sit on k consecutive frames starting at frame f.
- The gap after it starts at `d = f + k` and has `G >= 1` frames; the next group starts at `d + G`.
- `G <= 13`: `pause_(G-1)` and its forced frames. `G > 13`: either an `SS ... SE EPAD` event (when a real silence
  of 0.6 s or more precedes the next group and `long_gap = "ss_se"`, the default) or chained pauses of at most 13
  frames (`long_gap = "chain"`). Which one the released model uses inside an utterance is still unknown
  [Inferred]: the six sessions of M0-11 hold no gap above 11 frames. The default stays `"ss_se"`
  (`docs/decisions/0022-long-gap-default.md`).
- `build_agent_turn` returns `(rows, None)`, the turn as rows `(frame, label, fed)`, or `(None, reason)`: a
  reason of the planner, or `turn starts too early` if SE would fall before `lo`, the first frame the turn may
  use (1 by default, because frame 0 is the forced SS). `to_arrays(rows, T, spec)` returns `(label, fed)` with
  the rows of one or more turns on a timeline of T frames.

Example at 7.5 morae per second (token split is illustrative):

```
frame : 20 21   22   23   24  25  26  27  28  29   30 31 32 33  34  35  36   37
label : SE -    京都 なら p5  -   -   -   -   -    五 月 の p3  -   -   -    下旬
fed   : SE EPAD 京都 なら PAD PAD PAD PAD PAD EPAD 五 月 の PAD PAD PAD EPAD 下旬
```

## Where the text lead is applied [Ext]

The paper defines the talker input as `y~[t] = y[t+3]`. This project builds the same talker examples with a
different bookkeeping: the **stream builder** places each token 3 frames before its sound
(`real[i] = round(onset_i / 0.08) - LEAD`), and talker training pairs `fed[t]` with `codes[t]` at the same
index. The lead is applied in this one place only. With this convention the composed training waveform is
what the user hears at run time, 1 frame later (the talker returns frame k-1 at tick k).

Audible response delay is about `(se_offset + 6) x 80 ms` plus decoding, network and playout buffer, where
`se_offset` is the number of frames from the end of the user's speech to SE. The 6 holds by construction for a
talker that starts the sound LEAD frames after the first token. The released English model does not: its first
sound comes 6 frames after the first token of a turn, so its delay is about `(se_offset + 9) x 80 ms` (see "What
the released model's streams show"). Talker v0 is measured the same way (spec 05, "Evaluation").

## Group planning

Inputs: `real[i]` (wanted frame per token), candidate boundaries `cand = {token index: tier}`
(tier 1 = bunsetsu start, tier 2 = morpheme start), `sil_before[i]` (real silence >= 0.6 s before token i).
A token never wants an earlier frame than the token before it: the planner first raises such a `real[i]` to
`real[i-1]`, and "late" and "early" are counted from the raised frames.

`saplex.text.segment.candidates(token_spans, morphs)` builds `cand` from the char span of every token and the
morphemes of the same text (`analyse(text)`). A token is a candidate only if it starts exactly where a bunsetsu
starts (tier 1, rules of `design-plan.md` section 4.3.2) or where another morpheme starts (tier 2). A boundary
that falls inside a token is dropped, punctuation never starts a group (the authors' English streams differ:
see "What the released model's streams show"), and token 0 has no entry. A token that starts inside the span of
the token before it continues a character (the byte tokens of a split character share its span, and a token can
end with the first bytes of the next character); it is never a candidate.

Dynamic programming over candidate boundaries; it always terminates. The first group starts on `real[0]`; a
later group starts on the wanted frame of its first token, or after a gap of 1 frame if the group before it
ends too late for that. `plan_groups` returns `(starts, first_frames, cost)`, the token index and the frame of
the first token of every group, or `(None, None, reason)`.

- Hard limits: a group head at most `lag_head = 1` frame late; any token at most `lag_tok = 2` frames late
  (still 1 frame before its sound); any token at most `adv_hard = 25` frames early.
- Cost: `w_late` per late frame, `w_adv` per frame of advance beyond `adv_soft = 6`, `w_drop` per dropped tier-1
  boundary, `w_split` per tier-2 boundary used, `w_chain` per extra chained pause.
- No solution: the reason is `empty`, `token lag` or `token too early`; the caller re-synthesizes slower or
  drops the utterance.

Weights and limits are starting values [Ext]. On the real timings of 189 replies they give no late token, no
rejection and a group at 99.5% of the bunsetsu starts, so M1-06 left them as they are
(`docs/reports/M1-06-units.md`).

`saplex.datagen.streams.build_stream(utterance, timing, spec, cfg)` makes the stream of one turn from a
`TokenTiming`: `real[i] = round(onset_i / 0.08) - LEAD`, `cand` from `bunsetsu_starts` and `morph_starts`,
`sil_before` from `pauses`. A token with the onset of the token before it (the rest of a split character, of a
word whose reading cannot be divided) wants the frame after that token, so the two can head a group without
a late token (decision 0032). It returns `(label, fed, cls, stats)` with the SE of the turn on frame 0 and its SS
on the last frame, or a `Rejection` with the reason of the planner or `alignment confidence`.

For reports, `planner_stats(real, starts, firsts)`, with `starts` and `firsts` as returned by `plan_groups`, returns
`{"late": {frames late: number of tokens}, "advance": {"p50", "p90", "p99", "max"}}`: `advance` holds
nearest-rank quantiles and the maximum of the number of frames a token is early (0 for a token that is not).

## Barge-in cut

`cut_for_barge_in(rows, u0_f, c_f, spec)` takes the rows of one turn, the frame `u0_f` on which the user starts
and the earliest frame `c_f` on which the agent may yield. It places SS on the first decision frame in SPEECH at
or after `max(c_f, u0_f + 2)`, never on a forced frame, and drops the rows after it. It returns
`(rows, kept_tokens, ss_frame)`: the rows that are left, the number of word pieces among them, and the frame of
the SS that now ends the turn.

- If the cut falls inside an `SS ... SE` silence the turn simply does not resume: it ends with the SS that
  opened the silence, and `ss_frame` is the frame of that SS, which can be earlier than `max(c_f, u0_f + 2)`.
- If the user starts before SE (`max(c_f, u0_f + 2)` is at or before the frame of SE) there is no agent turn:
  `(None, 0, None)`.
- If the turn ends before the cut (its own SS is at or before `max(c_f, u0_f + 2)`) it is returned unchanged:
  `(rows, the number of its tokens, None)`.

Data-side rules (audio cut time, heard versus fed tokens, consistency of what follows) are in
`03-data-pipeline.md`.

## What the released model's streams show [Measured]

Six sessions of the authors' English model (3,425 frames, 39 turns, 724 word pieces, 546 groups), read in M0-11
(`docs/reports/M0-11-format.md`). The grammar above describes them: `replay` reports no violation in four sessions
and only `sequence ends inside a forced run` in the two that the client stopped inside a pause.

| Convention of this spec | In the released model's streams |
|---|---|
| SE, forced EPAD, first word piece | 39 of 39 turns |
| A pause is declared after a word piece | 510 of 512 pauses; 2 follow another pause, none follows an SE |
| A gap of at most 13 frames is one pause | 505 of 507 gaps; 2 are two pauses in a row (8 and 2 frames) |
| SS on the frame after the last word piece | 33 of 33 |
| A gap above 13 frames inside an utterance (`long_gap`) | no event: the longest gap has 11 frames |
| A group starts at the start of a unit | no group starts inside a word (0 of 63 pieces); 415 of 529 later word starts head one |
| Punctuation never starts a group | 92 of 93 marks head a group, at the end of the silence: `word, pause_m, mark, word` |
| A token lies LEAD = 3 frames before its sound | from the seventh word of a turn on: median 3 (mean 3.40, 300 group heads); first token of a turn: median 6 (4 to 8) |
| `se_offset` (spec 03) | 8 to 11 frames, median 10, over 24 turns after the user stopped, in the replays of M0-10; in the authors' own recordings of the same conversations the agent's first word ends a median 7.5 frames earlier |

Three of these rows differ from this format, and the format does not follow them
(`docs/decisions/0023-timing-not-copied.md`): a mark stays with the unit before it, so the pause is declared after
the mark; LEAD is 3 for every token, the first of a turn included; `se_offset` keeps its own starting values. The
authors' groups are English words (1.3 word pieces per group); ours are bunsetsu.

## Delegation and the script (plan v2, stage D)

In a conversation with a head (`07-serving.md`, "The head";
`docs/decisions/0101-the-script-as-text-between-two-frames.md`) three ids of the tokenizer join the 17:

| Token | Id | Where |
|---|---|---|
| delegate, `<tool_call>` | 151657 | `label[t] = fed[t]`: a word piece of the agent's stream, legal where SS is; class 6; the talker gets PAD |
| script-start, `<tool_response>` | 151665 | a position of text |
| confirmed, `</tool_response>` | 151666 | a position of text |

A position of text stands between two frames: the model reads the token's embedding alone, with no frame of
the user, no label and no step of the talker, and the next frame reads `fed[t-1]` as ever. The data follows the
runtime's rule (`saplex.serve.engines.script`):

- A delegated turn is `SE, EPAD, delegate, [a filler], gaps, [the reading], SS`: the mouth delegates with the
  first token of its turn, fills, and reads the script in spoken style. The filler ends with the comma `、`,
  which a pause follows as in every reply; a second filler stands behind that pause, three frames before its own
  sound as every word piece, and ends in the same way.
- 151665 stands before the first frame that is behind 8 quiet frames of the user and two frames or more behind
  the delegate; then the word pieces of the script (at most 40) as the head writes them, at most one position
  between two frames; 151666 behind the last one of a whole script.
- The mouth reads from the first tokens: the word piece in frame `t` of the reading needs only tokens of the
  script whose positions stand before a frame `<= t`.
- A script that the user's next turn overtakes ends without 151666, and the delegation goes over to that turn:
  its script starts with a new 151665, and the mouth's turn there is `SE, EPAD, [a filler], gaps, [the reading],
  SS` without delegate, which the runtime does not allow in a turn that is delegated (`Mask.asks`). Without a
  script (the head failed, a turn over 32 s) nothing is fed and the mouth gives a holding answer.

## Invariants (each one is a test)

| # | Invariant |
|---|---|
| I1 | `replay(label, fed)` returns no violation for every built sequence |
| I2 | Frame 0 is (IGNORE, SS) |
| I3 | SE is always followed by one forced (IGNORE, EPAD) frame |
| I4 | `pause_m` occupies exactly m+1 frames and feeds PAD x m then EPAD (pause_0 feeds EPAD) |
| I5 | Frames of a turn are contiguous and strictly increasing; tokens keep their order |
| I6 | No token is more than `lag_tok` frames after `real[i]` (as raised by the planner) |
| I7 | The planner terminates on every input, including `real = [10, 11, 32]` with candidates {1, 2} |
| I8 | Gaps of 1 to 60 frames are legal in both encodings (13, 14, 26, 27 and 40 are regression cases) |
| I9 | Empty input and a turn that would start before frame 1 are rejected with a reason |
| I10 | After a barge-in cut the sequence is legal; the SS it places is at or after `max(c_f, u0_f + 2)` and not on a forced frame (a cut inside an `SS ... SE` silence places none) |
| I11 | `[SS, SE, word, SS]` (no EPAD) is rejected by `replay` |
| I12 | With the same legal samples, `Feed` and the upstream `EventFeed` (set up as the released engine does: `events_in_input=True`, silent before frame 1) hold the same state and feed the same token on every frame, and built timelines have no violation in the upstream `validate_stream` (marker `upstream`: not in `make check`; CI runs it in a step of its own in the job `check`) |
