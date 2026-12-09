# M7-B5 The streaming ear: a student of the thinker's own audio encoder

Code: spec 04, "Streaming ear". No human listened (nothing here is by ear). The adoption decision is the lead's.

## Lag (k = 1, one vector per 80 ms frame)
The stream is 40 samples (2.5 ms) late, so a step's last mel frame ends with the step's last sample. The frame of step t
reads the samples 1280 t - 1360 to 1280 t + 1279 at 16 kHz in its convolutions (165 ms) and 103 frames back (8.3 s) in
its layers, nothing behind the step. The Mimi ear's frame ends with the same sample: **no added lag**.
This holds for the encoder, not for the input of the runs below: their mel frames are the offline extractor's, whose
floor is the largest value of the whole clip less 8 (later audio too; one number, the clip's peak level). The code now
has the floor of a stream (`ear.mel`, the largest value so far; tested); the trained student is **not measured** on it.

## Training (run `M7-B5/20261209T122543Z`, one L40S)
| Fact | Value |
|---|---|
| Loss | D2 Eq. 4 (L1 + -log sigmoid(cos)) on the encoder's output behind `proj2` only (D2 names no layer); frame t against the teacher's position at or just before its centre (`ear.target`); trained parts and rates of D2's Table 6, the LoRA at scale 2 (rank 32, alpha 64); mel frames with the whole-clip floor; torch's generator not seeded in this run (fixed since) |
| Data | J-CHAT training parts only: 400.0 h (77,243 windows of 5 to 30 s, seed 0, of the 981.7 h of B2's parts); Common Voice 0 h, ReazonSpeech 0 h (their training audio is not stored, see below); never Basis |
| Leak check | `jchat.parts` + `configs/eval/heldout.json` ran over all 121 parts named (a held-out part or show raises; tested): none; the watched dev windows are of `/data/jchat/heldout/dev`, never trained on |
| Updates | 30,000 of 4 windows (D2's), 1.83 h, $4.80. A check of 300 first (`20261209T121908Z`): CER on 64 clips 46.6% to 24.4% |
| Memory | longest batch (4 x 30 s, backward pass, AdamW's state) 11.0 GiB, checked before the first update; peak 11.1 GiB of 44.4. No batch ran out of memory (one that does is skipped and counted). Checkpoint every 500 updates (1.8 min); a resumed run goes on with the optimizer's state (tested) |
| Distance, 32 training / 32 held-out dev windows (floor 0.313) | 500: 0.379 / 0.376; 10,000: 0.368 / 0.366; 30,000: 0.362 / 0.363: no gap |

## Ear alone (frozen thinker, native mode, no LoRA; run `M7-B5/20261209T141844Z`, one H200 job for all ears)
| Ear | CER cv-dev (200 clips) | less offline [95%] | CER jchat-dev (270) | less offline [95%] | facts of 51 | probe of 28 |
|---|---|---|---|---|---|---|
| offline encoder | 12.9% | | 30.1% | | 39 | 27 |
| student before training | 43.4% | +30.5 [+24.9, +37.0] | 39.6% | +9.5 [+4.8, +14.4] | 10 | 25 |
| student after 30,000 | **23.6%** | +10.7 [+5.5, +17.9] | **29.2%** | -0.9 [-3.3, +1.5] | 30 | 23 |
| student less the Mimi-ear arm `M7-B2/20261209T083402Z` at 12,000 (58.0% / 57.5% / 21) | | -34.4 [-44.8, -23.2] | | -28.2 [-32.3, -24.3] | | 23 to 21 |
| student less the same arm at 16,000 (58.8% / 59.3% / 25) | | -35.2 [-47.7, -22.8] | | -30.1 [-34.8, -25.8] | | 23 to 25 |

- Every student row was heard through the whole-clip floor (see Lag). Doubt: on a stream, silence before a clip's loudest frame is lower than the student ever saw; the rows of both students may move, the others not.
- Paired bootstrap over clips (`paired.cer_shift`). The rows of the arm were joined by hand: no committed code checked that the clips and their order are the arm's. `streaming_ear.py::table --run 20261209T141844Z --arm M7-B2/20261209T083402Z/measure-012000.json` (a CPU) now does; not run yet. The rates cannot change, the intervals against the arm could. The intervals of cer-jchat-dev take neighbouring windows as independent: about 1.2 to 1.4 times too narrow.
- One cv-dev clip with a runaway transcript (129 errors on 13 characters) is 4.4 of the 23.6 points. At 10,000 updates (`20261209T131104Z`): 20.5% / 29.8% / 25 of 51 / 24 of 28; 10,000 to 30,000 on cv-dev +3.1 [-1.7, +11.1].
- Probe: the user's audio of the same 28 records through the ear into the thinker's own prompt, no LoRA (as `train_thinker.py::answer` asks its own ear), scored by `scoring.facts`; the arms answer through Mimi with their LoRA.
- The owner's 42/60 and 34/60 are on a set that no longer exists: `facts-common-voice-dev` was pruned to 51 items today.

## Time (run `M7-B5/20261209T124547Z`, H200, batch 1, 6 conversations of 60 s, ms per engine step)
| Engine | unpaced p50 / p99 | paced p50 / p99 (3 conversations) | ear part p50 | outputs = first |
|---|---|---|---|---|
| M7-A5 engine, Mimi ear | 50.2 / 53.7 | 50.4 / 54.9 | 2.7 | (first) |
| + student beside Mimi | 52.9 / 60.5 | 54.0 / 58.1 | 5.1 | yes |
| student alone (Mimi's encoder does not run) | **48.4 / 53.0** | **48.4 / 52.6** | 2.5 | yes |

The student's step alone (a CUDA graph of its own: frame to 16 kHz, log-mel of 8 frames, 32 layers on a fixed state, bf16)
is p50 2.35, p99 2.36. It adds 2.4 ms; dropping the user's Mimi encoding saves 2.6 ms: net under 1 ms, below the spread
between jobs (the same engine: p50 47.9 and 50.2). A first run (`20261209T122118Z`) kept wrong codes; fixed.
Timed with the offline encoder's weights, all bf16, and no floor under the mel: a served student needs its LoRA folded
into the weights and everything in bf16 (not written), and the floor of a stream (a few small kernels more; not timed).

## Bar
| Line | Result |
|---|---|
| 1a. CER on cv-dev lower than the best Mimi-ear arm, paired 95% interval off zero | **pass** against both checkpoints with the whole-clip floor of the offline extractor (looks ahead); the floor of a stream **not measured**; the pairing with the arm by hand |
| 1b. Probe of 28 not lower than the arm's | **pass** against 12,000 (23 to 21); **miss** against 16,000 (23 to 25); with the whole-clip floor |
| 2. Engine step p99 under 80 ms with the student alone | **pass**: 53.0 unpaced, 52.6 paced (also under the 64 ms target) |
| 3. Streaming tests pass, no held-out data used | **pass** (`tests/model/test_ear.py`, CI, now with the mel of a stream; leak check above) |

## What else reads the user's Mimi codes, and what the builds kept of the user's audio (audit of 2026-12-09)
At serving only the thinker's ear (`codes_to_uemb`) and the session record (`record.user_codes`); the talker takes zeros.
In training every loader builds the user stream from stored `user_codes` (`thinker_data` 1a/1b/2, `duplex_data` 3b/4,
the shards): a thinker on the student needs the user's 16 kHz wave of every training set.

| Kind | 16 kHz wave of the user | Size |
|---|---|---|
| Common Voice 1a windows | lost: codes only, no clip names | 266,508 clips, about 274 h |
| ReazonSpeech 1a windows | lost: codes only, no clip names | 569,486 clips |
| 1b current `M4-03/20261207T141918Z` | Common Voice and ReazonSpeech share lost; turns share recomputable | 16,000 utterances |
| J-CHAT windows (1a) | kept: `audio.flac` per part | 981.7 h, 189,909 windows, 121 training parts (counted here; the audit named the 6.43 h pilot only) |
| Dialogue records (turns 1a, 1b old, single turns, 3b, 4a, 4b, A3, A4) | recomputable: `audio.flac` at 24 kHz, user on channel 0 | 22,469 turns; 8,952 single turns and 5,077 dialogues (about 130 h); 4a 15.6 h; 4b 40.5 h |
| Fresh questions of B4, Basis | kept since pull request #206 (B4 16 kHz, Basis 24 kHz channel 0) | 34,000 utterances planned; Basis not built |

A 1a on the student could train today, with no rebuild, on J-CHAT 981.7 h (and the user turns of the dialogue records by resampling); Common Voice 0 h, ReazonSpeech 0 h.

## Differs from the amendment, and gaps
- J-CHAT alone; one L40S; the loss on the output only; the teacher has 13 positions a second and the student 12.5 (`ear.target`); the convolutions read the last 8 k + 8 mel frames, not 104 (the same positions, tested).
- Training and measures heard whole clips with the offline extractor's floor (see Lag); the floor of a stream is built and tested, not measured, and the stored model was not trained on it. A streaming 24 to 16 kHz resampler and the folding of the LoRA are not built. The timing has linear interpolation in the resampler's place; the thinker does not read the student's vector there.
- Extra: the measure at 10,000 updates, the first timing run, one measure job that ended on its own layer check (fixed). All of M7-B5: about $12.9 at list price of the $50.

## Recommendation
Before adopting, measure the stored student on the mel of a stream (`streaming_ear.py::measure --model
M7-B5/20261209T122543Z/model.pt`, one H200, then `::table` with the arm's file): bar 1 holds for a stream if the CER
stays under the arm's with the interval off zero and the probe at 21 or more; if it moves, train on that mel (`::train`,
$4.80) and measure again. With the whole-clip floor: every line passes against 12,000; against 16,000 the probe misses
by 2 of 28 items, as much as the ears of this table differ among themselves (27, 25, 23), and the student transcribes
34 points better than either checkpoint with no lag and no time. On read speech it is not the offline encoder yet (23.6% against 12.9%, facts 30
against 39) while on J-CHAT, the only audio it was taught, it is: read speech in its training data comes before a 1a on it.
