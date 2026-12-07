# M0-07 Density simulation with the official tokenizer

## Purpose

Appendix D of `docs/spec/design-plan.md` measured the Japanese token density and the behavior of the group
planner with a tokenizer rebuilt from llama.cpp's vocabulary file. This report repeats the measurement with the
tokenizer files of the thinker, `Qwen/Qwen3-Omni-30B-A3B-Instruct`, and with the planner and the text rules of
the package (`saplex.stream`, `saplex.text`) in place of the script's own copies (plan item P0-7).

Result in short: the official tokenizer gives the same tokens as the rebuilt one, and the script of the plan
prints the table of Appendix D again. The numbers below differ from it only through the candidate rule of
`saplex.text`, which no longer lets a group start inside a character. With that rule a bunsetsu that begins
with a character split over two tokens (14 of 509 bunsetsu boundaries) usually loses its group boundary.

Since then the owner has chosen another bunsetsu rule (issue #28), which cuts the 91 sentences into 641
bunsetsu where Appendix D and the first run had 600. The simulation was run again with it: the section "Run
again with the owner's bunsetsu rule" has the numbers of the package as it is now. The sections before it keep
the first run, because only that run can be compared with Appendix D one to one.

## Method

| Item | Value |
|---|---|
| Code | `scripts/density_sim.py` at commit `0ca29e8`; run again at commit `7d4568c` |
| Sentences | `tests/fixtures/sentences_ja.txt`, the 91 hand-written replies of Appendix D, unchanged (sha256 `c7522166bcd6e257ca2df296085f50f2d73378ed824fad0273339803ffb57563`) |
| Tokenizer | `Qwen/Qwen3-Omni-30B-A3B-Instruct`, revision `26291f793822fb6be9555850f06dfe95f2d7e695` |
| Timing | synthetic: a mora lasts 1/rate s +-15%, a comma 0.15 to 0.35 s, a full stop 0.35 to 0.6 s; `random.Random(0)` for every rate |
| Rates | 6.5, 7.5, 8.5 and 9.5 morae per second |
| Bunsetsu rule | first run: the rule ported in M0-06 (`saplex.text.segment.bunsetsu_starts` at `0ca29e8`), 600 bunsetsu starts as in Appendix D. Run again: the rule that the owner chose in issue #28 (option B, design-plan 4.3.2), 641 starts |
| Planner | `plan_groups` with its default limits and weights |
| Machine | macOS 15.8.3 on arm64, CPU only; Python 3.12.8, tokenizers 0.23.3, fugashi 1.5.2, unidic-lite 1.0.8 |

The model repository has no `tokenizer.json`. Its tokenizer is three small files, downloaded on 2026-12-03 to a
directory outside this repository (no weights, nothing committed):

| File | Bytes | SHA-256 |
|---|---|---|
| `vocab.json` | 2,776,833 | `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910` |
| `merges.txt` | 1,671,839 | `599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3` |
| `tokenizer_config.json` | 7,344 | `dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670` |

```
pip install -e ".[dev,text,tokenizer]"
URL=https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/resolve/26291f793822fb6be9555850f06dfe95f2d7e695
mkdir -p "$TOK"                      # TOK: a directory outside the repository
for f in vocab.json merges.txt tokenizer_config.json; do curl -sSL --fail -o "$TOK/$f" "$URL/$f"; done
shasum -a 256 "$TOK"/*
python scripts/density_sim.py "$TOK" tests/fixtures/sentences_ja.txt
```

The last command runs in 0.5 s and prints the density line and four planner rows: at commit `0ca29e8` the rows
marked "this run" below, from commit `7d4568c` on the rows marked "owner's, 641 starts" of the section "Run
again with the owner's bunsetsu rule".

### How the tokenizer was checked

`scripts/density_sim.py` builds the tokenizer from `vocab.json` and `merges.txt` with the `tokenizers` package
alone, the way `Qwen2Tokenizer` of transformers 5.12.1 does (byte-level BPE, NFC normalizer, the same split
pattern). It does not add the 33 special tokens of `tokenizer_config.json`; the sentences hold none.

The reference was `AutoTokenizer.from_pretrained` of transformers 5.12.1 (the 5.12.x of design-plan section
11.1) with the tokenizers 0.22.2 that pip resolves for it, installed in a scratch directory and pointed at the
three files. It loads a fast `Qwen2Tokenizer` with 151,676 ids, and `<|audio_pad|>` is 151675. Token ids and
char offsets of the script's tokenizer were compared with it line by line:

| Text | Lines | Tokens | Lines that differ, tokenizers 0.23.3 | Lines that differ, tokenizers 0.22.2 |
|---|---|---|---|---|
| The 91 sentences | 91 | 1,834 | 0 | 0 |
| 12 lines written for this check: English, digits, half-width kana, decomposed kana, emoji, blanks, a URL | 12 | 211 | 0 | 0 |

## Results

### Token density

| | Appendix D (rebuilt tokenizer) | This run (official tokenizer) |
|---|---|---|
| Tokens per mora | 0.579 | 0.579 (1,834 tokens / 3,165 morae) |
| Tokens per character | 0.619 | 0.619 (1,834 tokens / 2,964 characters) |

Tokens per elapsed second (groups per second x tokens per group) are 3.2, 3.6, 4.0 and 4.4 at the four rates,
against 12.5 frames per second.

### Planner, per token

"Appendix D" is the table "Recomputed with the v1.2 planner" of the plan. Late and advance are counted for
every token against the frame it wants (audio onset - LEAD), in frames of 80 ms.

| Rate (morae per second) | Source | Groups per second | Tokens per group | Tokens late by 0 / 1 / 2 frames | Advance (median / p90 / p99 / max, frames) | Bunsetsu boundaries dropped | Morpheme boundaries used | Gaps above 13 frames (SS ... SE / chained pauses) | Sentences rejected | Most common pause range |
|---|---|---|---|---|---|---|---|---|---|---|
| 6.5 | Appendix D | 1.27 | 2.54 | 99.9% / 0.1% / 0% | 2 / 6 / 9 / 18 | 3.1% (15/483) | 163 | 5 / 0 (of 631) | 0/91 | 3 to 7 |
| 6.5 | this run | 1.25 | 2.58 | 99.84% / 0.16% / 0.00% | 2 / 6 / 9 / 18 | 2.6% (12/468) | 165 | 5 / 0 (of 621) | 0/91 | 3 to 7 |
| 7.5 | Appendix D | 1.34 | 2.73 | 99.9% / 0.1% / 0% | 2 / 6 / 9 / 16 | 3.1% (15/483) | 114 | 5 / 0 (of 582) | 0/91 | 2 to 6 |
| 7.5 | this run | 1.32 | 2.77 | 99.89% / 0.11% / 0.00% | 2 / 6 / 9 / 16 | 2.8% (13/468) | 117 | 5 / 0 (of 572) | 0/91 | 2 to 6 |
| 8.5 | Appendix D | 1.39 | 2.90 | 99.9% / 0.1% / 0% | 1 / 5 / 8 / 14 | 3.1% (15/483) | 74 | 4 / 0 (of 542) | 0/91 | 1 to 5 |
| 8.5 | this run | 1.38 | 2.93 | 99.89% / 0.11% / 0.00% | 1 / 5 / 8 / 14 | 2.8% (13/468) | 79 | 4 / 0 (of 534) | 0/91 | 1 to 5 |
| 9.5 | Appendix D | 1.46 | 3.03 | 99.9% / 0.1% / 0% | 1 / 5 / 8 / 12 | 3.1% (15/483) | 47 | 1 / 0 (of 515) | 0/91 | 1 to 5 |
| 9.5 | this run | 1.44 | 3.07 | 99.95% / 0.05% / 0.00% | 1 / 5 / 8 / 12 | 3.0% (14/468) | 52 | 1 / 0 (of 506) | 0/91 | 1 to 5 |

Late tokens as counts, of 1,834 tokens per rate:

| Rate | Appendix D script: on time / 1 frame late / 2 frames late | This run |
|---|---|---|
| 6.5 | 1,833 / 1 / 0 | 1,831 / 3 / 0 |
| 7.5 | 1,833 / 1 / 0 | 1,832 / 2 / 0 |
| 8.5 | 1,833 / 1 / 0 | 1,832 / 2 / 0 |
| 9.5 | 1,833 / 1 / 0 | 1,833 / 1 / 0 |

No token is more than 1 frame late, no sentence is rejected, every gap above 13 frames follows punctuation, and
all 364 turns built with `build_agent_turn` pass `replay`.

### Differences above 10%

| Value | Rate | Appendix D | This run | Change |
|---|---|---|---|---|
| Tokens 1 frame late | 6.5 | 1 | 3 | +200% |
| Tokens 1 frame late | 7.5 | 1 | 2 | +100% |
| Tokens 1 frame late | 8.5 | 1 | 2 | +100% |
| Bunsetsu boundaries dropped, as the column counts them | 6.5 | 15 of 483 (3.1%) | 12 of 468 (2.6%) | -20% (share -17%) |
| Bunsetsu boundaries dropped, as the column counts them | 7.5 | 15 of 483 (3.1%) | 13 of 468 (2.8%) | -13% (share -11%) |
| Bunsetsu boundaries dropped, as the column counts them | 8.5 | 15 of 483 (3.1%) | 13 of 468 (2.8%) | -13% (share -11%) |
| Morpheme boundaries used | 9.5 | 47 | 52 | +10.6% |
| Bunsetsu boundaries of the text at which no group starts (not a column of Appendix D, see below) | all | 41 of 509 (8.1%) | 53 to 55 of 509 (10.4% to 10.8%) | +29% to +34% |

Every other value of the table differs by less than 7%: the largest are the morpheme boundaries used at 8.5
(+6.8%) and the bunsetsu boundaries dropped at 9.5 (-6.7%); groups per second and tokens per group move by 1.5%
at most; the advance quantiles, the gaps above 13 frames, the rejections and the pause ranges are equal.

### Where the differences come from

Three runs separate the causes.

| Run | Result |
|---|---|
| The script of the plan, unchanged (`reference/density/density_sim.py` and `reference/stream_ref.py` of commit `995e90b`), on the official tokenizer | Prints every number of the Appendix D table |
| `scripts/density_sim.py` with the candidate rule of the old script patched in, official tokenizer | The same raw counts as the old script at all four rates (tokens, groups, seconds, late counts, advance quantiles, candidates, pause histogram) |
| The same comparison with four fake tokenizers at six rates | 24 of 24 runs equal, with rejected sentences, tokens 2 frames late and chained pauses among them |

- **Official tokenizer against the rebuilt one: no difference.** The same 1,834 tokens, and the old script
  gives the plan's numbers on it.
- **The port to `saplex.stream` and `saplex.text` (planner, builder, morae, pooled statistics): no difference.**
- **The candidate rule: all of the difference.**

The Qwen vocabulary is byte-level and splits some characters over two tokens: 毎 is two tokens, and 楽しそ is one
token that ends with the first two bytes of そ, followed by a token for its last byte. `tokenizers` gives such a
second token a span that starts where the character starts, so the old script made it a candidate whenever a
bunsetsu or a morpheme starts with that character. On the 91 sentences 29 tokens start inside the token before
them, and 17 of the old script's 1,089 candidates sat on such a token. `saplex.text.segment.candidates` (M0-06)
never makes them candidates, which leaves 1,072:

| Removed candidates | Number | What the old script did with them |
|---|---|---|
| Second token of a split character with which a bunsetsu starts (for 13 of them the first token of the character is a candidate as well; for 1 the first bytes of the character end the token before) | 14 | Started a group there at every rate: 14 of its 606 to 722 groups began in the middle of a character |
| Second token of the first character of a sentence (offset 0, counted as a bunsetsu boundary) | 1 | Never used: one of the 15 "dropped" boundaries of Appendix D |
| Second token of a split character with which another morpheme starts | 2 | Never used |

Both tokens of a split character want the same frame, and the tokens of a group sit on consecutive frames. A
group that starts with such a character therefore has its second token 1 frame late (`w_late` = 8), while
giving up the boundary costs `w_drop` = 2. The old script avoided both by leaving the first bytes of the
character at the end of the group before and starting the new group with the rest of the character. Counted on
the text, for the 509 bunsetsu boundaries inside the 91 sentences:

| Bunsetsu boundary | Number | Appendix D script | This run (6.5 / 7.5 / 8.5 / 9.5) |
|---|---|---|---|
| Inside a token of several characters | 40 | no group can start | no group can start |
| First character is one token | 455 | 454 start a group, 1 dropped | the same |
| First character is split over two tokens | 14 | 14 start a group inside the character | 12 / 13 / 13 / 14 without a group start; 2 / 1 / 1 / 0 start a group whose second token is 1 frame late |
| Without a group start in all | 509 | 41 (8.1%) | 53 / 54 / 54 / 55 (10.4% to 10.8%) |

So the column "Bunsetsu boundaries dropped" went down only because the old script counted candidates that are
not boundaries: 13 first tokens that it passed over for the second token of the same character, and the one
at offset 0. On the text the planner now gives up 12 to 14 more bunsetsu boundaries than before. The groups
on both sides merge (8 to 10 fewer groups) or are cut at a morpheme boundary nearby (2 to 5 more), which is
the +10.6% at 9.5. Every late token of both runs is the second token of a split character: 1 at the start of
a sentence in both runs, and the 2 / 1 / 1 / 0 of the table in this run.

## Run again with the owner's bunsetsu rule

Everything above was measured with the bunsetsu rule ported in M0-06, which attaches a verb or adjective that
UniDic tags 非自立可能 to the unit before it after any particle. The owner answered issue #28 with "Rule: option
B. Please apply it in a follow-up pull request that also updates design-plan 4.3.2 and re-runs the density
report of M0-07." Under option B such a word attaches only after て or で, or directly after a verb, adjective
or auxiliary; after any other particle it starts a bunsetsu (映画を|見に|行く). The simulation was run again on
2026-12-03 at commit `7d4568c`, which holds that rule, with the command of "Method", the three tokenizer files
of the first run (their SHA-256 values checked again), the same seed, machine and package versions.

The rule adds 41 bunsetsu starts on the 91 sentences and removes none: 641 in place of 600, of which 550 in
place of 509 lie inside a sentence. Tokens, morae and characters are the same, so the token density (0.579
tokens per mora, 0.619 per character) and the 3.2 to 4.4 tokens per elapsed second do not move. The 1,072
candidates sit on the same tokens: 25 that were tier 2 are tier 1 now (493 in place of 468), and the other 16
new boundaries lie inside a token.

| Rate (morae per second) | Bunsetsu rule | Groups per second | Tokens per group | Tokens late by 0 / 1 / 2 frames | Advance (median / p90 / p99 / max, frames) | Bunsetsu boundaries dropped | Morpheme boundaries used | Gaps above 13 frames (SS ... SE / chained pauses) | Sentences rejected | Most common pause range |
|---|---|---|---|---|---|---|---|---|---|---|
| 6.5 | ported, 600 starts | 1.25 | 2.58 | 99.84% / 0.16% / 0.00% | 2 / 6 / 9 / 18 | 2.6% (12/468) | 165 | 5 / 0 (of 621) | 0/91 | 3 to 7 |
| 6.5 | owner's, 641 starts | 1.27 | 2.54 | 99.84% / 0.16% / 0.00% | 2 / 6 / 9 / 18 | 2.6% (13/493) | 150 | 5 / 0 (of 630) | 0/91 | 3 to 7 |
| 7.5 | ported, 600 starts | 1.32 | 2.77 | 99.89% / 0.11% / 0.00% | 2 / 6 / 9 / 16 | 2.8% (13/468) | 117 | 5 / 0 (of 572) | 0/91 | 2 to 6 |
| 7.5 | owner's, 641 starts | 1.34 | 2.72 | 99.89% / 0.11% / 0.00% | 2 / 6 / 9 / 16 | 2.8% (14/493) | 104 | 5 / 0 (of 583) | 0/91 | 2 to 6 |
| 8.5 | ported, 600 starts | 1.38 | 2.93 | 99.89% / 0.11% / 0.00% | 1 / 5 / 8 / 14 | 2.8% (13/468) | 79 | 4 / 0 (of 534) | 0/91 | 1 to 5 |
| 8.5 | owner's, 641 starts | 1.40 | 2.88 | 99.89% / 0.11% / 0.00% | 1 / 5 / 8 / 14 | 2.8% (14/493) | 67 | 3 / 0 (of 546) | 0/91 | 1 to 5 |
| 9.5 | ported, 600 starts | 1.44 | 3.07 | 99.95% / 0.05% / 0.00% | 1 / 5 / 8 / 12 | 3.0% (14/468) | 52 | 1 / 0 (of 506) | 0/91 | 1 to 5 |
| 9.5 | owner's, 641 starts | 1.47 | 3.00 | 99.95% / 0.05% / 0.00% | 1 / 5 / 8 / 12 | 3.0% (15/493) | 42 | 1 / 0 (of 520) | 0/91 | 1 to 5 |

What moves: the planner starts 9, 11, 12 and 14 more groups at the four rates (721, 674, 637 and 611 against
712, 663, 625 and 597: +1.3% to +2.3%), and it cuts at a morpheme boundary 15, 13, 12 and 10 times less often
(-9% to -19%), since 25 morpheme starts are bunsetsu starts now. One gap above 13 frames at 8.5 morae per
second is gone. What does not move: the late tokens (3, 2, 2 and 1 of 1,834, none more than 1 frame),
the advance quantiles, the rejections (none), the pause ranges; every gap above 13 frames still follows
punctuation and all 364 turns pass `replay`.

On the text, the lost group starts at split characters stay as they were, with one more such bunsetsu:

| Bunsetsu boundary | Ported rule (6.5 / 7.5 / 8.5 / 9.5) | Owner's rule (6.5 / 7.5 / 8.5 / 9.5) |
|---|---|---|
| Inside the 91 sentences | 509 | 550 |
| Inside a token of several characters: no group can start | 40 | 56 |
| First character is one token | 455: 454 start a group, 1 dropped | 479: 478 start a group, 1 dropped |
| First character is split over two tokens | 14: 12 / 13 / 13 / 14 without a group start | 15: 13 / 14 / 14 / 15 without a group start |
| Without a group start in all | 53 / 54 / 54 / 55 (10.4% to 10.8%) | 70 / 71 / 71 / 72 (12.7% to 13.1%) |

The share without a group start rises because 16 of the 41 new boundaries lie inside a token, not because the
planner drops a larger share: the column "dropped" stays at 2.6% to 3.0% (13 to 15 of 493 against 12 to 14 of
468).

**These rows are no longer comparable one to one with Appendix D.** Appendix D and the first run cut the
sentences into the same 600 bunsetsu, so every difference between them had one cause, the candidate rule at
split characters. This run has 641, and a row now differs from Appendix D for two reasons at once: group starts
lost at split characters and tier-1 candidates gained after particles. They pull in opposite directions. Groups
per second (1.27, 1.34, 1.40, 1.47) and tokens per group (2.54, 2.72, 2.88, 3.00) are within 1% of Appendix D
(1.27, 1.34, 1.39, 1.46 and 2.54, 2.73, 2.90, 3.03); that is a coincidence, not a reproduction. For a
comparison with Appendix D use the first run; for what the package does now, this one.

## What this changes in the specs and the plan

- P0-7 asks that the numbers be close to Appendix D: they are, except at split characters. `pause_max = 12`
  and the 17 added tokens stay as they are, and nothing in the planner is changed here.
- New input for the tuning of the planner in M1-06: with the starting weights a bunsetsu that begins with a
  split character loses its group boundary (12 to 14 of 14 here, 2.4% to 2.8% of all bunsetsu boundaries; 13 to
  15 of 15 and 2.4% to 2.7% with the owner's rule),
  because the second token of the character counts as late. Whether such a group should start one frame early,
  whether that token should count as late at all, or whether losing the boundary is acceptable is a choice for
  that task; plan section 2.2 says that 22% of JIS level-1 kanji take two tokens.
- `docs/spec/design-plan.md`, section 2.2 and Appendix D: the caveat "tokenizer rebuilt from a vocabulary
  file" is closed, and Appendix D points to this report for the numbers under the current candidate rule. The
  synthetic timing stays the open caveat (M1 gate).
- `docs/spec/00-overview.md`, key numbers: the token density is now a measurement with the official tokenizer.
- `docs/spec/02-stream-format.md` needs no change: it already has the candidate rule.
- With the owner's rule (issue #28): design-plan 4.3.2 describes it, and Appendix D says that its tables have
  600 bunsetsu starts. No limit or weight of the planner was chosen from a number that moved, and nothing in
  the planner is changed.
- Kit corrections made with this task: the task text named a `tokenizer.json` that the model repository does
  not have, and Appendix D placed the sentences and the script under `scripts/density/`.

## What remains unknown

- **Real timing.** Mora durations and pauses are synthetic. Late tokens, advance and pause values on real TTS
  alignments are measured in M1-06.
- **Long silences.** The simulation treats every punctuation mark as a real silence, although its synthetic
  pauses last 0.15 to 0.6 s and spec 02 asks for 0.6 s or more. Under that rule the 1 to 5 gaps above 13 frames
  per rate would be chained pauses or be planned another way; real pause lengths decide.
- **Other text.** The 91 sentences are hand-written. Replies written by the LLM itself may hold more katakana,
  digits or Latin letters and have another density (M0-12 and the M1 data). How often a bunsetsu begins with a
  split character in such replies is not known either: here it is 14 of 509 (15 of 550 with the owner's rule).
- **The bunsetsu rule on other text.** The owner chose it in issue #28 with 20 hand-labelled sentences (boundary
  F1 0.958: 4 boundaries missed, 5 too many). How it cuts the replies of the LLM is not measured. Neither the 20
  labelled sentences nor the 91 sentences hold a te-form + は or も followed by a word tagged 非自立可能, so F1
  0.958 and the 641 starts do not measure the cut the rule makes there (座っても|いい, 撮っては|いけません), which
  the ported rule did not make and which the convention of the labels keeps as one bunsetsu; a rule that kept
  such a word attached gives the same numbers on both sets.
- **Advance.** A token is handed to the talker up to 12 to 18 frames before its wanted frame. Whether the
  talker's speech holds up under that is checked with the real talker.
- **The two older tables of Appendix D** (by grouping unit, and adaptive groups) came from scripts that are not
  in the repository and were not measured again.
- **Other `tokenizers` versions.** The candidate rule relies on the spans that `tokenizers` gives to the tokens
  of a split character. They were checked for 0.22.2 and 0.23.3 only.
