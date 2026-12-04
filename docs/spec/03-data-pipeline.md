# 03 Data pipeline

Quantities, sources and rationale: `design-plan.md` section 5. This file fixes schemas and rules.

## Records

```python
@dataclass
class Utterance:
    role: str  # "user" | "agent"
    display: str  # text as written
    reading: str  # kana reading, fixed at script time for numbers, counters, dates, names
    token_ids: list[int] | None  # agent only: IDs saved when the frozen thinker generated the reply
    kind: str  # question | statement | trailing | short | backchannel | stop_phrase
    voice: str  # voice id (designed voices only)


@dataclass
class TokenTiming:  # agent utterances
    onset_s: list[float]  # audio onset per token (tokens that cannot be separated share an onset)
    bunsetsu_starts: list[int]  # token indices, tier 1 candidates
    morph_starts: list[int]  # token indices, tier 2 candidates
    confidence: float


@dataclass
class DialogueMeta:  # meta.json of one shard record
    id: str
    split: str  # train | dev | sealed
    stage: list[str]
    seed: int
    frames: int
    persona: str
    agent_voice: str
    user_voice: str
    noise_dbfs: float
    events: list[dict]  # user_turn, agent_turn, barge_in, user_aizuchi, agent_backchannel
    heard_tokens: dict[str, list[int]]  # per cut agent turn: fed count, heard count
    gen: dict[str, str]  # model, TTS, aligner and code revisions
    rights_id: str
```

Arrays per record: `user_codes.npy` int16 [T, 8], `agent_codes.npy` int16 [T, 8], `fed.npy` int32 [T],
`label.npy` int32 [T], `cls.npy` uint8 [T] (0 ignore, 1 PAD, 2 word piece, 3 pause, 4 SS, 5 SE).
Records are packed as WebDataset tar shards. Audio is kept for 5% of records and for all evaluation records.

The three classes are `saplex.datagen.schema`. A record holds text, token IDs, times, counts and ids; audio and
arrays stay in the files beside it. `to_json()` gives one line of JSON (ASCII, the fields in their order) and
`from_json(text)` gives the record back, so a file of records has one line per record. A record is checked when
it is made and again when it is written (an attribute that is no field is refused then too), and `from_json`
accepts only records that `to_json` can write: the same fields, types and rules. Anything else raises
`ValueError` with the class and the field: an unknown field, a missing field, a value of another type, a broken
rule of the list below. Types are exact: a bool is no int, an int is no float (`1.0`, not `1`), a float is
finite, a list is no tuple, the keys of a dict are strings, and a NumPy number is none of them (convert it first).

- `Utterance`: `role` and `kind` are one of the values named. `token_ids` is a list for the agent and null for
  the user.
- `TokenTiming`: `onset_s` has one time per token of `Utterance.token_ids`, in seconds from the start of the
  audio of the utterance; the times start at 0 or later and never go back. `bunsetsu_starts` and `morph_starts`
  are the tier 1 and the tier 2 of `saplex.text.segment.candidates` (`02-stream-format.md`, "Group planning"):
  rising token indices from 1, and no index in both. `confidence` is 0 to 1.
- `DialogueMeta`: `split` is `train`, `dev` or `sealed`, the three sets of `06-evaluation.md`. `frames` is T, the
  length of the arrays. `noise_dbfs` is the level of the room tone in dBFS. Every event is an object whose `type`
  is one of the five names; its other keys belong to the timeline composer (frames end in `_f`; `design-plan.md`
  section 5.7 shows them). `heard_tokens` has one item per agent turn that was cut: the index of the turn's
  `agent_turn` in `events`, written as a decimal string, gives `[fed, heard]` with `0 <= heard <= fed`. `gen`
  maps a name (`tts`, `aligner`, `code_rev`, ...) to a revision. `rights_id` is the `id` of a row of the rights
  register.

## Text generation

- User side: Gemma 4 31B with topic, persona and style prompts; spoken Japanese, no ASCII, kanji numerals.
- Agent side: the **frozen Qwen3-Omni thinker itself** in text mode with the Japanese persona
  (`configs/persona_ja.txt`). Save the generated token IDs; never re-tokenize the reply.
- Filters: 1 to 2 sentences and at most 60 tokens; allowed characters only; no lists, brackets or stage
  directions; chat special tokens stripped from the saved IDs; near-duplicates capped.
- The allowed characters include the zero 〇, so a reply may write a number digit by digit (一一〇番, 二〇二六年).
  The dictionary reads 〇 as レー where it takes it for a digit (一一〇番 gives イチイチレーバン) and gives it no
  reading where it takes it for a symbol (それは〇です); the reading of such a number (ひゃくとおばん) is fixed
  at script time like that of every number (`docs/decisions/0015-zero-in-charset.md`).

`saplex.datagen.filters.accept_reply(text, token_ids, spec)` applies the filter to one reply and returns
`(kept, reason)`. `spec` is a `ReplySpec`: the ordinary tokens of the thinker by ID
(`saplex.text.mask.token_bytes`) and the replies kept so far. A reply is compared with the rules in this order,
and `reason` names the first one it breaks (empty if it breaks none):

| Reason | Rule |
|---|---|
| `special_token` | every ID is an ordinary token: the end of the turn is stripped before the reply is saved, and no other chat special token and no row of the LM head without a token is among the IDs |
| `tokens` | at most 60 IDs |
| `token_ids` | the bytes of the IDs are the UTF-8 of the text: nothing was tokenized again or normalized, and the last ID leaves no character open |
| `list_or_bracket` | no line starts with a list marker (a bullet, or a number with a stop) and the text has no bracket; 「」 are quotation marks of the allowed set. A stage direction is caught here by its brackets or below by its characters |
| `characters` | allowed characters only (`saplex.text.charset`), and kana wherever there is kanji: Chinese text can be written with allowed characters alone |
| `sentences` | 1 or 2 sentences, counted as the parts between 。！？ |
| `duplicate` | not the text of a kept reply, both as `saplex.text.cer.normalize` gives them |
| `opening` | at most 3 kept replies start with the same 12 IDs. The plan gives the 12 and no count: 3 is a starting value |

`accept_reply` counts nothing. `keep_reply(text, token_ids, spec)` counts a reply once it is kept, so a reply
that is dropped after the filter (for its reading) does not count against the two rules on duplicates.

## Alignment and token onsets

1. Word-level times from Qwen3-ForcedAligner (Japanese is segmented internally with nagisa; the caller
   cannot choose units) [Code].
2. Phone-level times from the Montreal Forced Aligner (`japanese_mfa`) for timing inside words.
3. Keep the mapping spelling <-> reading <-> morphemes <-> tokens as many-to-many spans
   (`一人` reads `ひとり`, `20日` reads `はつか`). A token's onset is the onset of the reading interval that
   corresponds to its character span. Tokens that split one character, or that fall inside a word whose
   reading cannot be divided, share one onset.
4. Agreement of group onsets between the two aligners within +-1 frame must be >= 90%; low-confidence
   utterances are rejected.

## Timeline rules (two channels, 24 kHz)

| Element | Rule |
|---|---|
| Lead-in | 0.5 to 2 s of silence at the start |
| Response delay | `se_offset` drawn per ending type: clear median 2 (0..6), trailing median 6 (3..12) frames. Starting values, tuned in M3; in the replays of M0-10 the released English model waits 8 to 11 frames, median 10, while the agent of the authors' own recordings of the same conversations is about 7 frames earlier (M0-11, decision 0023) |
| Next user turn | 0.3 to 1.5 s after the agent's audio ends; 5% long gaps of 2 to 4 s |
| Thinking pause | 0.6 to 2.5 s inside a user utterance after a filler or a non-final form; synthesize the whole utterance once, then cut and insert silence |
| Barge-in (4a) | probability 0.35 per answer; user starts at 35 to 70% of the answer; cut after 0.8 to 1.3 s of overlap |
| Short stop phrase | 15% of barge-ins are under 1 s ("ちょっと待って") |
| User backchannel | probability 0.30 on answers of 3 s or more; the answer continues unchanged |
| Minimal pairs | 15% of 4a: same opening, different continuation ("うん" versus "うん、待って、...") |
| Agent backchannel (4b) | on 20 to 40 s user monologues, 0.1 to 0.5 s after 40 to 60% of clause ends; SE, EPAD, 1 to 2 tokens, SS |
| Room tone | 3b: -75 to -45 dBFS; 4a/4b: -78 to -63 dBFS, colored noise |

## Barge-in on the data side

1. Fix the audio facts first: user start `u0`, cut time `c`. Move `c` to a group boundary if one lies in range;
   then the tokens fed equal the tokens heard.
2. `rows, kept_tokens, ss_frame = cut_for_barge_in(rows, u0_f, c_f, spec)` with `c_f = round(c / 0.08) - LEAD`
   (the three values are described in `02-stream-format.md`).
3. Cut the agent's audio with a 30 ms fade at `(ss_frame + LEAD) x 0.08`. Tokens fed but not fully voiced are
   recorded as not heard; drop examples with more than 2.
4. Zero tokens kept: no agent audio in that turn. User starts before SE: not a barge-in, inject nothing.
5. An LLM judges whether the next user utterance and later answers are consistent with the history **as
   heard**. If not, regenerate from that point and re-synthesize only those turns.
6. Controls (no cut) go through the same cut-and-fade processing so that artifacts do not reveal the label.

## Quality gates

| Check | Threshold | On failure |
|---|---|---|
| Grammar: `replay` on every record | 0 violations | drop, fix the cause |
| Tokens more than 1 frame late | <= 1% over the dataset | revisit planner weights |
| Agent kana CER (ASR round trip) | <= 0.10; also log the error from kana-direct recognition | re-synthesize, drop after 3 tries |
| User kana CER | <= 0.20; not applied to items under 1 s (judge by length, level, allowed word) | same |
| Audio length versus frame count | within 2 frames | drop |
| Speech energy before the first word | none | drop |
| Split leakage (speaker, script family, parent dialogue) | 0 | regenerate |
| Channel order and decoding | tone test passes; no U+FFFD | drop |
| Rejection rate by kind and by voice | no kind or voice far above the rest; overall <= 5%, any slice <= 10% | fix before scaling |

Filtering ASR and evaluation ASR are different systems.

## Manifest and rights register

`saplex.datagen.manifest` has the two rows. Both are records like the three above: one line of JSON per row, the
same checks, the same errors.

```python
@dataclass
class Entry:  # one row of the manifest: one record of a shard
    id: str  # DialogueMeta.id
    split: str  # train | dev | sealed
    speaker: str  # the user side: the id of a designed voice or the speaker of a recording
    family: str  # script family
    parent: str | None  # the id of the dialogue that this record is a variant of


@dataclass
class Rights:  # one row of the rights register: one asset
    id: str  # what DialogueMeta.rights_id names
    source: str  # where the asset comes from: a corpus and its release, or the models that generated it
    license: str
    terms: str  # what the distributor asks beyond the license; empty if nothing
    training: bool
    hosted_inference: bool
    public_playback: bool
    weight_release: bool
```

Splits are by group: no speaker, no script family and no parent has records in two splits.

- **Speaker**: who is heard on the user channel, a designed voice (its voice id) or the speaker of a recording.
  The voice of the agent is no group: it is the one voice of the product (two at most) and speaks in every split
  (`docs/decisions/0026-split-groups.md`).
- **Script family**: the scripts that share written text: a script, the minimal pairs with its opening, the
  continuations regenerated after a barge-in, the single-turn items cut from it. The text generation gives every
  script its family id.
- **Parent**: the dialogue that a record is a variant of (the same dialogue with other noise, with a barge-in,
  with a backchannel, or a window cut from it). It is always the dialogue that is no variant itself, and that
  dialogue has `null`.
- A recording session becomes the fourth group when the first recordings enter a manifest; generated data has
  none.

`check_splits(manifest)` takes the entries and returns one line per problem, an empty list if there is none
(as `saplex.locks.verify`). A leak names the group, the splits and the first record of the group in each:
`speaker u001: in dev (d3b-000007), train (d3b-000001)`. A parent that is a variant itself is a problem too
(`parent d4a-000001: is a variant itself, named by d4b-000007`), because its own parent would not be compared.
The rule is enforced in CI on the manifest: a manifest that the repository holds is checked with `check_splits`
by a test, and the task that commits the first one adds that test; until then CI tests the function. The job
that writes a manifest calls it too and stops on a line (the gate "Split leakage").

The rights register has one row per asset. A row says yes or no to each of the four uses: training, hosted
inference, public playback, weight release. An asset without an answer to one of them has no row, and no record
can name it. The answers come from the terms of `08-costs-licenses-risks.md`; the register gets its first row
with the first generated asset.
