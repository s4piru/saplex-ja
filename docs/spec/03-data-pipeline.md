# 03 Data pipeline

Quantities, sources and rationale: `design-plan.md` section 5. This file fixes schemas and rules.

## Records

**Keep the user's audio (plan v2, B5).** Every data build keeps the user's side as the codec heard it, so that an ear
reading audio (16 kHz wave or log-mel) trains without new synthesis: `audio.flac` per record (24 kHz, channel 0; also
Basis records), or 16 kHz `audio.flac` per folder cut by `ends * 1280` (J-CHAT windows, fresh questions).

```python
@dataclass
class Utterance:
    role: str  # "user" | "agent"
    display: str  # text as written
    reading: str  # kana reading, fixed at script time for numbers, counters, dates, names
    token_ids: list[int] | None  # agent only: IDs saved when the frozen thinker generated the reply
    kind: str  # question | statement | trailing | short | backchannel | stop_phrase | monologue
    voice: str  # voice id (designed voices only)


@dataclass
class TokenTiming:  # agent utterances
    onset_s: list[float]  # audio onset per token (tokens that cannot be separated share an onset)
    bunsetsu_starts: list[int]  # token indices, tier 1 candidates
    morph_starts: list[int]  # token indices, tier 2 candidates
    pauses: list[int]  # token indices with a silence of 0.6 s or more before them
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
    events: list[dict]  # user_turn, agent_turn, barge_in, user_aizuchi, agent_backchannel, script
    heard_tokens: dict[str, list[int]]  # per cut agent turn: fed count, heard count
    gen: dict[str, str]  # model, TTS, aligner and code revisions
    rights_id: str
```

Arrays per record: `user_codes.npy` int16 [T, 8], `agent_codes.npy` int16 [T, 8], `fed.npy` int32 [T],
`label.npy` int32 [T], `cls.npy` uint8 [T] (0 ignore, 1 PAD, 2 word piece, 3 pause, 4 SS, 5 SE, 6 delegate).
Records are packed as WebDataset tar shards. Audio is kept for 5% of records and for all evaluation records.

`saplex.datagen.encode.encode` gives the two channels of a timeline to Mimi as one stream of two, in calls of
10 s, and returns the codes of each. `saplex.datagen.shards.write_shard(records, path, tone)` writes the files
of a record as `<id>.meta.json`, `<id>.<array>.npy` and `<id>.audio.flac` (channel 0 the user, channel 1 the
agent) and refuses an array that has not `meta.frames` rows or a value outside its type. The first sample of a
shard, `_tone`, is the tone test: the codes of `encode.tone()`, a rising note on the user's channel and nothing
on the agent's, made by the code that encodes the records. `read_shard(path)` gives the records back and raises
if the shard does not start with a tone test whose silent channel (one code of the first codebook in half of
the frames or more) is the agent's.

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
  rising token indices from 1, and no index in both. `pauses` are the tokens before which the aligner leaves
  0.6 s or more without a word (`sil_before` of the planner), rising indices from 1. `confidence` is 0 to 1.
- `DialogueMeta`: `split` is `train`, `dev` or `sealed`, the three sets of `06-evaluation.md`. `frames` is T, the
  length of the arrays. `noise_dbfs` is the level of the room tone in dBFS. Every event is an object whose `type`
  is one of the six names; its other keys belong to the timeline composer (frames end in `_f`; `design-plan.md`
  section 5.7 shows them). `heard_tokens` has one item per agent turn that was cut: the index of the turn's
  `agent_turn` in `events`, written as a decimal string, gives `[fed, heard]` with `0 <= heard <= fed`. `gen`
  maps a name (`tts`, `aligner`, `code_rev`, ...) to a revision, and `overlap_s` to the overlap of a build that
  was given one, or of a 4a build of `records` whose table's range is not M4-01's 0.8 to 1.3 s. `rights_id` is the `id` of a row of the rights register.

### Head records (plan v2, D2)

A head record teaches the mouth when to delegate and how to read the head's script (`07-serving.md`, "The head";
`02-stream-format.md`, "Delegation and the script"). It is a record as above, `meta.stage` is `["head"]`, with:

- **`script.npy`** int32 [P, 2], in every head record (P may be 0): a row `(frame, token)` for every position of
  text that the mouth is fed, in the order read. The position is read before the frame `frame` (behind the
  frame `frame - 1`: the number that `Beside.fed` keeps), `1 <= frame < T`, at most one position before a frame.
  The tokens of a script are 151665, its word pieces (at most 40) and 151666 behind a whole script; a script
  that the user's next turn overtakes, or that is given up, ends without 151666.
- **Streams.** `label` and `fed` have delegate (151657) in the frame where the mouth delegates, in the class 6
  of `cls`. A position has no frame: no row of the five arrays, no user codes, no label.
- **Events.** A `script` event for each script behind the others: `start_f`, `end_f` (the frames of its first
  and last row), `tokens`, `confirmed`. An `agent_turn` has `head`, the kind of the turn: `self` (not
  delegated), `read` (delegated and read), `cut` (the user speaks over the reading), `none` (delegated, no
  script: a holding answer), `early` (delegated while the user still speaks, then read); and `filler`, the
  word pieces of the filler with which a delegated turn starts (0 in `self`): the word pieces behind them are
  the reading, or the holding answer. `tokens` counts the word pieces of the turn without delegate.

`saplex.datagen.head.with_scripts(record, scripts)` makes the rows and the events from `(frames, tokens)` of each
script and refuses what the runtime cannot feed: a frame that is not later than the one before, more than 40
word pieces, a script whose frame is not two frames or more behind a delegate (since the 151666 before), a
delegate outside its class. `saplex.datagen.shards` writes and reads `<id>.script.npy` for a record that has
`script`; another record has none. A trainer reads a position where it stands: before the frame `frame` the row
of the token alone, no audio, no target; the frame still reads `fed[frame - 1]`.

**Head data** (`scripts/head_data.py`, `saplex.cloud.head_data`, `saplex.datagen.head`). A head record is made
over the first one to four exchanges of a training record of the user side (the folders of the stages `2` and
`3b` of a manifest, `--manifest`): the user's turns are its frames, bit for bit, and the frames between them are
frames of the same record that are quiet to the runtime's rule (peak at most 1/128); a record without eight such
frames gives none, and none that `configs/data/left_out.json` names is read (`user_side.left_out`). Five jobs, each of which goes on from what an earlier start wrote:

1. `write` (H200): the plan of every record (`head.plan`) and the scripts. The head hears the user's turns frame
   by frame through `Beside` and `script.advance`, the code that serves it, and keeps its own scripts as the
   turns before (a cut script as far as it was written). Between two frames it works as long as the served head
   does (`head_data.Served`: the slices of a kind take what they took in M7-D1, start within the budgets that
   `Beside.warm` set, behind the mouth's step of 50 ms), so a script that the user goes on behind (a pause that
   ends a turn of the rule) stays as far as the served head has written it; behind the last frame of a turn the
   head has all the time it wants. `served` checks this on the dev fact items that the served engine held (run
   `M7-D1/20261210T052200Z`). Gemma 4 31B
   then writes the reading of each script: spoken style, its numbers, times and names kept. A reading is kept if
   it passes the filters of a reply, has every number of the script with its counter and every proper name that
   the dictionary finds in it (`faithful`; a word in Latin letters is not checked; a reading in kana alone of a
   script with kanji is refused), and gets a kana reading.
   With `--folders`, the folders are named themselves; with `--after <runs>`, no source record that the plans of
   those runs hold is planned again (another set of the same folders). A folder of the fresh questions of stage 1b
   (`M7-B4/<run>/train-NNN`, never `dev`) gives the pool `fact`: each plain synthetic utterance (the user states
   facts and asks about them) is one turn `read`, in silence. It is planned if the head's script has a number or a name. A run of `users` (`M7-D2/<run>`) gives
   the pool `recall`: a statement of one to three details of the generator of those questions
   (`details.recalls`: no ask, nothing shared with the evaluation) and a question that asks back one detail
   whose slot no other has (何時, 何月何日, 誰, どこ, 何という名前, 何 and the counter, いくら), both turns `read`,
   spoken by one designed voice of the training split, plain or through one chain (`[mix]`), and passed by the
   recognizer as M7-B4's questions; planned if the script of the question gives the detail (`answered`: also
   a number as its bare numeral or with the first character of its counter, 30分 for 30分間; never with another
   counter, 七時 for 七人), however short.
2. `speak` (L4): the agent's voice says the readings and four holding answers; the clips pass the gates of every
   reply and are timed by the aligner.
3. `build` (L4): `head.compose` lays out each record and `with_scripts` checks it. `build` makes the waves of the
   pools `fact` and `recall` again (another image and host than `write`), which may differ slightly, so a frame at
   the loudness threshold can change the user's turns: a plan whose user's turns of the rule, in the exchanges it
   keeps, are not those that `write` counted is left out (`turns differ`). The mouth's SE in a turn that is not
   `early` stands `se_offset` frames behind the user's last loud frame (1 at least), drawn as the composed
   dialogues draw theirs (`timeline.se_offset`, the table of `configs/data/timeline.toml`) from a seed of the
   record and the exchange, for every pool: the SE of a source is not kept. Where the mouth delegates changes no
   script (the head starts LIKELY quiet frames behind the turn), so a new timeline needs the build alone,
   `--tag <tag>` naming its set `<set>-<tag>`. The set is
   `head/<run of write>/shards/` on the private data volume, with `records.json`, whose `counts` have the
   scripts that are read by what they give the mouth to copy (`script number`, `script time`, `script name`,
   `script plain`), those of 3 tokens at most (`script short`) and of them those right behind a script that the
   user went on behind or cut (`script short behind a stop`), and the questions of `recall` by the type of their
   detail (`asked number`, `asked time`, `asked name`) and their short scripts (`asked short`).
4. `label` (H200): for every turn `read`, the loss of a mouth (`--pack`) on the word pieces of the reading with
   the scripts as positions, and without the script of that turn (`labels.json`). A pack with `ear.*` keys hears
   through the streaming ear.
5. `build --labels <run of label> --margin <nats>`, or `--alone <nats>`: the set `<run of write>-<run of label>`,
   in which the mouth says the reading by itself, without delegate or script, where the script takes less than
   the margin off its loss a word piece or, with `--alone`, where its loss without the script is below that,
   whatever the script does. A turn whose script has a number or a name stays delegated. The labels of the final
   build are `--alone 1.0` on the 4b mouth: a mouth that has never read a script cannot be asked the plan's rule
   (decision 0114).

`build` keeps what it was started with in `build.json` of the set (the two runs, the seed, the turns of the
mouth's own, `se_offset` of the timeline) and `label` in `label.json` of its run (the set and the pack, which `labels.json` names too): a start
with anything else, or on parts without that file, is refused and reuses nothing.

Kinds of the agent's turn. A short reaction of the user is answered by the turn of the source (`self`); the
user's next turn then starts no earlier than the served head has written that turn's script whole: `L + 3 + 5 +
ceil(n / 2)` (`L`: the user's last loud frame, `n`: the tokens of the script), a frame later behind a turn of over
100 frames (a window of the head's ear). Every
other turn is delegated, its kind drawn at 52% `read`, 28% `cut`, 10% `early`, 10% `none`; a turn `cut` without
a next turn of the user that is no short reaction is `read` (two in three of them):

| Kind | The mouth | The script |
|---|---|---|
| `read` | SE, EPAD, delegate two frames behind the SE, a filler of the backchannel bank (はい, そうですね, なるほど, ええ) and the comma that closes it, as a phrase of a reply is closed before a pause (behind another filler, in a quarter of those turns, the pause and then そうですね with its comma, three frames before its own sound: 3 or 6 word pieces, 6 in 19% of the turns), a pause, then the reading | 151665 before the frame `max(L + 9, d + 2)` (`L`: the user's last loud frame, `d`: the frame of delegate), the first token a gap later, or up to 6 gaps later in a quarter of the records, then a token every 1.5 to 1.75 frames (one pace a record), 151666 behind the last |
| `cut` | as `read`; the user speaks 4 frames or more before a group of the reading starts, and the mouth yields there | 60%: cut where the user speaks (8 tokens or more fed, 3 or more not), and the delegation goes over to the next turn, which is `read` or `none` and has no delegate: the runtime allows none there, and the mouth starts with the filler; 40%: whole |
| `early` | SE 2 to 4 frames before the user's last loud frame, or (half of them, if the turn has one) in a pause of 3 to 7 frames behind which the user goes on | written from one quiet frame, fed as in `read` |
| `none` | delegate, the filler, then a holding answer 3 to 8 frames behind the frame at which 151665 was due | none: the head is off, or the turn is the rest of the dialogue as one turn of more than 32 s. It ends the record |

A token of a reading never stands before the position of the script token that it copies, and one more
(`head.needs`: the two texts matched by characters, the digits of the script as kanji numerals); a reading that
copies nothing waits for the whole script. Where the timing of the clip would put it earlier, the reading starts
later.

## Text generation

- User side: Gemma 4 31B with topic, persona and style prompts; spoken Japanese, no ASCII, kanji numerals. The
  second LLM that the plan names for 30% of the user side (`design-plan.md` section 5.2) is the frozen thinker in
  text mode, for 35% of the scripts (`textgen.SECOND`, drawn per script; decision 0135): the only confirmed text
  model besides Gemma.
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
| `sentences` | 1 or 2 sentences, counted as the parts between 。！？ that have more than punctuation |
| `duplicate` | not the text of a kept reply, both as `saplex.text.cer.normalize` gives them |
| `opening` | at most 3 kept replies start with the same 12 IDs. The plan gives the 12 and no count: 3 is a starting value |

`accept_reply` counts nothing. `keep_reply(text, token_ids, spec)` counts a reply once it is kept, so a reply
that is dropped after the filter (for its reading) does not count against the two rules on duplicates.

### Scripts

`saplex.datagen.textgen` writes the scripts; `scripts/generate_text.py` runs it on one GPU that holds both models
(`docs/decisions/0028-text-generation-job.md`, measured in `docs/reports/M1-02-textgen.md`).

- A script is one dialogue: 4 to 8 exchanges, the user first. Its role, its topic, its register and the kind of
  each user utterance are drawn from the lists of `saplex.datagen.prompts` with the seed of the run and the number
  of the script: question 40%, statement 10%, trailing 35%, short 15% (aimed at what recorded speech lacks; the
  plan's 45/25/15/15 until M7-C8), and no short reaction as the opening. The topics are the lines of
  `configs/data/topics.txt` (467: the 30 typed for the dry run, then 437 that Gemma wrote,
  `generate_text.py::topics`, and a review that no human read kept, about 73 of each category, with no two
  naming one topic in other words), read only by the image of the text generation. `THINK` (25%) of the
  utterances of a kind other than `short` that do not speak over a reply are asked for a thinking pause: one "…"
  inside the utterance, behind a filler or a form that goes on (`textgen.pause`, drawn from the family and the
  exchange). The request shows two fillers of `prompts.FILLERS` drawn per script (`textgen.fillers`), one of
  which to use, and no content word, as a writer copies the examples it sees, and it asks for no other "…" (behind
  another filler, a "。" or a "？"). The trailing kind shows two endings of `prompts.ENDINGS` drawn per script
  (`textgen.endings`) for the same reason. Whether the thinker writes the user's side is drawn per
  script (`second`).
  Every Japanese text that a model is shown is in `prompts`, and none shows a character that an utterance may
  not have (a model copies the spelling it sees).
- **Script family.** The id of a script family is `<run id>-<number of the script in its run, four digits>`, for
  example `20261204T010203Z-0007`. The script as it was written is the family; a variant that is derived from
  its text keeps the id (`check_splits` below compares it): a dialogue of stage 4a keeps the family of the
  dialogue it was made from ("Barge-in on the data side").
- **User.** `google/gemma-4-31B-it`, sampled as its model card says (temperature 1.0, top-p 0.95, top-k 64), with
  thinking off and at most 96 new tokens; in a script of `second` the thinker, from the same system and user
  message in its own chat template, sampled as for its replies under the content mask, with 96 new tokens at
  most. The system message gives the role, the topic and the register; the user message gives the dialogue so far
  and the kind of the next utterance. An utterance is kept unless it did not end within the limit (`cut`), is
  empty (`empty`) or has a character outside the allowed set (`characters`: a letter, a digit, a bracket, a line
  break).
- **Agent.** The frozen thinker under the persona, with the whole dialogue so far as its prompt. An earlier reply
  enters the prompt as the IDs that were saved for it. Sampling: temperature 0.7, top-p 0.9, no top-k (the value
  0, because the library would otherwise keep the 50 most likely IDs), the content mask on, at most 61 new tokens
  (a reply that has not ended by then breaks the rule `tokens`). The saved IDs are the row before `<|im_end|>`;
  the text is the bytes of these IDs, and the job stops if the tokenizer decodes them to anything else.
- **Readings.** `saplex.datagen.readings.spans` finds, with the dictionary, the parts of an utterance that the
  dictionary misreads: the runs of numerals with their counters (so also dates and times) and the proper names
  with the nouns and suffixes that follow them. Gemma is asked, without sampling, how each is read in its
  sentence, one line `<span>：<kana>` per span. The answer is used only if it has exactly these lines in their
  order and every reading is kana with a plausible length (between half and twice plus two of the morae of the
  dictionary's reading; the lower bound leaves out the two morae of レー that the dictionary gives each 〇, so
  that 一〇〇〇円 may be センエン). `Utterance.reading` is the reading of the dictionary with these readings in their
  places, in katakana, long vowels as the dictionary gives them. An utterance is not kept (`reading`) if the
  answer cannot be used, if a 〇 stands outside every span, or if a word is left without kana. No program
  checks that a reading is the right one: the job writes every span with the generator's reading and the
  dictionary's to `readings.jsonl` for a reader.
- An utterance that is not kept is written again, 5 times in all; a script that still has none ends unfinished
  and is not written. A reply counts against the rules `duplicate` and `opening` over the whole run.
- **Fields.** `Utterance.voice` is the empty string until the synthesis (M1-04) gives the utterance a voice.
  `kind` of a user utterance is the kind that was drawn for it (what the simulator was asked for; nothing checks
  that it wrote that). `kind` of a reply is `question` if it ends with ？ and `statement` otherwise.
  `backchannel` is written by the timeline composer, not here; `stop_phrase` comes with the dialogues of
  stage 4a and `monologue` with `--monologues` (stage 4b, "Backchannels").
- **Seeds.** Every call of `generate` has its own seed, `1000000 * <seed of the run> + <number of the call>`,
  recorded with its step and its rows. Rows of one batch influence each other's sampling, so a run is repeated
  only as a whole, on the same GPU and versions.
- **Files** on the volume of the runs, below `/runs/M1-02/<run id>/`: `attempt` (the marker),
  `scripts/<family>.jsonl` (one `Utterance` a line, user and agent in turn), `readings.jsonl`, `result.json` (the
  numbers of the report, the revisions of both models and of the code, the versions, the sampling) and
  `record.json` (every script as drawn with `second`, every call with its seed, every utterance that was not kept
  with its reason and `second`).

## Voices and synthesis

- **Engine** (decision 0029): Qwen3-TTS, `VoiceDesign` for the one reference clip of a voice, `Base` for every
  other clip. The agent is cloned from its speaker embedding alone, a user voice continues its reference.
- **Registry**: `configs/voices.jsonl`, one `Voice` a line (`saplex.datagen.voices`): `id` (`a` or `u` and three
  digits), `description` (what `VoiceDesign` was asked for), `seed`, `text` and `clip` (the reference clip on the
  volume `saplex-runs`). A preset speaker of the engine cannot be registered.
- **Text given to the engine**: the display text with every span whose reading the script fixed written in
  hiragana (`voices.spoken`). An utterance with a thinking pause is synthesized whole; the timeline cuts it.
- **Backchannel bank**: `configs/backchannels.json`, `{role: {item: [clip, ...]}}` with the clips that the
  recognizer heard as written: 20 items for the agent, 15 for the users, and under `stop` the stop phrases of the
  users (ちょっと待って, 待って; `voice_bank.STOPS`), which only open a barge-in of 4a.
- `scripts/tts_bakeoff.py::bank` makes all of them in one run (`saplex.cloud.voice_bank`); nobody listened.
  `backs` (M7-C8) gives every train user voice of the registry clips: the 14 user items but ほんと to each voice
  without one (`lacking`), the stop phrases to each voice without one (`lacking(..., "stop")`), one try each, for a
  voice whose reference passes; `add` puts the clips that pass behind those of the bank, so a clip's place in its
  list does not change, and `backs` again makes only what a run before it did not. A dev or sealed
  voice gets none; a real voice speaks only its own recordings (`real`, decision 0129).
- **GPU memory** (`tts_bakeoff.synthesize`, `recognize`): the largest batch runs first; a TTS batch whose clips times
  frame limit pass `FRAMES` (6,000), or any batch that runs out of GPU memory, is made in halves, each with the seed of
  its own first row. A synthesis or recognition job started again goes on from what it saved and pays nothing twice.

## Alignment and token onsets

1. Word-level times from Qwen3-ForcedAligner (Japanese is segmented internally with nagisa; the caller
   cannot choose units; punctuation is left out; times lie on a grid of 80 ms) [Code]: `saplex.align.aligner`.
2. Inside a word the time runs evenly over its morae. The Montreal Forced Aligner (`japanese_mfa`) of the plan
   is not used: its terms are not confirmed (decision 0031).
3. Keep the mapping spelling <-> reading <-> morphemes <-> tokens as many-to-many spans
   (`一人` reads `ひとり`, `20日` reads `はつか`): `saplex.align.mapping.token_onsets`. The text is cut into
   pieces that have a place on the axis of the morae of the reading: each kana at the two ends of a morpheme
   that its reading spells out, the rest of the morpheme as one piece, and a span with a fixed reading as one
   piece. A token's onset is the time of the piece in which its first character lies. Tokens that split one
   character, or that fall inside a piece, share one onset. A token without a spoken character starts where
   the word before it ends.
4. `confidence` is the share of the morae that lie in a word the aligner returned; low-confidence utterances
   are rejected. The check of the timing is a second hearing by the same aligner, given the reading in
   hiragana with a comma between two bunsetsu: the onsets of the group heads (first token, bunsetsu starts) of
   the two hearings must agree within +-1 frame for >= 90% (`mapping.agreement`,
   `docs/reports/M1-05-alignment.md`).

## Timeline rules (two channels, 24 kHz)

| Element | Rule |
|---|---|
| Lead-in | 0.5 to 2 s of silence at the start |
| Response delay | `se_offset` drawn per ending type: clear median 4 (1..12), trailing median 8 (3..18) frames (wider since M7-C1, decision 0139; before: 2 (0..6) and 6 (3..12)); in the replays of M0-10 the released English model waits 8 to 11 frames, median 10, while the agent of the authors' own recordings of the same conversations is about 7 frames earlier (M0-11, decision 0023). In a share `late_share` of the turns (0.05 since M7-C1) SE comes `late` frames behind instead, 19 to 38 (1.5 to 3 s) |
| Next user turn | 0.3 to 1.5 s after the agent's audio ends; 5% long gaps of 2 to 4 s |
| Thinking pause | 0.6 to 2.5 s inside a user utterance after a filler or a non-final form, in 20% of the user turns with such a place, and in every turn whose writer put a "…" behind one, there (M7-C8); synthesize the whole utterance once, then lengthen the silence there with the clip's own room (as built since M7-C1, below) |
| Barge-in (4a) | 0.35 per answer realized (`barge_in.prob` 0.42 drawn, pilot `M7-C8/20261206T172853Z-4a-pilot2`: 0.352); user starts at 35 to 70% of the answer; cut after 0.3 to 0.8 s of overlap (the table since M7-C8, as in the records of M7-A4; M4-01's had 0.8 to 1.3 s, `--overlap 0.8,1.3`); planned in the text (M4-01) or drawn in the composer (M7-C8, below) |
| Short stop phrase | 15% of barge-ins are a stop phrase ("ちょっと待って"; about 1.8 s as spoken, M4-01); of the drawn ones, a stop phrase of the user's bank opens 15% |
| User backchannel | probability 0.30 on answers of 3 s or more; the answer continues unchanged (in the records of 4a and 4b) |
| Minimal pairs | same opening, different continuation ("うん" versus "うん、待って、..."): `barge_in.pair` (0.15) of the 4a dialogues whose voice has an opening in its bank, as two records: about 15% of the records of stage 4a in pairs, the owner's figure (M7-C8, below; before, not built, decision 0059) |
| Agent backchannel (4b) | on 20 to 40 s user monologues, the SE 0.1 to 0.5 s after 40 to 60% of clause ends; SE, EPAD, 1 to 2 tokens, SS |
| Room tone | 3b: -75 to -45 dBFS; 4a/4b: -78 to -63 dBFS, colored noise |

`saplex.datagen.timeline.compose(dialogue, rng, cfg, spec, tone, bank)` lays the turns of a dialogue (user and agent
in turn) on the two channels and the frames: the lead-in, a thinking pause where a user utterance has a place
for one (its `cut`), SE `se_offset` frames behind the frame in which the user's speech ends, the agent's clip where the
stream of its turn says (the turn moves as a whole), the next user utterance behind the end of the agent's
speech, and the room tone of the stage `tone` on the user's channel. It returns a `Timeline`: the two channels
(`frames` x 1,920 samples), `label`, `fed`, `cls`, the events, the level of the room tone and `heard`, the
`heard_tokens` of the record. `cfg` is the table of `configs/data/timeline.toml` (TOML, read with the standard
library; decision 0033). The barge-in of 4a and the backchannels of 4b (`bank`: their clips) have the next two
sections.

The silences of a reply (M7-C8, the owner: none above 1.04 s): `saplex.cloud.records.turns` cuts, in its middle,
the silence between two words of the aligner in an agent's clip that is longer than `agent_gap_f` frames of the
table (13, 1.04 s; 0: none) to that, and the silence before a group whose gap G in the reply's stream (spec 02, "One
turn": the silence plus the speech of the group before it behind its last token) is above it by the frames over
(`records.overlong`, never more than the silence), moves the later words with it (`records.tighten`) and times the
tokens again until no such cut is left; `real` does the same. So no gap above pause_12 is left where the clip has a
silence to cut. Only a composition with `draw` above 0 is cut, and its records name it in `gen.agent_gap_f`
(`records.agent_gap`): a first composition stays as it was built. A user's clip is never touched.

The place of a thinking pause (M7-C1; the pause had never been built before, as no builder set `cut`):
`saplex.cloud.records.turns` gives a user's turn as `cut` the silence behind the word of the aligner that is a
filler or a continuing particle as the row's `display` says it (`saplex.datagen.user_side.boundary`, `placed`:
never the last word, never a word that 。？！ follow, a word that ends in a particle's kana only where UniDic
makes its last morpheme a particle or an auxiliary, so not こんにちは, ほんと, ちょっと or laughter; with a silence of
0.12 s at least behind it; none where the longest silence is longer than 2.5 s), all of them, the longest silence
first (`boundaries`), and as `chosen` the one behind the first word that a "…" of the display follows (`dotted`,
the writer's place for a pause, M7-C8; none behind a noun or a 。). A
turn that speaks over a reply (4a) and a monologue (4b) have none. `compose` pauses at the longest; with
`thinking_pause.drawn` (M7-C8) at one drawn among them, and a chosen turn always, at its chosen place. `compose` makes that silence as long as the pause drawn,
in its middle, with the room of the clip (`timeline.room`: what the clip holds before and behind its speech, 0.16
s, two steps of the aligner's grid, away from its first and last word; with less than 0.2 s of that, the middle
half of the silence; played forth and back; never digital silence but for the step `silence` below, decision
0140), and the event `pause` of the turn has its
frames. A place is `loud` unless every 20 ms step of what `room` plays there (`timeline.played`, the room or the
middle half) is 20 dB under the clip's loud steps (its 90th percentile; `records.quiet_fill`): the turn makes no
pause in a loud place but draws its numbers as if it did, so a pause is never a loop of the clip's own sound and
no later draw moves. A recorded clip of the `real` pool has no aligned words and no such place; turns of J-CHAT bring pauses
of their own (`scripts/user_side.py::natural`: 0.6 to 2.5 s behind a filler or a particle, by the aligner's word
times and the corpus's punctuation; `floor` keeps a turn's longest such pause). `real` gives such a turn the clip's
`pause` as `natural`, at the clip's speed, and `compose` writes its frames, cut to the speech (behind an answer
that the turn speaks over, to the frames from two behind its SS), into the event `pause` without drawing a
number. `words` aligns every window of the stored parts once and keeps the words on
the private data volume (`/data/jchat/words/<split>/<part>.json`: for each window in its order, [word, start, end]
in s of the window); `natural` cuts on the CPU from them (`cut_job`, a part each) and hears only the cut turns
again; a turn's text is its words with the corpus's marks of a sentence end behind its last (`joined`), so a question
stays one. A turn ends at a word the corpus's text ends a sentence with, and never on the sentence alone
(`saplex.datagen.user_side.end_proof`, decision 0130): "quiet", 0.6 s or more of unbroken quiet inside the window
before the next word (`still`); or "manifest", at the window's last word, the window quiet behind it but for the
aligner's 80 ms, no word or diarizer turn of anyone starting within 0.6 s behind it in the corpus dialogue's
manifest and no diarizer turn running into those 0.6 s (`unheard`), one start later (never a dialogue's last word),
and the next stored window 0.4 s or more behind the window's stop. "manifest" is used only where `unheard` passes
at most 5% of the sentence ends inside windows with a measured silence under 0.4 s (the job reports the share);
else its turns are dropped. Each clip names its `proof` ("clip" for a whole clip of `fetch`); the E1 set of dev
(`e1-jchat-dev`, or a new name with `--stored-as`: a stored set is written once, so the runs that read it keep their
items) requires no end (a turn whose "manifest" fails the check stays with no proof), but its turns too end where the
speaker stops: at the window's last word or before a quiet silence of 0.3 s, never inside running speech. The
diarizer turns and the starts of the manifest, read in memory and never stored, show one speaker over the whole turn; the voice of a turn is that speaker of its dialogue, `jc-` and
a hash of both (`saplex.datagen.user_side.talker`), so that a speaker's turns make dialogues of one speaker and
neither the corpus's id nor its label is kept; at most `EPISODE_MOST` turns of one dialogue of the corpus, its
nearest to an episode, as the cap per source of plan v2's C2; the job reports how many voices, dialogues and shows
give how many turns, without a name; `--part-range <first>:<end>` takes those training parts in order. `floor`
(decision 0131) cuts turns of one voice each instead, where the floor passes, on the CPU from the same stored words
(`floor_cut_job`, a part each; `--cut-only` returns its counts alone, a pilot): of every dialogue of a part that no
held-out part and no other part of the split has (the same ids are in both subsets), with a voice of two diarizer
turns of 1.5 s or more, a word's voice is the diarizer turn that holds its middle (`speakers_of`); a run of one
voice goes on through fillers, pauses up to 2.5 s and the voice's next sentence, and breaks where the voice changes
or is None, at a longer silence or at one of 0.3 s or more that is not quiet; it is a turn of 1.5 to 12 s (longer
runs are dropped) if it begins where the corpus's text begins a sentence of its voice (behind a mark that ends one,
and the voice's own last word before it in the window ends one too, so a listener's はい。 inside the voice's
sentence begins nothing; at the window's first word, or for a voice with no word before it in the window, only if
the window begins a sentence: the stored window of its dialogue before it, or the dialogue's start, lies less than
5 s before it, so no window was dropped between, and its text ends with a mark) and ends where it ends one with a
proof that the speaker stopped (`proof`, tagged in `end`: "floor", the next word is another voice's and no word of
the voice's own or of no one voice in the window starts within 0.6 s behind it, so a listener's うん between two
sentences proves nothing; else `end_proof`'s "quiet"; "manifest" is not used, its check failing); a turn that a diarizer turn of another voice overlaps is dropped (`jchat.alone`); its text is the
corpus's with its punctuation (`excerpt`; `joined` where the window's text lacks a word). Every voice of a dialogue with two turns or more gives a dialogue of its
own (`taken`: its first six; a voice with an acknowledgement of its own first; the lead, 2026-12-10), heard again on
the GPU (`floor_job`) in batches until a show has 300 turns that Qwen3-ASR heard; a voice left with fewer than two heard
turns is dropped (`FLOOR_SIZES`: such a run makes dialogues of 2 to 6 exchanges, `real --fewest 2`; every other
source 3 to 6; `real` makes a voice of such a run, whose clips have `end`, one dialogue of its turns in time order,
neither drawn nor cut, `--times` not applying). A part is heard once: `floor` refuses a part named twice, and
`--after <run,...>` leaves out the parts of the clips of earlier finished runs; a part that might not end before the
deadline is not begun (counted), so a run always writes its results. `--paused <run,...>` takes only the turns with a
pause of their own (PAUSE_S behind a filler or a particle, on the stored words and again on the recognizer's, inside
its words with no gap over PAUSE_S[1], as `natural` takes one) whose text, punctuation, spaces and `_` aside, no clip
of those runs of the same voice is in or holds (`unused_pause`), of the dialogues with a voice of one diarizer turn of
1.5 s or more, a voice with one turn or more a dialogue (`real --fewest 1`; a dialogue of one exchange is numbered by
its place in the set, as every dialogue, so no two records of a set share a name); an acknowledgement that opens a
turn it leaves out is in that turn, as in a turn taken, and stays out of the bank.
An acknowledgement (`acknowledgements`: a user item of `configs/backchannels.json` that opens its
voice's turn right behind another voice, 0.2 s of quiet before and 0.3 s behind, 1.2 s at most, heard as its item)
of a voice kept goes to the run's `backchannels.json` as that voice's own (decision 0129); with `--split dev` every
one of the dev parts goes to `backchannels/e5-jchat-dev/` on the data volume (no stored set: it has no
`index.json`). `ruler` measures how often the speaker encoder hears such a clip nearer the other speaker than a
control word (counts only; `ruler.json` names a clip's part by its folder below the J-CHAT root, a dev part's too;
a stretch under 0.1 s, a word the aligner gave no length, is counted as too short, not heard).
Of its `--clips`, runs of `fetch` for `--split train` alone, a clip that a build of M7-B4 holds outside `train` is
left out (`matched`: label, text and seconds of speech, so a recording fetched again too); its speaker's other clips
stay (the owner, 2026-12-10).

## Barge-in on the data side

As built (decision 0058): the text side plans, the audio side cuts, in `saplex.datagen.barge_in`.

1. **Plan, in the text** (`textgen.dialogues` with a seed, `generate_text.py::generate --source <text run>`).
   The dialogues of a text run are taken with all their turns. The user speaks over 35% of the answers that
   have an utterance behind them: the user starts at 35 to 70% of the tokens of the answer and the agent says
   5 tokens more (about 1 s); the count ends on a whole character and leaves at least 3 tokens unsaid, else
   nobody speaks over that answer. `heard.json` of the run has `{family: {index of the reply: tokens heard}}`.
2. **Judge.** 15% of these barge-ins are a stop phrase ("ちょっと待って", kind `stop_phrase`) and are written
   again unjudged. For the others Gemma reads the dialogue as heard (the reply ends in "…" at its last token
   heard) and what follows, and answers whether that fits. If it does, the turns stay. If not, the dialogue is
   written again from the user's next utterance: the simulator is told that it speaks over the reply, and the
   thinker answers the dialogue as heard, with the ids of the cut reply up to its last token heard. A reply is
   saved whole: the audio is cut.
3. **Audio facts** (`barge_in.place`). The whole dialogue is spoken as stage 4a (`records --stage 4a`). The
   cut time `c` is the sound of the first token of the first group at or behind the planned tokens, so that
   the tokens fed are the tokens heard; a group behind an `SS ... SE` silence is no place to yield. The user
   starts at `u0 = c` minus 0.3 to 0.8 s (`barge_in.overlap_s` of the table since M7-C8; M4-01's records had 0.8
   to 1.3 s, now `--overlap 0.8,1.3`). `records --overlap
   <lowest>,<highest>` gives one build another range, and `gen.overlap_s` of its records has it, as it has the
   table's range for a 4a build without it where that is not 0.8 to 1.3 s (`"0.3,0.8"` in
   the records of M7-A4, composed again from the clips of M4-01: `SAPLEX_SOURCE=M4-01` and `--resume` with the
   runs of all tries). An overlap under 0.4 s is not kept: the SS is no earlier than 2 frames behind the frame in
   which the user starts and the clip ends LEAD frames behind the SS, so the two speak together for more than
   0.32 s, and the agent may say a token behind `c` (`docs/reports/M7-A4-barge-in.md`, decision 0078).
4. **Cut** (`barge_in.cut`). `rows, kept_tokens, ss_frame = cut_for_barge_in(rows, u0_f, c_f, spec)` with
   `c_f = round(c / 0.08) - LEAD`; the agent's clip ends at `(ss_frame + LEAD) x 0.08` in a fade of 30 ms. A
   token is heard if the sound behind it starts no later than the clip ends (half a frame is allowed for the
   frame of the cut). More than 2 tokens fed and not heard, a user who starts before the SE, or a turn that
   ends before the cut: no barge-in.
5. **Events.** The `agent_turn` has `yielded: true` and the tokens fed; a `barge_in` event behind it has
   `user_f` and `cut_f`; `heard_tokens` has `[fed, heard]`. The next SE is at least 2 frames behind the SS.
   Where no barge-in can be made the answer is said to its end and the dialogue ends with it: what follows was
   written for the answer as heard.
6. Controls (no cut) go through the same `barge_in.cut`: every agent clip ends in the same fade, so that
   artifacts do not reveal the label.

**Drawn in the composer** (M7-C8, design-plan App. C.3). A record of 4a whose text planned no barge-in
(`records.record`: the first stage is 4a and no turn has `heard`) has barge-ins that `compose` draws in the audio
(`barge`): of the answers with an utterance behind them, `barge_in.prob` (0.42 drawn for 0.35 realized: a drawn one
that cannot be placed is said whole), never before one of kind `short` and only on one that `fits` (the others
have the higher chance that keeps `prob` per answer). An answer
fits if the judge of App. C.3 step 5 (`prompts.judge`, Gemma) finds that what its script says behind it fits the
dialogue as heard where the user starts at the earliest, the answer's first 35% of tokens (to a whole character)
and "…" (`generate_text.py::fits --folder <text run>`, `textgen.fitting`: `fits.json` beside `heard.json`,
`{family: {turn: verdict}}`; `voice_bank.lines` gives each row `fits`, true for the last turn of a script, false
for a reply not judged); a later start lets the user hear more. `barge_in.place` without `heard` draws
the group whose start `c` the user speaks over: the share of the answer's tokens sounded at `u0` lies in
`barge_in.start` (0.35 to 0.70), and LEFT (3) tokens stay unsaid (a cut whose SS, two frames behind `u0_f` at
the earliest, feeds one more is not made); the `barge_in` event has that share as
`start`. Cut, events and heard tokens are as above; the turn that speaks over has no thinking pause; an answer
that cannot be placed is said whole and the dialogue goes on (the text was written for it whole). With a bank
key `stop` of the user's voice, `barge_in.stop` (0.15) of them open with a stop phrase from `u0`, the next turn
right behind it (`opening` in the events, `words_f` where its words start). A minimal pair (`records.build`,
drawn by the dialogue's number with `barge_in.pair`): the first drawn barge-in of the parent that can be placed
opens with an opening of the voice's bank (うん, はい, ええ) at `u0`, the next turn right behind it, and the agent
yields 0.3 to 0.8 s after its words start ("yield"); `-v<variants>` has the same seed, the opening alone as a
`user_aizuchi` with `pair`, and the answer whole ("keep"). Both halves draw the room tone from a generator of its
own (seeded first from the record's), so they are the same up to `u0`. `scripts/user_side.py::survey` counts all of it
(`rules.spoken_over`).

**Echo** (M7-C8, decisions 0134 and 0145). In `echo.share` (0.29 of 4a, 0.32 of 4b: about 0.15 of each stage's
reads, of which real voices, half of 4a, never have it) of the records of stage 4a or 4b whose user is a designed
voice, the user's channel has the agent's voice as a microphone hears it from a loudspeaker (`augment.echo`, added
before the chain of the user's side): through a reverberation of `echo.room_s`, between `echo.hz`, `echo.db` below
the agent's energy and `echo.delay_s` (0.08-0.40 s, the round trip and the buffer of a call) behind it. Labels and
events do not change; `gen.echo` has what was drawn. The draws follow `compose`, which they leave as it was. A
processed copy of such a record (`user_side.processed`) has no step `voice` (it would move the echo off the agent's
voice) and its `level` is measured on the user's own speech (`augment.process`), not on the echo.
Every record of a `4a,4b` composition has the room tone, and so the echo share, of its first stage: stage4a's
0.29; 0.32 applies only where 4b is the first stage (M4-02's monologues).

## Backchannels

As built (decision 0059), in `saplex.datagen.backchannel`; the clips are those of the backchannel bank.

1. **Text** (`generate_text.py::generate --monologues N`). A script is one ordinary exchange, then an utterance
   of the user of the kind `monologue` (110 to 240 characters in four sentences or more, 20 to 40 s said; else
   the reason `length`) and the reply of the thinker; a reply to a monologue that opens the dialogue is too long
   six times in seven. `result.json` has under `backchannels` the ids of the agent's items that the thinker
   writes in one or two tokens.
2. **Clips** (`records --stage 4b --variants 3`). `voice_bank.lines` gives a row for each sentence of a
   monologue (ids `NNNN-TT.KK`): each is said, heard and gated as a clip of its own. `records.monologue` puts
   their speech one after the other into one user turn with `ends`, the seconds at which they end.
3. **Monologue** (`backchannel.spread`, `backchannel.lay`). The composer puts 0.2 to 0.7 s of silence behind
   every sentence but the last; the `user_turn` event has `clauses`, the frames in which they end. 40 to 60% of
   them have a backchannel of the agent: the SE 0.1 to 0.5 s behind the end, EPAD, the one or two tokens, SS,
   and the clip from five frames behind the SE on (0.5 to 0.9 s behind the clause). One sounds no earlier than
   1 s behind the end of the one before it and ends two frames before the frame in which the monologue ends,
   never in the agent's own turn. Event `agent_backchannel`: `se_f`, `ss_f`, `item`.
4. **Answer** (`backchannel.over`). With probability 0.30 the user says a backchannel in the user's own voice
   over an answer of 3 s or more that nobody speaks over: 0.1 to 0.5 s behind the start of a group of the
   answer, not in the first or the last second of its speech. The streams do not change. Event `user_aizuchi`:
   `start_f`, `end_f`, `item`. Records of 4a and 4b have them in dialogues too (`records --stage 4a,4b`, `real
   --stage 4a,4b`). A recorded voice says only clips of its own recordings in the same J-CHAT dialogue, which
   `backchannels.json` of the run of its clips lists by voice (`{voice: [[item, "clips/bc/<n>.wav"]]}`);
   `saplex.cloud.user_side.own` refuses any other clip for it: a designed one, another speaker's, any for Common
   Voice or ReazonSpeech (decision 0129).
5. **Variants.** A dialogue is composed `--variants` times with other seeds (silences, places, items, room
   tone): `d4b-00NNNN` is the parent, `d4b-00NNNN-v1` and `-v2` are its variants, in its family and its split.

## Quality gates

| Check | Threshold | On failure |
|---|---|---|
| Grammar: `replay` on every record | 0 violations | drop, fix the cause |
| Tokens more than 1 frame late | <= 1% over the dataset | revisit planner weights |
| Agent kana CER (ASR round trip) | <= 0.10; digits of the transcript are read as the number they write. The error of a recognizer that writes kana is not logged: no confirmed one does (decision 0035) | re-synthesize with the next seed, drop after 3 tries |
| User kana CER | <= 0.20; a clip under 1 s is judged by its word instead (heard as written, long vowels aside) and its level (-40 dBFS or more) | same |
| Whole clip | the synthesis did not run to its cap; 0.1 s a mora or more; the last three kana heard | same |
| Speech energy before the first word | under -45 dBFS up to 80 ms before the word | same |
| Audio length versus frame count | within 2 frames | drop |
| Split leakage (speaker, script family, parent dialogue) | 0 | regenerate |
| Channel order and decoding | tone test passes; no U+FFFD | drop |
| Rejection rate by kind and by voice | no kind or voice far above the rest; overall <= 5%, any slice of 20 utterances or more <= 10% | fix before scaling |

Filtering ASR and evaluation ASR are different systems.

`saplex.datagen.quality` has the gates: `check_clip` for the numbers of a clip (the three CER rows, the whole
clip, the energy), `check_record` for a record (grammar, length, and its tokens must spell UTF-8) and
`check_set` for a set (late tokens, counted by `tokens` and `late` of every `agent_turn` event; leaks, by
`manifest.check_splits`; rejection rates). Each returns its findings, none if the gate passes. The tone test is
`shards.read_shard`. `scripts/quality_report.py` prints the tables of a run from its `records.json`; several
runs are one set, whose gates it judges over all of them.

## Sets of M1

`scripts/tts_bakeoff.py::records` makes every set from a folder of scripts; a record is named `d<first stage>-<number
of its script>` and lists the stages that train on it (`--stage`). It is composed with the seed `<number>`
(1,000,000 more for each variant) plus `--draw` x `saplex.cloud.records.OFFSET` (10,000,000), so that another
composition of the same clips has fresh draws: `--draw 0` for the first composition of 3b, 1 for that of 4a and
4b, 2 for a second one of 3b (`gen.draw` of the records and `draw` of `records.json`, which names the text run in
`text`). A stage lists no two compositions of one dialogue with the same `draw`. A composition never goes into a
folder of this task that holds a `records.json` (`--into` names a new one, below the task's folder, in any form of
its path; the first run of `--resume` is that folder without it); only a run of the task that ended early, before
its `records.json`, writes its own folder again. A record of 4a, also of `real`, has the table's overlap in
`gen.overlap_s` where it is not M4-01's.

| Set | Scripts | Records |
|---|---|---|
| Dialogues, `3b` | `generate_text.py::generate`: 4 to 8 exchanges | one user voice a dialogue |
| Single turns, `1b,2,3a` | `generate --single`: one question and the thinker's answer | `--each 23`: 23 questions after one another for a user voice. Stage 1b takes the question's audio and the ids of the answer as the teacher's answer, stages 2 and 3a the whole record (`docs/decisions/0036-single-turn-set.md`) |
| Coverage sentences, `talker` | `make_coverage.py::text`: 8 sentences a script, the agent alone | before every sentence a user's turn of 0.5 s in which nobody speaks; a sentence that fails its gates is left out and the rest of its script stays |

The user voices take the dialogues in the order of the registry and begin again after the last one. The number of
the user voice gives the split (`voices.split`): below `u180` train, `u180` to `u189` dev, `u190` and above sealed,
which are 157, 10 and 33 of the 200 voices (`docs/decisions/0039-splits-as-built.md`). A record without a user's speech has the voice that its number gives it, for its split alone.

## User side (plan v2, A3)

Every user voice of the sets above is one generator on a clean line. A build of stages 1b to 4b (and the head
data) reads three pools, at the shares of `[mix]` in `configs/data/user_side.toml` (real 0.45, processed 0.30,
plain 0.25; starting values, settled in C1; 3b at `real_3b` real and 4a and 4b at `late_real`, processed and plain
in their ratio: `stages`):

| Pool | What it is | Made by |
|---|---|---|
| plain | a synthetic record as the sets above make it | `scripts/tts_bakeoff.py::records` |
| processed | a synthetic training record whose user channel went through a drawn chain and was encoded again; labels, agent codes, events and split are those of the record | `scripts/user_side.py::process` |
| real | the user is a recorded clip (Common Voice, ReazonSpeech; J-CHAT turns with a pause of their own, `jchat-ja`), the reply is the frozen thinker's answer to the sentence of the clip, spoken and timed as every reply | `scripts/user_side.py::fetch` (or `::natural`), `::reply`, `::real` (`--again`: a run's stored replies composed again with the table as it is, without the speakers that its finished sets (single turns, `-3b`, `-4a`, `-4b`) keep out: `left_out.json`, `clean`'s copy; `--only singles` or `--only dialogues`: that set alone, of a run of its own or composed again; a set of no record still has its `records.json`) |

`saplex.datagen.augment` has the steps. Each keeps the length of the channel and the place of every sound (tests:
within 12 ms), so the frames keep their labels. A chain has them in this order, each with the probability and
the range of its table (`[processed]`, `[real]`):

| Step | What it does | Range |
|---|---|---|
| `voice` | pitch and vocal tract (formants), each without the other and without a change of duration: phase vocoder, resampling, cepstral envelope | -2 to +2 semitones, 0.92 to 1.08 (synthetic voices only) |
| `level` | the speech (frames within 30 dB of the loudest) at a drawn level; peaks above full scale clip | -35 to -10 dBFS, in every chain |
| `silence` | digital silence outside the user's speech and inside a quiet pause of a user turn (decision 0140: `user_side.quiet_pauses`, in the channel before the chain: the loudest 20 ms step of what would be silenced, the pause less its margins, a tenth of the turn's loud steps or less); 0.1 s around the speech stay, a pause's counted from behind the frame in which the speech before it ends, as behind a turn's `end_f`; so a pause of three frames (0.24 s) or less stays whole; a record with a pause that holds a sound between its margins has no step `silence` (`quiet_pauses` gives None, `process` leaves the step out, as `voice` of an echoed channel), since zeros behind its turns' ends and none in that pause would mark an end | - |
| `tone` | a room tone more (`timeline.room_tone`) | -75 to -55 dBFS |
| `gate` | what a noise suppressor leaves: a spectral gate on the noise floor of every frequency | at most 12 to 30 dB down |
| `band` | band limit without a shift in time | telephone 300 to 3,400 Hz, 4, 7 or 8 kHz |
| `opus` | a round trip through Opus (ffmpeg, libopus, `voip`) | 12 to 32 kbit/s |

`augment.process(wave, spans, seed, table, echoed, pauses)` draws the chain (`draw`) and applies it (`apply`;
`spans` of `user_side.spans`, the turns whole, `pauses` of `user_side.quiet_pauses`, read by `silence` alone, None
for no `silence`); the chain is kept as JSON in `meta.gen["user_side"]`, and a processed record names its source run
in `meta.gen["source"]`.
`meta.noise_dbfs` stays the level of the tone as composed. `augment.speed` changes the length of a clip: it is
applied to a recorded clip before its timeline is composed (`[real]`: 30% of the clips, 0.9 to 1.1), never to a
record; its rates stand first in the chain.

Real speech. `fetch` keeps a clip if its sentence is 8 to 60 characters of the scripts' character set, its
speech lasts 1.5 to 12 s by the forced aligner, and Qwen3-ASR hears the sentence (kana CER <= 0.20). The clip is
stored cut to its speech (0.15 s around it) at -23 dBFS on the private data volume, `user-side/<run id>/clips/`,
with `clips.json` (`file`, `source`, `voice`, `text`, `speech`). `voice` is an opaque label: `cv-` and the place of
the speaker in an order drawn with the seed, or `rs-` and a hash of the clip's name (ReazonSpeech names no
speaker: a clip is a voice of its own and enters single turns only). `reply` has the frozen thinker answer
every sentence (`textgen.given`; its ids are saved). `real` writes two sets: `<run id>`, single turns for stages
1b, 2 and 3a, and `<run id>-3b`, dialogues of one speaker each out of 3 to 6 of those exchanges, with the gaps of
"Timeline rules" and no new synthesis (`saplex.datagen.user_side.dialogues`); `--stage 4a,4b` names the dialogues
`<run id>-4a` (with `--again` the only set), with the voices' own backchannels ("Backchannels"); `--draw` as for
`records` ("Sets of M1"). The `records.json` of a set has `said` (`said.json` of its reply run: the run of the clips and
the first clip) and `kinds` (by record, the kind of each user turn: `saplex.datagen.user_side.kind`, the first of
trailing, correction (begins with いや、, いえ、, いいえ or 違, or says 、違, 違います, じゃなくて or ではなく; not the
filler いやー), request (says ください, a te- or de-form with ほしい, くれ or もらえ, お願い, ませんか or ましょう, not followed
by た or て: 手伝ってくれた is no request), question (a ？; else it ends on か behind kana but や or っ, かな, でしょう
or の, or its last sentence has an interrogative word, a UniDic morpheme but the numeral 何 with none of でも, も,
か, しても, ぞ, まで, の間 behind it, and ends in a plain form; not on そっか, そうか or そうですか as a clause of their own),
chit-chat that fits); `asides`, its
records with a backchannel of the user, and `owners`, its voices with backchannels of their own and all its voices
(`real` prints both); with `--draw` above 0 the speed rates and the chain of the user's channel draw afresh too. A user's turn that ends on a word that
continues the sentence (`saplex.datagen.user_side.trailing`: its last spoken morpheme is one of the particles
`JOINS` and a particle or an auxiliary to UniDic, and no ？ or ！ follows it) has the response delay of a trailing
turn, the others that of a clear one (the owner, 2026-12-10). Every record is `train`, has the
label as `user_voice` and the row of its source as `rights_id`. The sets lie on the private data volume,
`user-side/records/<set>/` (`saplex.cloud.user_side.RECORDS`; a trainer names them as `/data/user-side/records/<set>`),
never on the volume of the runs; the talker's `prepare` refuses a set there (decision 0085).
A trainer reads no record that `configs/data/left_out.json` names for its folder, each folder with the reason
(`saplex.datagen.user_side.left_out`). Only `clean` (`scripts/user_side.py::clean`, decision 0132) writes it, whole:
a sweep of every set below RECORDS, every folder of the stages of the manifest and every head set for the records
that may speak a recording an evaluation keeps, known by label, text and seconds of speech within 0.1 s
(`matched`; a set of the evaluation has no label). Held: the recorded clips of M7-B4 builds outside `train`, those
of the recorded sets below `/data/sets` but their variants (index texts and spans, or wav-header lengths as the
range from less both margins to the whole file; a fact said with its question less the gap and that question's
clip, of any set of facts), and the voices of `heldout.json`. The sets of Common Voice (`APART`) are not held: their
speakers, of dev.tsv and test.tsv, are in no fetch and no read-out window, so a match there is another speaker
reading the same sentence, counted as such and never left out. A single turn of a held clip is out, and every
dialogue of its speaker in a set that holds it (`leaks`, `held_records`); a head record is out where its source is
(`sources`). Folders that only stages 2 and 3a read keep their entry, so that trained stages go on as they began;
there, in the 1b questions and in the read-out windows (a window that holds a held text: an upper bound by text)
matches are counted, in `clean.json` of the run. `clean` never stops on a match. A set's clips are those of the
reply run that `--replies` names for it, else its `records.json`'s `said`, which is then written; they must fit the
set (`replied_from`: the run of clips its records name, the voices of its single turns and dialogues), or nothing
is written. A set built after the last sweep is swept before a manifest names it.

Builds are in parts that are written when done (`saplex.cloud.user_side.part`: the shard, read back, then its
numbers; the leak check `saplex.datagen.heldout.check` sees every user voice first) and that a restart skips.
`process` writes a part for each source run, `<run>/<number of the source>/shards/000000.tar` with its
`records.json`, in `--jobs` containers at once (`--kind` names a set of `[sets]` in `configs/data/user_side.toml`,
`--run` goes on with a run, `--longest` takes the longest records of each source for a worst case); `real` writes
`shards/<part>.tar` of 400 records each. A batch of the codec or of the aligner that the GPU does not hold is
split in halves (`saplex.cloud.tts_bakeoff.halving`).

The leak rule (`saplex.datagen.user_side.refuse`) fails a build that would take anything of an evaluation voice:
a processed record must be `train` and of a voice below `u180`; no Common Voice speaker of `test.tsv` or
`dev.tsv` is chosen; no ReazonSpeech archive of `saplex.cloud.user_side.HELD_ARCHIVES` is read.

`saplex.datagen.user_side.mix(pools, shares, seed, size)` turns the folders of the three pools, with their
numbers of training records, into the list for `--data` of `scripts/train_thinker.py::train`: whole folders in
an order drawn with the seed, a folder again when its pool is short for its share. `stages` mixes each kind of
`[sets]` so (a kind without real records at the shares of the other two) and gives the data of each stage of C2,
with the records and hours each reads by pool and kind (decision 0136): 2 and 3a the single turns at `[mix]`, as
many as the plain set has (as C2 read them); 3b the dialogues (the compositions named, of any draw) with `real_3b`
real (for 0144's goal on real pause turns; processed and plain in their ratio), as many as read no pool twice
(`once`: the scarce pool whole); 4a the barge-in kind alone (second compositions), once, at the late shares
(`late_real` 0.50 of the records real, decision 0145; processed and plain in their ratio); 4b as many records as
its updates draw (steps x batch x accumulate of `4b.toml`): `late_backchannel` (0.17, today's share) of them of the backchannel
kind, and of the barge-in kind, of each pool the first folders of the order 4a reads, as much as makes `late_real`
of the stage real. From 3b on a stage names no composition twice: no folder twice, and no processed part beside the
folder it was made from (`source` of its `records.json`: the same compositions, of the same draw). `stages` refuses
a mix in which 4a or 4b reads less than `least_real` (0.25) real, measured, or 4b lists records more than `ROOM`
(0.05) of them away from what its updates draw, or a backchannel share more than `ROOM` above `late_backchannel`.
It refuses as well a stage that would read two compositions of one dialogue at one draw from two folders
(`compositions`: the text run of a synthetic set or the clips and first clip (`said`) of the replies of a real one,
the record's name behind its stage, and `draw` of its `records.json`, 0 for a composition made before `--draw`; a
processed part has its own records of its source's dialogues and draw); a synthetic set is known by its synthesis
`run` as well, which a set composed again from its clips keeps. A folder with none of `text`, `said` and `run` is
known by its own name alone, so this check does not see it beside another folder: `manifest` prints such folders
that a stage written reads.
`scripts/user_side.py::manifest` writes it to `configs/data/user_side_mix.json`: the plain pool is `[sets]`, the
processed pool the runs of `process` or single parts of them that `--processed` names (the partition of the sources
between the two pools is in what is named), and `--stages` writes those stages alone (each from the kinds it reads;
2 and 3a together), keeping the others of the file, at its `seed`; `shares` are those of the last write, and the
`pools` of a kind those of the last write that read it. A kind that no stage written reads, a kind read with no
processed name, a part or a real set named twice, or a name with no part, is refused. 4b written alone takes the
barge-in order of its own sets, so 4a and 4b are written together when the barge-in sets change. `--data
configs/data/user_side_mix.json:<stage>` of the trainer names the folders of a stage (`stage_data`).

## Real conversations (plan v2, A9)

`saplex.datagen.basis` and `saplex.cloud.basis` (`scripts/basis.py`, app `saplex-basis`) make records from the
Japanese part of Basis Conversations 1500: one track for each speaker, 48 kHz. The audio stays on the private data
volume under `/data/basis/`. A conversation is one piece of a folder: the files
`<stem>.spk_<key>.flac` of a folder that share a stem, one timeline with one file per person (66 pieces in 51 folders,
10 folders with several). `saplex.datagen.basis.index` gives each piece an opaque number and each person (key) one
speaker number in every piece (62), labelled `bs-NN`. Hold-out is by person: the pieces of the 6 folders that share
a person with the fewest other folders are held out and raise at the builder (`refuse`), and their persons
(`held_speakers`, 13) are never the agent or the user of a training record, though their turns still end a stretch
as a third speaker's (`docs/decisions/0097-*.md`). The tracks of a piece must be equally long within a frame
(`saplex.cloud.basis.seconds`), or the conversion raises.

- **Turns.** The Japanese part has no labels (no machine labels, no human judgments). The turns are the times of the
  rows of `ja/segments.jsonl`, automatic recognition on each person's own track, in seconds from the start of the
  piece's files on one clock for every track. `scripts/basis.py::turns` (`saplex.datagen.basis.read`, CPU) writes
  `/data/basis/turns/<number>.json` for every piece: `{"segments": [[speaker, start_s, end_s], ...], "echo":
  [[speaker, other, share], ...], "cuts": [[start_s, end_s], ...], "tracks": {...}}`, speaker numbers of the index
  and times only, never text, and the piece's `tracks` of index.json (the builder refuses a file whose tracks are not
  those of index.json now); rows of one speaker that overlap or lie closer than 0.6 s become one turn (`turns`).
- **Echo.** A row is echo when at least half of its words are words of another speaker said within 0.3 s: the
  other voice heard on this track (a one-word row too). `echo` is the share of a speaker's echo rows against the
  other. Two speakers of whom one hears the other on more than 5% of its rows (`echoed`) are never agent and user of
  one record. Below that share, the times of every echo row (and so of the row it repeats) are `cuts`: no stretch
  holds them, as for a lost long turn. The text is compared in the Modal function and never stored or printed.
- **Stretches.** For every ordered pair (agent, user) of speakers with at least 30 s of speech, a stretch is a run
  of turns of these two only (a turn of a third speaker, a 1.5 s overlap of two long turns, or 3 s of silence ends
  it), 10 to 60 s long, with 1 s of room on both sides, in whole frames of which none holds a forbidden time. Two
  speakers give records for both choices of the agent.
  Nothing of a third speaker enters the user's channel: such a stretch is skipped (`docs/decisions/0084-*.md`).
- **The agent's text** is not the bundled transcript. The frozen thinker hears each agent turn's clip
  (`japanese.transcribe`, greedy, 512 ids at most; `ids.json` is saved after every batch, and the clips left at
  the deadline are not heard), its ids are the turn's tokens, the aligner times the text and `token_onsets` and
  `build_stream` make the turn, as for every record. A turn whose transcript did not end (`unended`), is empty
  (`silent`), has a character that the scripts do not allow, whose timed words leave more than 1 s of the turn (its
  own times, not its clip's) before the first or behind the last (`coverage`: speech with no tokens), whose words
  the aligner timed more than half a frame past the clip's end (`alignment`: tokens with no sound), whose clip's
  loudest 10 ms is below -50 dBFS while its transcript has text (`alignment`, not `silent`: the track lost the turn;
  decision 0146), whose clip has no such 10 ms where its tokens sound (SE to SS, 3 frames later; `alignment`), or
  whose alignment confidence is below 0.9 is not placed, nor is a turn that was not heard. A long one (over `BACK_S` =
  1.2 s) ends the stretch there, and so does a short one, unless `silent`, that answers a long user turn (the user's
  last long turn before it ends at most 0.8 s after its start, and no agent turn starts between that end and it;
  short user turns between change nothing), as its SE would be PAD. Another short one is
  left out of the stream and the agent channel (`short turns lost in records` counts those lost for another reason
  than `silent` that meet no user turn; `turns not heard in stretches` the agent turns that `asked` gave no step
  and that lie in a stretch that the heard turns leave).
- **No unanswered long turn, no talking over.** A record in which a long agent turn (over 1.2 s) would not sound in
  full is refused: `lay` dropped it (its SE would fall before the stretch or the previous turn's SS, or its stream
  past the end), or it crosses the edge of the stretch (beyond the first frame, whose label is IGNORE). Such a record
  would teach the agent to leave a turn unanswered. So is a record in which a long agent turn starts more than 0.8 s
  (`TALK_OVER`) before the end of a long user turn: it would teach the agent to talk over the user; a later start
  (latching) stays. So is a record whose user channel is silent throughout (`silent user channel`: its loudest
  10 ms below -50 dBFS) or in which the first held agent turn after the start of a user turn whose part of the user
  channel is silent starts at most 2 s (`ANSWER`) after its end (`an answer to a silent user turn`): it would teach
  the agent to answer silence (`saplex.cloud.basis.unanswerable`, decision 0147). One rule, `saplex.datagen.basis.kept`, ends a record: before the earliest SE (LEAD + 2 frames
  before the start of the turn's clip) of an agent turn, placed or not, that starts in its last frame or behind it,
  or is short and crosses its end or is short, placed and its stream crosses the end (again at the new end, until
  there is none: that SE is no PAD of it), and one frame behind its last user turn when no agent event reaches past
  it (what the agent did after it is not in the record). A record starts behind the SS of a placed agent turn whose
  stream crosses its start (SE before its second frame, SS in it: that SS would be PAD) and that is short or ends
  before its second frame; `saplex.cloud.basis.bounds` decides both ends, until neither moves, and a record they
  leave under 2 frames is refused (`empty`). A turn whose clip starts before the stretch is laid when its SE is in
  it; the clip's samples before the stretch (its PAD) are left out.
- **Backchannels, overlaps.** A turn of at most two tokens and 1.2 s is an `agent_backchannel` event, the user's short
  sounds over the agent are `user_aizuchi`. When a long user turn starts in the middle of a long agent turn, the agent
  yields at the next group of its tokens that sounds at least 5 frames after the user's start, within 1.5 s, using
  `saplex.datagen.barge_in.cut` (`barge_in` event, `heard_tokens`); the audio of the turn ends there with the same
  30 ms fade. Both channels are the real tracks at 24 kHz; no room tone is added.
- **Word-loss weight.** Every agent event has `weight` in its meta: 1 up to 8 tokens, 8 / tokens above, at least 0.1.
  The records teach timing; human chit-chat does not fit the persona. The trainer multiplies the class weight of
  each word piece of the turn by it (spec 04, "Loss (stage 3 onward)"); SE, SS, PAD and the pauses keep theirs, and
  a backchannel (at most two tokens) always weighs 1.
- **Rights.** `rights_id` is `basis-conversations-1500-ja`, whose row has `talker: false`:
  `scripts/train_talker.py::prepare` raises for a run that holds such a record. The user and agent voices are
  labels `bs-NN` (the speaker number) that say nothing of the dataset.

## J-CHAT windows (plan v2, B1)

`saplex.cloud.jchat`, run by `scripts/jchat.py` (app `saplex-jchat`, one L4 call per archive, three at a time). The
repository `sarulab-speech/J-CHAT` (gated; the owner accepted it) holds lists only; `transcribed_jchat/<subset>_train.json`
names, on the authors' storage `s3ds.mdx.jp` (read with no token), the archives of a lhotse Shar: `cuts.<n>.jsonl.gz`
(per dialogue: the words of reazonspeech-nemo-v2 with times, diarizer turns, read in memory only to tell the speakers of a
dialogue apart and never stored, `custom.shard_origin`)
and `recording.<n>.tar` (mono FLAC, 22.05 kHz, one per dialogue). A job streams an archive (at most `hours` of it) and
keeps, under `/data/jchat/windows/<subset>-<n>/` of the private volume `saplex-data`, the files of the windows of
stage 1a (`train.npz` with Mimi `codes` of 8 codebooks, made from the dialogue resampled straight from 22.05 to 24 kHz,
and `ends`; `train.json` with the words of the recognizer in each window as its sentence), `audio.flac` (16 kHz mono, the
windows one after the other) and `meta.json` (shard, dialogue and start of every window, the counts, the revision,
`sentences_rule` 2 and `codes_rule` 2; a part without these keys has sentences by the middle of each word and codes
made through 16 kHz); `meta.json` is written last, so a part without it is cut again after a preemption.
Parts stored before `sentences_rule` 2 are given its sentences by `jchat.retext` (`scripts/jchat.py::retext`, CPU,
from the manifests read again; dry unless `--no-dry`), which keeps their old sentences beside them as `train.v1.json`.
A trainer refuses a part that is still without `sentences_rule` 2 (`jchat.check_sentences`).
The stored set `cer-jchat-dev` (`/data/sets/cer-jchat-dev`, `scripts/jchat.py::devset`: the windows with a text of
the held-out dev parts) has `sentences_rule` 2 in its index and in each item its `dialogue`, the part and the number
of the dialogue in it (no id of the corpus). The set built under the first rule got the texts of the second by
`jchat.dev_texts` (`scripts/jchat.py::devtexts`, a CPU): the same items and clips, the old index kept as
`index.v1.json`, and in `unscored` the ids of the windows whose text now has no character that a CER counts; they
are no items any more, so no reader of the set scores them.

| Rule | Value |
|---|---|
| Window | 5 to 30 s in whole frames of 80 ms, cut at the widest pause of 0.2 s or more, 0.1 s of the pause kept at each end |
| Filters | `noise`: range of levels under 13 dB; `music`: change of the spectral shape under 0.18; `voices`: under 30% of loud moments with a clear voice period; `empty`: no word of the recognizer. Values from the pilot (`docs/reports/M7-B1-jchat.md`) |
| Sentence | a word belongs to the window in which it starts, else to the window that begins at most `LEAD` = 0.2 s after its start, else to none; its end is not used (the corpus gives the time to the next word as a word's duration) |
| Hold-out | `held(show)` of the shard of origin (the corpus names no show): SHA-256 mod 100, 0 is "dev", 1 is "sealed"; held-out windows go to `/data/jchat/heldout/<split>/<part>/`, and `store` raises on a shard in a folder of another split |

## Window audio of read speech (plan v2, B7)

`saplex.cloud.read_windows`, run by `scripts/read_windows.py` (app `saplex-read-windows`, CPU, one container per
ReazonSpeech archive). The windows of stage 1a of ReazonSpeech and Common Voice with the audio that the ear hears and
no Mimi codes, below `/data/read-windows/<corpus>/` of the private volume `saplex-data`:

| File | Content |
|---|---|
| `held.json` | the clip names that the corpus keeps for evaluation: ReazonSpeech the clips of the archives `reazon.HELD` (none); Common Voice every clip of `dev.tsv` and `test.tsv` and every clip of their speakers (names only: the speaker field stays in memory, decision 0010) |
| `<part>/audio.flac` | mono, 16 kHz, the windows one after the other; a window is its clips one after the other, padded with zeros to whole frames of 1280 samples |
| `<part>/train.npz` | `ends`: the frame behind each window (samples of the file = `ends[-1]` x 1280) |
| `<part>/train.json` | the sentence of each window (its clips' sentences joined), as in a J-CHAT part |
| `<part>/meta.json` | `clips`: the clip names of each window; `stats`: windows, windows left out, hours. Written last: a part without it is built again, a part with it is skipped |

Parts: ReazonSpeech `archive-<hex>`, a window for each clip of the archive that decodes and is at most 12 s, in the
order of sha256(seed:name); Common Voice `part-NNN` of `commonvoice.windows` (1 to `most` clips, the same choice for
the same seed). `saplex.datagen.heldout.check_clips(root, names)` raises when a clip of `names`, or with no `names`
of any finished part below `root`, is in `root/held.json` (or `held.json` is missing): a build calls it before it
writes a part, a trainer calls `heldout.check_clips(root)` before its first update. The stored evaluation sets do not
keep their source clip names; their clips come from Common Voice dev and test speakers, which `held.json` holds out.

## Fresh questions for stage 1b (plan v2, B4)

The 1b of M4-03 learned its 8,952 questions by heart. Its data now is built by `scripts/fresh_questions.py::build`
(`saplex.datagen.details`, `saplex.datagen.fresh`), about 40,000 utterances, each text used once:

- **Questions.** One to three details each (a number with its counter, a time or a date, a name of a person, a place
  or a thing), in clauses of many frames and topics, opened and ended by many asks that invite the answer to repeat
  them. A detail is stored in `meta.json` as `surface` (as written in the text) and `forms` (kanji, digits, wide
  digits; for a name also its hiragana and katakana): the spellings that `saplex.eval.sets.right` folds, so a loss
  can weight the answer tokens that copy it. 10 to 20% of the questions are minimal pairs (`pair`: `id`, `role`, the
  `changed` detail): the same question with one other detail, read in the same voice, kind and chain.
- **No overlap with the evaluation.** At every build `fresh.guard` raises if a text shares a name, a number set or a
  template with fact test v2 (dev and sealed), a generic question of it, or a stored set of real speech
  (`fresh.marks`: the sentences of the real sets, read from the private volume; a build that finds none stops). A
  number inside a longer number is another number (十分 is not in 二十分), and the facts of the real sets, common words
  such as 日本, are not held. A drawn question that overlaps is drawn again. Voices are those of the training split (`heldout.check`); recorded turns
  come from training speakers only (`saplex.cloud.user_side.speakers`). Stage 1b runs the same checks on
  the folders it trains on before its first update (spec 04, "Guards of stage 1b").
- **Answers.** The frozen thinker's greedy answer (at most 48 tokens) to the text, as `teach` writes it, kept only if it
  repeats every detail (`fresh.covers`): a number or a time must stand as that number with its counter, in kanji or
  in digits (17箱 is not in 77箱 or 117箱, 3時 not in 13時 or 3時半; the bare numeral does not count; 4,200円 is
  4200円).
- **Audio.** Questions: designed voices of the training split (Qwen3-TTS, the recognizer must hear every detail:
  `fresh.heard`, a number or a time as in the answers, a name also by its kana reading; `regate --run <run>` gates the
  clips of a stored run again and the next `build --run` with the options of its first call packs them anew),
  plain or through a chain of `[processed]`, per the shares of `[mix]` (real 0.45, processed 0.30, plain 0.25 of the
  utterances; the build aims at `--real 0.30`). Recorded turns: Common Voice (speakers take up to the smallest cap of
  `user_side.CAPS` that gives the clips wanted) and ReazonSpeech (`--archives`, in turn) sentences with a detail
  (`real_sets.details`; `fetch --detail`), the answer to the transcript, a chain of `[real]`. The fetched clips stay
  on the private volume (`user-side/<run>`): `--clips <run>` builds from them without a download. 0.3 s of silence stand
  before and behind each utterance. A text used again (`--times`) has another voice and another chain every time.
- **Folders.** `train-NNN` and `dev-NNN` (2% of the units, same voices; a recorded turn's split is drawn from its text, so a sentence read by several
  speakers lands in one split) of at most 2,000 utterances below
  `M7-B4/<run>/`: `train.npz`, `train.json`, `answers.json` as `teach` writes them, and `meta.json` (id, text, source,
  kind, voice, chain, details, pair, frame, topic, split, use). Stage 1b names the folders in `--data`.
  The waves the codec took are kept at 16 kHz as `saplex-data:/fresh/M7-B4/<run>/<folder>/audio.flac` (private:
  recorded turns are real speech); utterance i is samples `ends[i-1]*1280` to `ends[i]*1280` (`fresh.user_audio`).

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
    talker: bool  # may the talker be trained on the agent channel: false where it is a real person's voice
```

Splits are by group: no speaker, no script family and no parent has records in two splits.

- **Speaker**: who is heard on the user channel, a designed voice (its voice id) or the speaker of a recording;
  the id of a designed voice gives the split ("Sets of M1").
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

### Held-out voices

`configs/eval/heldout.json` names the voices that evaluation sets are spoken in: the dev and sealed designed voices
(`qwen3_tts`, the numbers of `saplex.datagen.voices.split`) and Open JTalk (`open_jtalk: never`). The places for
Common Voice, ReazonSpeech and J-CHAT hold the rules of the tasks that hold out their speakers; `basis` lists the
labels of the held-out persons of the real conversations, which `heldout.check` refuses too. `saplex.datagen.heldout.check`
raises when a record of the split `train` names a held-out voice. It is called where records are built
(`saplex.cloud.records.record`) and where training data is loaded (the dialogue and single-turn loaders of
`scripts/train_thinker.py`), so a build fails instead of noting the finding.
