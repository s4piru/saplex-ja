# 0028 The text generation runs both models on one GPU, samples Gemma as its card says, and takes the readings of numbers and names from Gemma, checked by form

## Context

- Spec 03 and `design-plan.md` section 5.2 name the two generators and the sampling of the thinker (temperature
  0.7, top-p 0.9, marked as inferred). They do not say how a dialogue of several exchanges is produced, how Gemma
  is sampled or prompted, who decides a reading, or what the id of a script family is.
- A dialogue alternates: every reply needs the user utterance before it, and every user utterance the reply
  before it. With one model per job, a dialogue of 8 exchanges would need 16 jobs, or the thinker would have to
  answer users that never heard its replies.
- The H200 has 139.8 GiB; the thinker holds 59.1 GiB (M0-12) and the bf16 weights of Gemma 4 31B are 58.3 GiB.
- `transformers` cuts sampling to the 50 most likely IDs unless `top_k` is set; the checkpoint of the thinker
  sets nothing. The model card of Gemma 4 gives one sampling for every use: temperature 1.0, top-p 0.95, top-k 64.
- The dictionary (UniDic) reads 二〇二六年 as ニレーニロクネン, 九時四分 as キュージシフン, 富士山 as フジヤマ and 羽生
  as ハブ. Spec 03 says the reading of a number is "fixed at script time"; the task says the readings of numbers,
  counters, dates and names are requested from the generator.
- `check_splits` needs a script family for every dialogue (decision 0026), and `Utterance.voice` is a required
  field that nothing can fill before the synthesis (M1-04).

## Decision

- **One job, one H200, both models loaded**, with plain `transformers` for both: the thinker as in M0-12, Gemma
  as `Gemma4ForConditionalGeneration` in bf16. All scripts of a run advance together, one exchange at a time, in
  batches whose size follows from the memory that is free. No inference server, no quantization, no second image.
- **The thinker** samples at temperature 0.7 and top-p 0.9 with `top_k=0`, so the two numbers of the plan are the
  whole sampling, under the content mask. It gets at most 61 new tokens: a reply that has not ended by then is
  too long for the filter anyway.
- **Gemma** samples as its card says. It gets a system message (the role, the topic, the register, the rules of
  writing) and one user message (the dialogue so far and the kind of the next utterance), with thinking off. It
  is not given the dialogue as its own turns: its side of the dialogue is the user's, and the request for a kind
  has to stand somewhere.
- **Readings.** The dictionary finds the spans it is known to misread (numerals with their counters, proper names
  with what follows them directly) and reads everything else. Gemma is asked for each span, without sampling.
  The answer is used only if it is exactly one line per span and every reading is kana of a plausible length;
  otherwise the utterance is not kept. Nothing judges whether a reading is right: both readings are written out
  for a reader, with whether they agree once long vowels are written alike.
- **Conventions.** The script family id is `<run id>-<four digits>`. `Utterance.voice` is the empty string until
  M1-04. `kind` of a user utterance is the kind that was requested; `kind` of a reply is `question` if it ends
  with ？, else `statement`.
- An utterance that is not kept is written again, 5 times in all, then its script ends unfinished. `opening`
  allows 3 kept replies with the same first 12 IDs (the plan gives the 12 and no count).
- Every call of `generate` has its own recorded seed. A run is repeatable only as a whole.

## Consequences

- One cold start pays for two loads, and the host needs room for the weights of one model at a time on their way
  to the GPU (128 GiB requested). Whether both fit as computed is first seen in the smoke run.
- The speed is that of `transformers` with small batches, not of an inference server. For 50 dialogues that is
  minutes; before the corpus of M1-05 is generated, the measured tokens a second decide whether Gemma moves to a
  server and the two sides are decoupled.
- A reading can be wrong and pass. Until a native speaker has read `readings.jsonl` of a run, the readings of
  numbers and names are unreviewed model output, and the synthesis (M1-04) inherits them.
- The readings depend on the dictionary version, so the image pins fugashi and unidic-lite (extra `textgen`).
- `kind` of a user utterance says what was asked for. If the timeline composer needs to know that an utterance
  really trails off, something has to check it.
- The 5 tries, the cap of 3 and the limit of 96 tokens for the user are starting values; the dry run measures
  what they cost.

## Status

Accepted for M1-02 by the coding agent, before any GPU run. It is no decision that the plan leaves to the owner;
the numbers in it are starting values that the dry run may change.
