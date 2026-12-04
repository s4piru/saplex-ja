# 0013 The baseline stays on moshi 0.2.13, and risk R10 is closed for the demo stack

## Context

- The model card of LLM-jp-Moshi-v1 names a version once, in its installation line (line 47 of 95 at the pinned
  revision): `pip install moshi<=0.2.2 sphn==0.1.12`, for `moshi.server --hf-repo`. It gives no reason. The project
  pins `moshi==0.2.13`, the version of the authors' code, and the engine loads three files by path. Risk R10 asks
  whether the model works that way; issue #41 left the answer to the owner's ear.
- Measured (`docs/reports/M1b-02-baseline.md`): the checkpoint loads with the strict loader; on an L4 and an A10
  the reply has 24,000 Hz, is not silent and comes with Japanese text (97 of 97 and 92 of 95 characters).
- The owner listened: "the L4 reply is fine; the A10 reply mispronounces 「図書館」; everything else sounded fine."
- Qwen3-ASR, which never sees the text of the model, names Japanese for both replies and writes the text back with
  a character error rate of 0.21 (L4) and 0.15 (A10), kana 0.12 and 0.15 (same report, "Recognizer check"). The
  differences are single words. 図書館 is in the text of the L4 run only, and the recognizer writes 食パン at both
  places, so the note most likely names the other file.
- The two replies differ because the engine samples every token (temperature 0.7 for text, 0.8 for audio): the
  same seven files by their hashes, the same clip and seed, and the texts part after six characters.

## Options

1. Close R10 for the demo stack and keep `moshi==0.2.13`.
2. Keep R10 open until the model has run under 0.2.2 next to 0.2.13: a second image, the adapter of record 0011
   checked against the older package, GPU runs, and enough clips to tell a difference from the spread of sampling.
3. Pin the baseline to `moshi<=0.2.2`: two versions of the package in one project (`saplex.model.talker_build`
   builds on 0.2.13), and the adapter written and measured again.

## Decision

Option 1. What R10 feared did not happen: under 0.2.13 the model loads, the owner understood both replies, and a
recognizer reads the model's own text back from the audio. One misread word in one sampled reply shows that the
baseline can misread a word. It shows no version problem (the package computes every frame, and the rest was
understood) and no GPU problem (both GPUs ran the same files, and one sample each compares nothing). A small loss
of quality against 0.2.2 is not excluded. The demo stack does not need to know that, since it tests the
infrastructure; a reported score of the baseline does, so M3-04, the first task that scores it, compares the
two versions first.

## Consequences

- The rows of R10 in spec 08 and in `design-plan.md` say closed for the demo stack. The other half of the risk
  (transformers 5.x, the keys of the talker) is not touched.
- `tasks/tasks.json`, M3-04: one more step, minutes of a 24 GB GPU inside the budget of that task.
- The misread word goes to the issue "[review] listening backlog", which blocks nothing.

## How to undo

Put "open" back into the two rows of R10, take the step out of M3-04 (`tasks/tasks.json`, then
`python scripts/render_guides.py`) and take option 2: `moshi==0.2.2` and `sphn==0.1.12` in the image of
`scripts/measure_baseline.py`, and several clips replayed under both versions (one clip shows only that the model
runs). The pin itself is unchanged.

## Status

Decided on 2026-12-04 by the coding agent under the owner's delegation of that day; the owner can overturn it.
