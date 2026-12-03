# 0011 The baseline engine runs the first step of the model in `start` and uses one codec

## Context

- `LMGen.step` of moshi 0.2.13 returns nothing for the first step of a conversation, and the model never reads the
  audio codes it is given in that step: every stream is fed its start token there, and the codes are overwritten
  before their place is read again. Checked on a small random model: the first-frame codes, zeros and fives in that
  step give the same conversation.
- The engine contract (spec 07) wants `frame_samples` samples from every `step`, and the relay numbers one agent
  packet per frame it reads.
- The two tools of the package differ. `moshi.server` drops the first frame (N frames in, N - 1 out) and resets the
  codec so that the second frame is encoded like a first one. `moshi.run_inference` steps the first frame twice
  (N in, N out), so its first frame costs two steps of the model.
- `reset_streaming` of a Mimi instance resets its encoder and its decoder together. The authors of the paper keep two
  instances because they reset the two directions at different times.

## Decision

`LlmJpMoshiEngine.start` resets the codec and the model and runs the first step itself, with codes of zero. Every
`step` then returns a frame. One Mimi instance serves both directions and is reset only in `start`.

## Consequences

- N frames in, N frames out, and the model hears the user from the first frame on. The output is that of
  `run_inference`, sample for sample (`tests/serve/test_llm_jp_moshi.py`, marker `moshi`).
- No step costs two steps of the model. The relay never makes up lost time, so a slow first step would delay the
  whole session.
- `start` takes one step of the model longer. The relay calls it before it sends `ready`.
- `open` and `start` draw random numbers before the first frame; `start` seeds torch first, so a conversation
  depends on its seed and its input only.

## Status

Accepted on 2026-12-03 (M1b-02).
