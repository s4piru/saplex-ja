# 0005 The key classification is tested in CI without torch; the tests that build a model carry the marker `moshi`

## Context

- M0-13 asks for a test on a tiny random config: every key is classified, a renamed key raises. Building even a
  tiny talker needs `torch` and `moshi` 0.2.13.
- CI runs `make setup` and `make check` on Python 3.11 and installs neither. moshi brings torch, an audio device
  library and a web server with it, and it needs `huggingface-hub` below 1.0, which the extra `fetch` contradicts.
- What can go wrong in the audit is mostly a matter of names and shapes: a key that no rule explains, a layer
  that gets the wrong number, rows cut at the wrong place.

## Decision

- `saplex.model.talker_keys.classify` is plain Python over names and shapes. CI tests it on
  `tests/fixtures/llm_jp_moshi_v1_keys.json`: the 355 key names and shapes of the real checkpoint and the shape and
  SHA-256 of the Qwen table, read from the safetensors headers on the model volume (20 kB, no weights).
- The tests that build a tiny random `LMModel` (in `tests/model/test_talker_keys.py`) carry the marker `moshi`.
  The default run deselects it, as it does `gpu` and `upstream`.
- `torch`, `moshi==0.2.13` and `safetensors` are the extra `moshi` of `pyproject.toml`. `make setup` does not install
  it.

## Consequences

- A change to `talker_build` or `talker_bench` is not checked by CI. Run
  `python -m pip install -e ".[moshi]" && pytest -m moshi` (CPU only, about 5 s) and paste its last line into the
  pull request.
- `modal run scripts/measure_talker.py::keys` builds all four candidates from the real files on the device `meta`
  and writes the fixture; it fails if moshi's classes and the classification disagree about the real checkpoint.
- The extras `moshi` and `fetch` do not install into one environment. `fetch` is installed only in the image of
  the fetch job.

## Status

Accepted on 2026-12-03 (M0-13).
