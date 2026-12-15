# saplex-ja

A Japanese implementation of "An LLM Is All You Need" (arXiv:2611.14774): full-duplex spoken dialogue
with a frozen Qwen3-Omni thinker that decides, every 80 ms, whether to speak, pause, yield or take the floor.

Status: the released model (the C2 mouth with the D3 head behind a switch; gate 4 approved with known limits,
`docs/reports/M7-release-gate.md`) is described in `MODEL_CARD.md`, and its weights are on Hugging Face as
[`s4piru/saplex-ja`](https://huggingface.co/s4piru/saplex-ja). Publishing the demo is the owner's step. Progress is
tracked in `docs/guide/STATUS.md`.

- Design: `docs/spec/` (start with `00-overview.md`)
- How to implement: `docs/guide/` (start with `README.md` and `WORKFLOW.md`)
- Rules for coding agents: `CLAUDE.md`

## Quick start

```
make setup
make check
```

`make check` also runs the tests of the web client with `node --test`: Node.js 22, no npm package.

No GPU is needed until task M0-09. GPU work runs on rented cloud instances (Modal) under explicit budgets.

The authors' code is the git submodule `third_party/awaken` (read-only), pinned in `locks/code.json`. A fresh
clone holds an empty directory there until the submodule is fetched:

```
git submodule update --init              # once per checkout
make doctor                              # the checkout against locks/code.json; fails while the submodule is missing
python -m pip install -e ".[upstream]"   # torch, for the next line only; no GPU is used
pytest -m upstream                       # our grammar against the authors' state machine
python -m pip install -e ".[moshi]"      # torch and moshi 0.2.13, for the next line only; no GPU is used
pytest -m moshi                          # the talker candidates and the baseline engine, with stand-ins for the weights
```

`make setup` and `make check` need neither the submodule nor torch. CI runs these two and then, in the same job
`check`, fetches the submodule, installs the extra `upstream` with the CPU wheel of torch and runs
`pytest -m upstream` (`docs/decisions/0024-upstream-check-in-ci.md`).

## Run the released model

It runs on Modal, on one H200 (141 GB class): about 82 GB of GPU memory in fast mode, 84 GB in smart mode (the head
on), a peak of about 111 GB. You need a Modal account that can rent an H200, and a Modal secret `huggingface` with
the key `HF_TOKEN` (a Hugging Face read token).

```
git clone --recurse-submodules https://github.com/s4piru/saplex-ja && cd saplex-ja
make setup && python -m pip install -e ".[cloud]" && modal setup
modal run --detach scripts/fetch_models.py::fetch --release --full --minutes 90   # once: the base models
modal run scripts/release.py::pull                                              # once: the released files
modal run scripts/release.py::talk --wav question.wav                           # fast mode: writes answer.wav
modal run scripts/release.py::talk --wav question.wav --head                    # smart mode: the head on
```

`fetch --release` takes no GPU and puts the three base models that the released model reads into your volume
`saplex-models` at the revisions this project pins: Qwen3-Omni-30B-A3B-Instruct, LLM-jp-Moshi-v1 and the Mimi codec of
`kyutai/moshiko-pytorch-bf16`, about 87 GB (without `--release` it takes every pinned model, about 173 GB). `pull` takes
no GPU and downloads the files of the Hugging Face repository into your volume `saplex-runs` at the paths that
`configs/serve/profile_ja_live.yaml` names, and checks every MD5; it never overwrites a file that differs.

`talk` lets the engine as it is served answer a mono PCM16 WAV file at 24 kHz, followed by 20 s of silence up to 180 s
in all (`--seconds` sets the whole length), at real-time pace, writes the agent's audio to `--out` (`answer.wav`) and
prints the text and the cost. Every `talk` starts a new container, which loads the models and compiles the engine first
(the first one also builds its image): that takes minutes. At Modal's H200 price with this project's CPU and memory,
6.39 USD an hour, a try of a 16 s question costs about 0.30 USD in fast mode (open in 122 s) and 0.60 USD in smart mode
(open in 275 s). Modal carries the question to the job as its input; it is written to no volume.

## License

The code is Apache-2.0 (`LICENSE`, `NOTICE`); commercial use is allowed. The weights on Hugging Face are under
Apache-2.0 as far as the authors' own rights go. They were trained with the data listed in `MODEL_CARD.md`, some of it
under non-commercial or purpose-limited terms: read that list and use the weights at your own responsibility. The
authors are not lawyers. Models, datasets and voices keep their own terms; see `docs/spec/08-costs-licenses-risks.md`.
