# saplex-ja

A Japanese implementation of "An LLM Is All You Need" (arXiv:2611.14774): full-duplex spoken dialogue
with a frozen Qwen3-Omni thinker that decides, every 80 ms, whether to speak, pause, yield or take the floor.

- Demo: https://saplex-lemon.pages.dev/ (Japanese page `/ja/`, English page `/en/`)
- Model weights: https://huggingface.co/s4piru/saplex-ja
- Blog (Japanese): https://zenn.dev/s4piru/articles/e7636dfbe02d0f
- Blog (English): https://s4piru.org/blog/saplex-ja/
- 日本語の使い方: [README.ja.md](README.ja.md)

Status: the released model (the C2 mouth with the D3 head behind a switch; gate 4 approved with known limits,
`docs/reports/M7-release-gate.md`) is described in `MODEL_CARD.md`, and its weights are on Hugging Face as
[`s4piru/saplex-ja`](https://huggingface.co/s4piru/saplex-ja). Publishing the demo is the owner's step. Progress is
tracked in `docs/guide/STATUS.md`.

- Design: `docs/spec/` (start with `00-overview.md`)
- How to implement: `docs/guide/` (start with `README.md` and `WORKFLOW.md`)
- Rules for coding agents: `CLAUDE.md`

## Run the released model

This guide takes you from a fresh clone to an answer, spoken by the model, to a question that you recorded. Everything
heavy runs on [Modal](https://modal.com): your computer only sends the commands, the question and gets the answer.

### What you get

- **Fast mode** (the default): the mouth alone. The frozen thinker with the mouth's LoRA hears you and decides every
  80 ms to speak, pause or yield; the talker voices it. It opens faster and costs less per try.
- **Smart mode** (`--head`): the same, with the head on. The mouth hands the content of a longer answer to the head
  (the same thinker without the LoRA) and says what the head writes. It opens slower and costs about twice as much
  per try.

`MODEL_CARD.md` has the parts, the training data, the measured numbers and the limits of both modes.

### Requirements

- Python 3.10 or later (`pyproject.toml`), and git.
- A [Modal](https://modal.com) account with a payment method, able to rent an H200 GPU (141 GB class).
- A [Hugging Face](https://huggingface.co) account and a read token (Settings, Access Tokens). The base models are
  public; the token is used for every download.
- No GPU, no large disk on your computer: nothing is stored locally beyond the checkout. Two Modal volumes hold the
  files: `saplex-models` (the base models, about 87 GB) and `saplex-runs` (the released files, about 3 GB).
- `ffmpeg` on your computer to convert a recording (step 6).

### Step by step

1. **Clone the repository with its submodule** (the authors' inference code, `third_party/awaken`):

   ```
   git clone --recurse-submodules https://github.com/s4piru/saplex-ja && cd saplex-ja
   ```

2. **Install** the package and the Modal client (the extra `cloud`):

   ```
   make setup
   python -m pip install -e ".[cloud]"
   ```

   A virtual environment (`python -m venv .venv && . .venv/bin/activate`) first is a good idea.

3. **Log in to Modal.** This opens a browser and stores a token in `~/.modal.toml`:

   ```
   modal setup
   ```

4. **Store your Hugging Face token as the Modal secret `huggingface`**, with the key `HF_TOKEN`. The jobs read it
   from there; it never goes into the repository:

   ```
   modal secret create huggingface HF_TOKEN=<your read token>
   ```

5. **Fetch the base models** into the volume `saplex-models` (once; no GPU; it runs in Modal, detached, so you may
   close the terminal):

   ```
   modal run --detach scripts/fetch_models.py::fetch --release --full --minutes 90
   ```

   It prints `run <id>, function call <id>` and then waits for the job. `--release` takes only the three base models
   that the released model reads, at the revisions this project pins: Qwen3-Omni-30B-A3B-Instruct, LLM-jp-Moshi-v1 and
   the Mimi codec of `kyutai/moshiko-pytorch-bf16`, about 87 GB. With `--release` it changes no file of your checkout
   (without it, it takes every pinned model, about 173 GB, and rewrites `locks/models.json`). The job ends at its
   deadline, `--minutes` after the command.

6. **Pull the released files** from Hugging Face into the volume `saplex-runs` (once; no GPU):

   ```
   modal run scripts/release.py::pull
   ```

   It downloads the files that the volume lacks at the paths that `configs/serve/profile_ja_live.yaml` names, checks
   the MD5 of each before it takes its name, and prints
   `saplex-runs: <k> files of s4piru/saplex-ja kept, <d> downloaded, every MD5 the release's`. A second run downloads
   nothing.

7. **Record a question.** Speak Japanese, a few seconds (one or two sentences), with any recorder. Convert it to the
   only format the command takes, mono PCM16 WAV at 24 kHz:

   ```
   ffmpeg -i my_recording.m4a -ac 1 -ar 24000 -c:a pcm_s16le question.wav
   ```

8. **Talk to the model**, in fast mode or in smart mode:

   ```
   modal run scripts/release.py::talk --wav question.wav           # fast mode
   modal run scripts/release.py::talk --wav question.wav --head    # smart mode
   ```

   | Option | Default | Meaning |
   |---|---|---|
   | `--wav` | (required) | the question: mono PCM16 WAV at 24 kHz |
   | `--out` | `answer.wav` | where the answer is written on your computer |
   | `--head` | off | smart mode: the head on |
   | `--seconds` | the question's length + 20, at most 180 | the whole conversation in seconds (question and the silence after it); never shorter than the question, at most 180 |
   | `--minutes` | 20 | the job's deadline, counted from the command |

   The model hears your question followed by silence, at real-time pace, as in a live conversation. When the job ends
   the command prints two lines: the text that the model said, and
   `answer.wav: opened in <s> s, <s> s, $<cost>` (the seconds to load the engine, the seconds of the whole job, its
   GPU cost at Modal's price). `answer.wav` holds the model's voice only, as long as the whole conversation, mono
   24 kHz: it is silent while you speak. Play it with any player (`afplay answer.wav` on macOS, `ffplay answer.wav`
   elsewhere).

Modal carries your question to the job as its input; it is written to no volume.

### Time and cost per try

Every `talk` starts a new container on one H200, loads the models and compiles the engine, then answers. At Modal's
H200 price with this project's CPU and memory, 6.39 USD an hour:

| Mode | Engine open | Cost of a 16 s question |
|---|---|---|
| Fast | about 122 s | about 0.30 USD |
| Smart (`--head`) | about 275 s | about 0.60 USD |

The very first `talk` also builds the container image (it clones and installs the authors' code), which adds several
minutes once. GPU memory: about 82 GB in fast mode, 84 GB in smart mode, a peak of about 111 GB.

### Troubleshooting

| What you see | What to do |
|---|---|
| Modal stops before any job starts with an error about the secret `huggingface` | Create it as in step 4, with the key spelled `HF_TOKEN`. |
| `talk` sits waiting for a GPU | Modal has no free H200 at the moment; the wait counts against `--minutes`. Try again later, or give more `--minutes`. |
| `pull` fails with `these files differ from the release and are not overwritten: [...]` | A file in `saplex-runs` is not the released one. Remove each named file with `modal volume rm saplex-runs <path>` and run `pull` again. |
| `pull` fails with `<file>: the download has another MD5 than the release` | The download was damaged; nothing was kept. Run `pull` again. |
| `talk --head` fails with `the head pack is not the release's` | Run `pull` (step 6). |
| `question.wav: a mono PCM16 file at 24 kHz is needed` | Convert the recording with the `ffmpeg` line of step 7. |
| `question.wav: a conversation of <n> s; the engine holds at most 180 s` | Use a shorter question or a smaller `--seconds`. |
| The first `talk` takes much longer than the table says | The image is built once and the engine compiles in every new container; this is expected. |
| `TimeoutExpired`, `talk failed` with a log, or a Modal timeout | The job passed its deadline (often after a long wait for a GPU). Run it again with a larger `--minutes`. |
| `talk` fails while loading a model | The base models are missing: run step 5 and let it finish. |

### What this is not

- It does not run locally or on a CPU: one H200 on Modal is needed.
- `talk` is not a live microphone client: it answers one recorded question. The live, streaming conversation is the
  web demo (link above).
- It speaks and understands Japanese only. It is a research demo, not a product; no human listened to its answers
  (`MODEL_CARD.md`).

### Where to go next

- `MODEL_CARD.md`: the training data, the measured numbers and the limits.
- `docs/spec/00-overview.md`: how the system works.
- Training from scratch: the milestone guides in `docs/guide/`; what it cost is in `docs/reports/costs.md`.

## Developing

### Quick start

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

## License

The code is Apache-2.0 (`LICENSE`, `NOTICE`); commercial use is allowed. The weights on Hugging Face are under
Apache-2.0 as far as the authors' own rights go. They were trained with the data listed in `MODEL_CARD.md`, some of it
under non-commercial or purpose-limited terms: read that list and use the weights at your own responsibility. The
authors are not lawyers. Models, datasets and voices keep their own terms; see `docs/spec/08-costs-licenses-risks.md`.
