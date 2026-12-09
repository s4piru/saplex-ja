# M7-B2 the ear on J-CHAT: what was built, and the smoke run

Recipe: decision 0086 (transcripts of the corpus as targets, stage 1a). Switches: decision 0087.

## Built

| Item | Where |
|---|---|
| 1a reads `jchat` (all finished parts) or `jchat:<part>+<part>`; held-out part or show raises; `--longest` and empty-sentence windows dropped while reading | `scripts/train_thinker.py` (`window_groups`, `stored`, `ear`), `saplex.cloud.jchat.parts`, `heldout.check_parts`, `configs/eval/heldout.json` |
| `--shares jchat=0.75` (others split the rest); fixed pattern of 1,000 draws, in the manifest | `thinker_train.pools`, `picks` |
| `--every N`: `model-<step>.pt` in the run folder, every stage; `--start` takes such a file | `run`, `loaded` |
| `hear --start <run or file> --sets a,b`: CER of both ears per set, one table | `set_codes_job` (L4), `hear_sets_job` (H200) |
| `cer-jchat-dev` (270 windows with a text of the 4 held-out dev parts, 4,946 s; the reference is recognizer output: **relative**) | `jchat.dev_set`, `scripts/jchat.py::devset`, `/data/sets/cer-jchat-dev` |
| `scripts/jchat.py::main` KeyError `chars` on a part done before | test in `tests/cloud/test_jchat_script.py` |

## Ear D

| Stage | Run |
|---|---|
| after 1a | `M4-03/20261208T005124Z` (15,109 of 16,000 updates; start `M4-03/20261207T161906Z`) |
| after 1b | `M4-03/20261208T060151Z` (start: the run above) |

## Smoke (H200, 4 x 4, `--longest 375` = 30 s, J-CHAT 0.75, `20261205T215042Z` 0.25)

Run `M7-B2/20261209T054327Z`, from `M4-03/20261208T005124Z`, 32 finished J-CHAT parts: 45,748 windows of at most 30 s, plus 109,961 CV clips.

| Number | Value |
|---|---|
| Updates / seconds per update (log) | 20 / 0.99 s (train 41 s with two checkpoints; load 132 s) |
| Peak GPU memory | 72.3 GiB of 140: the configured 4 x 4 fits windows of 30 s; 8 x 2 not tried |
| Mean loss of the 20 updates | 1.74 per token |
| Checkpoints | `model-000010.pt`, `model-000020.pt`, `model.pt` (371 MiB each) |
| List price | smoke $0.29; hear $0.79 and $0.93; a start that failed after the load $0.25; devset and codes cents: about $2.4 of $4 |

CER of the sets (%, 200 and 270 clips), one job per model (`hear --sets cer-common-voice-dev,cer-jchat-dev`):

| Ear | cer-common-voice-dev | cer-jchat-dev (relative) |
|---|---|---|
| native (frozen thinker, LoRA off; the same from every start) | 12.9 | 30.1 |
| ear D after 1a | 66.0 | 86.6 |
| after 20 updates (step 20) | 59.3 | 71.7 |

Native was first read through the LoRA of `--start` with dropout on (28.2 / 28.5 and 53.4 / 48.1, not native); now with the LoRA off (`lora.without`), rerun once on D after 1a (`M4-03/20261208T005124Z`, `M7-B2/20261209T...` list price $0.72 plus cents for codes). The M4-03 gate distance was measured against 15.86%. 20 updates show that the pipeline learns on
J-CHAT, not what a real run reaches.

## Not done

A real run, a choice of shares or learning rate, the CER of the step 10 checkpoint, a listening check (no human
listened). Windows of J-CHAT built after the smoke are read by the next start.
