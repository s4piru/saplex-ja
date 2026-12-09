# M7-B1 J-CHAT: fetching and cutting into windows (first part)

**Status: blocked on the owner. The token of the secret `huggingface` is not on the access list of the dataset, so no
audio was read and no pilot was run.** Code and tests are done against made-up archives.

## What the owner must do

Open https://huggingface.co/datasets/sarulab-speech/J-CHAT while logged in to the account that made the secret
`huggingface`, and accept the gate (automatic approval; the terms: use solely for the purpose of Article 30-4 of the
Japanese Copyright Act). Then run `SAPLEX_TASK=M7-B1 modal run --detach scripts/jchat.py::main` (podcast and
youtube, archive 0 each); the printed line has the windows and seconds by filter and the cost.

## The dataset as found (card and paper arXiv:2407.15828, public parts)

| Item | Found |
|---|---|
| Size | 76,000 h of Japanese dialogue: YouTube 11 k h, podcast 65 k h; train/valid/test/other = 10872.5/108.7/1.2/(rest) h (YouTube), 57291.5/575/1.3 h (podcast) |
| Gate | `gated: auto` (accept the terms on the page); card license "other", CC BY-NC 4.0; revision `c1976b48` of 2025-02-09 pinned in `jchat.REVISION` |
| Repository | lists only: `filelists/<subset>_<split>.txt` (urls of webdataset shards) and `transcribed_jchat/<subset>_<split>.json` (lhotse Shar fields); both 403 for our token |
| Transcripts | by reazonspeech-nemo-v2 (card) |
| Making | Whisper language id (p > 0.8), pyannote diarization, dialogues split at gaps of 5 s or more, dialogues with one speaker over 80% dropped, Demucs on everything (paper); audio is mono per dialogue |
| Not known | file format and sampling rate, the manifest fields (so which field is a show or channel), archive sizes: the files were unreadable |

## What is built

| Part | Where |
|---|---|
| Windows 5 to 30 s at pauses, three filters, `held(show)`, `store`, `part` (resumable per archive) | `src/saplex/cloud/jchat.py` |
| Modal app `saplex-jchat`: `main` (archives, 3 L4 at a time, prints the filter counts and the list-price cost), `probe` | `scripts/jchat.py` |
| 10 tests on made-up speech, noise, notes, bursts, a tar and a gzip list | `tests/cloud/test_jchat.py` |
| Spec | `docs/spec/03-data-pipeline.md` "J-CHAT windows" |

## Runs

| Run | What | List-price cost |
|---|---|---|
| 7 CPU probes of `probe_job` | status of the gate (README 200, lists 403) | under $0.01 |
| GPU | none | $0 |
| Total | | under $0.01 of $8 |

## Not done (after the gate is accepted)

Pilot of 5 to 10 h; yields of the filters on real audio and their thresholds (first values only); throughput, cost per
hour and the estimate for 1,000 h; the held-out shows of the pilot under `/data/jchat/heldout/`; the check of the
show id (if the manifest has a channel field, use it in `jchat.show`); the sanity check of 50 windows by a recognizer.
The format of the archives is an assumption (lhotse Shar), and `scripts/jchat.py` has never run on real data.
