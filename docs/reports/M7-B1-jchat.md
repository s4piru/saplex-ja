# M7-B1 J-CHAT: fetching and cutting into windows (first part)

**Status: the gate is accepted and the lists are readable (200). The repository holds only lists of URLs, no audio; the
pilot is stopped there for a decision (see below).** Code and tests are done against made-up archives.

## Found after the gate (2026-12-08, inside Modal)

| Item | Found |
|---|---|
| Lists | `filelists/<subset>_<split>.txt`: addresses of webdataset shards, e.g. `https://s3ds.mdx.jp/jchat/wds/podcast/train/data-00-000000.tar.gz`; podcast train 1,432 shards, youtube train 396 |
| Shar | `transcribed_jchat/<subset>_train.json` has `cuts`, `features`, `recording`: 4,226 (podcast) and 1,281 (youtube) addresses each, like `https://s3ds.mdx.jp/jchat-transcribed/podcast_train/00000-of-01432/recording.000000.tar` |
| Where the audio is | not on Hugging Face; on the authors' own storage `s3ds.mdx.jp` (mdx). Nothing was requested from it, and nothing from YouTube or podcast hosts |
| Basis `basis-ai/basis-conversations-1500` | readable |
| Still unknown | audio format, rate, manifest fields, show id, archive sizes: they are in the archives on mdx |

Decision for the lead: the code fetches `cuts`/`recording` from mdx with no token (it sends the token to
huggingface.co only). If the lead allows reading the dataset's own storage, `main` runs the pilot unchanged apart
from fixing `jchat.show` to the real manifest field.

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
