# M7-B1 J-CHAT: fetching and cutting into windows (first part)

Pilot on the real corpus (2026-12-08): 12 archives, 8 of them with the final rules. The gate is accepted; the
repository holds lists only, the audio is read from the authors' storage `s3ds.mdx.jp` with no token (decision 0081).

## The dataset as found

| Item | Found |
|---|---|
| Size | 76,000 h: YouTube 11 k h, podcast 65 k h (paper arXiv:2407.15828); train split of 57,291 h and 10,872 h |
| Lists | `filelists/<subset>_<split>.txt` (webdataset shards: podcast train 1,432, youtube 396) and `transcribed_jchat/<subset>_train.json` (Shar: `cuts`, `features`, `recording`: 4,226 and 1,281 addresses, 3 per shard) |
| Archive | `recording.<n>.tar` about 1.0 GB (about 11 h) of mono FLAC 16 bit at 22.05 kHz, one file per dialogue (8 to 90 s seen), named by an id; `cuts.<n>.jsonl.gz` about 1.9 MB; `features` unused |
| Manifest | per dialogue: `id` (a hash, the same ids occur in both subsets), `duration`, `custom.shard_origin` (the shard of the original corpus), `supervisions`: diarizer turns (a speaker label, never read) and the words of reazonspeech-nemo-v2 with start and duration |
| Show or channel | none. The only source named is `shard_origin`; the hold-out groups by it (archive dir i of a subset is shard i of the list, checked at 3 places each) |
| Transcripts as the sentence of a window | usable and stored: the words that start in a window or at most 0.2 s before it (`sentences_rule` 2; the corpus gives no word end). Parts stored before 2026-12-09 have rule 1, by the middle: against rule 2 their texts differ in 96,168 of 194,349 windows (42,449 by more than punctuation, about 0.8% of characters), recomputed from the manifests; not yet rewritten. 4.4 chars/s in kept windows (the 1a loader reads one string per window). They are recognizer output, not a reference; 11% of the cut windows have no word and are dropped |

## Pilot

| Number | Value |
|---|---|
| Archives, final rules | podcast 4002, 1501, youtube 202, 1102: 8.03 h read, 2 h each |
| Kept for training | 6.43 h in 1,249 windows (80.1% of the audio read); 17 s on average |
| Dropped | empty 10.9%, music 1.2%, noise 0.5%, voices 0.15%; 7.1% lies outside any window (pauses, dialogues under 5 s) |
| Chars/s of dropped windows | music 0.7, voices 1.4, noise 4.4 (9 windows), kept 4.0 |
| Held out apart | `/data/jchat/heldout/dev/` podcast-00018 (0.48 h), youtube-00341 (1.36 h); `heldout/sealed/` podcast-00736 (0.49 h), youtube-00024 (1.39 h); each archive is one shard, so all of it is held out; 0 windows of a held-out shard in a training part, 0 of a training shard in a held-out part (`summary`) |
| Earlier rules (thresholds 20 dB and 0.25), 4 archives, 8.0 h | kept 68%, music 16.9%, noise 2.6%, empty 8.3% |

Filter thresholds: windows with at least 3 chars/s ("speech", 340 windows) and with under 1 (151) have the same
measures (median range 34 and 32 dB, change 0.30 and 0.28), so the measures do not tell speech from the rest. The
old thresholds dropped 21% of the clear speech by `change` and 9% by `range`; they are now at the 2nd percentile of
the speech windows (range 13 dB, change 0.18). Demucs had cleaned the corpus, so the filters drop little; `voices`
(0.3) has not dropped a window with clear speech. The words of the recognizer do the real work (filter `empty`).
No human listened to any window and no recognizer was run on the audio.

## Cost and size

| Run | What | List price |
|---|---|---|
| podcast 0 and 1 | first tries (one failed on a name clash in the entry point) | $0.02 |
| 8 archives (first rules) | a bug of an all-held-out archive, 4 of them repeated | $0.17 |
| 4 archives, earlier rules; 4 archives, final rules | 8 h each | $0.08 + $0.09 |
| Probes, measure (3 archives, CPU) | | under $0.05 |
| Total | | about $0.45 of $8 |

An L4 container reads, cuts and encodes 2 h in 55 to 95 s, with 15 to 25 s of start: 80 to 130 times real time.
Per hour of audio read: $0.011. For 1,000 h: about $11 and 11 L4 container-hours; at 3 containers 4 h of wall time
(1,000 h are 90 archives of 11 h, read in full). Codes are 0.7 MB per hour; the FLAC size was not measured.

## cer-jchat-dev under sentence rule 2 (2026-12-09)

`scripts/jchat.py::devtexts` (a CPU job, under $0.01) gave `/data/sets/cer-jchat-dev/index.json` the rule-2 texts of its
270 windows; the old index is `index.v1.json` beside it, no clip changed. 117 texts changed; 2 windows have no character
now (`unscored`): 268 are scored (18,313 characters), in 122 dialogues (77 of one window, the longest of 19). Kept
transcripts scored again, no GPU; second less first in points with the 95% interval:

| Pair | Old texts, clips alone | Rule 2, clips alone | Rule 2, dialogues together |
|---|---|---|---|
| 1a pack 250 less step 0 | +2.94 [+0.07, +6.39] | +2.87 [-0.03, +6.07] | +2.87 [-0.03, +6.66] |
| 1a pack 500 less step 0 | +3.66 [+0.28, +7.73] | +3.59 [+0.25, +7.45] | +3.59 [+0.16, +8.31] |
| 1a pack 750 less step 0 | +1.68 [-0.66, +4.28] | +1.77 [-0.55, +4.23] | +1.77 [-0.29, +4.19] |
| 1a pack 1,000 less step 0 | +3.67 [+0.65, +7.44] | +3.76 [+0.69, +7.17] | +3.76 [+0.91, +7.83] |
| student after less Mimi arm at 12,000 | -27.76 [-31.70, -23.93] | -28.57 [-32.68, -24.82] | -28.57 [-32.70, -24.52] |
| student after less Mimi arm at 16,000 | -29.63 [-34.18, -25.65] | -29.90 [-34.23, -26.24] | -29.90 [-34.42, -25.69] |
| student after less offline | -0.43 [-2.65, +1.50] | -0.46 [-2.47, +1.48] | -0.46 [-3.05, +1.53] |

- Rows: step 0 `M7-B6/20261209T164212Z/clip`, packs `M7-B11/20261209T181846Z/hear/model-<step>/clip`, the student
  `M7-B5/20261209T151016Z/{after,offline}`, arms `M7-B2/20261209T083402Z/measure-<step>.json`. Column 1: as reported.
- CER under rule 2 (%): step 0 28.48; packs 31.35, 32.08, 30.25, 32.24; student after 28.52; offline 28.98; arms 57.09,
  58.42. Dialogues drawn together make the intervals 0.94 to 1.16 times as wide, not the 1.2 to 1.4 estimated before.
- The third column, for any two runs: `modal run scripts/streaming_ear.py::shift --rows
  M7-B11/20261209T181846Z/hear/model-000750/clip --against M7-B6/20261209T164212Z/clip --sets cer-jchat-dev`.
- The 90 windows of podcast-00018, whose `audio.flac` is longer than its codes, match their texts (offline encoder 17.7%
  on them, 37.6% on the 178 of youtube-00341). Its re-cut is still open and needs `devset` again.

## Not done

A listening or recognizer check of the windows; shows (the corpus has none: a show may cross two shards, and the
held-out unit is a shard of about 3,000 dialogues); the speaker overlap of the diarizer turns as a filter.
