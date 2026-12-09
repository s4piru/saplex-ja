# 0081 J-CHAT windows: hold-out unit, thresholds, storage (M7-B1)

Decided by the coding agent under the owner's standing delegation.

- **Choice:** (1) the hold-out groups by `custom.shard_origin` (about 3,000 dialogues; 1% of shards dev, 1% sealed, by SHA-256). (2) Filters `noise` 13 dB, `music` 0.18, `voices` 0.3, set at the 2nd percentile of speech in the pilot, plus `empty` (no word of the recognizer in the window). (3) The sentence of a window is the words of the corpus recognizer in it. (4) Audio kept as one 16 kHz FLAC per archive. (5) The archives are read from `s3ds.mdx.jp`, the dataset's own distribution named by the gated lists (coordinator, 2026-12-08): no token goes there, only inside Modal functions, only what a run needs, pinned by the list revision.
- **Reason:** (1) the corpus has no show, channel or episode id. (2) measures do not tell speech from non-speech here; Demucs already cleaned it. (3) it is what exists; it is a recognizer's label.
- **Undo:** (1) group by a better key if one appears (held-out parts must be cut again). (2) edit `FILTERS`. (3) re-transcribe with the teacher. (4) cut the audio per window.
