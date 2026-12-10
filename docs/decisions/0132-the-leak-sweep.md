# 0132 The leak sweep (M7-C8)

- **Choice:** `clean` sweeps every set of `real`, every folder of the manifest's stages and every head set for records
  that may speak a held recording (label, text, speech seconds within 0.1 s); held: M7-B4 outside `train`, the recorded
  sets of `/data/sets` (sealed ones by index and lengths, gate "leak" in `sets.USED`), `heldout.json`'s voices. It
  rewrites `left_out.json` for what is still to be trained (3b-4b, head data), keeps the entries of folders only stages
  2 and 3a read, counts matches there, in 1b and in read-out windows, never exits. Supersedes point 2 of decision 0123:
  no new `-train` copies (`shards.without` is gone); a held recording in a set still leaves out its speaker's dialogues.
- **Reason:** a recording fetched again matched no file name (cv-00039); the lead's ruling of 2026-12-10.
- **Undo:** revert `clean` and restore the earlier `left_out.json`.
