# 0132 The leak sweep (M7-C8)

- **Choice:** `clean` sweeps every set of `real`, every folder of the manifest's stages and every head set for records
  that may speak a held recording (label, text, speech seconds within 0.1 s); held: M7-B4 outside `train`, the recorded
  sets of `/data/sets` (sealed ones by index and lengths, gate "leak") but Common Voice's, whose dev/test speakers no
  fetch takes (counted as "same sentence, other speaker", never dropped), the voices of `heldout.json`. It rewrites
  `left_out.json` for 3b-4b and head data, keeps the entries of folders only 2 and 3a read, counts matches there, in 1b
  and in read-out windows, never exits; `natural` drops a B4-held clip. Supersedes point 2 of decision 0123.
- **Reason:** a recording fetched again matched no file name (cv-00039); the lead's ruling of 2026-12-10; #285's review.
- **Result:** sweep M7-C8/20261210T105126Z leaves out 87 records of 11 folders (M7-B4 85, head 2), none of 2 or 3a.
- **Undo:** revert `clean` and restore the earlier `left_out.json`.
