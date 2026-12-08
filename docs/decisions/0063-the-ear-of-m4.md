# 0063 The ear of M4: adapter and LoRA on real speech, 1b on the teacher that reads; the CER gate stays open

- **Choice:** stage 1a trains the adapter and the LoRA, in three runs: 110,000 clips of Common Voice and the
  user's turns (L), all of Common Voice (C), ReazonSpeech `medium` added (D, left at its deadline after 15,109 of
  16,000 updates, as the owner said). Stage 1b distils the thinker that reads the utterance (`teach`) with the
  read-out added. The chain on D is adopted: 1b `M4-03/20261208T060151Z`, stage 2 `M4-03/20261208T064409Z`.
- **Reason (facts of the probe on `dev` after 1b / CER on Common Voice after 1b / facts after stage 2):** on L
  9 of 28, 63.5%, 6; on C 9, 60.0%, 6; on D 10, 50.9%, 8. The ear alone (1a): L 24 of 28, 62.5%; C 23, 54.6%;
  D 23, 68.6%. The thinker's own ear after stage 2: 19 to 21 of 28. The gate "CER at most 5 points above the own
  ear" (24.1% here) is not met; the owner's two data steps are used up, so the trials end (`M4-03-stage4.md`).
- **Undo:** start stage 1b from `M4-03/20261207T161906Z` (C) or `M4-03/20261207T114843Z` (L).
- Decided by the coding agent under the owner's standing delegation (2026-12-04). No human listened (issue #51).
