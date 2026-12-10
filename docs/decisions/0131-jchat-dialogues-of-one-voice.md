# 0131 J-CHAT dialogues of one voice (M7-C8)

- **Choice:** `natural --floor` cuts J-CHAT turns where the floor passes: one diarizer voice per corpus dialogue
  (labels read in memory, written only as `talker`'s hash), its first 6 turns, 300 turns per show (a part has one
  show: the cap per show is the cap per part), text from the corpus with its punctuation, Qwen3-ASR kana CER ≤ 0.20.
- A turn ends at a sentence of the corpus with a proof (floor, quiet 0.6 s, manifest), the lead's rule of 2026-12-10;
  runs over 12 s are dropped (no "hold" clips: `real` has no turn without an answer).
- Real backchannels come only from the same voice of the same dialogue (decision 0129); in half of the dialogues a
  voice with such a clip goes first. The speaker encoder is a ruler only (`ruler_job`: counts, nothing stored).
- No `jc-<part>` check in `heldout.check`: the voice is a hash; `jchat.parts` refuses held parts, held cut ids are skipped.
- **Reason:** the owner's 2026-12-10 order (about 5,000 dialogues, natural fillers and pauses, caps per source).
- **Undo:** `natural` without `--floor`; leave the run's `backchannels.json` unread.
