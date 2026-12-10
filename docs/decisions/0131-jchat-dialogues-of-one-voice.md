# 0131 J-CHAT dialogues of one voice (M7-C8)

- **Choice:** `floor` cuts J-CHAT turns where the floor passes: dialogues of one diarizer voice each
  (labels read in memory, written only as `talker`'s hash), its first 6 turns, 300 turns per show (a part has one
  show: the cap per show is the cap per part), text from the corpus with its punctuation, Qwen3-ASR kana CER ≤ 0.20.
- A turn begins where the corpus text begins a sentence of its own voice (a window only behind a stored window
  under 5 s before it that ends one, or the dialogue's start; review of #292) and ends at one with a proof (floor, or
  decision 0130's "quiet"; not "manifest": its check passed 31.7% of short silences against 5%, the lead,
  2026-12-10); runs over 12 s are dropped (no "hold" clips: `real` has no turn without an answer).
- Real backchannels come only from the same voice of the same dialogue (decision 0129); in a dialogue a voice
  with such a clip goes first. The speaker encoder is a ruler only (`ruler_job`: counts, nothing stored).
- No `jc-<part>` check in `heldout.check`: the voice is a hash; `jchat.parts` refuses held parts, held cut ids are skipped.
- Its dialogues have 2 to 6 exchanges (`FLOOR_SIZES`, `real --fewest 2`; other sources 3): 3 to 6 gave about 1,500
  of the owner's about 5,000 (the lead, 2026-12-10). Undo: 3 again; drop the 2-exchange dialogues by `records.json`.
- Every voice of a corpus dialogue with 2 heard floor turns gives a dialogue (the lead, 2026-12-10: new voices and
  speech; two voices share no audio, an overlapped turn is dropped). Undo: one voice; drop the others by label.
- **Reason:** the owner's 2026-12-10 order (about 5,000 dialogues, natural fillers and pauses, caps per source).
- **Undo:** do not name a `floor` run in the manifest; leave the run's `backchannels.json` unread.
