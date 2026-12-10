# 0129 User backchannels: a real voice only in its own recording (M7-C8)

- Choice: user backchannels at 0.30 of answers of 3 s or more, in 4a and 4b, for every voice that has clips of its
  own, and no higher rate for any voice. All 157 designed train voices get bank clips. A real voice gets one only
  from the same person's own recording in the same J-CHAT dialogue (at least 2 diarized speakers, the clip opens
  its speaker's turn behind another's, 0.2 s and 0.3 s of quiet around it, at most 1.2 s, kana CER at most 0.20);
  Common Voice voices get none. The J-CHAT cut prefers speakers with such a clip for up to half of its dialogues.
- Reason (a Fable helper's judgment, used because the owner's "for every voice" cannot be met as written): a real
  voice is never cloned or imitated; another person's or a designed clip in a real channel makes "a second voice"
  or "a clean burst in a noisy channel" the cue to keep talking, which never occurs live; a higher rate on designed
  voices adds no real-voice evidence. The share stage-wide is reported as measured (estimate 0.22-0.25).
- Attribution is measured once in the pilot with the Qwen3-TTS speaker encoder as a ruler (in memory, counts only,
  nothing stored or synthesized: comparison is not conditioning); above 0.10 excess no J-CHAT backchannel is used.
- Undo: `user_prob` and the preference cap are one constant each; recompose (about $2).
