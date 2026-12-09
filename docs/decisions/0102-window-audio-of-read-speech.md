# 0102 Window audio of read speech: ReazonSpeech first, Common Voice with the owner's answer

- **Choice.** The read-speech windows of stage 1a are built again with their audio (16 kHz) and clip names, no
  Mimi codes (`scripts/read_windows.py`): about 30 h of ReazonSpeech now (archives 001-004); Common Voice later.
- **Reason.** ReazonSpeech is CDLA-Sharing-1.0 under Art. 30-4 and already used whole for training; stage 1a can
  start on it. Keeping about 15 h of Common Voice derived window audio on `saplex-data` until the end of stage C's
  run touches Data Consumer Terms 2.b (ix), the open point of decision 0010: the owner is asked in issue #215.
  If the owner says no, ReazonSpeech fills the share with no code change.
- **The owner's answer (2026-12-09, issue #215): yes.** About 15 h of Common Voice training-speaker audio, cut
  into windows, may lie on `saplex-data` until the end of the stage C run; then it is deleted and the deletion is
  recorded. Her reading: 2.b (ix) forbids acquiring a dataset to host or store it elsewhere except as its license
  permits; Common Voice is CC0, and a private volume used for training is neither a mirror nor making it available.
  The other rules of decision 0010 stay: no speaker field written, no audio in the repository, no sentence quoted.
- **Undo.** Delete `/data/read-windows/<corpus>/` on `saplex-data`.
