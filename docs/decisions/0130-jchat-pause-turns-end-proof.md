# 0130 J-CHAT pause turns end with a proof (M7-C1)

By the lead after a Fable helper's judgment, under the owner's standing delegation, 2026-12-10.

- **Choice:** a cut turn ends at a sentence end of the corpus text plus a proof (`user_side.end_proof`): 0.6 s of
  quiet inside the window, or at its last word the manifest (nobody within 0.6 s, the next window 0.4 s apart),
  used only if it passes at most 5% of short (<0.4 s) measured silences; every train and dev window is aligned once
  (`words`) and cut on the CPU; the dev E1 set needs no end; the arms compose thinking pauses at 0.10 (main 0.20).
- **Reason:** the review's rules left 4 dev items and about 250 train turns; a window edge proves only 0.2 s.
- **Undo:** drop clips by their `proof` without cutting again; the arms' 0.10 is a setting of their branches.
