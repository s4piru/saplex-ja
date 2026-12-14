# 0153 Stage C is final; C4 picks the decoding; D3 starts without C4 (M7-C4, M7-D3)

The owner, 2026-12-13. **Choice:** the C2 pack (`M7-C2/20261214T000634Z`, decision 0151) is the mouth of stage D and
of the release, whatever C4 shows: no retraining, no new data for the mouth. C4 gates nothing: it picks the decoding
(nudge, temperature) by E11 on both sets first, then E4, then E1 (a setting that improves E11 or E4 at a cost to E1
wins), and records each gate-4 shortfall as a known limit with its number; no runs to fix one. D3 starts now on the
C2 pack (depends: D1, D2, C2), with C1's decoding (T1.0, no nudge) until C4's pick; D5 measures with the pick. Only a
defect (a bug in the audio, a label, the pack or the serving) stops D.
**Reason:** the owner's: stage C will not be redone, and the release decision stays the owner's at D5.
**Undo:** the owner's; restore C4's goal and D3's dependency in `docs/plans/plan-v2.md` and `tasks/tasks.json`.
