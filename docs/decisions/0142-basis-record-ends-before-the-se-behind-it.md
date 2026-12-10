# 0142 Basis records end before the SE of the agent turn behind them (M7-A9, review of #316)
- **Choice:** a record ends before the earliest SE (its clip's first frame minus LEAD + 2) of an agent turn, placed or
  lost, that starts in its last frame or behind it or is short and crosses its end (again at the new end, until none;
  second review); a long agent turn that crosses the stretch's start or end by more than a frame still refuses the
  record. Options were this trim or refusing such records (an edge test reaching 0.68 s behind the end).
- **Why:** every frame kept keeps its true label (that SE would be PAD), and refusing would lose every record that
  ends where a lost long turn starts; the trim costs at most 9 frames (0.72 s), more only for a short turn over the
  end. The start refusal stays: a long agent turn over the start can follow a user turn whose tail is in the record,
  whose frames would be PAD while the agent spoke.
- **Undo:** in `saplex.cloud.basis.convert`, drop the `behind` trim and refuse instead. Lead, owner's delegation.
