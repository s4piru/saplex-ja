# 0142 Basis records end before the SE of the agent turn behind them (M7-A9, review of #316)
- **Choice:** a record ends before the earliest SE (its clip's first frame minus LEAD + 2) of an agent turn, placed or
  lost, that starts in its last frame or behind it or is short and crosses its end, or short and placed with its
  stream over the end; it starts behind the SS of a placed turn whose stream crosses its start, short or ending before
  its second frame; one function, `bounds`, repeats both until neither moves. A long agent turn over the start or the
  end still refuses the record. Options were trims or refusals.
- **Why:** every frame kept keeps its true label (that SE or SS would be PAD), and refusing would lose every record
  that ends where a lost long turn starts; the end trim costs at most 9 frames (0.72 s), more only for a short turn
  over the end. A long turn over the start still refuses: a user turn whose tail is in the record can precede it.
- **Undo:** in `saplex.cloud.basis.bounds`, drop a trim and refuse instead. Lead, owner's delegation.
