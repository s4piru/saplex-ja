# 0171 The release ships with the head behind its switch: the owner's decision (M7-D5)

**Choice** (the owner, 2026-12-14, before the head's sealed rows were read): the release offers the head
(`M7-D3/20261214T062358Z`, bias 0, net off) behind its switch on the C2 mouth, whatever the head's rows of gate 4 say.
So plan v2's fallback ("if stage D misses its bar, the release candidate is the stage-C mouth with the head off") does
not pick the candidate; the gate still gives both rows, and the head's misses are reported in full
(`docs/reports/M7-release-gate.md`, decision 0172). **Reason:** the owner's call on the release, which is hers.
**Undo:** the owner sets the head to none in Lemon's `config/release.json`: the mouth alone, the plan's fallback
candidate.
