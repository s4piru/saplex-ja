# 0114 The self/delegate label of the head data is the mouth's loss without the script (M7-D2)

Decided by the coding agent under the owner's standing delegation.

- **Choice:** a delegated turn becomes the mouth's own (the reading said without delegate or script) where the 4b mouth (`M4-03/20261208T103018Z`) reads its reference at less than 1.0 nat a word piece without the script, and the script has no number and no name; every other turn stays delegated. `build --labels <run> --alone 1.0`.
- **Reason:** the plan's rule (the script lowers the loss by a clear margin, as in Toolformer) needs a mouth that reads scripts. A mouth without a head LoRA has never seen a position of text: on the pilot the script raises its loss on 232 of 238 turns (median +1.8 nats; run `M7-D2/20261210T005831Z`), so the rule would delegate nothing, with C2's 4b too. Without the script the loss orders the turns as wanted: below 1.0 nat (41 of 238, 17%) are general advice and common knowledge, which the mouth gives a probability of 37% a word piece by itself; real-voice turns with names have a median of 3.8. Numbers and names stay delegated, as D3's safety net has it.
- **Scope:** this is the rule of the final build. For D3's final run the labels are computed again with C2's 4b: `label --data <set> --pack <its run>`, then `build --labels <run> --alone 1.0`. D3's provisional LoRA labels nothing that is released.
- **Undo:** label with a mouth that has a head LoRA, then `build --labels <run> --margin <nats>` without `--alone`: the plan's rule as written, with a margin chosen on that run's deciles.
