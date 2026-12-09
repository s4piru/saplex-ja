# 0100 The head works in slices on the mouth's GPU thread, on the mouth's weights (M7-A6)

- **Choice:** the head (`saplex.serve.engines.head`) is a second tree over the thinker of the mouth with the frozen layers in the place of the LoRA wrappers (`twin`), with a cache and a compiled token step of its own. Its work is cut into slices (`mel`, `hear`, `read`, `step`) that the mouth's thread runs between two steps; `fill` starts a slice only if its budget (1.25 times the 99th percentile measured, `budgets`) ends before the next step is due.
- **Reason:** in slices the mouth's step p99 is 52.7 ms (alone 52.8) and the head writes 24.4 tokens/s (12 on a slower container); on a thread and CUDA stream of its own the head takes the mouth's p99 to 75 ms, with steps of 80 ms. A second copy of the text model is 60.47 GB and does not fit; the twin adds about 0.2 GB (its cache, by its shape) and its graph (`docs/reports/M7-A6-co-location.md`).
- **Not chosen:** merging the LoRA (the head would need its own weights); the mouth's dense experts for the head's token (51 ms without a graph, 11.4 ms with the 8 routed experts under a graph).
- **Undo:** do not build `Head`: nothing of the mouth changes. The demo's GPU layout stays the owner's choice.
- Decided by the agent under the owner's standing delegation (2026-12-04).
