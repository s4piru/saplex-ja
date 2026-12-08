# 0066 The paper engine is served as it was measured; no cost reduction before the release

- **Choice:** the serving configuration of M6 is one H200 with 8 cores and 128 GiB, bf16, on demand ($6.39 an
  hour at list price). None of the three reductions of design-plan 9.4 is built or run before the release
  (`docs/reports/M6-02-reductions.md`); the chunked prefill and its test are not written.
- **Reason:** a step of the engine takes 67 to 70 ms of the 80 ms of a frame on the H200 (M2-07; M6-01 measured the
  same behind the worker), so a slower GPU or a quantized thinker has no room. The 96 GB GPU would save a third of
  every GPU second, but needs new code inside the authors' prefill and a frame time nobody has measured there; a
  memory snapshot can only be tried on a deployed app, which is the owner's. The month's cap goes to M4 and M6.
- **Undo:** the three rows of the report, each with what it needs; the 96 GB GPU first.
- Decided by the agent under the owner's standing delegation (2026-12-04).
