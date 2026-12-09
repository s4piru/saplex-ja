# 0079 The step of the paper engine is ours, bit for bit (M7-A5)

- **Choice:** the tick of the authors' session, the step of their thinker runner and their state machine (with the mask and the nudge) are replaced by `saplex.serve.engines.paper_step`; Mimi runs under CUDA graphs (profile key `frontend.mimi_cuda_graph`); the garbage collector rests during a conversation. Adopted only because every output (fed tokens, kinds, sampled tokens, user and agent codes, words, PCM hash) is identical to theirs on six fixed conversations.
- **Reason:** the step falls from about 72 ms to about 53 ms (p99 under 64 ms), which also shortens every later evaluation job. The authors' code under `third_party/` is not touched.
- **Undo:** `tune(ours=())` gives their tick, step and machine; set `frontend.mimi_cuda_graph` to false in the two profiles for Mimi.
- Decided by the agent under the owner's standing delegation (2026-12-04).
