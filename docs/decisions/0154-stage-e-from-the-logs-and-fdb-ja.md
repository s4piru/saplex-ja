# 0154 Stage E: our systems from the logs, other models on fdb-ja (M7-E1 to M7-E5)

The owner, 2026-12-13 (plan v2, section 7, replaced). **Choice:** M7-E1 compares our own systems from the logged
per-item results only (no new runs; without a comparable log the cell stays empty with its reason). Other models are
compared on fdb-ja (M7-E2 to E5): Irodori-TTS-v5-Small voices only, five scenarios of 150 items, VAD, ASR and string
matching, no LLM judge, six systems; M3-DuplexBench is not used. Firewall: nothing of fdb-ja feeds a plan v2 decision;
ours runs and anything is scored only after the owner's 'fdb-ja: run ours'. Approved for this evaluation only:
Irodori-TTS-v5-Small (MIT; never a real person's voice), Haru-4B (Apache-2.0), J-Moshi-ext (CC BY-NC 4.0). GPT-Live-1:
the smoke set only until the owner confirms OpenAI's terms. Low priority: one agent, deferred when plan v2 needs room.
**Reason:** our sets are built as our training data is (decision 0073), so other models on them are not a fair
comparison; M3-DuplexBench's Japanese audio cannot be downloaded. **Undo:** the owner's; section 7 and M7-E1 to E5.
