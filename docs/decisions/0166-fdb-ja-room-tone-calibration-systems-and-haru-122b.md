# 0166 fdb-ja: a room tone under every input, two calibration systems, Haru-122B as a seventh system (M7-E3)

**Choice:** one room tone (pink noise made in code from seed 20261214, -58 dBFS RMS, 300 s, stored with each set as
`noise.wav`) under every input and the loop's waits, added in 16 bits; the input checks run on the noisy inputs with
the input VAD unchanged (threshold 0.5, 0.1 s of least silence): 19 of 600 stored inputs failed and were refilled.
`silent` and `babble` run on CPU as calibration rows; `score.table` refuses unless they score as the config's
`calibration` says. Haru-122B: the NVFP4 build of Haru-122B-A10B-Preview (`f3a93aa`; V1 if out when it runs) through
`haru_vllm` at `91b2450` (vLLM 0.32.0, cutlass MoE for the router's bias) on one RTX PRO 6000, run after E4's four.
**Reason:** the owner's amendment of 2026-12-14. **Undo:** rebuild from `clean/` without `noise`; drop `calibration`
and `haru-122b` from the config, `volume.FDB_JA` and the rights.
