# 0166 fdb-ja: a room tone under every input, two calibration systems, Haru-122B as a seventh system (M7-E3)

**Choice:** one room tone (pink noise from seed 20261214, nothing under 20 Hz, -58 dBFS RMS, 300 s, `noise.wav`) under
every input and the loop's waits, in 16 bits; speech that would clip with it is turned down by the least gain (206 of
800 items, at most 0.06 dB; 0 samples clip). Input VAD unchanged (threshold 0.5, 0.1 s); 10 items failed the check
under the band-limited tone and were rebuilt. `silent` and `babble` run on CPU as calibration rows. Haru-122B: NVFP4
build `f3a93aa` (V1 if out when it runs) through `haru_vllm` `91b2450` (vLLM 0.32.0, asserted in the image) on one RTX
PRO 6000, after E4's four. **Reason:** the owner's amendment of 2026-12-14; the first tone had 56.5% of its energy
under 20 Hz (review of #359). **Undo:** `untone` with the old tone, which each set keeps as `noise-<sha>.wav`; drop
`calibration` and `haru-122b` from the config, `volume.FDB_JA` and the rights.
