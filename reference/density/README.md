# Density simulation

`density_sim.py` reproduces the table of Appendix D (v1.2 planner) in `docs/spec/design-plan.md`.
`sentences_ja.txt` holds the 91 hand-written conversational replies; the random seed is 0.

The numbers in the plan were obtained with a tokenizer rebuilt from llama.cpp's `ggml-vocab-qwen2.gguf`,
not the official tokenizer file. Task M0-07 reruns the script with the tokenizer of
`Qwen/Qwen3-Omni-30B-A3B-Instruct` and records the result in `docs/reports/`.
