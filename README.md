# saplex-ja

A Japanese implementation of "An LLM Is All You Need" (arXiv:2611.14774): full-duplex spoken dialogue
with a frozen Qwen3-Omni thinker that decides, every 80 ms, whether to speak, pause, yield or take the floor.

Status: design complete (plan v1.2), implementation starting at milestone M0.
Progress is tracked in `docs/guide/STATUS.md`.

- Design: `docs/spec/` (start with `00-overview.md`)
- How to implement: `docs/guide/` (start with `README.md` and `WORKFLOW.md`)
- Rules for coding agents: `CLAUDE.md`

## Quick start

```
make setup
make check
```

No GPU is needed until task M0-09. GPU work runs on rented cloud instances (Modal) under explicit budgets.

## License

Code: Apache-2.0 (add the license file in M0-01). Models, datasets and voices keep their own terms; see
`docs/spec/08-costs-licenses-risks.md`.
