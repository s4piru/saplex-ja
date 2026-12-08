# saplex-ja

A Japanese implementation of "An LLM Is All You Need" (arXiv:2611.14774): full-duplex spoken dialogue
with a frozen Qwen3-Omni thinker that decides, every 80 ms, whether to speak, pause, yield or take the floor.

Status: the model of milestone M4 is described in `MODEL_CARD.md`; its public demo waits for the owner
(`docs/reports/M6-release.md`). Progress is tracked in `docs/guide/STATUS.md`.

- Design: `docs/spec/` (start with `00-overview.md`)
- How to implement: `docs/guide/` (start with `README.md` and `WORKFLOW.md`)
- Rules for coding agents: `CLAUDE.md`

## Quick start

```
make setup
make check
```

`make check` also runs the tests of the web client with `node --test`: Node.js 22, no npm package.

No GPU is needed until task M0-09. GPU work runs on rented cloud instances (Modal) under explicit budgets.

The authors' code is the git submodule `third_party/awaken` (read-only), pinned in `locks/code.json`. A fresh
clone holds an empty directory there until the submodule is fetched:

```
git submodule update --init              # once per checkout
make doctor                              # the checkout against locks/code.json; fails while the submodule is missing
python -m pip install -e ".[upstream]"   # torch, for the next line only; no GPU is used
pytest -m upstream                       # our grammar against the authors' state machine
python -m pip install -e ".[moshi]"      # torch and moshi 0.2.13, for the next line only; no GPU is used
pytest -m moshi                          # the talker candidates and the baseline engine, with stand-ins for the weights
```

`make setup` and `make check` need neither the submodule nor torch. CI runs these two and then, in the same job
`check`, fetches the submodule, installs the extra `upstream` with the CPU wheel of torch and runs
`pytest -m upstream` (`docs/decisions/0024-upstream-check-in-ci.md`).

## License

Code: Apache-2.0 (`LICENSE`, `NOTICE`). Models, datasets and voices keep their own terms; see
`docs/spec/08-costs-licenses-risks.md`.
