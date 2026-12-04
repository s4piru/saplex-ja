# 0033 Config files are TOML (M1-07)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation).

- **Choice:** `configs/data/timeline.toml` instead of the `timeline.yaml` that the task and Appendix B of the plan name; later config files follow it.
- **Reason:** `tomllib` is in the standard library, YAML needs a new dependency, and the files are flat tables of numbers.
- **Undo:** add `pyyaml` to `pyproject.toml`, rename the file and load it with `yaml.safe_load`; `compose` takes the table as a dict either way.
