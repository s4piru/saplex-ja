"""fdb-ja, a Japanese full-duplex benchmark after Full-Duplex-Bench v1/v1.5 (docs/spec/06-evaluation.md, "fdb-ja"):
the frozen protocol `CONFIG`, the builder of its items (`build`), the one entry point of the systems (`protocol`) and
the scoring (`score`). Nothing of fdb-ja feeds a decision of plan v2."""

import json
from pathlib import Path

# In the repository, and in an image that has the package at /root and the file at /configs/eval.
PATH = Path(__file__).resolve().parents[4] / "configs" / "eval" / "fdb_ja.json"
CONFIG = json.loads(PATH.read_text(encoding="utf-8"))
