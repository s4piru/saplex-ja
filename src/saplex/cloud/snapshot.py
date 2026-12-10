"""The paper engine in a GPU memory snapshot, checked (task M7-C7, step 4; `scripts/snapshot_check.py`).

`main` is a child in the authors' Python: it starts the engine as the worker does (the compiler's cache, no MD5 pass
with it, the head built), holds the check of `precompile` (CHECK and `written`), prints it after MARK, and holds and
prints it again for every line on its standard input. `Child` starts it from the provider's Python and talks to it.
Outputs vary between containers with the same code and cache, so a check is compared within one container.
"""

import itertools
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from saplex.cloud import paper, precompile, upstream

MARK = "CHECKED "  # before the line of JSON of a check


def main(profile, persona, pack, folder, seconds):
    from saplex.eval import run
    from saplex.serve import paper_worker
    from saplex.serve.engines import compiled
    from saplex.serve.engines.paper_ja import served

    began = time.monotonic()
    engine = served(profile, head=persona)
    engine.head_pack = pack
    with paper_worker.phases(paper_worker.POINTS, began) as mark:
        cached, line = compiled.load(profile)
        mark(line)
        engine.verify = not cached  # as the worker (decision 0129)
        engine.open(later=True)
        mark("the engine is open")
        while engine.build():
            pass
        mark("the head is built")
    items = run.heard_items(folder, len(precompile.CHECK) + 1, 3)  # the questions of the precompile job
    for _ in itertools.chain([None], sys.stdin):
        print(MARK + json.dumps(precompile.check(engine, items, seconds), ensure_ascii=False), flush=True)


class Child:
    """`main` with `args` in the authors' Python on this host, started and read until its first check (`first`).
    Its compiler runs in its own process (TORCHINDUCTOR_COMPILE_THREADS): a snapshot holds no pool of workers."""

    def __init__(self, args: dict) -> None:
        env = upstream.environment(Path(tempfile.mkdtemp())) | {"PYTHONPATH": paper.SOURCES}
        env |= {"PYTHONUNBUFFERED": "1", "TORCHINDUCTOR_COMPILE_THREADS": "1"}
        command = [upstream.BIN / "python", "-m", "saplex.cloud.paper", "snapshot", json.dumps(args)]
        self.lines = []
        self.process = subprocess.Popen(
            command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        self.first = self.read()

    def read(self) -> dict:
        """The next check that the child prints; RuntimeError with the end of its output if it ends before."""
        for line in self.process.stdout:
            self.lines.append(line)
            if line.startswith(MARK):
                return json.loads(line[len(MARK) :])
        raise RuntimeError("the child ended:\n" + "".join(self.lines)[-paper.SHOWN :])

    def check(self) -> dict:
        """The check held again by the child as it is now."""
        self.process.stdin.write("check\n")
        self.process.stdin.flush()
        return self.read()

    def phases(self) -> list:
        """The phases of the child's start (`paper.PHASE`, numbers)."""
        return [[phase, *map(float, seconds)] for phase, *seconds in paper.PHASE.findall("".join(self.lines))]

    def end(self) -> None:
        self.process.kill()
        self.process.wait()
