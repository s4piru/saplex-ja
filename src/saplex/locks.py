"""Pinned revisions and hashes, compared with what is on disk (`make doctor`).

A lock file is a JSON object that maps a path to the record made when that path was pinned. A record with
`sha256` pins a file by its content. Any other record pins a git checkout by the `revision` checked out.
"""

import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path


def sha256(path):
    """Hex digest of the file at `path`; None if there is no file."""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _revision(path):
    """Commit checked out at `path`; None if `path` is not a git checkout (a submodule that was never fetched)."""
    head = subprocess.run(["git", "--git-dir", path / ".git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return head.stdout.strip() if head.returncode == 0 else None


def verify(paths):
    """One line for every pinned path that is missing or differs from its lock; empty means no drift.

    `paths` maps each lock file to the directory that the paths in it are relative to.
    """
    problems = []
    for lock, root in paths.items():
        for name, record in json.loads(Path(lock).read_text(encoding="utf-8")).items():
            key, read = ("sha256", sha256) if "sha256" in record else ("revision", _revision)
            found = read(Path(root, name))
            if found is None:
                problems.append(f"{name}: missing")
            elif found != record[key]:
                problems.append(f"{name}: {key} is {found}, the lock says {record[key]}")
    return problems


def usd_per_second(prices, gpu, cores, gib):
    """The exact price of a host in USD per second at the unit prices of `prices`, the content of the price lock:
    one GPU of the kind `gpu` (None for a host without one), `cores` physical cores and `gib` GiB of memory."""
    unit = prices["usd_per_second"]

    def exact(price):  # "4.99/3600" is 4.99 USD an hour
        dollars, _, seconds = price.partition("/")
        return Fraction(dollars) / int(seconds)

    return (exact(unit["gpu"][gpu]) if gpu else 0) + cores * exact(unit["cpu_core"]) + gib * exact(unit["memory_gib"])


if __name__ == "__main__":  # the checkout against its code lock; a text makes sys.exit print it and exit with 1
    sys.exit("\n".join(verify({"locks/code.json": "."})) or 0)
