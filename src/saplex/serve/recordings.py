"""The debug recordings of the owner's own sessions (docs/spec/07-serving.md, "Debug recording").

A worker with SAPLEX_RECORD=1 keeps every conversation in a folder of its own below MOUNT, where its container
mounts the private volume NAME of its workspace. `saplex.serve.gateway.recording` refuses that setting in an open
deployment: a public visitor is never recorded. A folder is deleted DAYS days after its conversation began.
"""

import calendar
import shutil
import time
from pathlib import Path

NAME = "saplex-debug"  # the private volume of the provider
MOUNT = "/recordings"
DAYS = 14
STAMP = "%Y%m%dT%H%M%SZ"


def folder(now: float, seed: int) -> str:
    """The name of the folder of the conversation that begins at `now`, seconds of the clock, with `seed`."""
    return f"{time.strftime(STAMP, time.gmtime(now))}-{seed}"


def prune(root, now: float) -> list[str]:
    """Delete the conversations below `root` that began more than DAYS days before `now`; returns their names."""
    old = [path for path in sorted(Path(root).iterdir()) if began(path.name) < now - DAYS * 86400]
    for path in old:
        shutil.rmtree(path)
    return [path.name for path in old]


def began(name: str) -> int:
    """When the conversation of the folder `name` began, in seconds of the clock."""
    return calendar.timegm(time.strptime(name.rsplit("-", 1)[0], STAMP))
