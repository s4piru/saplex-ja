"""Fetch a debug recording of the worker (docs/spec/07-serving.md, "Debug recording").

    python scripts/fetch_recording.py                    the conversations that are kept, the latest one last
    python scripts/fetch_recording.py <name> <folder>    the files of one of them, into <folder>/<name>

The volume is that of the Modal profile of the command. A recording is a session of the owner: its files stay out
of the repository.
"""

import sys
from pathlib import Path

from saplex.serve import recordings


def fetch(volume, name: str, out) -> list[str]:
    """Write the files of the conversation `name` on `volume` into `out`/`name`; returns their names."""
    target = Path(out, name)
    target.mkdir(parents=True)
    files = sorted(entry.path for entry in volume.listdir(name))
    for path in files:
        with open(target / Path(path).name, "wb") as file:
            for chunk in volume.read_file(path):
                file.write(chunk)
    return [Path(path).name for path in files]


def main(name=None, out=".") -> None:
    import modal

    volume = modal.Volume.from_name(recordings.NAME)
    found = fetch(volume, name, out) if name else sorted(entry.path for entry in volume.listdir("/"))
    print("\n".join(found))


if __name__ == "__main__":
    main(*sys.argv[1:])
