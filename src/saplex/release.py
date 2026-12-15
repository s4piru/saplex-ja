"""The release of the weights on Hugging Face (task M7-R1; the jobs are `scripts/release.py`).

The release is every file below the volume of the runs that the profile of the engine as it is served pins with an
MD5, and the head pack of decision 0162 (HEAD). The model repository REPO keeps their paths below that volume, so
that a copy pulled into another volume of the same name serves with every command and profile of this repository
unchanged. Its README is the model card: MODEL_CARD.md behind FRONT.
"""

import hashlib
from pathlib import Path

from saplex import locks
from saplex.cloud.volume import RUNS_MOUNT

REPO = "s4piru/saplex-ja"  # the model repository (the owner's decision of 2026-12-14)
HEAD = ("M7-D3/20261214T062358Z/pack.pt", "25e894a56a5f8e020c630a0e8dd7cc35")  # read from the volume on 2026-12-14
FRONT = """---
license: apache-2.0
language:
- ja
pipeline_tag: audio-to-audio
base_model:
- Qwen/Qwen3-Omni-30B-A3B-Instruct
- llm-jp/llm-jp-moshi-v1
tags:
- full-duplex
- spoken-dialogue
- speech
- japanese
---

"""


def files(profile) -> list[tuple[str, str]]:
    """The release: (path below RUNS_MOUNT, MD5) of every file below it that the profile file `profile` names, then
    HEAD. The MD5 of the file of a key `x` is `x_md5`, or the key of its first word, as `canon_md5` is that of
    `canon_table` in the authors' profiles. KeyError for a file without one."""
    import yaml  # of the image of the jobs, and of the extra `dev`

    found = []
    for part in yaml.safe_load(Path(profile).read_text(encoding="utf-8")).values():
        for key, value in part.items() if isinstance(part, dict) else ():
            if isinstance(value, str) and value.startswith(RUNS_MOUNT + "/"):
                md5 = part.get(f"{key}_md5") or part[f"{key.split('_')[0]}_md5"]
                found.append((str(Path(value).relative_to(RUNS_MOUNT)), md5))
    return [*found, HEAD]


def md5(path) -> str:
    digest = hashlib.md5()
    with Path(path).open("rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def check(folder, release) -> dict[str, list[str]]:
    """The files of `release` (`files`) below `folder`: the names of those that are `missing`, of those with
    another MD5 (`wrong`) and of the right ones (`ok`)."""
    found = {"missing": [], "wrong": [], "ok": []}
    for name, want in release:
        path = Path(folder, name)
        found["missing" if not path.is_file() else "ok" if md5(path) == want else "wrong"].append(name)
    return found


def pull(folder, release, download) -> dict[str, list[str]]:
    """Bring the files of `release` into `folder`: `download(name, path)` writes the file `name` of REPO to `path`,
    for each one that is missing (under another name first, so that a cut download leaves no file of the release).
    A file there with another MD5 is never overwritten: ValueError before any download. Returns `check` after it,
    or ValueError unless every file is right then."""
    found = check(folder, release)
    if found["wrong"]:
        raise ValueError(f"{folder}: these files differ from the release and are not overwritten: {found['wrong']}")
    for name in found["missing"]:
        path = Path(folder, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        download(name, path.with_name(path.name + ".part"))
        path.with_name(path.name + ".part").replace(path)
    found = check(folder, release)
    if found["missing"] or found["wrong"]:
        raise ValueError(f"{folder}: after the download {found}")
    return found


def card(text) -> str:
    """The README of REPO: the model card `text` behind its front matter."""
    return FRONT + text


def blob(path) -> str:
    """The git object ID of the file at `path`, which the hub states of a file that it keeps outside LFS."""
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def differ(local, stated) -> list[str]:
    """A line for each file of `local` (name in REPO -> local path) that the hub's `stated` (name -> size, SHA-256 of
    a file in LFS or None, git object ID) does not hold with the same size and hash."""
    bad = []
    for name, path in local.items():
        if name not in stated:
            bad.append(f"{name}: not in {REPO}")
            continue
        size, sha256, git = stated[name]
        if size != Path(path).stat().st_size or (sha256 != locks.sha256(Path(path)) if sha256 else git != blob(path)):
            bad.append(f"{name}: {REPO} has size {size}, sha256 {sha256}, object {git}")
    return bad
