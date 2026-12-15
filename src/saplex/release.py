"""The release of the weights on Hugging Face (task M7-R1; the jobs are `scripts/release.py`).

The release is every file below the volume of the runs that the profile of the engine as it is served pins with an
MD5, and the head pack of decision 0162 (HEAD). The model repository REPO keeps their paths below that volume, so
that a copy pulled into another volume of the same name serves with every command and profile of this repository
unchanged. Its README is the model card: MODEL_CARD.md behind FRONT. `push` and `pull` take the client of the hub
as `hub`: the module `huggingface_hub` in the jobs, a stand-in in the tests.
"""

import hashlib
import shutil
import tempfile
import wave
from pathlib import Path

from saplex import locks
from saplex.cloud.volume import RUNS_MOUNT

REPO = "s4piru/saplex-ja"  # the model repository (the owner's decision of 2026-12-14)
HEAD = ("M7-D3/20261214T062358Z/pack.pt", "25e894a56a5f8e020c630a0e8dd7cc35")  # read from the volume on 2026-12-14
# The base models that the engine reads from the model volume: the thinker, the talker's start and the repository of
# the codec that the authors' runtime loads (`scripts/fetch_models.py::fetch --release`).
BASES = ("Qwen/Qwen3-Omni-30B-A3B-Instruct", "llm-jp/llm-jp-moshi-v1", "kyutai/moshiko-pytorch-bf16")
CARD = "README.md"  # the name of the model card in REPO
HUBS = {".gitattributes"}  # the file of REPO that the hub writes itself
CAP_S = 180.0  # the session cap of the served profile (2,250 frames)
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
    """Bring the files of `release` into `folder`: `download(name, path)` writes the file `name` of REPO to `path`
    for each one that is missing, under another name until its MD5 is the release's; a download that fails or has
    another MD5 leaves nothing and raises. A file there with another MD5 is never overwritten: ValueError before any
    download. Returns the names `kept` and `downloaded`."""
    found, want = check(folder, release), dict(release)
    if found["wrong"]:
        raise ValueError(f"{folder}: these files differ from the release and are not overwritten: {found['wrong']}")
    for name in found["missing"]:
        path = Path(folder, name)
        part = path.with_name(path.name + ".part")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            download(name, part)
            if md5(part) != want[name]:
                raise ValueError(f"{name}: the download has another MD5 than the release")
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        part.replace(path)
    return {"kept": found["ok"], "downloaded": found["missing"]}


def fetcher(hub):
    """The `download` of `pull` from REPO by the client `hub`, through a temporary folder."""

    def download(name, path):
        with tempfile.TemporaryDirectory() as folder:
            shutil.copyfile(hub.hf_hub_download(REPO, name, local_dir=folder), path)

    return download


def blob(path) -> str:
    """The git object ID of the file at `path`, which the hub states of a file that it keeps outside LFS."""
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def stated(api) -> tuple[str, bool, dict]:
    """The commit of REPO, whether it is private, and what the hub states of each of its files: name -> size, SHA-256
    of a file in LFS or None, git object ID."""
    info = api.model_info(REPO, files_metadata=True)
    return info.sha, info.private, {f.rfilename: (f.size, f.lfs and f.lfs.sha256, f.blob_id) for f in info.siblings}


def differ(local, stated) -> list[str]:
    """A line for each file of `local` (name in REPO -> local path) that the hub's `stated` (`stated`) does not hold
    with the same size and hash, and for each file of `stated` but HUBS that `local` has not."""
    bad = []
    for name, path in local.items():
        if name not in stated:
            bad.append(f"{name}: not in {REPO}")
            continue
        size, sha256, git = stated[name]
        if size != Path(path).stat().st_size or (sha256 != locks.sha256(Path(path)) if sha256 else git != blob(path)):
            bad.append(f"{name}: {REPO} has size {size}, sha256 {sha256}, object {git}")
    return bad + [f"{name}: in {REPO}, not in the release" for name in sorted(set(stated) - set(local) - HUBS)]


def push(folder, release, card, public, hub) -> dict:
    """Upload the files of `release` below `folder` and the model card `card` (MODEL_CARD.md) to REPO, after their
    MD5 check: a new repository is created private, and files go in one commit to a private repository only, with
    `public` to a new one only. Then the size and hash of every file that the hub states are checked (ValueError
    for a difference). With `public`, a private repository is downloaded whole again by `pull` and made public
    only behind that. A public repository is never written: it is checked. Returns its URL and commit."""
    found = check(folder, release)
    if found["missing"] or found["wrong"]:
        raise ValueError(f"{folder}: not the release: {found}")
    work = Path(tempfile.mkdtemp())
    (work / CARD).write_text(FRONT + card, encoding="utf-8")
    local = {name: Path(folder, name) for name, _ in release} | {CARD: work / CARD}
    api = hub.HfApi()
    new = not api.repo_exists(REPO)
    if new:
        api.create_repo(REPO, private=True)
    private = new or stated(api)[1]
    if private and (new or not public):
        adds = [hub.CommitOperationAdd(name, str(path)) for name, path in local.items()]
        api.create_commit(REPO, adds, commit_message="The weights of saplex-ja (M7-R1)")
    commit, _, remote = stated(api)
    if bad := differ(local, remote):
        hint = [] if private else [f"{REPO} is public and never written: make it private, push, then push --public"]
        raise ValueError("\n".join(bad + hint))
    if public and private:
        with tempfile.TemporaryDirectory() as again:  # the bytes that the hub serves, as a user gets them
            pull(again, [*release, (CARD, md5(work / CARD))], fetcher(hub))
        api.update_repo_settings(REPO, private=False)
    return {"url": f"https://huggingface.co/{REPO}", "commit": commit, "public": public or not private}


def conversation(wav, seconds=0.0) -> float:
    """The seconds of a conversation of `talk` over the mono PCM16 file at 24 kHz `wav`: `seconds`, at least the
    file's length, or if none are given its length and 20 s, at most CAP_S. ValueError for another format or for a
    conversation longer than CAP_S."""
    with wave.open(str(wav), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 24_000):
            raise ValueError(f"{wav}: a mono PCM16 file at 24 kHz is needed")
        length = f.getnframes() / 24_000
    found = max(seconds, length) if seconds else min(length + 20, CAP_S)
    if found > CAP_S:
        raise ValueError(f"{wav}: a conversation of {found:.0f} s; the engine holds at most {CAP_S:.0f} s")
    return found
