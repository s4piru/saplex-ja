"""The model volume: its name, its mount point, the model repositories pinned on it, and what every cloud job needs
before it spends money (one attempt per run, an absolute deadline).

Nothing here imports the provider's client. `fetch` runs in a container and imports `huggingface_hub` there.
"""

import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import dropwhile
from pathlib import Path

from saplex import locks

NAME = "saplex-models"
MOUNT = "/models"
HF_HOME = f"{MOUNT}/huggingface"  # a job that loads a model sets HF_HOME to this and HF_HUB_OFFLINE to 1
# The volume a job writes to, because it mounts the model volume read-only: attempt markers and outputs that are
# larger than a return value, below RUNS_MOUNT/<task>/<run id>/.
RUNS = "saplex-runs"
RUNS_MOUNT = "/runs"

# Model repository -> pinned commit, read from the Hugging Face API on 2026-12-02 (Gemma: on 2026-12-03). The owner
# confirmed the terms of every one of them; nothing else is downloaded.
MODELS = {
    "Qwen/Qwen3-Omni-30B-A3B-Instruct": "26291f793822fb6be9555850f06dfe95f2d7e695",
    "kyutai/moshiko-pytorch-bf16": "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289",
    "llm-jp/llm-jp-moshi-v1": "1b5ccfae9cb4f9e981af7538c55671175236af40",
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base": "fd4b254389122332181a7c3db7f27e918eec64e3",
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign": "5ecdb67327fd37bb2e042aab12ff7391903235d3",
    "Qwen/Qwen3-ASR-1.7B": "7278e1e70fe206f11671096ffdd38061171dd6e5",
    "Qwen/Qwen3-ForcedAligner-0.6B": "c7cbfc2048c462b0d63a45797104fc9db3ad62b7",
    # The authors' English release. Its license is undecided: private verification only, never an initialization,
    # never redistributed.
    "openmartdev/AwakenFullDuplex-Qwen3Omni": "d4f5f5295fe483e6437148a3663b86b51fcc96fc",
    # The user simulator of the text generation (task M1-02). Apache-2.0, not gated.
    "google/gemma-4-31B-it": "842da3794eaa0b77d5f08bae87a17459d91ff475",
}
# For the evaluation fdb-ja alone, as the owner approved them on 2026-12-13 and 2026-12-14 (configs/rights.jsonl; read
# on those days): the TTS of its voices and its codec (MIT), and three of the systems it compares (Apache-2.0; CC BY-NC
# 4.0, non-commercial evaluation only; Apache-2.0, Haru-122B's NVFP4 build, 80 GB, fetched only when it runs).
# `fetch` never takes them: scripts/fdb_ja.py alone does, one at a time, so nothing of them reaches a volume that
# serves.
FDB_JA = {
    "Aratako/Irodori-TTS-v5-Small": "4d96f8a7c51ae62c70b89ee34b735e521eb074c6",
    "Aratako/Semantic-DACVAE-Japanese-32dim": "47376ee24834d7a05a48ebabfe3cde29b3c5e214",
    "higurashi-ai/Haru-4B": "8d6e83bcd3701a76fc27a764965665da1df7da78",
    "nu-dialogue/j-moshi-ext": "c4676f5aae2155bb20c300dd6c71b6115f97ec1f",
    "higurashi-ai/Haru-122B-A10B-Preview-NVFP4": "f3a93aa31f8619e6978a17a4826302dae448c252",
}
# The only files taken from a repository; one that is not named here is taken whole. The Moshiko repository gives the
# Mimi codec; the owner did not confirm its language model.
ONLY = {"kyutai/moshiko-pytorch-bf16": ("README.md", "tokenizer-e351c8d8-checkpoint125.safetensors")}
SMOKE_BYTES = 20_000_000  # a smoke run takes no larger file

TABLE = (
    "| Repository | Revision | Files | Bytes | License lines of the model card | Checked |\n|---|---|---|---|---|---|\n"
)


def snapshot(repo):
    """The directory in the cache on the volume that holds the files of `repo` at its pinned commit (MODELS, FDB_JA)."""
    return Path(HF_HOME, "hub", "models--" + repo.replace("/", "--"), "snapshots", (MODELS | FDB_JA)[repo])


def verify(lock, keep):
    """Raise unless the files on the volume are the ones that the lock file `lock` pins (spec 01, Locks), for the
    records that a job reads. `keep` maps what the job reads (the words of the error) to a function that says of a
    path of the lock whether it belongs to it; the lock must hold a record of each."""
    pinned = json.loads(Path(lock).read_text(encoding="utf-8"))
    records = {name: record for name, record in pinned.items() if any(mine(name) for mine in keep.values())}
    absent = [f"{lock} has no record {what}" for what, mine in keep.items() if not any(map(mine, records))]
    subset = Path(tempfile.mkdtemp(), "models.json")
    subset.write_text(json.dumps(records), encoding="utf-8")
    if problems := absent or locks.verify({subset: MOUNT}):
        raise RuntimeError("\n".join(problems))


def check_deadline(deadline):
    """Raise once `deadline` has passed: the absolute end of a job in seconds since the epoch, set by its caller."""
    if time.time() >= deadline:
        raise TimeoutError(f"the deadline {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(deadline))} UTC has passed")


def claim(marker, commit):
    """Take the only attempt of a run: create the file `marker` and call `commit`, or raise if the file is there.

    The provider starts a preempted or crashed job again by itself, with the same arguments. A job therefore calls
    this before any paid work, with a path on a volume that contains its run ID and with the commit of that volume,
    so that the second start of the same run ends here.
    """
    marker = Path(marker)
    marker.parent.mkdir(parents=True, exist_ok=True)
    try:
        marker.touch(exist_ok=False)
    except FileExistsError:
        raise RuntimeError(f"{marker} exists: this run was attempted before and is not started again") from None
    commit()


def drift(lock, directory, subset):
    """What `saplex.locks.verify` finds in `directory` on the mounted volume: a line per file that is missing or
    differs from the lock file `lock`, and one line if the lock has no record of a file there.

    The records of the files that lie directly in `directory` are written to the lock file `subset`, and only those
    files are read: a job that loads one model does not hash the whole volume.
    """
    records = json.loads(Path(lock).read_text(encoding="utf-8"))
    mine = {path: record for path, record in records.items() if Path(MOUNT, path).parent == Path(directory)}
    if not mine:
        return [f"{directory}: {lock} has no record of a file in it"]
    Path(subset).write_text(json.dumps(mine, indent=2), encoding="utf-8")
    return locks.verify({subset: MOUNT})


def license_lines(card):
    """The lines of a model card's front matter that state its license (`license`, `license_name`, `license_link`)."""
    front = card.split("\n---", 1)[0] if card.startswith("---") else ""
    return [line.strip() for line in front.splitlines() if line.startswith("license")]


def record(path, size, lfs_sha256):
    """Size and SHA-256 of the fetched file at `path`.

    Raises unless they are what the model hub states for the file: its `size`, and its `lfs_sha256` if it has one
    (the hub gives a SHA-256 only for a file kept in LFS; pass None for any other).
    """
    found = {"size": path.stat().st_size, "sha256": locks.sha256(path)}
    if found["size"] != size or lfs_sha256 not in (None, found["sha256"]):
        raise RuntimeError(f"{path}: found {found}, the hub states size {size} and sha256 {lfs_sha256}")
    return found


def _fetch(repo, revision, cache, smoke, commit):
    """One repository of `fetch`: download it into `cache`, point `refs/main` at `revision`, commit, hash."""
    from huggingface_hub import HfApi, snapshot_download

    started = time.time()
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    if info.sha != revision:
        raise RuntimeError(f"{repo}: asked for the revision {revision}, the hub answered with {info.sha}")
    stated = {f.rfilename: (f.size, f.lfs and f.lfs.sha256) for f in info.siblings}
    names = [name for name in ONLY.get(repo, stated) if not smoke or stated[name][0] <= SMOKE_BYTES]
    snapshot = Path(snapshot_download(repo, revision=revision, cache_dir=cache, allow_patterns=names))
    ref = snapshot.parents[1] / "refs" / "main"
    ref.parent.mkdir(exist_ok=True)
    ref.write_text(revision, encoding="utf-8")
    commit()
    fetched = time.time()
    with ThreadPoolExecutor() as pool:
        records = list(pool.map(lambda name: record(snapshot / name, *stated[name]), names))
    hashed, total = time.time(), sum(found["size"] for found in records)
    print(f"{repo}: {total} bytes, fetched in {fetched - started:.1f} s, hashed in {hashed - fetched:.1f} s")
    return {
        "repo": repo,
        "revision": revision,
        "license": license_lines((snapshot / "README.md").read_text(encoding="utf-8")),
        "files": {str((snapshot / name).relative_to(MOUNT)): found for name, found in zip(names, records, strict=True)},
    }


def fetch(run_id, deadline, commit, smoke, repos=tuple(MODELS)):
    """Put the pinned repositories `repos` (every one of MODELS by default) into the Hugging Face cache on the volume
    and return what is there.

    Runs in a container that mounts the volume at MOUNT with write access; `commit` makes the writes durable. Each
    file is hashed where it lies, through its path in the snapshot. `refs/main` of each repository is pointed at the
    pinned commit, because a library that asks for the branch `main` finds a snapshot offline only through that file.
    A smoke run works below MOUNT/smoke and takes only the files up to SMOKE_BYTES.

    Returns one dictionary per repository: `repo`, `revision`, `license` (the license lines of its model card) and
    `files`, which maps the path of each file below MOUNT to its `size` and `sha256`.
    """
    root = Path(MOUNT, "smoke") if smoke else Path(MOUNT)
    claim(root / "runs" / run_id, commit)
    result = []
    for repo in repos:
        check_deadline(deadline)
        try:
            result.append(_fetch(repo, MODELS[repo], root / Path(HF_HOME).relative_to(MOUNT) / "hub", smoke, commit))
        except Exception as error:  # an error of the hub client holds its request, whose headers hold the token
            raise RuntimeError(f"{repo}: {type(error).__name__}: {error}") from None
    return result


def lock(result):
    """The records of `locks/models.json` (docs/spec/01-architecture.md, Locks) for what `fetch` returned."""
    return {path: {"revision": m["revision"], **found} for m in result for path, found in m["files"].items()}


def fill(report, result, day):
    """The text of a report with the rows of its model table replaced by one row for each repository of `result`.

    `day` is the date on which the repositories were checked.
    """
    head, _, rest = report.partition(TABLE)
    rows = []
    for m in result:
        size = sum(found["size"] for found in m["files"].values())
        terms = "<br>".join(f"`{line}`" for line in m["license"])
        rows.append(f"| `{m['repo']}` | `{m['revision']}` | {len(m['files'])} | {size:,} | {terms} | {day} |\n")
    return head + TABLE + "".join(rows) + "".join(dropwhile(lambda line: line.startswith("|"), rest.splitlines(True)))
