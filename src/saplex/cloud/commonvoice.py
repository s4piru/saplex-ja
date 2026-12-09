"""The Common Voice clips of the Japanese probe: the pinned archive, its download, the choice of the clips and
the manifest that the repository keeps.

The terms of the dataset forbid identifying a speaker and hosting the dataset again. So the archive stays on the
disk of the container that downloads it, the private data volume gets the chosen clips with their sentences, and
the manifest has names, ids, hashes and durations only. The speaker field is used in memory for the choice and is
never written, printed or returned.

Nothing here imports the provider's client. `download` runs in a container.
"""

import csv
import hashlib
import http.client
import io
import json
import random
import re
import shutil
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from saplex.cloud.volume import check_deadline, claim
from saplex.locks import sha256

NAME = "saplex-data"  # a private volume of the provider
MOUNT = "/data"
ROOT = f"{MOUNT}/common-voice-27.0-ja"  # `clips/<name>` and `references.json` (clip name -> sentence)

API = "https://mozilladatacollective.com/api"
# Common Voice Scripted Speech 27.0 - Japanese. The owner accepted its terms on the platform; size and SHA-256 of the
# archive are those of the platform's catalogue and of the release file of Common Voice.
DATASET = "cmu5xbhnf00fmnq07z9p3aa70"
RELEASE = "cv-corpus-27.0-2026-09-11"
ARCHIVE = {"size": 15_417_014_005, "sha256": "dba2e11b7b1365360a5f1f31a97cd83410760b9071734c0376d896428c299882"}
USER_AGENT = "cv-download/0.1"  # the platform answers the default name of urllib with 403
TRIES = 5  # connections to the storage for one download

SEED = "M0-12"
CLIPS = 200
RULE = (
    f'the rows of test.tsv in the order of sha256("{SEED}:" + path), the first row of every speaker, '
    f"the first {CLIPS} of these"
)
CLIP_NAME = re.compile(r"common_voice_ja_\d+\.mp3")
WINDOWS = f"{ROOT}/windows"  # `<run id>/`: the codes and the sentences of the windows of stage 1a
CLIP_MS, WINDOW_MS = 12_000, 60_000  # the longest clip that goes into a window, and the longest window


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # urllib would send the request again, with the key, to the address of the redirect


def _session(key):
    """Open a download of the dataset. Each call spends one of the seven downloads a day; the answer holds the
    presigned URL of the archive, which is a credential."""
    headers = {"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT}
    request = urllib.request.Request(f"{API}/datasets/{DATASET}/download", method="POST", headers=headers)
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        try:
            said = json.loads(error.read()).get("error")  # the message that the API writes for its clients
        except (ValueError, AttributeError):
            said = None  # not the API: the filter in front of it answers in plain text
        kind, retry = error.headers.get("Content-Type"), error.headers.get("Retry-After")
        text = f"the platform refused the download: HTTP {error.code}, {kind}, error={said!r}, Retry-After={retry}"
        raise RuntimeError(text) from None
    except Exception as error:  # the text of a client error can hold the key, for example a header it rejects
        raise RuntimeError(f"the download was not opened: {type(error).__name__}") from None


def _size(path):
    return path.stat().st_size if path.exists() else 0


def _resume(url, dest):
    """Append to `dest` what the storage sends from the end of `dest` on."""
    have = _size(dest)
    headers = {"User-Agent": USER_AGENT} | ({"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
        # 206 answers the range; with 200 the storage sends the whole file, so the file starts again.
        with dest.open("ab" if response.status == 206 else "wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)


def fetch_archive(key, dest):
    """Download the pinned archive to the path `dest` with one download session.

    Raises unless the platform announces the pinned size and SHA-256 and the file has them. A dropped connection is
    resumed with the same URL. No error text holds the key or the URL.
    """
    answer = _session(key)
    offered = {"size": int(answer["sizeBytes"]), "sha256": answer["checksum"]}
    if offered != ARCHIVE:
        raise RuntimeError(f"the platform offers {offered}, pinned is {ARCHIVE}")
    started = time.time()
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started))
    print(f"download opened at {now}, its URL expires at {answer.get('expiresAt')}")
    for attempt in range(TRIES):
        time.sleep(2 * attempt)
        try:
            _resume(answer["downloadUrl"], dest)
        except Exception as error:  # the text of a client error can hold the URL
            # A dropped connection is tried again. An answer of the storage is final: 403 once the URL has expired.
            dropped = isinstance(error, (OSError, http.client.HTTPException))
            if isinstance(error, urllib.error.HTTPError) or not dropped:
                status = getattr(error, "code", "no answer")
                raise RuntimeError(f"the download stopped: {type(error).__name__}, HTTP {status}") from None
        if _size(dest) == ARCHIVE["size"]:
            break
    print(f"{_size(dest)} bytes, connections: {attempt + 1}, seconds: {time.time() - started:.0f}")
    if sha256(dest) != ARCHIVE["sha256"]:
        raise RuntimeError(f"the downloaded file has {_size(dest)} bytes and not the pinned SHA-256")


def read_members(archive, names) -> dict[str, bytes]:
    """The content of the files called `names` (without their directories) from one pass over the archive.

    The pass ends at the last of them, so it is short when they come first. A name that is not there is left out.
    """
    found = {}
    with tarfile.open(archive, mode="r|gz") as tar:  # a stream: nothing is unpacked, no member name becomes a path
        for member in tar:
            name = member.name.rpartition("/")[2]
            if member.isfile() and name in names and name not in found:
                found[name] = tar.extractfile(member).read()
                if len(found) == len(names):
                    break
            tar.members.clear()  # Python up to 3.12 keeps a record of every member, also in a stream
    return found


def rows(data) -> list[dict]:
    """The rows of a TSV file of Common Voice. It is written without quoting: a sentence may start with a quote."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:  # the error holds the whole table, and a job sends its error to the caller
        raise RuntimeError(f"a table is not UTF-8 at byte {error.start}") from None
    return list(csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE))


def select(test, count) -> list[dict]:
    """Up to `count` rows of `test`, each of another speaker: RULE. The order of `test` does not matter."""
    chosen, speakers = [], set()
    for row in sorted(test, key=lambda row: hashlib.sha256(f"{SEED}:{row['path']}".encode()).hexdigest()):
        if row["client_id"] not in speakers and len(chosen) < count:
            speakers.add(row["client_id"])
            chosen.append(row)
    return chosen


def windows(validated, held, durations, count, most, seed) -> list[list[dict]]:
    """Up to `count` windows for stage 1a: each the `path` and the `sentence` of 1 to `most` rows of `validated`
    whose clips are heard one after the other, WINDOW_MS at most. No clip is taken twice, none longer than
    CLIP_MS, and none of a speaker of the rows `held` (the test and the development set). The order is drawn with
    `seed`. The speaker field is read here for this choice and is not in what is returned."""
    speakers = {row["client_id"] for row in held}
    free = [
        row
        for row in validated
        if row["client_id"] not in speakers
        and CLIP_NAME.fullmatch(row["path"])
        and durations.get(row["path"], CLIP_MS + 1) <= CLIP_MS
    ]
    free.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['path']}".encode()).hexdigest())
    rng, made, at = random.Random(seed), [], 0
    while len(made) < count and at < len(free):
        size, window, length = rng.randint(1, most), [], 0
        while at < len(free) and len(window) < size and length + durations[free[at]["path"]] <= WINDOW_MS:
            window.append({"path": free[at]["path"], "sentence": free[at]["sentence"]})
            length += durations[free[at]["path"]]
            at += 1
        made.append(window)
    return made


def held_clips(validated, held) -> set[str]:
    """The names of the clips of the rows `held` (the test and the development set) and of every clip of their
    speakers in `validated`: what no training window may hold. The speaker field is read here and not returned."""
    speakers = {row["client_id"] for row in held}
    return {row["path"] for row in held} | {row["path"] for row in validated if row["client_id"] in speakers}


def store(archive, root, commit) -> dict:
    """Choose the clips in `archive`, write them and their sentences below `root`, and return the manifest."""
    tables = read_members(archive, {"test.tsv", "clip_durations.tsv"})
    test = rows(tables["test.tsv"])
    durations = {row["clip"]: int(row["duration[ms]"]) for row in rows(tables["clip_durations.tsv"])}
    chosen = sorted(select(test, CLIPS), key=lambda row: row["path"])
    speakers = len({row["client_id"] for row in test})
    print(f"test.tsv: {len(test)} rows, {speakers} speakers, columns {list(test[0])}")
    clips = read_members(archive, {row["path"] for row in chosen if CLIP_NAME.fullmatch(row["path"])})
    if len(clips) != CLIPS:
        raise RuntimeError(f"{len(chosen)} rows chosen, {len(clips)} of their clips are in the archive")
    manifest = {
        "dataset": DATASET,
        "release": RELEASE,
        "archive": ARCHIVE,
        "test_tsv": {"rows": len(test), "sha256": hashlib.sha256(tables["test.tsv"]).hexdigest()},
        "selection": {"seed": SEED, "rule": RULE},
        "clips": {
            row["path"]: {
                "sentence_id": row["sentence_id"],
                "sha256": hashlib.sha256(clips[row["path"]]).hexdigest(),
                "duration_ms": durations[row["path"]],
            }
            for row in chosen
        },
    }
    (root / "clips").mkdir(parents=True, exist_ok=True)
    for name, data in clips.items():
        (root / "clips" / name).write_bytes(data)
    sentences = {row["path"]: row["sentence"] for row in chosen}
    (root / "references.json").write_text(json.dumps(sentences, ensure_ascii=False, indent=1), encoding="utf-8")
    commit()
    return manifest


def download(run_id, deadline, key, commit) -> dict:
    """The body of the download job: fetch the archive to the disk of the container, keep the chosen clips on the
    data volume, return the manifest. `key` is the API key of the platform; `commit` makes the volume durable.

    The attempt marker is taken before the request that spends a download, so a job that the provider starts again
    does not spend a second one.
    """
    claim(Path(ROOT, "runs", run_id), commit)
    check_deadline(deadline)
    archive = Path(tempfile.mkdtemp(), "archive.tar.gz")
    fetch_archive(key, archive)
    check_deadline(deadline)
    return store(archive, Path(ROOT), commit)
