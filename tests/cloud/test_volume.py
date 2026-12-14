"""Tests of the model volume module: the pinned list, the attempt guard, the deadline, and the fetch job against a
stand-in for `huggingface_hub` that lays out a cache the way the library does. No network, no provider.
"""

import hashlib
import json
import pickle
import re
import sys
import time
import types
from pathlib import Path

import pytest

from saplex.cloud import volume
from saplex.locks import verify

ROOT = Path(__file__).resolve().parents[2]
MIMI = "tokenizer-e351c8d8-checkpoint125.safetensors"
CARD = b"---\nlicense: other\nlicense_name: apache-2.0\ntags:\n- audio\n---\n# Model\nlicense: not this line\n"
# What every repository of the stand-in hub holds. A `.safetensors` file is kept in LFS, so the hub states its SHA-256.
# The language model is one byte too large for the smoke run of these tests.
FILES = {"README.md": CARD, "config.json": b"{}", MIMI: b"mimi codec", "model.safetensors": bytes(len(CARD) + 1)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def mount(tmp_path, monkeypatch):
    """A temporary directory in the place of the mounted volume."""
    monkeypatch.setattr(volume, "MOUNT", str(tmp_path))
    monkeypatch.setattr(volume, "HF_HOME", f"{tmp_path}/huggingface")
    monkeypatch.setattr(volume, "SMOKE_BYTES", len(CARD))  # the largest file a smoke run of these tests takes
    return tmp_path


@pytest.fixture
def hub(monkeypatch):
    """Stand-in for `huggingface_hub`; its `downloads` lists the repositories it was asked to download.

    `snapshot_download` writes what the library writes for a commit hash: the content under `blobs/` and a relative
    link to it under `snapshots/<revision>/`, and no `refs/`.
    """
    downloads = []

    class HfApi:
        def model_info(self, repo, *, revision, files_metadata):
            assert files_metadata
            lfs = {name: types.SimpleNamespace(sha256=digest(data)) for name, data in FILES.items() if "safet" in name}
            siblings = [types.SimpleNamespace(rfilename=n, size=len(d), lfs=lfs.get(n)) for n, d in FILES.items()]
            return types.SimpleNamespace(sha=revision, siblings=siblings)

    def snapshot_download(repo, *, revision, cache_dir, allow_patterns):
        downloads.append(repo)
        folder = Path(cache_dir, "models--" + repo.replace("/", "--"))
        snapshot = folder / "snapshots" / revision
        (folder / "blobs").mkdir(parents=True, exist_ok=True)
        snapshot.mkdir(parents=True, exist_ok=True)
        for name in allow_patterns:
            (folder / "blobs" / digest(FILES[name])).write_bytes(FILES[name])
            (snapshot / name).unlink(missing_ok=True)
            (snapshot / name).symlink_to(Path("..", "..", "blobs", digest(FILES[name])))
        return str(snapshot)

    stand_in = types.SimpleNamespace(HfApi=HfApi, snapshot_download=snapshot_download, downloads=downloads)
    monkeypatch.setitem(sys.modules, "huggingface_hub", stand_in)
    return stand_in


def later():
    return time.time() + 60


def test_pinned_list_is_the_one_the_owner_confirmed():
    assert set(volume.MODELS) == {
        "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "kyutai/moshiko-pytorch-bf16",
        "llm-jp/llm-jp-moshi-v1",
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "Qwen/Qwen3-ASR-1.7B",
        "Qwen/Qwen3-ForcedAligner-0.6B",
        "openmartdev/AwakenFullDuplex-Qwen3Omni",
        "google/gemma-4-31B-it",
    }
    assert all(re.fullmatch("[0-9a-f]{40}", revision) for revision in volume.MODELS.values())
    assert len(set(volume.MODELS.values())) == len(volume.MODELS)
    # Of the Moshiko repository only the Mimi codec and the card are taken, never its language model.
    assert volume.ONLY == {"kyutai/moshiko-pytorch-bf16": ("README.md", MIMI)}


def test_the_models_of_fdb_ja_are_a_table_of_their_own_that_fetch_never_takes():
    # fdb-ja alone (decision 0154); J-Moshi-ext is CC BY-NC: nothing of these may reach a volume that serves.
    assert set(volume.FDB_JA) == {
        "Aratako/Irodori-TTS-v5-Small",
        "Aratako/Semantic-DACVAE-Japanese-32dim",
        "higurashi-ai/Haru-4B",
        "nu-dialogue/j-moshi-ext",
        "higurashi-ai/Haru-122B-A10B-Preview-NVFP4",
    }
    assert not set(volume.FDB_JA) & set(volume.MODELS)
    assert all(re.fullmatch("[0-9a-f]{40}", revision) for revision in volume.FDB_JA.values())
    assert volume.snapshot("higurashi-ai/Haru-4B").name == volume.FDB_JA["higurashi-ai/Haru-4B"]


def test_committed_lock_holds_only_files_of_pinned_repositories_at_their_pinned_revisions():
    snapshots = {
        f"huggingface/hub/models--{repo.replace('/', '--')}/snapshots/{revision}/": revision
        for repo, revision in (volume.MODELS | volume.FDB_JA).items()
    }
    lock = json.loads((ROOT / "locks" / "models.json").read_text(encoding="utf-8"))
    for path, found in lock.items():
        assert [revision for prefix, revision in snapshots.items() if path.startswith(prefix)] == [found["revision"]]
    # every pinned repository is fetched and recorded, Haru-122B's 80 GB too (task M7-E4), so a job can verify it
    assert all(any(path.startswith(prefix) for path in lock) for prefix in snapshots)
    big = volume.snapshot("higurashi-ai/Haru-122B-A10B-Preview-NVFP4").relative_to(volume.MOUNT)
    shards = sorted(
        Path(path).name for path in lock if Path(path).parent == big and Path(path).name.startswith("model-")
    )
    count = len(shards)  # 1..N of N, none left out
    assert count and shards == [f"model-{k:05d}-of-{count:05d}.safetensors" for k in range(1, count + 1)]


def test_deadline_that_has_not_passed_lets_the_job_go_on(monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 999.9)
    volume.check_deadline(1000.0)


@pytest.mark.parametrize("now", [1000.0, 1000.1])
def test_deadline_that_has_passed_stops_the_job(monkeypatch, now):
    monkeypatch.setattr(time, "time", lambda: now)
    with pytest.raises(TimeoutError, match="1970-01-01 00:16:40 UTC"):
        volume.check_deadline(1000.0)


def test_claim_makes_the_marker_durable_and_refuses_the_second_attempt(tmp_path):
    marker = tmp_path / "runs" / "20261203T000000Z"
    commits = []
    volume.claim(marker, lambda: commits.append(marker.exists()))
    assert commits == [True]  # the marker was there when the volume was committed
    with pytest.raises(RuntimeError, match="attempted before"):
        volume.claim(marker, lambda: commits.append("again"))
    assert commits == [True]


def test_drift_reads_the_files_of_one_directory_and_names_what_differs_from_the_lock(mount, tmp_path):
    model, other = mount / "hub" / "model", mount / "hub" / "other"
    for directory in (model, other):
        directory.mkdir(parents=True)
        (directory / "weights.bin").write_bytes(b"weights")
    (model / "config.json").write_bytes(b"{}")
    records = {
        "hub/model/weights.bin": {"revision": "r", "size": 7, "sha256": digest(b"weights")},
        "hub/model/config.json": {"revision": "r", "size": 2, "sha256": digest(b"{}")},
        "hub/other/weights.bin": {"revision": "r", "size": 7, "sha256": "not the digest of the file"},
    }
    lock, subset = tmp_path / "models.json", tmp_path / "mine.json"
    lock.write_text(json.dumps(records), encoding="utf-8")

    assert volume.drift(lock, model, subset) == []  # the other directory differs and is not read
    assert json.loads(subset.read_text(encoding="utf-8")) == {path: records[path] for path in list(records)[:2]}
    (model / "weights.bin").write_bytes(b"changed")
    assert volume.drift(lock, model, subset) == [
        f"hub/model/weights.bin: sha256 is {digest(b'changed')}, the lock says {digest(b'weights')}"
    ]
    # A directory that the lock does not know is a problem, not a model that needs no check.
    assert volume.drift(lock, mount / "hub", subset) == [f"{mount / 'hub'}: {lock} has no record of a file in it"]


def test_license_lines_come_from_the_front_matter_of_the_card():
    assert volume.license_lines(CARD.decode()) == ["license: other", "license_name: apache-2.0"]
    undecided = 'license: other  # TBD: the license of the weights is not decided yet (see "License")'
    card = f"---\n{undecided}\nlicense_link: LICENSE\n---\n"
    assert volume.license_lines(card) == [undecided, "license_link: LICENSE"]
    # The front matter ends at its closing line, not at a `---` inside a value.
    dashes = "---\nlicense_link: https://x/a---b\nlicense: mit\n---\n# Model\n"
    assert volume.license_lines(dashes) == ["license_link: https://x/a---b", "license: mit"]
    assert volume.license_lines("# Model\nlicense: apache-2.0\n") == []


def test_record_reads_through_a_link_and_compares_with_what_the_hub_states(tmp_path):
    (tmp_path / "blob").write_bytes(b"abc")
    (tmp_path / "file").symlink_to("blob")
    found = {"size": 3, "sha256": digest(b"abc")}
    assert volume.record(tmp_path / "file", 3, None) == found
    assert volume.record(tmp_path / "file", 3, digest(b"abc")) == found
    with pytest.raises(RuntimeError, match="the hub states size 4"):
        volume.record(tmp_path / "file", 4, None)
    with pytest.raises(RuntimeError, match=f"sha256 {digest(b'')}"):
        volume.record(tmp_path / "file", 3, digest(b""))
    with pytest.raises(FileNotFoundError):
        volume.record(tmp_path / "absent", 3, None)


def test_fetch_fills_the_cache_and_describes_every_file(mount, hub):
    commits = []
    result = volume.fetch("run-1", later(), lambda: commits.append(sorted(mount.rglob("refs/main"))), smoke=False)
    assert [(m["repo"], m["revision"]) for m in result] == list(volume.MODELS.items())
    assert all(m["license"] == ["license: other", "license_name: apache-2.0"] for m in result)
    for m in result:
        snapshot = f"huggingface/hub/models--{m['repo'].replace('/', '--')}/snapshots/{m['revision']}"
        names = volume.ONLY.get(m["repo"], FILES)
        assert m["files"] == {f"{snapshot}/{n}": {"size": len(FILES[n]), "sha256": digest(FILES[n])} for n in names}
        # A reader that asks for the branch `main` gets the pinned commit: the file holds the hash and nothing else.
        assert (mount / snapshot / ".." / ".." / "refs" / "main").read_text() == m["revision"]
    assert (mount / "runs" / "run-1").is_file()
    assert sorted(path.name for path in mount.iterdir()) == ["huggingface", "runs"]
    # One commit for the marker, then one per repository, each after its `refs/main` was written.
    assert [len(refs) for refs in commits] == list(range(len(volume.MODELS) + 1))
    # The lock made from the result describes the volume: `verify` hashes every file through its snapshot path.
    lock = mount / "models.json"
    lock.write_text(json.dumps(volume.lock(result)))
    assert verify({lock: mount}) == []
    assert len(volume.lock(result)) == (len(volume.MODELS) - 1) * len(FILES) + 2  # moshiko: two files
    on_volume = {str(p.relative_to(mount)) for p in mount.glob("huggingface/hub/*/snapshots/*/*")}
    assert on_volume == set(volume.lock(result))  # nothing else was downloaded
    # A job that loads a model by path finds its files in `snapshot`.
    for m in result:
        assert {(mount / path).parent for path in m["files"]} == {volume.snapshot(m["repo"])}


def test_smoke_run_stays_below_its_prefix_and_takes_small_files_only(mount, hub):
    result = volume.fetch("run-1", later(), lambda: None, smoke=True)
    assert [m["repo"] for m in result] == list(volume.MODELS)
    for m in result:
        small = [name for name in volume.ONLY.get(m["repo"], FILES) if name != "model.safetensors"]
        assert [Path(path).name for path in m["files"]] == small
        assert all(path.startswith("smoke/huggingface/hub/models--") for path in m["files"])
    assert sorted(path.name for path in mount.iterdir()) == ["smoke"]
    assert (mount / "smoke" / "runs" / "run-1").is_file()
    on_volume = {str(p.relative_to(mount)) for p in mount.glob("smoke/huggingface/hub/*/snapshots/*/*")}
    assert on_volume == set(volume.lock(result))  # nothing else was downloaded


def test_second_attempt_of_a_run_is_refused_before_anything_is_fetched(mount, hub):
    volume.fetch("run-1", later(), lambda: None, smoke=True)
    del hub.downloads[:]
    with pytest.raises(RuntimeError, match="run-1 exists"):
        volume.fetch("run-1", later(), lambda: None, smoke=True)
    assert hub.downloads == []
    volume.fetch("run-2", later(), lambda: None, smoke=True)  # another run is another attempt
    assert hub.downloads == list(volume.MODELS)


def test_fetch_stops_at_the_deadline_between_two_repositories(mount, hub, monkeypatch):
    now, download = [0.0], hub.snapshot_download

    def slow(repo, **kwargs):  # the second download ends at the deadline
        now[0] = 100.0 if len(hub.downloads) == 1 else now[0]
        return download(repo, **kwargs)

    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(hub, "snapshot_download", slow)
    with pytest.raises(TimeoutError):
        volume.fetch("run-1", 100.0, lambda: None, smoke=True)
    assert hub.downloads == list(volume.MODELS)[:2]


def test_fetch_downloads_nothing_when_the_deadline_passed_before_it_started(mount, hub):
    with pytest.raises(TimeoutError):
        volume.fetch("run-1", time.time() - 1, lambda: None, smoke=True)
    assert hub.downloads == []


def test_fetch_fails_when_the_hub_answers_with_another_revision(mount, hub, monkeypatch):
    other = types.SimpleNamespace(sha="0" * 40, siblings=[])
    monkeypatch.setattr(hub.HfApi, "model_info", lambda *args, **kwargs: other)
    with pytest.raises(RuntimeError, match=f"Qwen3-Omni-30B-A3B-Instruct: asked for .* answered with {'0' * 40}"):
        volume.fetch("run-1", later(), lambda: None, smoke=False)
    assert hub.downloads == []


def test_fetch_fails_when_a_file_is_not_the_one_the_hub_states(mount, hub, monkeypatch):
    stated = hub.HfApi.model_info

    def model_info(self, repo, **kwargs):  # the hub states the SHA-256 of other content for the Mimi file
        info = stated(self, repo, **kwargs)
        next(f for f in info.siblings if f.rfilename == MIMI).lfs.sha256 = digest(b"other content")
        return info

    monkeypatch.setattr(hub.HfApi, "model_info", model_info)
    with pytest.raises(RuntimeError, match=f"{MIMI}: found .* the hub states .* sha256 {digest(b'other content')}"):
        volume.fetch("run-1", later(), lambda: None, smoke=True)


def test_fetch_fails_when_the_download_left_a_file_out(mount, hub, monkeypatch):
    download = hub.snapshot_download

    def incomplete(repo, **kwargs):
        snapshot = Path(download(repo, **kwargs))
        (snapshot / "config.json").unlink()
        return str(snapshot)

    monkeypatch.setattr(hub, "snapshot_download", incomplete)
    with pytest.raises(RuntimeError, match="config.json"):
        volume.fetch("run-1", later(), lambda: None, smoke=False)


def test_error_of_the_hub_client_leaves_fetch_without_its_request(mount, hub, monkeypatch):
    def model_info(*args, **kwargs):  # like the hub client: the error holds the request, whose headers hold the token
        error = OSError("404 Client Error")
        error.request = {"authorization": "Bearer made-up-token"}
        raise error

    monkeypatch.setattr(hub.HfApi, "model_info", model_info)
    with pytest.raises(RuntimeError, match="Qwen3-Omni-30B-A3B-Instruct: OSError: 404 Client Error") as raised:
        volume.fetch("run-1", later(), lambda: None, smoke=False)
    assert type(raised.value) is RuntimeError
    assert b"made-up-token" not in pickle.dumps(raised.value)  # the provider sends the pickled error of a failed job


RESULT = [
    {
        "repo": "org/one",
        "revision": "1" * 40,
        "license": ["license: other", "license_name: apache-2.0"],
        "files": {
            "hub/one/README.md": {"size": 1234, "sha256": "aa"},
            "hub/one/model.safetensors": {"size": 70_530_594_340, "sha256": "bb"},
        },
    },
    {
        "repo": "org/two",
        "revision": "2" * 40,
        "license": ["license: cc-by-4.0", "license_link: LICENSE"],
        "files": {"hub/two/README.md": {"size": 5, "sha256": "cc"}},
    },
]


def test_lock_has_one_record_per_file_in_the_format_of_spec_01():
    assert volume.lock(RESULT) == {
        "hub/one/README.md": {"revision": "1" * 40, "size": 1234, "sha256": "aa"},
        "hub/one/model.safetensors": {"revision": "1" * 40, "size": 70_530_594_340, "sha256": "bb"},
        "hub/two/README.md": {"revision": "2" * 40, "size": 5, "sha256": "cc"},
    }
    assert [list(found) for found in volume.lock(RESULT).values()] == [["revision", "size", "sha256"]] * 3


def test_fill_replaces_the_rows_of_the_table_and_nothing_else():
    rows = (
        f"| `org/one` | `{'1' * 40}` | 2 | 70,530,595,574 | `license: other`<br>`license_name: apache-2.0` | 2026-12-03"
        f" |\n| `org/two` | `{'2' * 40}` | 1 | 5 | `license: cc-by-4.0`<br>`license_link: LICENSE` | 2026-12-03 |\n"
    )
    empty = f"# Report\n\nBefore.\n\n{volume.TABLE}\nAfter.\n| not | this | table |\n"
    filled = f"# Report\n\nBefore.\n\n{volume.TABLE}{rows}\nAfter.\n| not | this | table |\n"
    assert volume.fill(empty, RESULT, "2026-12-03") == filled
    assert volume.fill(filled.replace("org/one", "org/old"), RESULT, "2026-12-03") == filled
    assert volume.fill(f"{volume.TABLE}| old |\n", RESULT, "2026-12-03") == volume.TABLE + rows


def test_table_of_the_report_is_the_one_the_script_fills():
    assert volume.TABLE in (ROOT / "docs" / "reports" / "M0-09-models.md").read_text(encoding="utf-8")
