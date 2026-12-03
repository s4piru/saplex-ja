"""Tests of the locks: `verify` and the doctor command on temporary trees with pinned files and git checkouts.

No network.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from saplex.locks import verify

ROOT = Path(__file__).resolve().parents[1]
ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"  # SHA-256 of b"abc"
EMPTY = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"  # SHA-256 of b""
PINNED = "a83ed751d316e8d94302dd6e8b4362f341399e91"  # the commit M0-05 pins; no checkout made here has it


def lock(path, records):
    """Write a lock file and return its path."""
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def git(*args, cwd):
    """Run git without settings or state from outside the test: no signing, no hooks, never the real repository."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    command = ["git", "-c", "user.name=saplex", "-c", "user.email=saplex@example.com", *args]
    return subprocess.run(command, cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout.strip()


def checkout(path):
    """Make `path` a git checkout laid out like a submodule (`.git` is a file) and return its commit."""
    path.mkdir(parents=True)
    git("init", "--quiet", "--separate-git-dir", path.with_suffix(".git"), ".", cwd=path)
    git("commit", "--quiet", "--allow-empty", "--message", "pinned", cwd=path)
    return git("rev-parse", "HEAD", cwd=path)


@pytest.fixture
def volume(tmp_path):
    """The `paths` argument for one model file pinned the way M0-09 records it, and that file."""
    file = tmp_path / "volume" / "mimi" / "model.safetensors"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"abc")
    records = {"mimi/model.safetensors": {"revision": "main", "size": 3, "sha256": ABC}}
    return {lock(tmp_path / "models.json", records): tmp_path / "volume"}, file


def test_clean_state_gives_no_problem(volume):
    paths, _ = volume
    assert verify(paths) == []


def test_changed_hash_is_reported(volume):
    paths, file = volume
    file.write_bytes(b"")
    assert verify(paths) == [f"mimi/model.safetensors: sha256 is {EMPTY}, the lock says {ABC}"]


def test_missing_file_is_reported(volume):
    paths, file = volume
    file.unlink()
    assert verify(paths) == ["mimi/model.safetensors: missing"]
    file.mkdir()  # a directory in its place is not the file either
    assert verify(paths) == ["mimi/model.safetensors: missing"]


def test_file_larger_than_one_read_is_hashed_whole(tmp_path):
    data = bytes(range(256)) * 10_000  # 2.56 MB; verify reads 1 MiB at a time
    (tmp_path / "large").write_bytes(data)
    records = {"large": {"sha256": hashlib.sha256(data).hexdigest()}}
    assert verify({lock(tmp_path / "models.json", records): tmp_path}) == []


def test_checkout_at_the_locked_revision_is_clean(tmp_path):
    commit = checkout(tmp_path / "third_party" / "awaken")
    assert verify({lock(tmp_path / "code.json", {"third_party/awaken": {"revision": commit}}): tmp_path}) == []


def test_checkout_at_another_revision_is_reported(tmp_path):
    commit = checkout(tmp_path / "third_party" / "awaken")
    paths = {lock(tmp_path / "code.json", {"third_party/awaken": {"revision": PINNED}}): tmp_path}
    assert verify(paths) == [f"third_party/awaken: revision is {commit}, the lock says {PINNED}"]


def test_submodule_that_was_never_fetched_is_missing(tmp_path):
    commit = checkout(tmp_path / "repo")  # the commit of the repository around it must not pass for its own
    (tmp_path / "repo" / "third_party" / "awaken").mkdir(parents=True)
    paths = {lock(tmp_path / "code.json", {"third_party/awaken": {"revision": commit}}): tmp_path / "repo"}
    assert verify(paths) == ["third_party/awaken: missing"]


def test_every_record_of_every_lock_is_compared_in_the_order_given(tmp_path):
    (tmp_path / "kept").write_bytes(b"abc")
    code = lock(tmp_path / "code.json", {"third_party/awaken": {"revision": PINNED}})
    files = lock(tmp_path / "models.json", dict.fromkeys(["kept", "lost", "gone"], {"sha256": ABC}))
    problems = ["third_party/awaken: missing", "lost: missing", "gone: missing"]
    assert verify({code: tmp_path, files: tmp_path}) == problems


def doctor(cwd):
    """Run `python -m saplex.locks`, the command behind `make doctor`, in the directory `cwd`."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run([sys.executable, "-m", "saplex.locks"], cwd=cwd, env=env, capture_output=True, text=True)


def test_doctor_prints_nothing_and_exits_with_0_when_the_checkout_matches_its_code_lock(tmp_path):
    commit = checkout(tmp_path / "third_party" / "awaken")
    (tmp_path / "locks").mkdir()
    lock(tmp_path / "locks" / "code.json", {"third_party/awaken": {"revision": commit}})
    done = doctor(tmp_path)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")


def test_doctor_prints_the_problems_and_exits_with_1(tmp_path):
    commit = checkout(tmp_path / "third_party" / "awaken")
    (tmp_path / "locks").mkdir()
    lock(tmp_path / "locks" / "code.json", dict.fromkeys(["third_party/awaken", "gone"], {"revision": PINNED}))
    done = doctor(tmp_path)
    problems = f"third_party/awaken: revision is {commit}, the lock says {PINNED}\ngone: missing\n"
    assert (done.returncode, done.stdout, done.stderr) == (1, "", problems)
