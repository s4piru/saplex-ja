"""Tests of `saplex.release` and of the action `talk` of `saplex.cloud.paper`, which `scripts/release.py` runs."""

import hashlib
import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import replay

from saplex import release
from saplex.cloud import paper
from saplex.serve.engines.fake import FakeEngine

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "configs" / "serve" / "profile_ja_live.yaml"


def test_the_release_is_every_file_that_the_served_profile_pins_and_the_head_pack():
    files = dict(release.files(LIVE))
    pack = "M7-C2/20261214T000634Z/"
    assert files == {
        pack + "checkpoints/thinker/model.pt": "810ee452d4c42dbe4696e8d989c80c97",
        pack + "checkpoints/thinker/persona_ja.txt": "98356daa0cf3843ad656ae818e2988cc",
        pack + "checkpoints/talker/model.safetensors": "9d2227d8d02f368c13ff7f715835d513",
        pack + "data/talker_ja.yaml": "cde6b590edaa3f24a51f34fa8ef9fe54",
        pack + "data/vp_codes_ja.npy": "f9e3d475d8250205599a375be0c68f62",
        pack + "data/vp_text_ja.npy": "44a2a76b89181a5e7b7b37ece7d23390",
        pack + "data/talker_canon_ja.json": "dc202a530a14e5e52cffb21677161cf6",  # its key is canon_md5
        "M7-D3/20261214T062358Z/pack.pt": "25e894a56a5f8e020c630a0e8dd7cc35",
    }


def test_a_file_of_the_profile_without_its_md5_is_an_error(tmp_path):
    (tmp_path / "p.yaml").write_text("thinker:\n  ckpt: /runs/a/model.pt\n  persona: /runs/a/p.txt\n  ckpt_md5: 0f\n")
    with pytest.raises(KeyError, match="persona_md5"):
        release.files(tmp_path / "p.yaml")


def write(folder, name, data):
    (folder / name).parent.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(data)
    return name, hashlib.md5(data).hexdigest()


def test_check_finds_the_missing_the_wrong_and_the_right_files(tmp_path):
    right, wrong = write(tmp_path, "a/x.pt", b"x"), write(tmp_path, "y.txt", b"y")
    (tmp_path / "y.txt").write_bytes(b"changed")
    found = release.check(tmp_path, [right, wrong, ("a/z.npy", "00")])
    assert found == {"missing": ["a/z.npy"], "wrong": ["y.txt"], "ok": ["a/x.pt"]}


def test_pull_downloads_only_what_is_missing_and_checks_it(tmp_path):
    there = write(tmp_path, "a/x.pt", b"x")
    hub = {"b/c/y.npy": b"y", "a/x.pt": b"x"}
    asked = []

    def download(name, path):
        asked.append((name, path.name))
        path.write_bytes(hub[name])

    files = [there, ("b/c/y.npy", hashlib.md5(b"y").hexdigest())]
    assert release.pull(tmp_path, files, download) == {"missing": [], "wrong": [], "ok": ["a/x.pt", "b/c/y.npy"]}
    assert asked == [("b/c/y.npy", "y.npy.part")] and (tmp_path / "b/c/y.npy").read_bytes() == b"y"
    assert release.pull(tmp_path, files, download) and len(asked) == 1  # all there: the hub is never asked


def test_pull_never_overwrites_a_file_with_another_md5(tmp_path):
    name, _ = write(tmp_path, "x.pt", b"mine")
    asked = []
    with pytest.raises(ValueError, match="not overwritten"):
        release.pull(tmp_path, [(name, "0f"), ("y.pt", "0f")], lambda *given: asked.append(given))
    assert asked == [] and (tmp_path / "x.pt").read_bytes() == b"mine"


def test_pull_fails_if_a_download_is_not_the_release(tmp_path):
    with pytest.raises(ValueError, match="after the download"):
        release.pull(tmp_path, [("x.pt", "0f")], lambda name, path: path.write_bytes(b"other"))


def test_the_card_is_the_model_card_behind_its_front_matter():
    import yaml

    text = release.card((ROOT / "MODEL_CARD.md").read_text(encoding="utf-8"))
    _, front, body = text.split("---\n", 2)
    meta = yaml.safe_load(front)
    assert meta["license"] == "apache-2.0" and meta["language"] == ["ja"]
    assert meta["base_model"] == ["Qwen/Qwen3-Omni-30B-A3B-Instruct", "llm-jp/llm-jp-moshi-v1"]
    assert body.lstrip().startswith("# ") and "J-CHAT" in body


def test_differ_compares_size_and_the_hash_that_the_hub_states(tmp_path):
    big, small = tmp_path / "m.pt", tmp_path / "p.txt"
    big.write_bytes(b"weights")
    small.write_bytes(b"persona")
    sha256 = hashlib.sha256(b"weights").hexdigest()
    git = hashlib.sha1(b"blob 7\0persona").hexdigest()  # `git hash-object`
    local = {"m.pt": big, "p.txt": small}
    assert release.differ(local, {"m.pt": (7, sha256, "lfs"), "p.txt": (7, None, git)}) == []
    bad = release.differ(local, {"m.pt": (7, "0f", "lfs"), "p.txt": (8, None, git)})
    assert [line.split(":")[0] for line in bad] == ["m.pt", "p.txt"]
    assert release.differ({"x": big}, {}) == [f"x: not in {release.REPO}"]


def question(path, seconds):
    pcm = np.zeros(round(seconds * replay.SAMPLE_RATE), np.float32)
    pcm[: replay.SAMPLE_RATE // 4] = 0.5  # a loud start, which the fake engine answers with its tone
    replay.write_wav(path, pcm)


def test_talk_answers_the_question_padded_with_silence_and_writes_the_answer(tmp_path):
    question(tmp_path / "q.wav", 0.24)
    found = paper.talk(FakeEngine(), tmp_path / "q.wav", tmp_path / "a.wav", 0.4, pace=False)
    answer = replay.read_wav(tmp_path / "a.wav")
    assert answer.size == 5 * 1920 and np.abs(answer[:1920]).max() > 0.1 and not answer[-1920:].any()
    assert found["text"] == "" and found["open_seconds"] >= 0 and set(found["step_ms"]) >= {"p99", "max"}


def test_talk_keeps_a_question_longer_than_the_seconds_whole(tmp_path):
    question(tmp_path / "q.wav", 0.4)
    paper.talk(FakeEngine(), tmp_path / "q.wav", tmp_path / "a.wav", 0.1, pace=False)
    with wave.open(str(tmp_path / "a.wav")) as f:
        assert f.getnframes() == 5 * 1920


def test_the_action_talk_builds_the_served_engine_with_its_head_and_paces_only_without_it(
    monkeypatch, capsys, tmp_path
):
    question(tmp_path / "q.wav", 0.16)
    built, paced = [], []
    monkeypatch.setattr(paper, "engine_of", lambda *given, **named: built.append((given, named)) or FakeEngine())
    monkeypatch.setattr(replay, "replay", lambda engine, pcm, pace: paced.append(pace) or ([], []))
    monkeypatch.setattr(replay, "stats", lambda outs, steps, text: {"text": "はい。", "step_ms": {}})
    for head in ("", "M7-D3/r"):
        args = {"question": str(tmp_path / "q.wav"), "answer": str(tmp_path / "a.wav"), "seconds": 1.0}
        paper.main("talk", args | {"head": head, "persona": "/configs/persona_ja.txt", "out": str(tmp_path)})
    assert built == [((str(tmp_path), True, h), {"persona": "/configs/persona_ja.txt"}) for h in ("", "M7-D3/r")]
    assert paced == [True, False]
    lines = capsys.readouterr().out.splitlines()
    assert [json.loads(line[len(paper.MARK) :])["text"] for line in lines] == ["はい。", "はい。"]


class Job:  # in the place of the cloud function of `talk`
    def with_options(self, timeout):
        self.timeout = timeout
        return self

    def remote(self, *given):
        self.given = given
        return {"answer": b"RIFF", "text": "はい。", "open_seconds": 150.4, "seconds": 360.0}


def test_the_command_talk_pads_the_question_by_20_s_and_writes_the_answer(monkeypatch, capsys, tmp_path):
    script = pytest.importorskip("release")  # scripts/release.py, which needs the extra `cloud`
    job = Job()
    monkeypatch.setattr(script, "talk_job", job)
    question(tmp_path / "q.wav", 2.0)
    script.talk.info.raw_f(wav=str(tmp_path / "q.wav"), out=str(tmp_path / "a.wav"), head=True, minutes=20)
    sent, seconds, head, deadline = job.given
    assert sent == (tmp_path / "q.wav").read_bytes() and seconds == 22.0 and head and job.timeout == 1500
    assert (tmp_path / "a.wav").read_bytes() == b"RIFF"
    # 360 s of an H200 billed as one with 8 cores and 128 GiB: $6.39 an hour
    assert capsys.readouterr().out == f"はい。\n{tmp_path / 'a.wav'}: opened in 150 s, 360 s, $0.64\n"


def test_the_command_talk_wants_mono_pcm16_at_24_khz_and_at_most_the_session_cap(tmp_path):
    script = pytest.importorskip("release")
    with wave.open(str(tmp_path / "s.wav"), "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(24_000), f.writeframes(b"\0" * 4)
    with pytest.raises(ValueError, match="mono PCM16"):
        script.talk.info.raw_f(wav=str(tmp_path / "s.wav"))
    question(tmp_path / "q.wav", 1.0)
    with pytest.raises(ValueError, match="at most 180 s"):
        script.talk.info.raw_f(wav=str(tmp_path / "q.wav"), seconds=200.0)


class Hub:  # in the place of huggingface_hub.HfApi
    def __init__(self):
        self.exists, self.calls, self.files = False, [], {}

    def repo_exists(self, repo):
        return self.exists

    def create_repo(self, repo, private, exist_ok):
        self.calls.append(("create", repo, private))
        self.exists = True

    def create_commit(self, repo, operations, commit_message):
        self.calls.append(("commit", sorted(one.path_in_repo for one in operations)))
        self.files |= {one.path_in_repo: Path(one.path_or_fileobj).read_bytes() for one in operations}

    def model_info(self, repo, files_metadata):
        def sibling(name, data):  # weights in LFS, text in git
            lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if name.endswith(".pt") else None
            git = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            return SimpleNamespace(rfilename=name, size=len(data), lfs=lfs, blob_id=git)

        return SimpleNamespace(sha="c0ffee", siblings=[sibling(name, data) for name, data in self.files.items()])

    def update_repo_settings(self, repo, private):
        self.calls.append(("private", private))


@pytest.fixture
def jobs(monkeypatch, tmp_path):
    """scripts/release.py with a volume of the runs in `tmp_path/runs` that holds a release of two files."""
    script = pytest.importorskip("release")
    runs = tmp_path / "runs"
    head = write(runs, "D3/r/pack.pt", b"head")
    _, md5 = write(runs, "C2/r/p.txt", b"persona")
    (tmp_path / "p.yaml").write_text(f"thinker:\n  persona: /runs/C2/r/p.txt\n  persona_md5: {md5}\n")
    (tmp_path / "card.md").write_text("# card\n")
    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(runs))
    monkeypatch.setattr(script.release, "HEAD", head)
    monkeypatch.setattr(script, "PROFILE", str(tmp_path / "p.yaml"))
    monkeypatch.setattr(script, "CARD", str(tmp_path / "card.md"))
    hub = Hub()
    fake = SimpleNamespace(
        HfApi=lambda: hub,
        CommitOperationAdd=lambda path, data: SimpleNamespace(path_in_repo=path, path_or_fileobj=data),
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    return script, hub, runs


def test_push_uploads_to_a_new_private_repository_and_checks_what_the_hub_states(jobs):
    script, hub, _ = jobs
    found = script.push_job.local(False)
    names = ["C2/r/p.txt", "D3/r/pack.pt", "README.md"]
    assert hub.calls == [("create", release.REPO, True), ("commit", names)]
    assert found == {"url": f"https://huggingface.co/{release.REPO}", "commit": "c0ffee", "public": False, "files": 3}
    assert hub.files["README.md"].decode() == release.FRONT + "# card\n"


def test_push_public_on_a_repository_that_exists_checks_it_and_only_then_switches_its_visibility(jobs):
    script, hub, _ = jobs
    script.push_job.local(False)
    script.push_job.local(True)
    assert hub.calls[2:] == [("private", False)]  # nothing uploaded again
    hub.files["D3/r/pack.pt"] = b"other"
    with pytest.raises(RuntimeError, match="D3/r/pack.pt"):
        script.push_job.local(True)
    assert hub.calls[3:] == []


def test_push_refuses_a_volume_that_is_not_the_release(jobs):
    script, hub, runs = jobs
    (runs / "C2/r/p.txt").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="not the release"):
        script.push_job.local(False)
    assert hub.calls == []


def test_pull_downloads_what_the_volume_lacks_and_commits_it(jobs, monkeypatch):
    script, _, runs = jobs
    (runs / "D3/r/pack.pt").unlink()
    asked, committed = [], []

    def download(repo, name, local_dir):
        asked.append((repo, name))
        write(Path(local_dir), name, b"head")
        return str(Path(local_dir, name))

    sys.modules["huggingface_hub"].hf_hub_download = download
    monkeypatch.setattr(script.runs, "commit", lambda: committed.append(True))
    assert script.pull_job.local()["ok"] == ["C2/r/p.txt", "D3/r/pack.pt"]
    assert asked == [(release.REPO, "D3/r/pack.pt")] and committed == [True]
