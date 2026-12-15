"""Tests of `saplex.release` and of the action `talk` of `saplex.cloud.paper`, which `scripts/release.py` runs."""

import hashlib
import json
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
    assert release.pull(tmp_path, files, download) == {"kept": ["a/x.pt"], "downloaded": ["b/c/y.npy"]}
    assert asked == [("b/c/y.npy", "y.npy.part")] and (tmp_path / "b/c/y.npy").read_bytes() == b"y"
    assert release.pull(tmp_path, files, download)["downloaded"] == [] and len(asked) == 1  # the hub is never asked


def test_pull_never_overwrites_a_file_with_another_md5(tmp_path):
    name, _ = write(tmp_path, "x.pt", b"mine")
    asked = []
    with pytest.raises(ValueError, match="not overwritten"):
        release.pull(tmp_path, [(name, "0f"), ("y.pt", "0f")], lambda *given: asked.append(given))
    assert asked == [] and (tmp_path / "x.pt").read_bytes() == b"mine"


def test_a_bad_download_leaves_nothing_and_the_next_pull_takes_a_good_one(tmp_path):
    files = [("a/x.pt", hashlib.md5(b"x").hexdigest())]
    with pytest.raises(ValueError, match="another MD5"):
        release.pull(tmp_path, files, lambda name, path: path.write_bytes(b"other"))
    assert list((tmp_path / "a").iterdir()) == []

    def cut(name, path):
        path.write_bytes(b"x"[:0])
        raise ConnectionError("cut")

    with pytest.raises(ConnectionError):
        release.pull(tmp_path, files, cut)
    assert list((tmp_path / "a").iterdir()) == []
    assert release.pull(tmp_path, files, lambda name, path: path.write_bytes(b"x"))["downloaded"] == ["a/x.pt"]
    assert [path.name for path in (tmp_path / "a").iterdir()] == ["x.pt"]


def test_the_card_is_the_model_card_behind_its_front_matter():
    import yaml

    text = release.FRONT + (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")
    _, front, body = text.split("---\n", 2)
    meta = yaml.safe_load(front)
    assert meta["license"] == "apache-2.0" and meta["language"] == ["ja"]
    assert meta["base_model"] == ["Qwen/Qwen3-Omni-30B-A3B-Instruct", "llm-jp/llm-jp-moshi-v1"]
    assert body.lstrip().startswith("# ") and "J-CHAT" in body


def test_differ_compares_size_and_hash_and_names_files_of_the_hub_outside_the_release(tmp_path):
    big, small = tmp_path / "m.pt", tmp_path / "p.txt"
    big.write_bytes(b"weights")
    small.write_bytes(b"persona")
    sha256 = hashlib.sha256(b"weights").hexdigest()
    git = hashlib.sha1(b"blob 7\0persona").hexdigest()  # `git hash-object`
    local = {"m.pt": big, "p.txt": small}
    hub = {"m.pt": (7, sha256, "lfs"), "p.txt": (7, None, git), ".gitattributes": (1, None, "0f")}
    assert release.differ(local, hub) == []
    bad = release.differ(local, {"m.pt": (7, "0f", "lfs"), "p.txt": (8, None, git)})
    assert [line.split(":")[0] for line in bad] == ["m.pt", "p.txt"]
    assert release.differ({"x": big}, {}) == [f"x: not in {release.REPO}"]
    assert release.differ(local, hub | {"old.pt": (1, "0f", "lfs")}) == [
        f"old.pt: in {release.REPO}, not in the release"
    ]


def test_the_bases_are_the_models_that_the_engine_reads():
    from saplex.cloud import volume
    from saplex.datagen import encode
    from saplex.serve.engines import paper_ja

    assert release.BASES == (paper_ja.QWEN[0], paper_ja.MOSHI, encode.REPO)
    assert set(release.BASES) <= set(volume.MODELS) and encode.FILE in volume.ONLY[encode.REPO]


def test_a_conversation_is_the_question_and_20_s_within_the_session_cap(tmp_path):
    import yaml

    session = yaml.safe_load(LIVE.read_text(encoding="utf-8"))["session"]
    assert release.CAP_S == session["cap_frames"] * 0.08
    question(tmp_path / "q.wav", 2.0)
    assert release.conversation(tmp_path / "q.wav") == 22.0
    assert release.conversation(tmp_path / "q.wav", 1.0) == 2.0 and release.conversation(tmp_path / "q.wav", 30) == 30
    question(tmp_path / "long.wav", 170.0)
    assert release.conversation(tmp_path / "long.wav") == release.CAP_S
    with pytest.raises(ValueError, match="at most 180 s"):
        release.conversation(tmp_path / "q.wav", 200.0)
    with wave.open(str(tmp_path / "s.wav"), "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(24_000), f.writeframes(b"\0" * 4)
    with pytest.raises(ValueError, match="mono PCM16"):
        release.conversation(tmp_path / "s.wav")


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


def test_the_command_talk_sends_the_question_and_writes_the_answer(monkeypatch, capsys, tmp_path):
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


class Api:  # in the place of huggingface_hub.HfApi, over the files of `hub`
    def __init__(self, hub):
        self.hub = hub

    def repo_exists(self, repo):
        return self.hub.exists

    def create_repo(self, repo, private):
        self.hub.calls.append(("create", repo, private))
        self.hub.exists, self.hub.private = True, private

    def create_commit(self, repo, operations, commit_message):
        self.hub.calls.append(("commit", sorted(one.path_in_repo for one in operations)))
        self.hub.files |= {one.path_in_repo: Path(one.path_or_fileobj).read_bytes() for one in operations}

    def model_info(self, repo, files_metadata):
        def sibling(name, data):  # weights in LFS, text in git
            lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if name.endswith(".pt") else None
            git = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            return SimpleNamespace(rfilename=name, size=len(data), lfs=lfs, blob_id=git)

        siblings = [sibling(name, data) for name, data in self.hub.files.items()]
        return SimpleNamespace(sha="c0ffee", private=self.hub.private, siblings=siblings)

    def update_repo_settings(self, repo, private):
        self.hub.calls.append(("private", private))
        self.hub.private = private


class Hub:  # in the place of the module huggingface_hub
    def __init__(self):
        self.exists, self.private, self.calls, self.files, self.served = False, True, [], {}, {}

    def HfApi(self):  # noqa: N802, the name of the client
        return Api(self)

    def CommitOperationAdd(self, path, data):  # noqa: N802
        return SimpleNamespace(path_in_repo=path, path_or_fileobj=data)

    def hf_hub_download(self, repo, name, local_dir):
        self.calls.append(("download", name))
        Path(local_dir, name).parent.mkdir(parents=True, exist_ok=True)
        Path(local_dir, name).write_bytes(self.served.get(name, self.files[name]))
        return str(Path(local_dir, name))


@pytest.fixture
def volume_of_runs(tmp_path):
    """A volume of the runs that holds a release of two files, and that release."""
    runs = tmp_path / "runs"
    return runs, [write(runs, "C2/r/p.txt", b"persona"), write(runs, "D3/r/pack.pt", b"head")]


NAMES = ["C2/r/p.txt", "D3/r/pack.pt", "README.md"]


def test_push_uploads_to_a_new_private_repository_and_checks_what_the_hub_states(volume_of_runs):
    hub = Hub()
    found = release.push(*volume_of_runs, "# card\n", False, hub)
    assert hub.calls == [("create", release.REPO, True), ("commit", NAMES)] and hub.private
    assert found == {"url": f"https://huggingface.co/{release.REPO}", "commit": "c0ffee", "public": False}
    assert hub.files["README.md"].decode() == release.FRONT + "# card\n"


def test_push_public_downloads_everything_again_and_only_then_makes_it_public(volume_of_runs):
    hub = Hub()
    release.push(*volume_of_runs, "# card\n", False, hub)
    assert release.push(*volume_of_runs, "# card\n", True, hub)["public"]
    assert hub.calls[2:] == [*(("download", name) for name in NAMES), ("private", False)]  # nothing uploaded again


def test_push_public_on_a_new_repository_whose_check_fails_leaves_it_private(volume_of_runs):
    hub = Hub()
    hub.served = {"D3/r/pack.pt": b"other"}  # the hub serves other bytes than it states
    with pytest.raises(ValueError, match="another MD5"):
        release.push(*volume_of_runs, "# card\n", True, hub)
    assert hub.private and ("private", False) not in hub.calls


def test_push_never_writes_a_public_repository_and_refuses_one_that_differs(volume_of_runs):
    hub = Hub()
    release.push(*volume_of_runs, "# card\n", True, hub)
    calls = len(hub.calls)
    assert release.push(*volume_of_runs, "# card\n", False, hub)["public"] and len(hub.calls) == calls
    hub.files["old.pt"] = b"stale"
    with pytest.raises(ValueError, match="old.pt: in .*\n.* is public and never written"):
        release.push(*volume_of_runs, "# card\n", False, hub)
    assert len(hub.calls) == calls


def test_push_refuses_a_volume_that_is_not_the_release(volume_of_runs):
    runs, files = volume_of_runs
    (runs / "C2/r/p.txt").write_bytes(b"changed")
    hub = Hub()
    with pytest.raises(ValueError, match="not the release"):
        release.push(runs, files, "# card\n", False, hub)
    assert hub.calls == []


def test_the_downloader_of_pull_takes_a_file_of_the_repository(tmp_path):
    hub = Hub()
    hub.files = {"D3/r/pack.pt": b"head"}
    release.fetcher(hub)("D3/r/pack.pt", tmp_path / "pack.part")
    assert (tmp_path / "pack.part").read_bytes() == b"head" and hub.calls == [("download", "D3/r/pack.pt")]
