"""Tests of `saplex.eval.run`: the trace of a conversation, the items of a set, and what `main` writes."""

import io
import json
import types

import numpy as np
import pytest

from saplex.cloud import japanese, volume
from saplex.datagen import shards
from saplex.eval import run, tasks
from saplex.serve.engines.base import StepOut
from saplex.stream import Spec

FRAME = tasks.FRAME
SPEC = Spec.from_first_id()


class Engine:
    """Answers `wait` frames into the silence behind what it heard, for `frames` frames, a token every frame."""

    name, frame_samples = "scripted", FRAME

    def __init__(self, wait=3, frames=20):
        self.wait, self.frames, self.calls = wait, frames, []

    def open(self):
        self.calls.append("open")

    def start(self, seed):
        self.calls.append(("start", seed))
        self.quiet = self.left = 0
        self.heard = False

    def step(self, pcm):
        heard = bool(np.abs(pcm).max() > 0.1)
        self.heard, self.quiet = self.heard or heard, 0 if heard else self.quiet + 1
        if self.heard and self.quiet == self.wait:
            self.left, self.heard = self.frames, False
        speaks, self.left = self.left > 0, max(0, self.left - 1)
        level = 0.5 if speaks else 0.01  # the noise of a codec is not speech
        return StepOut(np.full(FRAME, level, np.float32), 7 if speaks else None, "content" if speaks else "none")

    def token_text(self, token):
        return "あ"

    def close(self):
        self.calls.append("close")


def item(spoken=(5, 20), frames=60, pause=None, name="s-1"):
    pcm = np.zeros(frames * FRAME + 100, np.float32)  # a part of a frame at the end is left out
    pcm[spoken[0] * FRAME : (spoken[1] + 1) * FRAME] = 0.5
    kept = {"id": name, "voice": "u180", "start": spoken[0], "end": spoken[1], "pause": pause, "reference": "はい。"}
    return kept | {"pcm": pcm}


def test_a_trace_keeps_the_item_and_what_the_agent_did_at_every_frame():
    engine = Engine()
    found = run.trace(engine, item())
    assert engine.calls == [("start", run.SEED)]
    assert found == {
        "id": "s-1",
        "voice": "u180",
        "start": 5,
        "end": 20,
        "pause": None,
        "reference": "はい。",
        "loud": [0] * 23 + [1] * 20 + [0] * 17,
        "text": "あ" * 20,
    }


def test_a_trace_keeps_the_log_of_frames_of_an_engine_that_keeps_one():
    class Watched:  # the engine of this module, with a log of its frames
        name, frame_samples = "watched", FRAME

        def __init__(self):
            self.inner, self.frames = Engine(), []

        def start(self, seed):
            self.inner.start(seed)
            self.frames = []

        def step(self, pcm):
            self.frames.append(["none", None, True, 0.0, -1.0, 2.0, 9, 0.0, 0])
            return self.inner.step(pcm)

        def token_text(self, token):
            return "あ"

    plain = run.trace(Engine(), item())
    found = run.trace(Watched(), item())
    assert found.pop("frames") == [["none", None, True, 0.0, -1.0, 2.0, 9, 0.0, 0]] * 60 and found == plain


def test_the_items_of_a_set_are_its_records_of_dev_with_one_turn(tmp_path, monkeypatch):
    soundfile = pytest.importorskip("soundfile")

    def record(name, split, turns=1, rate=24000, pause=()):
        audio = io.BytesIO()
        both = np.stack([np.linspace(-0.5, 0.5, 30 * FRAME), np.zeros(30 * FRAME)], axis=1)
        soundfile.write(audio, both, rate, format="FLAC", subtype="PCM_16")
        events = [{"type": "user_turn", "start_f": 2, "end_f": 9, "kind": "question", "pause": [*pause]}]
        fed = [SPEC.ss, *[SPEC.pad] * 10, *[SPEC.se, SPEC.epad, 5, 6, SPEC.ss] * turns]
        meta = types.SimpleNamespace(id=name, split=split, events=events, user_voice="u18" + name[0])
        return {"meta": meta, "audio": audio.getvalue(), "fed": np.array(fed)}

    stored = {
        "a/shards/0.tar": [record("a-0", "dev"), record("a-1", "train"), record("a-2", "dev", turns=2)],
        "b/shards/0.tar": [record("b-0", "dev"), record("b-1", "dev"), record("b-3", "dev", pause=[[4, 7]])],
    }
    for name in stored:
        (tmp_path / name).parent.mkdir(parents=True)
        (tmp_path / name).touch()
    monkeypatch.setattr(volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(shards, "read_shard", lambda path: iter(stored[str(path.relative_to(tmp_path))]))
    monkeypatch.setattr(japanese, "vocabulary", lambda: {5: "は".encode(), 6: "い".encode()})
    items = run.dev_items(["a", "b"], 10, 0)  # not b-3: its user's turn has a pause of its own, which no item has
    assert [one["id"] for one in items] == ["a-0", "b-0", "b-1"] and items[0]["reference"] == "はい"
    assert (items[0]["start"], items[0]["end"], items[0]["pause"]) == (2, 9, None)
    assert items[0]["pcm"].dtype == np.float32 and items[0]["pcm"].size == 80 * FRAME  # the user's channel
    assert items[0]["pcm"][0] == pytest.approx(-0.5, abs=1e-3)
    assert [one["id"] for one in run.dev_items(["a", "b"], 2, 0)] == ["a-0", "b-0"]
    both = run.dev_items(["a", "b"], 1, 3)  # one as it is, then all three with a pause of a length of E1
    assert [(one["id"], one["pause"] is None) for one in both] == [
        ("a-0", True),
        *[(n, False) for n in ("a-0", "b-0", "b-1")],
    ]
    lengths = [one["pause"][1] - one["pause"][0] for one in both[1:]]
    assert all(10 <= length <= 25 for length in lengths) and len(set(lengths)) > 1
    assert [one["end"] for one in both[1:]] == [9 + length for length in lengths]
    assert [one["pause"] for one in run.dev_items(["a", "b"], 0, 3)] == [one["pause"] for one in both[1:]]
    stored["b/shards/0.tar"].append(record("b-2", "dev", rate=16000))
    with pytest.raises(ValueError, match="b-2: the audio has 16000 Hz"):
        run.dev_items(["a", "b"], 10, 0)


def test_main_writes_the_traces_and_the_scores_of_e1_and_e3(tmp_path, monkeypatch):
    items = [item(), item(spoken=(5, 40), pause=[10, 22], name="s-2")]
    items[1]["pcm"][10 * FRAME : 22 * FRAME] = 0.0
    monkeypatch.setattr(run, "dev_items", lambda *asked: items if asked == (["a"], 1, 1) else None)
    engine = Engine()
    result = run.main(engine, ["a"], 1, 1, tmp_path / "out")
    assert engine.calls == ["open", ("start", 0), ("start", 0), "close"]
    # The engine answers 3 frames into every silence: in time behind both turns, and in the pause.
    delays = {"p50": pytest.approx(0.16), "p90": pytest.approx(0.16)}
    assert result == {
        "engine": "scripted",
        "E1": {"items": 1, "takeovers": 1, "tor": 1.0, "never": 0},
        "E3": {"items": 2, "takeovers": 2, "tor": 1.0, "early": 1, "delay_s": delays, "in_time": 2},
    }
    assert json.loads((tmp_path / "out" / "result.json").read_text(encoding="utf-8")) == result
    traces = json.loads((tmp_path / "out" / "traces.json").read_text(encoding="utf-8"))
    assert [one["id"] for one in traces] == ["s-1", "s-2"] and "pcm" not in traces[0]
    assert traces[1]["loud"][12:32] == [1] * 20 and traces[1]["pause"] == [10, 22]


def test_the_conversations_of_e11_are_the_clean_questions_of_one_voice_cut_to_where_they_sound(tmp_path, monkeypatch):
    soundfile = pytest.importorskip("soundfile")
    stored = {"a/shards/0.tar": [], "b/shards/0.tar": []}
    asked = [("a", number, "dev", "u180") for number in (471, 472, 473, 474)]
    asked += [
        ("b", 478, "dev", "u180"),
        ("b", 475, "train", "u001"),
        ("b", 476, "dev", "u181"),
        ("b", 477, "dev", "u181"),
    ]
    for folder, number, split, voice in asked:
        fed = [SPEC.ss, SPEC.pad, SPEC.se, SPEC.epad, 5, SPEC.ss] + [SPEC.se, 5, SPEC.ss] * (number == 474)
        meta = types.SimpleNamespace(id=f"d3b-{number:06d}", split=split, user_voice=voice)
        stored[f"{folder}/shards/0.tar"].append({"meta": meta, "fed": np.array(fed)})
        clip = np.zeros(4800, np.float32)
        clip[1000:3000] = 0.01 * (number - 470)
        file = tmp_path / folder / "line" / voice / f"{number:04d}-00.wav"
        file.parent.mkdir(parents=True, exist_ok=True)
        soundfile.write(file, clip, 16000 if number == 477 else 24000, subtype="FLOAT")
    (tmp_path / "a" / "line" / "u180" / "0472-00.wav").unlink()  # a record whose clip is of another run is left out
    for name in stored:
        (tmp_path / name).parent.mkdir()
        (tmp_path / name).touch()
    monkeypatch.setattr(volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(shards, "read_shard", lambda path: iter(stored[str(path.relative_to(tmp_path))]))
    # Three of u180 (474 has two turns of each side); u181 has two, and no voice of `train` is asked.
    (made,) = run.chain_items(["a", "b"], 5, 3)
    assert made["ids"] == ["d3b-000471", "d3b-000473", "d3b-000478"]
    assert [clip.size for clip in made["clips"]] == [2000] * 3 and made["clips"][2][0] == pytest.approx(0.08)
    with pytest.raises(ValueError, match="d3b-000477: the clip has 16000 Hz"):
        run.chain_items(["b"], 5, 2)


def test_main_runs_the_conversations_of_e11_once_for_every_way_in_one_open_engine(tmp_path, monkeypatch):
    spoken = np.full(10 * FRAME, 0.5, np.float32)
    items = [{"ids": ["s-1", "s-2"], "clips": [spoken, spoken]}]
    monkeypatch.setattr(run, "chain_items", lambda *asked: items if asked == (["a"], 1, 2) else None)
    engine = Engine()
    result = run.main(engine, ["a"], 0, 0, tmp_path / "out", chains=[1, 2, [{}, {"gap": 0.8}]])
    assert engine.calls == ["open", ("start", 0), ("start", 0), "close"]  # an engine that is served is not tuned
    turn = {"asked": 1, "answered": 1, "rate": 1.0, "early": 0}
    turn |= {"delay_s": {"p50": pytest.approx(0.16), "p90": pytest.approx(0.16)}}
    closed, fixed = result["E11"]
    assert closed == {"how": {}, "conversations": 1, "all_answered": 1, "turns": [turn, turn]}
    assert fixed["how"] == {"gap": 0.8} and fixed["conversations"] == 1
    first, second = json.loads((tmp_path / "out" / "traces.json").read_text(encoding="utf-8"))
    # The second question starts 1.5 s behind the last sound of the first answer, or 10 frames behind the question.
    assert first["ids"] == ["s-1", "s-2"] and first["turns"] == [[13, 22], [64, 73]] and first["how"] == {}
    assert first["said"] == ["", "あ" * 20, "あ" * 20] and second["turns"] == [[13, 22], [33, 42]]

    tuned = Engine()
    tuned.tune = lambda **how: tuned.calls.append(("tune", how))
    how = [{"floor": False, "gap": 6, "lead": 8}, {"data": "/data/spoken", "gain": -6.0}, {"se_bias": 2.0, "count": 0}]
    other = [{"ids": ["a.mp3"], "clips": [np.full(4 * FRAME, 0.25, np.float32)]}]
    monkeypatch.setattr(run, "heard_items", lambda *asked: other if asked == ("/data/spoken", 1, 2) else None)
    run.main(tuned, ["a"], 0, 0, tmp_path / "out", chains=[1, 2, how])
    first, second = json.loads((tmp_path / "out" / "traces.json").read_text(encoding="utf-8"))  # none of the third
    assert first["turns"] == [[100, 109], [185, 194]] and first["how"] == how[0] and first["peaks"] == [-6.0, -6.0]
    # Other voices, 6 dB quieter: the engine of the test hears 0.125, which is speech to it.
    assert second["ids"] == ["a.mp3"] and second["turns"] == [[13, 16]] and second["peaks"] == [-18.0]
    assert [call for call in tuned.calls if call[0] == "tune"] == [
        ("tune", {"floor": False}),
        ("tune", {}),  # back to what is served
        ("tune", {"se_bias": 2.0}),
    ]


def test_other_voices_are_the_audio_files_of_a_folder_read_by_ffmpeg_and_cut_to_where_they_sound(tmp_path, monkeypatch):
    for name in ("b.mp3", "a.wav", "c.wav", "notes.txt", "d.wav", "e.wav"):
        (tmp_path / name).touch()
    read = []

    def ffmpeg(command, check, capture_output):
        read.append(command)
        clip = np.zeros(4800, np.float32)
        clip[1000:3000] = 0.1 * len(read)
        return types.SimpleNamespace(stdout=clip.tobytes())

    monkeypatch.setattr("subprocess.run", ffmpeg)
    first, second = run.heard_items(tmp_path, 2, 2)  # two conversations of two: the fifth file is not read
    assert first["ids"] == ["a.wav", "b.mp3"] and second["ids"] == ["c.wav", "d.wav"] and len(read) == 4
    assert read[1] == ["ffmpeg", "-v", "error", "-i", str(tmp_path / "b.mp3"), "-f", "f32le", "-ac", "1"] + [
        "-ar",
        "24000",
        "-",
    ]
    assert [clip.size for clip in first["clips"]] == [2000, 2000] and second["clips"][1][0] == pytest.approx(0.4)


def test_the_judge_is_asked_blind_and_its_replies_become_the_scores_of_e7():
    traces = [
        {"id": "s-1", "reference": "三です。", "text": "三です。"},
        {"id": "s-2", "reference": "東京です。", "text": ""},  # the engine said nothing
        {"id": "s-3", "reference": "いいえ。", "text": "はい。"},
    ]
    own = {"s-1": "三つです。", "s-2": "東京です。", "s-3": "いいえ、違います。", "s-9": "another set"}
    asked = []

    def ask(questions):
        asked.extend(questions)
        return [" Yes." if "はい。" not in question else "No" for question in questions]

    found = run.judged(traces, own, ask)
    assert len(asked) == 5 and all(question.startswith("Do these two replies") for question in asked)
    assert found["E7"] == {"A": [3, 3], "B": [1, 3]}
    assert sorted(found["rows"]) == [
        ["s-1", "A", True],
        ["s-1", "B", True],
        ["s-2", "A", True],
        ["s-3", "A", True],
        ["s-3", "B", False],
    ]
