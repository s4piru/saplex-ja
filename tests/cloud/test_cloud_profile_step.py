"""Tests of `saplex.cloud.profile_step` with stand-ins for the engine, the GPU and `nvidia-smi`. CPU only."""

import gc
import json
import sys
import time
import types
from contextlib import contextmanager

import numpy as np
import pytest

from saplex.cloud import profile_step
from saplex.serve.engines import paper_ja
from saplex.serve.engines.base import StepOut

FRAME = profile_step.FRAME


def test_the_questions_of_a_conversation_come_at_fixed_times_over_silence():
    clips = [np.full(100, 0.5, np.float32), np.full(48000, 0.25, np.float32), np.ones(10, np.float32)]
    pcm = profile_step.timeline(clips, 15.0)
    assert pcm.dtype == np.float32 and pcm.size == 15 * 24000
    assert np.flatnonzero(pcm)[[0, 99]].tolist() == [48000, 48099] and set(pcm[48000:48100]) == {0.5}
    assert not pcm[48100 : 14 * 24000].any() and set(pcm[14 * 24000 :]) == {
        0.25
    }  # cut at the end; the third is left out


def test_spread_has_the_quantiles_the_mean_and_the_largest():
    assert profile_step.spread(range(1, 102)) == {"p50": 51.0, "p90": 91.0, "p99": 100.0, "mean": 51.0, "max": 101.0}


def test_differences_name_the_conversation_the_field_and_the_first_frame():
    one = {field: [1, 2, 3] for field in profile_step.FIELDS} | {"words": "はい", "pcm": "0f"}
    other = one | {"fed": [1, 2, 4], "sampled": [1, 2], "pcm": "1f"}
    assert profile_step.differences([one, one], [one, one]) == []
    assert profile_step.differences([one, one], [one, other]) == [
        {"conversation": 1, "field": "fed", "frame": 2},
        {"conversation": 1, "field": "sampled", "frame": None},
        {"conversation": 1, "field": "pcm", "frame": None},
    ]
    assert profile_step.differences([one, one], [other]) == [  # a paced mode holds the first conversations alone
        {"conversation": 0, "field": field, "frame": frame}
        for field, frame in (("fed", 2), ("sampled", None), ("pcm", None))
    ]


def test_timed_calls_add_their_seconds_and_are_taken_away_again(monkeypatch):
    clock = iter(range(100))
    monkeypatch.setattr(profile_step.time, "perf_counter", lambda: next(clock))
    waited = []

    class Part:
        kept = "of the call"

        def step(self, value):
            return value + 1

    part, module = Part(), types.SimpleNamespace(apply=lambda value: 2 * value)
    theirs = module.apply
    found = [(part, "step", "thinker"), (module, "apply", "thinker.machine")]
    with profile_step.timed(found, lambda: waited.append(1)) as spent:
        assert part.step(1) == 2 and module.apply(2) == 4 and part.step(5) == 6
        assert spent == {"thinker": 2, "thinker.machine": 1} and len(waited) == 6  # before and behind each call
        assert "step" in vars(part) and module.apply is not theirs
    assert "step" not in vars(part) and module.apply is theirs  # a method of the class, a value of the module
    with profile_step.timed(found) as spent:
        with pytest.raises(TypeError):
            part.step()  # the seconds of a call that fails count too
        assert spent == {"thinker": 1}
    part.step = types.SimpleNamespace(kept="of the call", __call__=None)
    assert profile_step.Timed(part.step, "x", {}).kept == "of the call"  # what else the call has is reached


class Session:
    def __init__(self, seed):
        self.seed, self.frames = seed, 0
        self.rec = types.SimpleNamespace(fed=[], kinds=[], sampled=[], user_codes=[], agent_codes={}, agent_pcm={})
        self.rec.tick_ms, self.rec.comp_ms = [], {part: [] for part in ("encode", "thinker", "talker", "decode")}


class Engine:
    """In the place of the paper engine: token 7 at every third frame, a sound of the seed and of the parts."""

    frame_samples = FRAME

    hearing = None  # the audio adapter

    def __init__(self):
        frontend = types.SimpleNamespace(mimi_cuda_graph=False)
        self._engine = types.SimpleNamespace(prof=types.SimpleNamespace(frontend=frontend))
        self._engine.encoder, self._engine.decoder = types.SimpleNamespace(), types.SimpleNamespace()
        self.calls, self.ours, self.deltas, self.collecting = [], paper_ja.PARTS, None, []

    def tune(self, ours):
        self.ours = ours
        self.calls.append(("tune", ours))

    def _swap(self, deltas):
        time.sleep(0.002)
        self.deltas = deltas

    def start(self, seed, deltas=None):
        self.calls.append(("start", seed, deltas))
        if deltas != self.deltas:
            self._swap(deltas)
        self._session = Session(seed)
        gc.disable()

    def step(self, pcm):
        session, rec = self._session, self._session.rec
        if not session.frames:
            self.collecting.append(gc.isenabled())
        content = session.frames % 3 == 2
        rec.fed.append(7 if content else 20 + (self.deltas is not None))
        rec.kinds.append("content" if content else "pad")
        rec.sampled.append(rec.fed[-1])
        rec.user_codes.append([int(1000 * abs(pcm).max())] * 8)
        rec.agent_codes[session.frames - 1] = [session.seed] * 8
        rec.agent_pcm[session.frames - 1] = np.full(FRAME, session.seed + len(self.ours), np.int16)
        rec.tick_ms.append(50.0)
        for part, ms in zip(rec.comp_ms, (10.0, 20.0, 15.0, 5.0), strict=True):
            rec.comp_ms[part].append(ms)
        session.frames += 1
        return StepOut(pcm=np.zeros(FRAME, np.float32), token=7 if content else None, kind=rec.kinds[-1])

    def token_text(self, token):
        return "あ"

    def report(self):
        self.calls.append(("report", self._session.frames))

    def end(self):
        self.calls.append(("end", self._session.frames))

    def close(self):
        self.calls.append("close")


@contextmanager
def readings():  # in the place of `watching`
    rows = []
    yield rows
    rows += [80, 90]


def test_a_conversation_leaves_its_outputs_and_the_times_of_its_steps():
    engine, pcm = Engine(), np.concatenate([np.zeros(3 * FRAME, np.float32), np.full(2 * FRAME + 5, 0.5, np.float32)])
    waited = []
    left, times, noted = profile_step.converse(engine, pcm, 4, {"collect": True}, waited.append)
    assert engine.calls == [("start", 4, None), ("report", 5)] and engine.collecting == [True] and noted is None
    assert left["fed"] == [20, 20, 7, 20, 20] and left["kinds"][2] == "content" and left["words"] == "あ"
    assert left["user_codes"] == [[0] * 8] * 3 + [[500] * 8] * 2 and left["agent_codes"] == [[4] * 8] * 5
    assert len(left["pcm"]) == 64 and set(left) == set(profile_step.FIELDS)
    assert list(times) == list(profile_step.TIMES) and times["tick"] == [50.0] * 5 and times["decode"] == [5.0] * 5
    assert len(times["step"]) == 5 and all(ms >= 0 for ms in times["step"])
    assert np.allclose(np.diff(waited), 0.08) and len(waited) == 5  # frame k is due k frame times after the first
    profile_step.converse(engine, pcm, 4, {"collect": False})
    profile_step.converse(engine, pcm, 4, {})  # as the engine leaves it
    assert engine.collecting == [True, False, False] and gc.isenabled()  # and it runs again behind a conversation


@pytest.fixture
def gpu(monkeypatch):
    """A torch that has nothing but the wait for the GPU, which the list gets."""
    waited = []
    cuda = types.SimpleNamespace(synchronize=lambda: waited.append(time.perf_counter()))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    return waited


def test_measure_holds_the_conversations_of_a_mode_and_spreads_their_times(monkeypatch, gpu):
    monkeypatch.setattr(profile_step, "watching", readings)
    monkeypatch.setattr(profile_step, "parts", lambda engine: [(engine, "token_text", "words")])
    engine, heard = Engine(), [np.zeros(6 * FRAME, np.float32)] * 3
    left, numbers, steps = profile_step.measure(engine, heard, {"paced": 2}, "unpaced", None)
    assert [call[:2] for call in engine.calls[::2]] == [("start", 1), ("start", 2), ("start", 3)] and len(left) == 3
    assert numbers["tick"] == {"p50": 50.0, "p90": 50.0, "p99": 50.0, "mean": 50.0, "max": 50.0}
    assert numbers["busy"] == 85.0 and set(numbers) == {*profile_step.TIMES, "busy"}
    assert [len(one) for one in steps["step"]] == [6, 6, 6] and list(steps) == list(profile_step.TIMES)
    assert len(profile_step.measure(engine, heard, {"paced": 2}, "sleep", lambda due: None)[0]) == 2
    left, numbers, _ = profile_step.measure(engine, heard, {}, "host", None)
    assert len(left) == 1 and list(numbers["parts"]) == ["words"] and numbers["parts"]["words"] >= 0  # 2 of 6 frames
    assert not gpu and profile_step.measure(engine, heard, {}, "sync", None)[1]["parts"]["words"] >= 0
    assert len(gpu) == 4  # before and behind each of the two calls

    @contextmanager
    def counted():
        sites = profile_step.Counter()
        yield sites
        sites.update({"session.py:167": 500, "codec.py:128": 250})

    monkeypatch.setattr(profile_step, "counted", counted)
    heard = [np.zeros(300 * FRAME, np.float32)]
    left, numbers, _ = profile_step.measure(engine, heard, {}, "count", None)
    assert len(left[0]["fed"]) == 250 and numbers["syncs"] == {"session.py:167": 2.0, "codec.py:128": 1.0}


def test_a_variant_is_prepared_by_its_switches_and_a_dry_conversation():
    engine = Engine()
    profile_step.prepare(engine, {"name": "theirs", "mimi": True, "ours": []})
    core = engine._engine
    assert (core.encoder.graphed, core.decoder.graphed) == (True, True)
    assert engine.calls == [("tune", ()), ("start", 0, None), ("report", paper_ja.DRY)]
    profile_step.prepare(engine, {"name": "ours"})  # Mimi as the profile says, every part ours
    assert (core.encoder.graphed, core.decoder.graphed) == (False, False) and engine.calls[3] == (
        "tune",
        paper_ja.PARTS,
    )


def test_swaps_time_every_start_and_compare_the_tokens(gpu):
    engine = Engine()
    found = profile_step.swaps(engine, np.zeros(profile_step.SWAPPED * FRAME, np.float32))
    assert found["order"] == ["profile", "profile", "bare", "profile", "bare", "profile"]
    assert len(found["start_s"]) == 6 and found["same"] is True and found["other"] is True
    assert [seconds > 0 for seconds in found["swap_s"]] == [False, False, True, True, True, True]  # 0: no swap
    assert "_swap" not in vars(engine)
    starts = [call for call in engine.calls if call[0] == "start"]
    assert starts == [("start", 1, deltas) for deltas in (None, None, "bare", None, "bare", None)]
    assert engine.calls[1] == ("end", profile_step.SWAPPED)
    profile_step.swaps(engine, np.zeros(7 * FRAME, np.float32))  # a shorter conversation, whole
    assert engine.calls[-1] == ("end", 7)


def test_main_holds_the_conversations_of_every_variant_and_writes_what_they_left(tmp_path, monkeypatch, gpu):
    made = []

    def served(profile):
        made.append(Engine())
        made[-1].open = lambda: made[-1].calls.append(("open", profile))
        return made[-1]

    clips = [np.full(100, 0.5, np.float32)] * 5
    monkeypatch.setitem(sys.modules, "replay", types.SimpleNamespace(LIVE="profile_ja_live.yaml"))
    monkeypatch.setattr(paper_ja, "served", served)
    monkeypatch.setattr("saplex.eval.run.heard_items", lambda folder, count, turns: [{"clips": clips}] * count)
    monkeypatch.setattr(profile_step, "watching", readings)
    monkeypatch.setattr(profile_step, "waits", lambda engine: {"sleep": lambda due: None})
    variants = [{"name": "theirs", "ours": [], "paced": 1}, {"name": "ours", "modes": ["unpaced"]}]
    profile_step.main(tmp_path, variants, "/runs/M6-06/inputs/ojt", 2, 3.0, True)
    (engine,) = made
    assert engine.calls[0] == ("open", "profile_ja_live.yaml") and engine.calls[-1] == "close"
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result["frames"] == 37 and [row["name"] for row in result["variants"]] == ["theirs", "ours"]
    assert "equal" not in result and "long" not in result  # of the streaming ear alone
    theirs, ours = (row["modes"] for row in result["variants"])
    assert list(theirs) == ["unpaced", "sleep"] and theirs["unpaced"]["differs"] == theirs["sleep"]["differs"] == []
    # The stand-in sounds otherwise with other parts: the sound of both conversations differs, and nothing else.
    assert ours["unpaced"]["differs"] == [{"conversation": k, "field": "pcm", "frame": None} for k in (0, 1)]
    assert result["swaps"]["same"] is True and result["open_s"] >= 0
    outputs = json.loads((tmp_path / "outputs.json").read_text(encoding="utf-8"))
    assert len(outputs) == 2 and len(outputs[0]["fed"]) == 37  # of the first mode of the first variant
    steps = json.loads((tmp_path / "steps.json").read_text(encoding="utf-8"))
    assert list(steps) == ["theirs/unpaced", "theirs/sleep", "ours/unpaced"] and len(steps["theirs/sleep"]["tick"]) == 1
    # A run that ended early goes on in its folder: what it measured is kept, the rest is measured.
    del result["variants"][1], result["swaps"]
    result["variants"][0]["modes"].pop("sleep")
    result["variants"][0]["modes"]["unpaced"]["step"] = "kept"
    (tmp_path / "result.json").write_text(json.dumps(result), encoding="utf-8")
    profile_step.main(tmp_path, variants, "/runs/M6-06/inputs/ojt", 2, 3.0, True)
    again = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    theirs, ours = (row["modes"] for row in again["variants"])
    assert theirs["unpaced"]["step"] == "kept" and list(theirs) == ["unpaced", "sleep"] and "swaps" in again
    assert ours["unpaced"]["differs"] == [{"conversation": k, "field": "pcm", "frame": None} for k in (0, 1)]
    started = [call for call in made[1].calls if call[0] == "start"]
    assert len(started) == (1 + 1) + (1 + 2) + 6  # a dry one and the paced one; a dry one and two; the swaps
    assert json.loads((tmp_path / "outputs.json").read_text(encoding="utf-8")) == outputs


def test_main_serves_a_pack_and_holds_its_streaming_ear_against_training_first(tmp_path, monkeypatch, gpu):
    made, rows = [], []

    def served(profile):
        made.append(Engine())
        made[-1].open, made[-1].hearing = lambda: made[-1].calls.append(("open", profile)), "the ear"
        made[-1]._engine.cap_frames = lambda: 50
        return made[-1]

    def row(name):
        def measured(engine, pcm, file):
            rows.append((name, pcm.size / profile_step.RATE, float(pcm.max()), file, len(engine.calls)))
            return {"row": name}

        return measured

    clips = [np.full(100, 0.5, np.float32)] * 5
    items = [{"clips": [{"pcm": np.full(50, 0.25 * (k + 1), np.float32)}]} for k in range(2)]
    monkeypatch.setitem(sys.modules, "replay", types.SimpleNamespace(LIVE="profile_ja_live.yaml"))
    monkeypatch.setattr(paper_ja, "served", served)
    monkeypatch.setattr(profile_step.paper, "profile", lambda pack, out: f"the profile of {pack} in {out.name}")
    monkeypatch.setattr("saplex.eval.run.heard_items", lambda folder, count, turns: [{"clips": clips}] * count)
    monkeypatch.setattr("saplex.eval.sets.find", lambda name: f"/voices/sets/{name}")
    monkeypatch.setattr("saplex.eval.sets.load", lambda folder: {"items": items, "folder": folder})
    monkeypatch.setattr(profile_step, "watching", readings)
    monkeypatch.setattr(profile_step, "waits", lambda engine: {})
    monkeypatch.setattr(profile_step, "equal", row("equal"))
    monkeypatch.setattr(profile_step, "long", row("long"))
    given = (tmp_path, [{"name": "student", "modes": ["unpaced"]}], "/runs/M6-06/inputs/ojt", 1, 3.0, False)
    more = {"pack": "/runs/M7-B10/pack", "trained": "/runs/M7-B6/run/model.pt", "spoken": "e11-common-voice-dev"}
    profile_step.main(*given, **more)
    assert made[0].calls[0] == ("open", f"the profile of /runs/M7-B10/pack in {tmp_path.name}")
    # Before any variant: a conversation as long as the engine holds one (50 frames: one clip fits), then the long one.
    assert rows == [("equal", 4.0, 0.25, more["trained"], 1), ("long", profile_step.LONG_S, 0.5, more["trained"], 1)]
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result["equal"] == {"row": "equal"} and result["long"] == {"row": "long"}
    assert list(result["variants"][0]["modes"]) == ["unpaced"]
    del result["long"]
    (tmp_path / "result.json").write_text(json.dumps(result), encoding="utf-8")
    profile_step.main(*given, **more)  # the row that is there is not measured again
    assert [name for name, *_ in rows] == ["equal", "long", "long"]
