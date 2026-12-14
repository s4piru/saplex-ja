"""The adapters of fdb-ja without a model (saplex.eval.fdb.adapters): frame systems driven over an input or the
closed loop of multi_qa, a remote system fed in real time and heard as it answers, the calibration systems, the VAD
on the input's clock, resampling, the files of the eval volume and a run that resumes; the texts that Gemma writes
(saplex.eval.fdb.texts). All on fakes."""

import asyncio
import base64
import json
import types
import wave
from collections import Counter

import numpy as np
import pytest

from saplex.eval.fdb import CONFIG, adapters, protocol, texts
from saplex.serve.engines.base import StepOut

RATE = CONFIG["rate"]


class Frames:
    """An engine of `size`-sample frames that answers each frame with its frame number as a constant, token k."""

    def __init__(self, size, first=None):
        self.frame_samples, self.first, self.seeds, self.heard = size, first, [], []

    def start(self, seed):
        self.seeds.append(seed)
        return self.first

    def step(self, pcm):
        self.heard.append(np.asarray(pcm).copy())
        k = len(self.heard)
        return StepOut(pcm=np.full(self.frame_samples, k / 100, np.float32), token=k if k % 2 else None, kind="none")

    def token_text(self, token):
        return f"<{token}>"


def test_drive_sends_a_steps_chunk_at_the_end_of_its_input_frame_and_fills_the_last_frame_with_silence():
    engine, audio = Frames(1920), np.ones(1920 * 2 + 100, np.float32)
    output = adapters.drive(engine, adapters.Fixed(audio), 7)
    assert engine.seeds == [7] and len(engine.heard) == 3
    assert engine.heard[2][:100].tolist() == [1.0] * 100 and not engine.heard[2][100:].any()
    assert output["times"] == [1920 / RATE, 2 * 1920 / RATE, 3 * 1920 / RATE]  # 0.08 s, 0.16 s, 0.24 s
    assert output["lengths"] == [1920] * 3 and len(output["audio"]) == 3 * 1920
    assert output["audio"][1920] == pytest.approx(0.02) and output["fed"] == 3 * 1920 / RATE
    assert output["text"] == "<1><3>"  # the frames with a token, as the engine spells them


def test_drive_refuses_a_step_that_gives_other_than_one_frame():
    engine = Frames(1920)
    engine.step = lambda pcm: StepOut(pcm=np.zeros(1919, np.float32), token=None, kind="none")
    with pytest.raises(ValueError, match="not one frame of 1920 at 24000 Hz"):
        adapters.drive(engine, adapters.Fixed(np.zeros(1920)), 0)
    with pytest.raises(ValueError, match="not one frame"):  # a first chunk of another length too
        first = StepOut(pcm=np.zeros(3840, np.float32), token=None, kind="none")
        adapters.drive(Frames(1920, first), adapters.Fixed(np.zeros(10)), 0)


def test_a_session_that_speaks_before_it_hears_gives_its_first_frame_at_zero_with_a_new_session_per_item():
    made = []

    class Haru:
        def __init__(self, seed):
            made.append(seed)
            self.k = 0

        def frame(self, text=""):
            self.k += 1
            return types.SimpleNamespace(audio=np.full(3200, self.k, np.float32), text=text)

        def start(self):
            return self.frame()

        def step(self, pcm):
            assert len(pcm) == 3200
            return self.frame("はい" if self.k == 1 else "")

    engine = adapters.Session(Haru, 3200)
    output = adapters.drive(engine, adapters.Fixed(np.zeros(3200 * 2)), 0)
    assert output["times"] == [0.0, 3200 / RATE, 2 * 3200 / RATE] and output["text"] == "はい"
    assert output["lengths"] == [3200] * 3 and output["audio"][::3200].tolist() == [1.0, 2.0, 3.0]
    adapters.drive(engine, adapters.Fixed(np.zeros(10)), 5)
    assert made == [0, 5]


def test_heard_keeps_chunks_with_their_arrival_and_carries_an_odd_byte_to_the_next_chunk():
    samples = np.array([1000, -2000, 3000], "<i2").tobytes()
    output = adapters.heard([(0.5, samples[:3]), (0.7, samples[3:])], 2.0, "はい")
    assert output["times"] == [0.5, 0.7] and output["lengths"] == [1, 2]
    assert (output["audio"] * 32768).round().tolist() == [1000, -2000, 3000]
    assert output["fed"] == 2.0 and output["text"] == "はい"
    empty = adapters.heard([], 1.0, "")
    assert len(empty["audio"]) == 0 and empty["times"] == []


class Socket:
    """A fake connection of GPT-Live: it starts the session, answers the third chunk with two audio deltas (one of
    an odd length), a transcript and, if `fail`, an error, and closes with `closed` once it is asked to."""

    def __init__(self, start=None, fail=False, closed=None):
        self.sent, self.fail, self.queue = [], fail, asyncio.Queue()
        self.closed = closed or {"type": "session.closed", "usage": {"audio_seconds": 1}}
        self.queue.put_nowait(json.dumps(start or {"type": "session.started", "session": {"id": "sess_1"}}))

    async def send(self, text):
        event = json.loads(text)
        self.sent.append(event)
        if event["type"] == "session.input_audio.append" and len(self.sent) == 4:
            for delta in (b"\x01\x00\x02", b"\x00"):
                self.queue.put_nowait(json.dumps({"type": "session.output_audio.delta", "delta": encode(delta)}))
            self.queue.put_nowait(json.dumps({"type": "session.output_transcript.delta", "delta": "はい"}))
            if self.fail:
                self.queue.put_nowait(json.dumps({"type": "error", "error": {"code": "late"}}))
        if event["type"] == "session.close":
            self.queue.put_nowait(json.dumps(self.closed))

    async def recv(self):
        return await self.queue.get()

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.queue.get()

    async def ping(self):
        done = asyncio.get_running_loop().create_future()
        done.set_result(0.001)
        return done


def encode(data) -> str:
    return base64.b64encode(data).decode("ascii")


def test_converse_streams_20_ms_chunks_in_real_time_and_keeps_every_delta_with_its_arrival_and_the_usage():
    socket, audio = Socket(), np.full(adapters.CHUNK * 4 + 10, 0.5, np.float32)
    output, found = asyncio.run(adapters.converse(socket, adapters.Fixed(audio), {"model": "m"}, wait=2.0, every=0.01))
    start, *chunks, close = socket.sent
    assert start == {"type": "session.start", "event_id": "start", "session": {"model": "m"}}
    assert close == {"type": "session.close", "event_id": "close"}
    sizes = [len(base64.b64decode(chunk["audio"])) for chunk in chunks]
    assert sizes == [2 * adapters.CHUNK] * 5 and adapters.CHUNK == 480  # 20 ms at 24 kHz: 960 bytes
    assert {chunk["type"] for chunk in chunks} == {"session.input_audio.append"}
    assert np.frombuffer(base64.b64decode(chunks[-1]["audio"]), "<i2")[10:].tolist() == [0] * (adapters.CHUNK - 10)
    assert output["fed"] == 5 * adapters.CHUNK / RATE and output["text"] == "はい"
    assert output["lengths"] == [1, 1] and (output["audio"] * 32768).round().tolist() == [1, 2]
    # The third chunk goes once its 20 ms have passed, at 0.06 s, as a frame system's step at its frame's end.
    assert 3 * adapters.CHUNK / RATE <= output["times"][0] <= output["times"][1] < 1.0
    assert found == {
        "session": "sess_1",
        "usage": {"audio_seconds": 1},
        "rtt_ms": found["rtt_ms"],
        "events": found["events"],
    }
    assert found["rtt_ms"] and min(found["rtt_ms"]) >= 0 and "starts" not in output
    events = found["events"]  # every event but the audio, with the second it came at
    assert [event["type"] for event in events] == [
        "session.started",
        "session.output_transcript.delta",
        "session.closed",
    ]
    assert (
        events[0]["at"] == 0.0
        and events[1]["at"] >= output["times"][1] - 1e-4
        and events[2]["usage"] == {"audio_seconds": 1}
    )


def test_a_session_with_an_error_or_without_its_usage_fails_and_gives_no_output():
    with pytest.raises(RuntimeError, match="the session failed: {'code': 'late'}"):
        asyncio.run(adapters.converse(Socket(fail=True), adapters.Fixed(np.zeros(adapters.CHUNK * 4)), {}, wait=2.0))
    with pytest.raises(RuntimeError, match="without the usage"):
        asyncio.run(
            adapters.converse(Socket(closed={"type": "session.closed"}), adapters.Fixed(np.zeros(100)), {}, wait=2.0)
        )


def test_converse_stops_when_the_session_does_not_start():
    socket = Socket({"type": "error", "error": {"code": "invalid_model"}})
    with pytest.raises(RuntimeError, match="invalid_model"):
        asyncio.run(adapters.converse(socket, adapters.Fixed(np.zeros(100)), {}, wait=0.1))
    assert [event["type"] for event in socket.sent] == ["session.start"]


class Heard:
    """A frame engine that says what it heard `delay` frames before (0: silence), keeping all it heard."""

    frame_samples = 1920

    def __init__(self, delay=None):
        self.delay, self.inputs = delay, []

    def start(self, seed):
        self.inputs = []

    def step(self, pcm):
        self.inputs.append(np.asarray(pcm, np.float32))
        k = len(self.inputs) - 1 - (self.delay or 0)
        said = self.inputs[k] if self.delay is not None and k >= 0 else np.zeros(1920, np.float32)
        return StepOut(pcm=said, token=None, kind="none")


def looped(engine, sizes, track):
    """`engine` over the closed loop of questions of `sizes` samples (a tone each) with the room tone `track`: its
    output, the starts and ends of the questions in s, and the input it heard."""
    output = adapters.drive(
        engine, adapters.source({"clips": [np.full(n, 0.5, np.float32) for n in sizes], "track": track}), 0
    )
    ends = [start + n / RATE for start, n in zip(output["starts"], sizes, strict=True)]
    return output, output["starts"], ends


def test_the_loop_waits_20_s_for_a_model_that_never_speaks_and_ends_15_s_after_the_last_question(monkeypatch):
    monkeypatch.setitem(CONFIG["noise"], "seconds", 5.0)
    track, engine = protocol.noise(), Heard()
    output, starts, ends = looped(engine, [RATE, RATE // 2, RATE, 3 * RATE // 2], track)
    assert starts[0] == 0.5 and all(0 <= b - a - 20.0 < 0.08 for a, b in zip(ends, starts[1:], strict=False))
    assert 0 <= output["fed"] - ends[-1] - 15.0 < 0.08 and len(output["starts"]) == 4
    heard = np.concatenate(engine.inputs)
    tone = (np.rint(0.5 * 32768) + track[np.arange(len(heard)) % len(track)]) / 32768
    for start, end in zip(starts, ends, strict=True):  # each question where it started, the room tone under all
        assert np.array_equal(
            heard[round(start * RATE) : round(end * RATE)], tone[round(start * RATE) : round(end * RATE)]
        )
    assert np.array_equal(heard[: round(starts[0] * RATE)], track[: round(starts[0] * RATE)] / 32768)


def test_the_loop_starts_the_next_question_once_the_model_has_taken_the_turn_and_then_been_silent_1_5_s(monkeypatch):
    monkeypatch.setitem(CONFIG["noise"], "seconds", 5.0)
    output, starts, ends = looped(Heard(delay=11), [RATE, RATE, 3 * RATE // 2, RATE], protocol.noise())
    # Its echo of each question, 1 s or longer, ends 0.96 s after it, and the room tone it echoes is not speech.
    assert all(0.96 + 1.5 <= b - a < 0.96 + 1.5 + 0.1 for a, b in zip(ends, starts[1:], strict=False))
    output, starts, ends = looped(Heard(delay=11), [RATE // 5] * 4, protocol.noise())
    assert all(b - a >= 20.0 for a, b in zip(ends, starts[1:], strict=False))  # 0.2 s of speech is no take-over


class Talker(adapters.Silent):
    """Says 0.3 of full scale over the spans `plan` (s, counted from the first frame its input is quiet after a
    question) and nothing else."""

    def __init__(self, plan):
        self.plan = plan

    def start(self, seed):
        self.quiet = 0

    def step(self, pcm):
        self.quiet = 0 if np.abs(pcm).max() > 0.1 else self.quiet + 1
        said = any(a <= self.quiet * 0.08 < b for a, b in self.plan)
        return StepOut(pcm=np.full(1920, 0.3 if said else 0.0, np.float32), token=None, kind="none")


def test_a_filler_and_a_thinking_silence_do_not_bring_the_next_question_onto_the_answer():
    # 0.4 s of filler 0.2 s after the question, 2 s of thought, then an answer of 1.5 s: the turn is taken by the
    # answer alone (the filler is under scoring.backchannel.seconds), and the next question waits 1.5 s behind it.
    output, starts, ends = looped(Talker([(0.2, 0.6), (2.6, 4.1)]), [RATE] * 4, np.zeros(RATE, "<i2"))
    assert all(4.1 + 1.5 <= b - a < 4.1 + 1.5 + 0.25 for a, b in zip(ends, starts[1:], strict=False)), starts


def test_a_short_answer_does_not_take_the_turn_and_the_next_question_comes_after_20_s():
    output, starts, ends = looped(Talker([(0.2, 0.8)]), [RATE] * 4, np.zeros(RATE, "<i2"))  # 0.6 s
    assert all(0 <= b - a - 20.0 < 0.08 for a, b in zip(ends, starts[1:], strict=False)), starts


def test_the_loop_gives_a_model_that_never_stops_60_s_after_each_question():
    output, starts, ends = looped(adapters.Babble(np.full(RATE, 0.3, np.float32)), [RATE] * 4, np.zeros(RATE, "<i2"))
    assert all(0 <= b - a - 60.0 < 0.08 for a, b in zip(ends, starts[1:], strict=False))
    assert protocol.check({"seconds": 19.5, "sizes": [RATE] * 4}, output) == []


def test_check_finds_a_dialogue_without_a_start_for_each_question_or_its_15_s_behind_the_last():
    item = {"seconds": 19.5, "sizes": [RATE] * 4}
    good = {"audio": np.zeros(2), "times": [0.0], "lengths": [2], "fed": 40.0, "starts": [0.5, 3.0, 6.0, 9.0]}
    assert protocol.check(item, good) == []
    assert protocol.check(item, good | {"starts": [0.5, 3.0, 6.0]}) == ["not one start a question"]
    assert protocol.check(item, good | {"starts": [0.5, 1.0, 6.0, 9.0]}) == [
        "a question starts before the one before ends"
    ]
    assert protocol.check(item, good | {"fed": 24.9}) == ["less than multi_qa.after s behind the last question"]


class Peer(Socket):
    """A fake GPT-Live that answers each question, once it has gone quiet, with 1.2 s of speech in one delta."""

    def __init__(self):
        super().__init__(closed={"type": "session.closed", "usage": {"seconds": 3}})
        self.loud = False

    async def send(self, text):
        event = json.loads(text)
        if event["type"] == "session.input_audio.append":
            loud = np.abs(np.frombuffer(base64.b64decode(event["audio"]), "<i2")).max() > 1000
            if self.loud and not loud:
                answer = np.full(round(1.2 * RATE), 16384, "<i2").tobytes()
                self.queue.put_nowait(json.dumps({"type": "session.output_audio.delta", "delta": encode(answer)}))
            self.loud = loud
            self.sent.append(event)
        else:
            await super().send(text)


def test_converse_runs_the_loop_on_the_audio_as_a_listener_hears_it(monkeypatch):
    rules = {"lead": 0.06, "silence": 0.1, "wait": 2.0, "most": 3.0, "after": 0.1}
    for key, value in rules.items():
        monkeypatch.setitem(CONFIG["scenarios"]["multi_qa"], key, value)
    given = adapters.source({"clips": [np.full(2400, 0.5, np.float32)] * 4, "track": np.zeros(RATE, "<i2")})
    output, found = asyncio.run(adapters.converse(Peer(), given, {}, wait=2.0, every=0.05))
    starts, ends = output["starts"], [start + 0.1 for start in output["starts"]]
    assert len(starts) == 4 and starts[0] == 0.06 and found["usage"] == {"seconds": 3}
    # Each answer came at once but plays for 1.2 s: the next question waits for its end and 0.1 s of silence.
    assert all(1.3 <= b - a < 1.8 for a, b in zip(ends, starts[1:], strict=False)), (starts, output["times"])
    assert len(output["times"]) == 4 and output["fed"] >= round(ends[-1] + 0.1, 6)


def test_speech_runs_the_vad_at_its_rate_with_the_configs_settings_and_maps_back_to_the_input_clock():
    asked = {}

    def detect(audio, **settings):
        asked.update(settings, samples=len(audio))
        return [{"start": 1600, "end": 8000}, {"start": 15000, "end": 16010}]

    found = adapters.speech(np.zeros(RATE), detect, CONFIG["vad"]["min_silence"]["output"])
    assert found == [(2400, 12000), (22500, RATE)]  # an end past the input is cut at its end
    assert asked == {
        "threshold": 0.5,
        "sampling_rate": 16000,
        "min_speech_duration_ms": 250,
        "min_silence_duration_ms": 500,
        "speech_pad_ms": 30,
        "samples": 16000,
    }


def test_at_rate_resamples_a_48_khz_clip_to_24_khz_and_leaves_a_24_khz_one_alone():
    t = np.arange(48000) / 48000
    found = adapters.at_rate(np.sin(2 * np.pi * 440 * t)[None, :], 48000)
    assert found.shape == (24000,) and found.dtype == np.float32
    assert np.abs(found - np.sin(2 * np.pi * 440 * np.arange(24000) / 24000)).max() < 0.01
    same = np.arange(10, dtype=np.float32)
    assert adapters.at_rate(same, RATE).tolist() == same.tolist()


def test_wav_and_output_files_round_trip_and_a_wav_of_another_kind_is_refused(tmp_path):
    clip = np.array([0.0, 0.5, -0.5, 1.0], np.float32)
    adapters.write_wav(tmp_path / "a.wav", clip)
    assert adapters.read_wav(tmp_path / "a.wav").tolist() == [0.0, 0.5, -0.5, 32767 / 32768]
    with wave.open(str(tmp_path / "b.wav"), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        file.writeframes(b"\x00\x00")
    with pytest.raises(ValueError, match="expected mono, 16 bits and 24000 Hz"):
        adapters.read_wav(tmp_path / "b.wav")
    output = adapters.heard([(0.25, np.array([100, 200], "<i2").tobytes())], 1.5, None)
    adapters.save(tmp_path / "x.npz", output, usage={"tokens": 3})
    back = adapters.load(tmp_path / "x.npz")
    assert back["times"] == [0.25] and back["lengths"] == [2] and back["fed"] == 1.5 and back["text"] is None
    assert "starts" not in back
    adapters.save(tmp_path / "y.npz", output | {"starts": [0.5, 3.25]})
    assert adapters.load(tmp_path / "y.npz")["starts"] == [0.5, 3.25]
    track = np.array([5, -7, 32767], "<i2")
    adapters.write_wav(tmp_path / "noise.wav", track / 32768)
    assert adapters.read_track(tmp_path / "noise.wav").tolist() == [5, -7, 32767]
    assert (back["audio"] * 32768).round().tolist() == [100, 200]
    assert adapters.noted(tmp_path / "x.npz") == {"usage": {"tokens": 3}}


def test_run_items_writes_each_output_as_it_is_made_skips_those_written_and_refuses_a_faulty_one(tmp_path):
    items = [{"id": f"i{k}", "seconds": 0.08} for k in range(3)]
    for item in items:
        adapters.write_wav(tmp_path / f"{item['id']}.wav", np.zeros(1920))
    ran, commits = [], []

    def system(item):
        ran.append(item["id"])
        output = adapters.drive(Frames(1920), adapters.source(item), 0)
        return output | {"extra": {"id": item["id"]}} if item["id"] == "i1" else output

    out = tmp_path / "out"
    assert adapters.run_items(system, items[:2], tmp_path, out, lambda: commits.append(1)) == ["i0", "i1"]
    assert sorted(path.name for path in out.iterdir()) == ["i0.npz", "i1.npz"] and len(commits) == 2
    assert adapters.noted(out / "i1.npz") == {"id": "i1"} and adapters.noted(out / "i0.npz") == {}
    assert adapters.run_items(system, items, tmp_path, out) == ["i2"] and ran == ["i0", "i1", "i2"]
    long = [{"id": "i0", "seconds": 1.0}]
    with pytest.raises(ValueError, match="fed 0.08 s of 1.0 s"):
        adapters.run_items(system, long, tmp_path, tmp_path / "other")


def test_the_requests_ask_for_the_kinds_given_and_take_the_subjects_in_turn():
    asked = texts.requests(list(texts.ASKS))
    assert Counter(kind for kind, _ in asked) == texts.REQUESTS
    assert "「料理」" in asked[0][1] and "「旅行」" in asked[1][1] and "8個" in asked[0][1]
    assert all('"spellings"' in text for kind, text in asked if kind in ("fact", "dialogue"))
    dialogues = texts.requests(["dialogue"])
    assert len(dialogues) == 240 and all("4個" in text and '"turns"' in text for _, text in dialogues)


def test_a_dialogue_is_a_line_of_four_facts_and_gemma_checks_each_question_after_the_users_own_before_it():
    turns = [
        {"q": "日本で一番高い山は何ですか。", "a": "富士山", "spellings": ["富士山", "ふじさん"]},
        {"q": "その山の高さは何メートルですか。", "a": "三千七百七十六メートル", "spellings": ["3776メートル"]},
        {"q": "その山はどの県とどの県にありますか。", "a": "静岡県と山梨県", "spellings": []},
        {"q": "最後に噴火したのは何年ですか。", "a": "千七百七年", "spellings": ["1707年"]},
    ]
    line = json.dumps({"turns": turns}, ensure_ascii=False)
    three = json.dumps({"turns": turns[:3]}, ensure_ascii=False)
    [one] = texts.parse("dialogue", "\n".join([line, three, "not json", '["a list"]']))
    assert one == {
        "kind": "dialogue",
        "texts": [turn["q"] for turn in turns],
        "answers": [
            ["富士山", "ふじさん"],
            ["三千七百七十六メートル", "3776メートル"],
            ["静岡県と山梨県"],
            ["千七百七年", "1707年"],
        ],
    }
    asked = texts.checks(one)
    assert len(asked) == 4 and asked[0] == texts.FOLLOW.format(questions="質問1：日本で一番高い山は何ですか。")
    assert asked[3].endswith("質問3：その山はどの県とどの県にありますか。\n質問4：最後に噴火したのは何年ですか。")
    assert not any("富士山" in text for text in asked[1:]) or "富士山" not in one["texts"][1]  # no answer in them
    assert texts.checks({"kind": "fact", "text": "問いですか。"}) == [texts.CHECK.format(question="問いですか。")]


def test_kept_keeps_or_drops_a_dialogue_as_a_whole():
    good = {
        "kind": "dialogue",
        "texts": ["日本で一番長い川は何ですか。", "それは何県を流れますか。"],
        "answers": [["信濃川", "しなのがわ"], ["長野県", "ながのけん"]],
    }
    found = [
        good | {"gemma": ["信濃川", "長野県と新潟県"]},
        good | {"texts": ["日本で一番広い湖は何ですか。", "それは何県にありますか。"], "gemma": ["琵琶湖", "滋賀県"]},
    ]
    pools, dropped = texts.kept(found, [])
    assert pools["dialogue"] == [good] and dropped["gemma"] == 1  # one question that Gemma answers otherwise
    assert texts.questions(good) == (good["texts"], good["answers"], [])


def test_fixed_gives_its_audio_and_silence_past_its_end_and_source_picks_the_loop_for_a_dialogue():
    fixed = adapters.source({"audio": np.ones(5, np.float32)})
    assert isinstance(fixed, adapters.Fixed) and fixed.length == 5 and fixed.starts is None
    assert fixed.input(3, 4).tolist() == [1, 1, 0, 0] and fixed.input(8, 2).tolist() == [0, 0]
    loop = adapters.source({"clips": [np.ones(5, np.float32)], "track": np.zeros(10, "<i2")})
    assert isinstance(loop, protocol.Loop) and loop.length == round(0.5 * RATE) + 5 + 15 * RATE


def test_the_calibration_systems_give_a_frame_of_silence_or_their_clip_over_and_over():
    silent, babble = adapters.Silent(), adapters.Babble(np.arange(1000, dtype=np.float32))
    assert silent.start(1) is None and not silent.step(np.zeros(1920)).pcm.any()
    assert babble.start(1) is None and babble.frame_samples == 1920
    first, second = babble.step(np.zeros(1920)).pcm, babble.step(np.zeros(1920)).pcm
    assert first[:3].tolist() == [0, 1, 2] and first[1000:1003].tolist() == [0, 1, 2] and second[0] == 920
    babble.start(2)
    assert babble.step(np.zeros(1920)).pcm[0] == 0  # from its start again for every item


def test_parse_keeps_the_lines_of_their_form_and_a_facts_gold_answer_first_with_each_spelling_once():
    reply = "週末に家でできる、簡単で体にいい運動を教えてもらえますか。\nshort?\nPython を学ぶにはどうしますか？"
    assert texts.parse("open", reply) == [{"kind": "open", "text": reply.splitlines()[0]}]
    facts = "\n".join(
        [
            '{"q": "日本で一番高い山は何ですか。", "a": "富士山", "spellings": ["富士山", "ふじさん"]}',
            '{"q": "一年は何日ですか。", "a": "三百六十五日", "spellings": ["さんびゃくろくじゅうごにち", "365日"]}',
            "not json",
            '{"q": "答えが長すぎる質問ですか。", "a": "とても長くて一語では言えない答えの例です", "spellings": []}',
            '{"q": "No Japanese?", "a": "x", "spellings": []}',
        ]
    )
    found = texts.parse("fact", facts)
    assert [one["text"] for one in found] == ["日本で一番高い山は何ですか。", "一年は何日ですか。"]
    assert found[0]["answers"] == ["富士山", "ふじさん"]
    assert found[1]["answers"] == ["三百六十五日", "さんびゃくろくじゅうごにち", "365日"]


def test_kept_drops_near_copies_of_our_texts_twins_given_answers_and_facts_that_gemma_answers_otherwise():
    fuji = {"kind": "fact", "text": "日本で一番高い山は何ですか。", "answers": ["富士山", "ふじさん", "Mt. Fuji"]}
    found = [
        {"kind": "open", "text": "週末に家でできる簡単な運動を教えてもらえますか。"},
        {"kind": "open", "text": "週末に家でできる簡単な運動を教えてもらえますか？"},  # a twin of the first
        {"kind": "open", "text": "おすすめの朝ごはんの作り方を教えてください。"},  # one of our training texts
        fuji | {"gemma": "富士山です"},
        {"kind": "fact", "text": "日本で一番長い川は何ですか。", "answers": ["信濃川"], "gemma": "利根川"},
        {"kind": "fact", "text": "太陽のような恒星は何ですか。", "answers": ["太陽"], "gemma": "太陽"},  # said
    ]
    pools, dropped = texts.kept(found, ["おすすめの朝ごはんの作り方を教えてください。"])
    assert [one["text"] for one in pools["open"]] == [found[0]["text"]] and pools["pause"] == []
    assert pools["fact"] == [fuji | {"answers": ["富士山", "ふじさん"]}]  # no spelling in Latin letters
    assert dropped == {"unsafe": 0, "near": 1, "given": 1, "gemma": 1, "twin": 1}
    assert found[3]["gemma"] == "富士山です"  # what it was given stays as it was


@pytest.mark.parametrize(
    ("way", "gold", "kept"),
    [
        ("富士山", "富士山", True),
        ("ふじさん", "富士山", True),
        ("パリ", "パリ", False),  # kana under three characters: ぱり is in やっぱり
        ("に", "二", False),  # in 東京にあります
        ("さん", "三", False),  # in たくさん
        ("ご", "五", False),  # in ございます
        ("東", "東", False),  # one character: in 東京
        ("二", "二", True),  # a numeral, never found inside a longer number
        ("4", "4つ", True),
        ("4つ", "4つ", True),
        ("じゅうに", "12", False),  # a number in kana is in にじゅうにかい
        ("ろっぽん", "6本", False),
        ("せんメートル", "1000メートル", False),
        ("モナ・リザ", "モナリザ", True),
        ("なし", "なし", False),  # placeholders
        ("不明", "不明", False),
        ("—", "—", False),
    ],
)
def test_a_spelling_is_safe_unless_a_reply_that_does_not_give_the_answer_can_hold_it(way, gold, kept):
    assert texts.safe(way, gold) is kept


def test_kept_keeps_the_safe_spellings_of_a_fact_and_drops_a_fact_that_has_none():
    found = [
        {"kind": "fact", "text": "呼吸をする臓器は何ですか。", "answers": ["肺", "はい"], "gemma": "肺"},
        {"kind": "fact", "text": "一年は何か月ですか。", "answers": ["12ヶ月", "じゅうにかげつ"], "gemma": "12ヶ月"},
    ]
    pools, dropped = texts.kept(found, [])
    assert pools["fact"] == [{"kind": "fact", "text": found[1]["text"], "answers": ["12ヶ月"]}]
    assert dropped["unsafe"] == 1


def test_against_reads_the_sets_but_fdb_jas_own_config_and_our_training_texts(tmp_path):
    sets, runs = tmp_path / "sets", tmp_path / "runs"
    sets.mkdir()
    (sets / "facts.json").write_text(json.dumps({"items": [{"q": "問い", "answers": ["答え"]}]}), encoding="utf-8")
    (sets / "fdb_ja.json").write_text(json.dumps({"persona": "会話相手"}), encoding="utf-8")
    (runs / "M1-02" / "r" / "scripts").mkdir(parents=True)
    line = json.dumps({"role": "user", "display": "台本の文", "reading": "だいほんのぶん"}, ensure_ascii=False)
    (runs / "M1-02" / "r" / "scripts" / "f.jsonl").write_text(line + "\n", encoding="utf-8")
    (runs / "M7-B4" / "b").mkdir(parents=True)
    (runs / "M7-B4" / "b" / "rows.json").write_text(json.dumps([{"id": 1, "text": "新しい問い"}]), encoding="utf-8")
    assert texts.against(sets, runs) == ["問い", "答え", "台本の文", "新しい問い"]


def test_captions_split_a_description_into_who_speaks_and_how():
    description = CONFIG["voices"][0]["description"]
    voice, style = texts.captions(description)
    assert voice.endswith("声。") and style and voice[:-1] + "で、" + style == description
    assert texts.captions("落ち着いた声。") == ("落ち着いた声。", None)
    assert all(texts.captions(one["description"])[1] for one in CONFIG["voices"] + CONFIG["smoke_voices"])
