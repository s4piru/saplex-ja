"""The visitor of the live checks and the score of a debug recording (`saplex.eval.live`)."""

import json
import wave

import numpy as np

from saplex.eval import chain, live

P = live.PACKET


def test_the_noise_of_a_room_has_its_level_and_is_the_same_for_a_seed():
    room = live.noise(2.0, 3)
    assert room.shape == (48000,) and room.dtype == np.float32 and np.array_equal(room, live.noise(2.0, 3))
    assert abs(20 * np.log10(np.sqrt((room**2).mean())) + 68.0) < 0.01 and np.abs(room).max() < 1 / 128
    low, high = (np.abs(np.fft.rfft(room))[a:b].mean() for a, b in ((10, 100), (10000, 20000)))
    assert low > 5 * high  # pink: more of it is low


def test_a_visitor_asks_the_next_question_behind_the_answer_or_after_seven_seconds_without_one():
    clips = [np.full(10 * P, 0.5, np.float32), np.full(5 * P + 7, 0.25, np.float32), np.full(P, 0.5, np.float32)]
    visitor = live.Visitor(clips)
    sent = []

    def run(packets, loud=False):
        for _ in range(packets):
            sent.append(visitor.packet())
            visitor.hears(loud)

    run(50)  # 1 s of digital silence before the first question
    assert not np.concatenate(sent).any() and visitor.turns == []
    run(10)
    assert set(np.concatenate(sent[50:]).tolist()) == {16384} and visitor.turns == [[50 * P, 60 * P - 1]]
    run(20)  # the agent is silent for 0.4 s, then speaks for 2 s
    run(100, loud=True)
    run(76)  # 1.5 s behind its last sound: not yet
    assert not np.concatenate(sent[60:]).any() and len(visitor.turns) == 1
    run(6)  # the second question, whose last packet is short
    assert visitor.turns[1] == [256 * P, 261 * P + 6] and sent[-1][:8].tolist() == [8192] * 7 + [0]
    run(350)  # no answer: 7 s
    assert len(visitor.turns) == 2
    run(1)
    assert visitor.turns[2] == [612 * P, 613 * P - 1]
    run(10, loud=True)
    run(76)
    assert visitor.packet() is None and visitor.packet() is None and len(sent) == 699  # over behind the answer


def test_a_visitor_waits_at_most_20_s_for_an_answer_to_end():
    visitor = live.Visitor([np.full(P, 0.5, np.float32), np.full(P, 0.5, np.float32)])
    for _ in range(1051):  # the question is the packet 50, and the agent speaks from then on
        assert visitor.packet() is not None
        visitor.hears(True)
    assert len(visitor.turns) == 1
    visitor.packet()
    assert visitor.turns[1][0] == 1051 * P


def test_the_room_lies_under_the_questions_and_between_them():
    room = live.noise(1.0, 0)
    visitor = live.Visitor([np.full(2 * P, 0.5, np.float32)], room)
    packets = [visitor.packet() for _ in range(52)]
    assert np.array_equal(packets[0], np.rint(room[:P] * 32768).astype(np.int16)) and packets[0].dtype == np.int16
    assert np.array_equal(packets[51], np.rint((room[P : 2 * P] + 0.5) * 32768).astype(np.int16))  # the room repeats


def record(folder, user, agent):
    """A recording as the authors' session writes it: the levels of the two sides by frame, 16 bits."""
    stereo = np.repeat(np.rint(32767 * np.stack([user, agent], axis=1)).astype(np.int16), live.FRAME, axis=0)
    folder.mkdir()
    with wave.open(str(folder / "stereo.wav"), "wb") as file:
        file.setparams((2, 2, live.RATE, 0, "NONE", "not compressed"))
        file.writeframes(stereo.tobytes() + b"\0\0\0\0")  # and a part of a frame, which is left out


def test_a_recording_is_scored_as_the_engine_heard_it(tmp_path):
    # A question of 20 frames with a pause of 10 in it, answered 5 frames later; a cough; a question without answer.
    user = [0.0] * 10 + [0.2] * 8 + [0.001] * 10 + [0.2] * 2 + [0.001] * 30 + [0.2] * 3 + [0.001] * 40 + [0.2] * 12
    user += [0.001] * 40
    agent = [0.0] * 35 + [0.1] * 15 + [0.0] * 105
    record(tmp_path / "a", user, agent)
    trace = live.recorded(tmp_path / "a")
    assert trace["turns"] == [[10, 29], [103, 114]] and sum(trace["loud"]) == 15 and len(trace["loud"]) == 155
    assert trace["quiet_dbfs"] == -30.1 and trace["peak_dbfs"] == -14.0  # the cough is outside the turns
    assert live.answered(trace) == [0.4, None]
    assert chain.e11([trace])["turns"][0]["rate"] == 1.0
    record(tmp_path / "b", [0.0] * 30, [0.0] * 30)
    assert live.recorded(tmp_path / "b") == {"turns": [], "loud": [0] * 30, "quiet_dbfs": -120.0, "peak_dbfs": -120.0}


def test_the_text_of_the_agent_goes_to_the_turn_it_came_behind():
    messages = ['{"type": "ready"}', b"audio"]
    for frame, text in ((3, "あ"), (40, "は"), (41, "い"), (120, "ね")):
        messages.append(json.dumps({"type": "token", "frame": frame, "text": text, "kind": "content"}))
    found = live.tokens(messages)
    assert [one["frame"] for one in found] == [3, 40, 41, 120]
    assert live.said([[10, 29], [103, 114]], found) == ["あ", "はい", "ね"]


def test_the_fake_microphone_plays_a_clip_for_the_check_then_the_questions_with_a_fixed_gap():
    check, clips = np.full(100, 0.5, np.float32), [np.full(50, 0.25, np.float32), np.full(60, -0.25, np.float32)]
    track = live.capture(check, clips, 0.01, 0.005)
    assert track.dtype == np.int16 and track.size == 100 + 120 + 50 + 240 + 60 + 240
    assert set(track[:100].tolist()) == {16384} and not track[100:220].any() and set(track[220:270].tolist()) == {8192}
    assert not track[270:510].any() and set(track[510:570].tolist()) == {-8192} and not track[570:].any()
