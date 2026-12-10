import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import tomllib
from test_streams import REPLY, SPEC, TIMING

from saplex.datagen.barge_in import FADE
from saplex.datagen.streams import build_stream, classes
from saplex.datagen.timeline import RATE, SAMPLES, Turn, compose, played, room, room_tone
from saplex.stream import replay

CFG = tomllib.loads((Path(__file__).parents[2] / "configs" / "data" / "timeline.toml").read_text(encoding="utf-8"))
STREAM = build_stream(REPLY, TIMING, SPEC, {})
# The delay table of main before M7-C1 widened it (decision 0139), without a late start: no draw for one.
NARROW = {"se_offset": {"clear": [0, 2, 6], "trailing": [3, 6, 12], "late_share": 0.0, "late": [19, 38]}}
OFF = {"agent_gap_f": 0, "barge_in": {"overlap_s": [0.8, 1.3]}} | NARROW  # M7-C8 and M7-C1 off, the overlap of main
MAIN = [
    "dbb19e5eb37a05ba",
    "95467f8d66099c6f",
    "ddb8ae5c3fa2123c",
    "019f4026f455b8cd",
    "7b5674d7a54011ef",
    "d058da9223de919c",
    "bb2a2af406d40dad",
    "e6bc4be534c70223",
    "a7ddbececdfb8b27",
    "3601a60a799cd694",
    "397226c141153e59",
    "94a5d62eec8b56e6",
    "616d81e495700486",
    "92fc815407baad2c",
    "83559029801422f8",
    "1d862e6f0307e457",
]  # what `as_before` gave on main
SUMS = [
    [63191.98828125, 112320.0],
    [109574.6640625, 73560.0],
    [66072.4296875, 112320.0],
    [103579.9453125, 73560.0],
    [77120.9921875, 112320.0],
    [96030.3203125, 73560.0],
    [69391.0, 112320.0],
    [96039.734375, 73560.0],
    [67754.109375, 112320.0],
    [109541.8515625, 73560.0],
    [68475.1953125, 112320.0],
    [96044.1953125, 73560.0],
    [69597.59375, 112320.0],
    [96097.21875, 73560.0],
    [53671.23828125, 112320.0],
    [96038.1953125, 73560.0],
]


def clip(seconds, level):
    return np.full(round(seconds * RATE), level, np.float32)


def dialogue(exchanges=3, kind="question", cut=None):
    """`exchanges` times a user utterance of 2 s (speech from 0.1 to 1.8 s) and the reply of the stream tests."""
    ask = Turn("user", kind, clip(2.0, 0.25), (0.1, 1.8), cut=cut)
    answer = Turn("agent", "statement", clip(2.9, 0.5), (0.16, 2.8), stream=STREAM, onsets=TIMING.onset_s)
    return [ask, answer] * exchanges


def as_before(cut):
    """Compositions that M7-C8 and M7-C1 leave as they were with each of their settings off (`OFF`), and those
    of the settings they do not touch drawn often: thinking pauses in the silence `cut`, a barge-in that the text
    planned, a monologue with the agent's backchannels, the user's over answers. The digest of every one (its
    frames, events and streams) and the sums of its two channels."""
    off = CFG | OFF | {"thinking_pause": {"prob": 0.5, "dur_s": [0.6, 2.5]}}
    off |= {"backchannel": CFG["backchannel"] | {"user_prob": 0.5, "user_min_s": 2.0}}
    back = np.concatenate([np.zeros(1200, np.float32), np.full(7200, 0.3, np.float32), np.zeros(2400, np.float32)])
    bank = {"a": [("はい", STREAM[0][2:4], back)], "u": [("うん", 0.6 * back)]}
    made = []
    for seed in range(8):
        turns = dialogue(4, "trailing" if seed % 2 else "question", cut)
        turns[3] = dataclasses.replace(turns[3], heard=2)
        ask, answer = dialogue(1, "monologue")
        monologue = dataclasses.replace(ask, pcm=clip(14.0, 0.25), speech=(0.1, 13.9), ends=[3.0, 6.5, 9.0, 12.0])
        for said, tone in ((turns, "stage4a"), ([monologue, answer, *dialogue(1, cut=cut)], "stage4b")):
            line = compose(said, np.random.default_rng(seed), off, SPEC, tone, bank)
            facts = [line.frames, line.events, line.heard, line.label, line.fed, line.cls, round(line.noise_dbfs, 6)]
            digest = hashlib.sha256(json.dumps(facts).encode()).hexdigest()[:16]
            made.append((digest, float(np.abs(line.user).sum()), float(np.abs(line.agent).sum())))
    return made


def spoken(timeline, turns):
    """(start, end) in samples of the speech of every turn, by the events and the clips."""
    found = []
    for turn, event in zip(turns, timeline.events, strict=True):
        if turn.role == "user":
            found.append((event["start_f"] * SAMPLES, (event["end_f"] + 1) * SAMPLES))
        else:
            start = (event["se_f"] + turn.stream[3]["clip"]) * SAMPLES
            found.append(tuple(start + round(second * RATE) for second in turn.speech))
    return found


@pytest.mark.parametrize("seed", range(20))
def test_nobody_speaks_while_the_other_does_and_the_stream_is_legal(seed):
    turns = dialogue(kind="trailing" if seed % 2 else "question")
    timeline = compose(turns, np.random.default_rng(seed), CFG, SPEC)
    assert len(timeline.user) == len(timeline.agent) == timeline.frames * SAMPLES  # the frames are the audio
    assert len(timeline.fed) == len(timeline.cls) == timeline.frames and timeline.cls == classes(timeline.label, SPEC)
    assert not replay(timeline.label, timeline.fed, SPEC)
    speech = spoken(timeline, turns)
    assert all(end <= start for (_, end), (start, _) in zip(speech, speech[1:], strict=False))
    low, _, high = CFG["se_offset"]["trailing" if seed % 2 else "clear"]
    for user, agent in zip(timeline.events[::2], timeline.events[1::2], strict=True):
        assert (user["type"], agent["type"], agent["yielded"]) == ("user_turn", "agent_turn", False)
        delay, late = agent["se_f"] - user["end_f"], CFG["se_offset"]["late"]
        assert (low <= delay <= high or late[0] <= delay <= late[1]) and agent["first_tok_f"] == agent["se_f"] + 2
        assert timeline.label[agent["se_f"]] == SPEC.se and timeline.label[agent["ss_f"]] == SPEC.ss
        assert agent["tokens"] == len(REPLY.token_ids) and agent["late"] == 0
    first = timeline.events[0]["start_f"] * SAMPLES / RATE
    assert CFG["lead_in_s"][0] <= first + SAMPLES / RATE and first <= CFG["lead_in_s"][1]
    for agent, user in zip(speech[1::2], speech[2::2], strict=False):  # the next utterance: 0.3 to 4 s later
        assert 0.3 - SAMPLES / RATE <= (user[0] - agent[1]) / RATE <= 4.0
    assert CFG["room_tone_dbfs"]["stage3b"][0] <= timeline.noise_dbfs <= CFG["room_tone_dbfs"]["stage3b"][1]


def test_a_share_of_the_replies_starts_late_and_the_user_waits_for_them_in_the_room():
    cfg = CFG | {"se_offset": CFG["se_offset"] | {"late_share": 0.05}}
    rules, delays = cfg["se_offset"], {"question": [], "trailing": []}
    for seed in range(600):
        kind = "trailing" if seed % 2 else "question"
        timeline = compose(dialogue(kind=kind), np.random.default_rng(seed), cfg, SPEC)
        events = timeline.events
        delays[kind] += [agent["se_f"] - user["end_f"] for user, agent in zip(events[::2], events[1::2], strict=True)]
        for agent, user in zip(events[1::2], events[2::2], strict=False):  # the next turn waits for the reply
            assert user["start_f"] > agent["ss_f"]
    for kind, name in (("question", "clear"), ("trailing", "trailing")):
        late = [delay for delay in delays[kind] if delay > rules[name][2]]
        assert all(rules["late"][0] <= delay <= rules["late"][1] for delay in late)
        assert abs(len(late) / len(delays[kind]) - rules["late_share"]) < 0.02  # 900 replies of each kind
    # The table as shipped: SE waits longer behind a trailing turn, and a few of the turns start late (decision 0139).
    assert np.median(delays["trailing"]) > np.median(delays["question"]) and CFG["se_offset"]["late_share"] <= 0.1


def test_a_recorded_pause_is_held_as_it_is_inside_the_turn_and_draws_no_number():
    turns = [*dialogue(1), *dialogue(1)]
    plain = compose(turns, np.random.default_rng(3), CFG, SPEC)
    turns[0].natural, turns[2].natural = (0.9, 1.1), (1.5, 2.0)  # the second runs behind the speech: cut there
    held = compose(turns, np.random.default_rng(3), CFG, SPEC)
    first, second = (event for event in held.events if event["type"] == "user_turn")
    for event, seconds in ((first, (0.9, 1.1)), (second, (1.5, 1.8))):  # the speech is 0.1 to 1.8 s
        at = event["start_f"] * SAMPLES - round(0.1 * RATE)  # the clip's first sample, to a frame
        ((start, end),) = event["pause"]
        wanted = [(at + round(at_s * RATE)) // SAMPLES for at_s in seconds]
        assert abs(start - wanted[0]) <= 1 and abs(end - wanted[1]) <= 1
    assert second["pause"][0][1] == second["end_f"]  # never a frame behind the turn's last loud one
    turns[0].natural = (0.0, 0.5)  # a pause that begins before the speech begins with it
    assert compose(turns, np.random.default_rng(3), CFG, SPEC).events[0]["pause"][0][0] == first["start_f"]
    assert [{k: v for k, v in event.items() if k != "pause"} for event in held.events] == [
        {k: v for k, v in event.items() if k != "pause"} for event in plain.events
    ]  # the same draws: only the pauses are new
    assert held.label == plain.label and np.array_equal(held.user, plain.user)


def test_compose_is_the_same_for_a_seed_and_puts_every_clip_where_its_events_say():
    turns = dialogue()
    one, two = (compose(turns, np.random.default_rng(7), CFG, SPEC) for _ in range(2))
    assert one.events == two.events and np.array_equal(one.user, two.user) and one.label == two.label
    assert one.events != compose(turns, np.random.default_rng(8), CFG, SPEC).events
    se = one.events[1]["se_f"]
    start = (se + STREAM[3]["clip"]) * SAMPLES  # the clip of the reply starts on a frame, with its stream
    faded = start + len(turns[1].pcm) - round(FADE * RATE)  # every clip ends in the fade of `barge_in.cut`
    assert np.all(one.agent[start:faded] == 0.5) and one.agent[start - 1] == 0.0 and one.agent[faded + 1] < 0.5
    assert one.label[se : se + len(STREAM[0])] == STREAM[0] and one.fed[se : se + len(STREAM[1])] == STREAM[1]
    tone = 10 ** (one.noise_dbfs / 20)
    assert np.sqrt(np.mean(one.user[:4000] ** 2)) == pytest.approx(tone, rel=0.5)  # only the room before the user
    assert np.sqrt(np.mean(one.user**2)) > 0.1 and one.events[0]["pause"] == []


def test_a_thinking_pause_makes_the_silence_of_its_place_as_long_as_drawn_with_the_room_of_the_clip():
    always = CFG | {"thinking_pause": {"prob": 1.0, "dur_s": [1.0, 1.0]}}
    quiet = always | {"room_tone_dbfs": {"stage3b": [-120.0, -120.0]}}
    pcm = 0.002 * np.random.default_rng(0).standard_normal(round(2.0 * RATE)).astype(np.float32)  # the room
    pcm[round(0.1 * RATE) : round(0.9 * RATE)] += 0.25  # speech from 0.1 to 1.8 s, silent from 0.9 to 1.1 s
    pcm[round(1.1 * RATE) : round(1.8 * RATE)] += 0.25

    def turns(cut):
        return [Turn("user", "question", pcm, (0.1, 1.8), cut=cut), dialogue(1)[1]]

    plain = compose(turns(None), np.random.default_rng(3), quiet, SPEC)
    paused = compose(turns([(0.9, 1.1)]), np.random.default_rng(3), quiet, SPEC)
    ((start, end),), event = paused.events[0]["pause"], paused.events[0]
    assert end - start in (12, 13) and event["start_f"] < start and end < event["end_f"]  # 1 s in all
    assert event["end_f"] - plain.events[0]["end_f"] == 10  # 0.8 s more: the reply waits for the end of the turn
    inside = paused.user[(start + 1) * SAMPLES : end * SAMPLES]
    assert np.sqrt(np.mean(inside**2)) == pytest.approx(0.002, rel=0.2) and not np.any(inside == 0.0)  # no zeros
    assert paused.events[1]["se_f"] >= event["end_f"]
    never = compose(
        turns([(0.9, 1.1)]),
        np.random.default_rng(3),
        always | {"thinking_pause": {"prob": 0.0, "dur_s": [1.0, 1.0]}},
        SPEC,
    )
    assert never.events[0]["pause"] == []
    # A silence as long as drawn stays as it is; a clip without room outside its speech gives that of its silence.
    long = compose(turns([(0.5, 1.6)]), np.random.default_rng(3), quiet, SPEC)
    assert long.events[0]["end_f"] == plain.events[0]["end_f"] and len(long.events[0]["pause"]) == 1
    loud = np.full(RATE, 0.25, np.float32)
    loud[10800:13200] = 0.001  # the middle half of the silence from 9600 to 14400, what `played` gives of it
    assert played(loud, (0, RATE), (9600, 14400))[1] == (10800, 13200)
    assert np.all(room(loud, (0, RATE), (9600, 14400), 5000) == np.float32(0.001))


def test_a_loud_place_gets_no_pause_and_every_later_number_is_drawn_as_without_it():
    def moved(event, frames):  # the event with every frame `frames` later
        pause = [[first + frames, last + frames] for first, last in event.get("pause", [])]
        return {k: v + frames if k.endswith("_f") else pause if k == "pause" else v for k, v in event.items()}

    paused = 0
    for seed in range(60):
        for chosen in (None, 1):  # drawn among the two places, or the writer's place: always
            turns = dialogue(3, cut=[(0.9, 1.1), (0.4, 0.5)])
            turns[0] = dataclasses.replace(turns[0], chosen=chosen)
            quiet = compose(turns, np.random.default_rng(seed), CFG, SPEC)
            turns[0] = dataclasses.replace(turns[0], loud=(0, 1))
            loud = compose(turns, np.random.default_rng(seed), CFG, SPEC)
            frames = quiet.events[0]["end_f"] - loud.events[0]["end_f"]  # the pause that the loud turn does not make
            paused += frames > 0
            assert loud.events[0]["pause"] == [] and loud.noise_dbfs == quiet.noise_dbfs
            assert [moved(event, frames) for event in loud.events[1:]] == quiet.events[1:]  # the same delays, pauses
    assert paused >= 60  # every chosen turn, and some drawn ones


def test_a_drawn_place_that_is_loud_gets_no_pause_and_the_quiet_one_does():
    found = []
    for seed in range(600):
        turns = dialogue(1, cut=[(0.9, 1.1), (0.4, 0.5)])
        turns[0] = dataclasses.replace(turns[0], loud=(1,))  # the second place loud, no place chosen
        event = compose(turns, np.random.default_rng(seed), CFG, SPEC).events[0]
        found.append(event["pause"] and event["pause"][0][0] - event["start_f"])  # frames behind its start
    paused = [frames for frames in found if frames]
    assert set(paused) == {10}  # behind the first place (0.9 s) when it is drawn, never behind the loud one (0.4 s)
    assert abs(len(paused) / 600 - CFG["thinking_pause"]["prob"] / 2) < 0.05  # the first is drawn half the time


def test_the_room_of_a_clip_keeps_away_from_its_speech_where_the_aligner_is_a_step_off():
    floor = 0.002 * np.random.default_rng(1).standard_normal(round(3.0 * RATE)).astype(np.float32)
    pcm = floor.copy()
    pcm[round(0.4 * RATE) : round(1.6 * RATE)] += 0.25  # speech from 0.4 to 1.6 s, the room to 3.0 s
    for start, end in ((0.4, 1.52), (0.48, 1.6), (0.48, 1.52)):  # the aligner's first or last word a step off
        filled = room(pcm, (round(start * RATE), round(end * RATE)), (0, 0), 2 * RATE)
        assert np.abs(filled).max() < 0.02  # no syllable of the speech in it, only the room
    short = floor.copy()  # less than ROOM s outside the speech: the middle of the silence that is lengthened
    short[round(0.05 * RATE) : round(2.95 * RATE)] += 0.25
    short[round(1.0 * RATE) : round(1.4 * RATE)] = floor[round(1.0 * RATE) : round(1.4 * RATE)]
    filled = room(short, (round(0.05 * RATE), round(2.95 * RATE)), (round(1.0 * RATE), round(1.4 * RATE)), RATE)
    assert np.abs(filled).max() < 0.02


def test_room_tone_has_its_level_and_its_seed():
    tone, level = room_tone(5 * RATE, np.random.default_rng(1), -75.0, -45.0)
    assert tone.dtype == np.float32 and len(tone) == 5 * RATE and -75.0 <= level <= -45.0
    assert 20 * np.log10(np.sqrt(np.mean(tone**2))) == pytest.approx(level, abs=0.01)
    again, _ = room_tone(5 * RATE, np.random.default_rng(1), -75.0, -45.0)
    assert np.array_equal(tone, again) and not np.array_equal(
        tone, room_tone(5 * RATE, np.random.default_rng(2), -75, -45)[0]
    )


def test_with_every_new_setting_off_a_composition_is_the_one_of_main():
    # Made with `as_before((0.9, 1.1))` by the code of main at 2c1b24b, before M7-C8: a pause place was one silence.
    made = as_before([(0.9, 1.1)])
    assert [digest for digest, *_ in made] == MAIN
    np.testing.assert_allclose([sums for _, *sums in made], SUMS, rtol=1e-6)


def test_a_chosen_place_always_pauses_there_and_the_others_at_a_drawn_place():
    places = [(0.9, 1.1), (0.4, 0.5)]  # the longest silence first; the writer chose the second
    found = {"chosen": [], "drawn": []}
    for seed in range(600):
        for name in found:
            turns = dialogue(1, cut=places)
            turns[0] = dataclasses.replace(turns[0], chosen=1 if name == "chosen" else None)
            event = compose(turns, np.random.default_rng(seed), CFG, SPEC).events[0]
            found[name].append(event["pause"] and event["pause"][0][0] - event["start_f"])  # frames behind its start
    drawn = [frames for frames in found["drawn"] if frames]
    assert set(found["chosen"]) <= {3, 4}  # always, behind the word the writer chose: 0.3 s behind the speech
    assert abs(len(drawn) / 600 - CFG["thinking_pause"]["prob"]) < 0.05 and set(drawn) <= {3, 4, 10}
    assert abs(sum(frames < 10 for frames in drawn) / len(drawn) - 0.5) < 0.15  # either place
    longest = CFG | {"thinking_pause": CFG["thinking_pause"] | {"drawn": False}}
    for seed in range(40):  # without the switch: the longest silence, and a chosen place is like any other
        turns = dialogue(1, cut=places)
        plain = compose(turns, np.random.default_rng(seed), longest, SPEC).events[0]["pause"]
        for chosen in (0, 1):
            turns[0] = dataclasses.replace(turns[0], chosen=chosen)
            assert compose(turns, np.random.default_rng(seed), longest, SPEC).events[0]["pause"] == plain
