"""Tests of the script of the head for the mouth (docs/spec/07-serving.md, "The head"): the rule that confirms a
script, and the feed, on a stand-in head and a stand-in mouth."""

import json
import random
from pathlib import Path

import numpy as np
import pytest

from saplex.serve.engines import head as heads
from saplex.serve.engines import script
from saplex.serve.engines.script import CONFIRMED, END, LATE, LIKELY, SCRIPT, Turn
from saplex.stream import Spec

FRAME = np.zeros(1920, np.float32)
SLICE = 0.01  # what a slice of the stand-in head and a position of the stand-in mouth take


class Head:
    """A stand-in for `heads.Head`: a slice for every window and for the rest of a turn, then a token a slice.
    The first token of a script is the number of frames that it was written from, the others count up."""

    def __init__(self, clock, tokens=4, broken=False):
        self.clock, self.tokens, self.broken = clock, tokens, broken
        self.written, self.done, self.did, self.heard = [], False, [], 0

    def forget(self):
        self.heard = 0

    clear = forget

    def turn(self):
        self.did.append("turn")
        self.heard = 0
        yield from ()

    def _slice(self, kind):
        yield kind
        self.clock[0] += SLICE

    def listen(self, wave, rate):
        yield from self._slice("hear")
        self.heard += len(wave) // len(FRAME)
        self.did.append(("listen", self.heard))

    def answer(self, wave, most, rate):
        yield from self._slice("hear")
        if self.broken:
            raise RuntimeError("a slice of the head")
        frames = self.heard + len(wave) // len(FRAME)
        self.did.append(("answer", frames))
        for token in range(self.tokens):
            yield from self._slice("step")
            self.written.append(frames + token)
        self.done = True


def converse(events, slices=2, room=1000, prefill=True, **head):
    """A conversation of the stand-ins, a character of `events` a frame: S, the user speaks; a dot, the user is
    quiet; D and Z, as a dot and as S, and the mouth delegates in its step. `slices` is how many slices fit
    between two steps (a number, or one for every frame). Returns the `Beside` and the positions fed by frame."""
    clock = [0.0]

    def feed(token):
        clock[0] += SLICE

    one = heads.Beside(Head(clock, **head), feed, 24000, prefill)
    one.start(room)
    one.costs = dict.fromkeys(heads.TIMED, SLICE)
    for k, event in enumerate(events):
        one.hear(FRAME, event in "SZ")
        one.asked = event in "DZ"
        one.work(clock[0] + SLICE * (slices if isinstance(slices, int) else slices[k]) + 1e-9, lambda: clock[0])
    return one, one.fed


def test_the_kinds_are_timed_on_turns_of_noise_before_the_first_conversation():
    clock, fed = [0.0], []
    one = heads.Beside(Head(clock), fed.append, 24000)
    assert set(one.costs.values()) == {0.0}
    one.warm(np.zeros(heads.WINDOW * 1920, np.float32))
    turns, most = heads.DRY
    # Every length of the rest of a turn once, then each turn is a window that is heard and answered from a
    # window more: 200 frames, four tokens. Nothing of the scripts before is fed.
    lengths = [("answer", frames) for frames in range(1, heads.WINDOW + 1)]
    assert one.head.did == lengths + [("listen", 100), ("answer", 200)] * turns
    assert fed == [SCRIPT, 200, 201, 202, 203, CONFIRMED] * turns
    # Only the turns are timed. A kind that the head did not show costs what the dearest does.
    counts = {kind: len(seconds) for kind, seconds in one.seen.items()}
    assert counts == {"mel": 0, "hear": 2 * turns, "read": 0, "step": 4 * turns, "part": 0, "feed": 6 * turns}
    assert 0 < one.costs["hear"] and one.costs["mel"] == max(one.costs.values())
    assert (one.turn, one.fed, one.jobs, one.room, one.dead) == (Turn(), [], [], 0, False)  # as a conversation starts
    costs = dict(one.costs)
    one.seen["hear"].extend([9.0] * 50)  # slow slices of a conversation
    one.start(100)
    assert one.costs == costs


def scripts(fed):
    """The scripts among the positions `fed`: for each SCRIPT, the tokens behind it and whether CONFIRMED ends
    them. A token outside a script, or a CONFIRMED without one, fails."""
    found = []
    for _, token in fed:
        if token == SCRIPT:
            found.append([[], False])
        else:
            assert found and not found[-1][1]
            if token == CONFIRMED:
                found[-1][1] = True
            else:
                found[-1][0].append(token)
    return [tuple(one) for one in found]


def test_a_turn_that_is_delegated_behind_its_end_gets_its_script_between_the_markers():
    one, fed = converse("SSSSSS" + "." * 9 + "D" + "." * 6)
    # The head starts to write at the third quiet frame, from the six frames of speech and the three behind them.
    assert one.head.did == ["turn", ("answer", 9)]
    assert scripts(fed) == [([9, 10, 11, 12], True)]
    assert [frame for frame, _ in fed] == [17, 17, 18, 18, 19, 19]  # two positions a frame, from the delegation on


def test_a_turn_that_is_delegated_while_the_user_speaks_is_written_at_its_first_quiet_frame():
    one, fed = converse("SSSZSS" + "." * 12)
    assert one.head.did == ["turn", ("answer", 7)]
    assert scripts(fed) == [([7, 8, 9, 10], True)]
    # Nothing is fed before the turn has ended, at the eighth quiet frame; the script waits whole.
    assert [frame for frame, _ in fed] == [14, 14, 15, 15, 16, 16]


def test_a_script_is_fed_as_it_is_written_and_confirmed_when_it_is_whole():
    _, fed = converse("SSSZ" + "." * 30, slices=1, tokens=6)
    # One slice a frame: the head hears at the first quiet frame and writes a token at each of the next six. At
    # the eighth the turn has ended, and the mouth gets a position a frame.
    assert scripts(fed) == [([5, 6, 7, 8, 9, 10], True)]
    assert [frame for frame, _ in fed] == [12, 13, 14, 15, 16, 17, 18, 19]


def test_a_script_from_a_part_of_the_turn_is_thrown_away_when_the_user_goes_on():
    one, fed = converse("SSSS" + "...." + "SSS" + "." * 7 + "D" + "." * 8)
    # The head had written from eight frames when the user went on; the script that counts is of all 14.
    assert one.head.did == ["turn", ("answer", 7), ("answer", 14)]
    assert scripts(fed) == [([14, 15, 16, 17], True)]
    assert min(frame for frame, _ in fed) == 20  # the eighth quiet frame behind the last loud one is frame 19


def test_nothing_is_fed_for_a_turn_that_the_mouth_does_not_delegate():
    one, fed = converse("SSSS" + "." * 30 + "SSS" + "." * 30)
    assert fed == []
    assert one.head.did == ["turn", ("answer", 7), "turn", ("answer", 6)]  # the head writes: the next turn has it


def test_a_delegation_before_anybody_has_spoken_is_not_carried_into_the_first_turn():
    _, fed = converse("D" + "." * 750 + "S" * 10 + "." * 30)
    assert fed == []
    _, fed = converse("D" + "." * 5 + "SSZ" + "." * 20)  # delegated again in the turn: answered
    assert len(fed) == 6


def test_a_barge_in_while_the_mouth_reads_starts_a_turn_that_must_be_delegated_again():
    events = "SSSS" + "." * 8 + "D" + "." * 5 + "SSS" + "." * 12
    assert scripts(converse(events)[1]) == [([7, 8, 9, 10], True)]
    assert scripts(converse(events + "D" + "." * 5)[1]) == [([7, 8, 9, 10], True), ([6, 7, 8, 9], True)]


def test_a_turn_goes_on_behind_a_script_that_was_not_whole_and_takes_the_delegation():
    one, fed = converse("SSSZ" + "." * 12 + "SSS" + "." * 30, slices=1, tokens=9)
    first, second = scripts(fed)
    assert first == ([5, 6, 7, 8], False)  # what was fed of the first script when the user spoke again
    # The stopped script is no turn before (no second "turn"): the next is of both parts, the 4 frames and their
    # 7 quiet ones, then the 3 and 1. The mouth still waits: no second delegation.
    assert one.head.did == ["turn", ("answer", 5), ("answer", 15)]
    assert second == ([15, 16, 17, 18, 19, 20, 21, 22, 23], True)
    # One slice a frame: once the mouth has what was written, a token is written in one frame and fed in the next.
    assert [frame for frame, _ in fed[-5:]] == [33, 35, 37, 39, 40]


def test_a_whole_script_stays_the_turn_before_and_stopped_ones_leave_nothing():
    # Not delegated, so nothing is fed: the head writes from the third quiet frame, a token a frame.
    one, _ = converse("SSSS" + "." * 30 + "SSS" + "." * 30, slices=1)
    assert one.head.did == ["turn", ("answer", 7), "turn", ("answer", 6)]  # whole: the turn before, as it was
    # Two stops in a row: each script is of everything the user has said since the last whole one.
    one, _ = converse("SSSS" + "." * 9 + "SSS" + "." * 9 + "SS" + "." * 30, slices=1, tokens=9)
    assert one.head.did == ["turn", ("answer", 7), ("answer", 4 + 7 + 3 + 3), ("answer", 4 + 7 + 3 + 7 + 2 + 3)]
    assert one.head.written == list(range(26, 35)) and one.head.done
    # A stop, then silence: one loud frame stops the script, and the next is of the turn with that frame.
    one, _ = converse("SSSS" + "." * 9 + "S" + "." * 30, slices=1, tokens=9)
    assert one.head.did == ["turn", ("answer", 7), ("answer", 4 + 7 + 1 + 3)] and one.head.done
    # The user speaks after all of it: the whole script closes the turn, of both parts.
    one, _ = converse("SSSS" + "." * 9 + "SSS" + "." * 30 + "SS" + "." * 30, slices=1, tokens=9)
    assert one.head.did == ["turn", ("answer", 7), ("answer", 17), "turn", ("answer", 5)]
    # A turn that goes on is capped as any other: over CAP frames with its parts, it gets no script and ends.
    events = "SSSS" + "." * 9 + "S" * script.CAP + "." * 30 + "SS" + "." * 30
    one, _ = converse(events, slices=1, tokens=9)
    assert [did for did in one.head.did if did[0] != "listen"] == ["turn", ("answer", 7), "turn", ("answer", 5)]


def test_a_head_that_fails_feeds_nothing_and_holds_nobody_up(caplog):
    one, fed = converse("SSSZ" + "." * 20 + "SSSZ" + "." * 20, broken=True)
    assert fed == [] and one.dead and one.jobs == []
    assert [record.message for record in caplog.records] == ["the head failed: it is off until the conversation ends"]
    one.start(1000)  # the next conversation has its head again
    assert not one.dead


def test_a_script_that_is_not_confirmed_in_time_is_given_up():
    slow = [0] * (4 + END + LATE) + [2] * 30  # no slice fits for the frames that the mouth waits
    one, fed = converse("SSSZ" + "." * (END + LATE + 29), slices=slow)
    assert fed == [] and one.turn.waited == LATE + 1 and not one.turn.asked
    # A slow head that had begun: the script stays open, and the next turn must be delegated again.
    slow = [2] * (4 + END + 2) + [0] * LATE + [2] * 60
    _, fed = converse("SSSZ" + "." * (END + LATE + 31) + "SS" + "." * 20, slices=slow, tokens=30)
    assert [whole for _, whole in scripts(fed)] == [False]


def test_a_turn_of_more_than_the_cap_gets_no_script():
    one, fed = converse("Z" + "S" * script.CAP + "." * 20)
    assert fed == [] and ("answer", script.CAP) not in one.head.did
    assert [did for did in one.head.did if did != "turn"] == [("listen", 100 * k) for k in range(1, 5)]
    assert len(one.heard) == 0  # no frame of the turn waits for a head that will not hear it


def test_the_head_hears_whole_windows_while_the_user_speaks_and_without_prefill_when_it_writes():
    events = "S" * 230 + "." * 3
    during, _ = converse(events[:201])
    assert during.head.did == ["turn", ("listen", 100), ("listen", 200)] and len(during.heard) == 1
    late, _ = converse(events[:231], prefill=False)
    assert late.head.did == ["turn"] and len(late.heard) == 231
    for prefill in (True, False):
        one, _ = converse(events + "." * 3, prefill=prefill)
        assert one.head.did == ["turn", ("listen", 100), ("listen", 200), ("answer", 233)]


def test_no_script_is_begun_when_the_cache_of_the_mouth_has_no_room_for_a_whole_one(caplog):
    one, fed = converse("SSSZ" + "." * 20, room=heads.MOST + 1)
    assert fed == [] and one.dead
    _, fed = converse("SSSZ" + "." * 20, room=heads.MOST + 2)
    assert len(fed) == 6


def test_a_turn_moves_on_frame_by_frame():
    turn, act = script.advance(Turn(), False, True, False)  # a delegation before anybody has spoken: dropped
    assert (turn, act) == (Turn(), None)
    turn, act = script.advance(turn, True, True, False)
    assert (turn, act) == (Turn(frames=1, asked=True), "open")
    turn, act = script.advance(turn, False, False, False)
    assert (turn, act) == (Turn(frames=2, quiet=1, asked=True, script=True), "write")
    assert script.feed(turn, [5], True) == (turn, None)  # the turn has not ended
    turn = turn._replace(quiet=END)
    turn, token = script.feed(turn, [5], True)
    assert (token, turn.sent) == (SCRIPT, 1)
    assert script.feed(turn, [], False) == (turn, None)  # nothing is written yet
    turn, token = script.feed(turn, [5], False)
    assert (token, turn.sent) == (5, 2) and script.feed(turn, [5], False) == (turn, None)
    # The user speaks again. The script is not whole: the turn goes on, and its script will be fed from SCRIPT.
    assert script.advance(turn, True, False, False) == (Turn(frames=3, asked=True), "drop")
    # It is whole, or the turn has none (over CAP): a new turn, which takes a delegation without an answer.
    assert script.advance(turn, True, False, True) == (Turn(frames=1, asked=True), "open")
    assert script.advance(turn._replace(script=False), True, False, False) == (Turn(frames=1, asked=True), "open")
    turn, token = script.feed(turn, [5], True)
    assert token == CONFIRMED and not turn.asked
    assert script.feed(turn, [5], True) == (turn, None)
    again, act = script.advance(turn, False, True, True)  # one script a turn: a second delegation is not answered
    assert act is None and not again.asked and script.feed(again, [5], True) == (again, None)


@pytest.mark.parametrize("seed", range(120))  # 15 confirmed scripts are of a turn that went on behind a stopped one
def test_in_any_order_of_events_the_mouth_is_fed_a_confirmed_script_of_the_whole_turn_or_none(seed, monkeypatch):
    rule, moved = script.advance, []  # the turn at every frame
    monkeypatch.setattr(script, "advance", lambda *given: moved.append(rule(*given)) or moved[-1])
    chance = random.Random(seed)
    events = ""
    while len(events) < 400:
        speech = "".join(chance.choice("SSSSZ") for _ in range(chance.choice((1, 3, 8, 40, 130))))
        quiet = "".join(chance.choice("....D") for _ in range(chance.choice((1, 2, 4, 7, 8, 9, 20, 70))))
        events += speech + quiet
    slices = [chance.choice((0, 1, 2, 3)) for _ in events]
    one, fed = converse(events, slices, tokens=chance.choice((0, 1, 5, 25)), broken=seed % 10 == 9)
    loud = [k + 1 for k, event in enumerate(events) if event in "SZ"]  # frames count from 1, as `Beside.frame`
    for frame, _ in fed:  # nothing is fed until the turn has ended
        assert not any(frame - END < at <= frame for at in loud)
    at, starts = 0, [k for k, (_, token) in enumerate(fed) if token == SCRIPT]
    for (tokens, whole), start in zip(scripts(fed), starts, strict=True):
        frame = fed[start + len(tokens) + whole][0]  # where the script was fed to its end, or left
        last = max(at for at in loud if at <= frame)
        first = last
        while first - 1 in loud or any(first - END <= at < first for at in loud):  # back to where the turn began
            first -= 1
        if whole:  # all of the script, written from every frame of the turn and the quiet ones behind it
            assert len(tokens) == one.head.tokens
            heard = moved[last - 1][0].frames  # the turn began at `first`, or before a script that was not whole
            assert not tokens or last - first + 1 <= heard < tokens[0] <= heard + LIKELY
            assert any(event in "DZ" for event in events[at:frame])  # and the mouth had asked for it
            at = frame - 1  # a delegation in the step before the script was confirmed is one for the next turn
    assert not one.dead or seed % 10 == 9


@pytest.mark.parametrize(
    ("text", "fact"),
    [
        ("3時に出ます。", True),
        ("１５分です。", True),
        ("二十人です。", True),
        ("三人で行きました。", True),  # one numeral before a counter
        ("田中さんです。", True),
        ("それはカレーですね。", True),  # a loan word: the net delegates too often, never too seldom
        ("はい、そうですね。", False),
        ("一緒に行きましょう。", False),
        ("お母さんは元気です。", False),
        ("", False),
    ],
)
def test_the_safety_net_takes_a_number_a_time_or_a_name_in_the_script(text, fact):
    assert script.must(script.Turn(frames=9, quiet=4, script=True), text) == fact


def test_the_safety_net_holds_while_the_script_is_of_the_whole_turn_and_the_turn_was_not_delegated():
    turn, text = script.Turn(frames=9, quiet=4, script=True), "3時です。"
    assert script.must(turn, text) and script.must(turn._replace(quiet=40), text)  # until the user speaks again
    assert not script.must(turn._replace(script=False), text)  # the user goes on, or a new turn: no script of it
    assert not script.must(turn._replace(asked=True), text)  # delegated: the mouth waits for the script
    assert not script.must(turn._replace(sent=1), text)  # the script is fed, or was: the mouth reads it
    assert not script.must(turn._replace(waited=script.LATE + 1), text)  # given up: the mouth answers by itself
    assert not script.must(script.Turn(), text)  # nobody has spoken


def test_the_talker_reads_pad_for_the_token_that_delegates():
    table = json.loads((Path(__file__).parents[2] / "data" / "talker_canon_ja.json").read_text(encoding="utf-8"))
    assert table["c1"][str(script.DELEGATE)] == ["PAD", Spec.from_first_id().pad]
