import json

import numpy as np
import pytest
from test_streams import REPLY, SPEC

from saplex.datagen import basis
from saplex.datagen.schema import DialogueMeta, TokenTiming, Utterance
from saplex.datagen.streams import FRAME, LEAD, build_stream
from saplex.datagen.timeline import RATE, SAMPLES
from saplex.stream import replay

# A made-up conversation of 120 s with the speakers 0, 1 and 2.
BY = {
    0: [(2.0, 5.0), (20.0, 24.0), (30.0, 31.0)],
    1: [(5.4, 12.0), (24.5, 29.0), (40.0, 52.0), (70.0, 75.0), (100.0, 102.0)],
    2: [(50.0, 54.0)],
}


def name(folder, stem, key):
    return f"ja/audio/{folder}/{stem}.spk_{key}.flac"


# Made-up folders: f0 has two pieces of the same two persons, f1 two groups _c1 and _c2 of one range that share a
# person, f5 shares a person with f6, and f6, f7, f8 share the person "hub".
FOLDERS = {
    "f0": [("x_0_600", "ka"), ("x_0_600", "kb"), ("x_700_900", "ka"), ("x_700_900", "kb")],
    "f1": [("x_0_500_c1", "kc"), ("x_0_500_c1", "kd"), ("x_0_500_c2", "kc"), ("x_0_500_c2", "ke")],
    "f2": [("x_0_400", "kf"), ("x_0_400", "kg")],
    "f3": [("x_0_400", "kh"), ("x_0_400", "ki")],
    "f4": [("x_0_400", "kj"), ("x_0_400", "kk")],
    "f5": [("x_0_400", "kl"), ("x_0_400", "km")],
    "f6": [("x_0_400", "km"), ("x_0_400", "hub")],
    "f7": [("x_0_400", "kn"), ("x_0_400", "hub")],
    "f8": [("x_0_400", "ko"), ("x_0_400", "hub")],
}
NAMES = [name(folder, stem, key) for folder, files in FOLDERS.items() for stem, key in files]
KEYS = {key for files in FOLDERS.values() for _, key in files}


def test_the_index_numbers_pieces_and_persons_and_holds_out_the_folders_that_share_the_fewest_persons():
    found = basis.index(NAMES)
    entries = found["conversations"]
    assert sorted(map(int, entries)) == list(range(11)) and basis.index(NAMES[::-1]) == found
    assert sum(len(entry["tracks"]) for entry in entries.values()) == len(NAMES)
    by_name = {track: int(who) for entry in entries.values() for who, track in entry["tracks"].items()}
    numbers = {key: {by_name[n] for n in NAMES if n.endswith(f".spk_{key}.flac")} for key in KEYS}
    assert all(len(found_) == 1 for found_ in numbers.values())  # one person, one number everywhere
    number = {key: found_.pop() for key, found_ in numbers.items()}
    assert sorted(number.values()) == list(range(len(KEYS)))
    f0 = [entry for entry in entries.values() if entry["folder"] == "f0"]
    assert len(f0) == 2 and set(f0[0]["tracks"]) == set(f0[1]["tracks"]) == {str(number["ka"]), str(number["kb"])}
    assert sum(entry["folder"] == "f1" for entry in entries.values()) == 2  # _c1 and _c2 are two pieces
    held = {entry["folder"] for entry in entries.values() if entry["held"]}
    assert held == {"f0", "f1", "f2", "f3", "f4", "f5"} and basis.HELD == 6
    assert all(entry["held"] == (entry["folder"] in held) for entry in entries.values())
    assert basis.held_speakers(found) == sorted({number[key] for folder in held for _, key in FOLDERS[folder]})
    plain = json.dumps([{**entry, "folder": None, "tracks": list(entry["tracks"])} for entry in entries.values()])
    assert not [key for key in KEYS if key in plain]  # only the folder and the file names carry a key


def test_the_index_refuses_a_file_without_a_key_and_a_person_twice_in_one_piece():
    for names in ([*NAMES, "ja/audio/f9/x_0_400.flac"], [*NAMES, NAMES[0]], [*NAMES, name("f9", "x_0_1", "")]):
        with pytest.raises(ValueError) as error:
            basis.index(names)
        assert "f9" not in str(error.value) and "ka" not in str(error.value)


def test_a_held_out_conversation_never_reaches_the_builder():
    basis.refuse({"held": False})
    with pytest.raises(ValueError, match="held out"):
        basis.refuse({"held": True})


def test_the_weight_is_one_for_short_turns_and_falls_for_long_ones():
    assert [basis.weight(n) for n in (1, 2, 8)] == [1.0, 1.0, 1.0]
    assert basis.weight(16) == 0.5 and basis.weight(400) == basis.FLOOR


def test_turns_merge_close_segments():
    assert basis.turns([(5.0, 6.0), (1.0, 2.0), (2.3, 3.0)]) == [(1.0, 3.0), (5.0, 6.0)]


def test_stretches_are_two_party_and_cut_at_a_third_speaker_and_at_idle_time():
    found, used = basis.windows(BY, 0, 1, 120.0)
    # 2-12 s and 20-31 s are 8 s apart (idle); the user's turn at 40-52 s meets a third speaker's at 50-54 s
    assert found == [(12, 163), (237, 400)]
    assert used["used"] == pytest.approx(25.0, abs=0.2)
    assert used["too short or one-sided"] > 0 and used["three speakers or an overlap"] > 0


def test_a_long_overlap_and_the_cuts_end_a_stretch():
    both = {0: [(2.0, 10.0)], 1: [(5.0, 14.0)], 2: []}  # 5 s at once, both long
    assert basis.windows(both, 0, 1, 30.0) == ([], {"three speakers or an overlap": 17.0, **UNUSED})
    two = {0: [(2.0, 5.0), (14.0, 16.0)], 1: [(5.5, 9.0), (10.0, 13.0)], 2: []}
    assert len(basis.windows(two, 0, 1, 30.0)[0]) == 1
    assert len(basis.windows(two, 0, 1, 30.0, cuts=[(9.2, 9.8)])[0]) == 0  # the parts are under MIN_S


def test_no_frame_of_a_stretch_holds_a_cut():
    # 0 and 1 take turns every 3 s; the cuts lie in two pauses, the second one's ends on the frame grid, where float
    # division puts 35.52 a little behind frame 444 and 35.76 a little before frame 447
    by = {0: [(6.0 * k, 6.0 * k + 2.0) for k in range(20)], 1: [(6.0 * k + 3.0, 6.0 * k + 5.0) for k in range(20)]}
    cuts = [(14.2, 14.7), (35.52, 35.76)]
    found = basis.windows(by, 0, 1, 130.0, cuts=cuts)[0]
    assert found[:3] == [(0, 177), (184, 444), (447, 1163)]
    assert all(basis.meets((b * FRAME, s * FRAME), cut) < 1e-9 for b, s in found for cut in cuts)


UNUSED = {"too short or one-sided": 0.0, "used": 0.0}


def spoken(frame, built, seconds, end):
    pcm = np.full(round(seconds * RATE), 0.5, np.float32)
    return {"frame": frame, "stream": built[0], "pcm": pcm, "onsets": built[1], "end": end}


# The same reply with no long silence: the groups are 一人で, 東京に and 行く。
TIMES = TokenTiming([0.16, 0.56, 0.9, 0.9, 1.4, 1.8, 2.2], [2, 5], [1, 4], [], 1.0)
STREAM = (build_stream(REPLY, TIMES, SPEC, {}), TIMES.onset_s)
AH = (
    build_stream(
        Utterance("agent", "うん", "ウン", [21], "backchannel", "x"), TokenTiming([0.16], [], [], [], 1.0), SPEC, {}
    ),
    [0.16],
)


def test_lay_makes_a_legal_stream_with_a_backchannel_a_barge_in_and_the_weights():
    frames = 300
    user = np.zeros(frames * SAMPLES, np.float32)
    # the user speaks from 2.3 s over the agent's turn (it sounds from 1.76 s): the agent yields at a later group
    one = basis.lay(
        frames,
        user,
        [spoken(20, STREAM, 3.0, 2.8), spoken(75, AH, 0.6, 0.5)],
        [(2.3, 8.0), (14.0, 14.5)],
        SPEC,
    )
    assert not replay(one["label"], one["fed"], SPEC) and one["dropped"] == []
    kinds = [event["type"] for event in one["events"]]
    assert kinds == ["agent_turn", "barge_in", "user_turn", "agent_backchannel", "user_turn"]
    turn, barge, _, back, _ = one["events"]
    assert (
        turn["yielded"] and turn["tokens"] < 7 and turn["weight"] == 1.0 and one["heard"] == {"0": [turn["tokens"]] * 2}
    )
    assert (
        barge["user_f"] == int(2.3 / FRAME) and barge["cut_f"] == turn["ss_f"] and turn["ss_f"] - barge["user_f"] >= 4
    )
    assert back["weight"] == 1.0 and back["se_f"] > barge["cut_f"]
    assert one["agent"][: 20 * SAMPLES].max() == 0.0 and one["agent"][turn["ss_f"] * SAMPLES + 4 * SAMPLES :].max() > 0
    assert sum(kind == 5 for kind in one["cls"]) == 2  # one SE for each turn
    # nothing of the agent follows the last user turn (14.0-14.5 s): the record ends one frame behind it
    assert len(one["label"]) == len(one["fed"]) == len(one["cls"]) == 183 and len(one["user"]) == 183 * SAMPLES


def test_a_short_user_turn_over_the_agent_is_an_aizuchi_and_a_turn_too_close_is_dropped():
    user = np.zeros(300 * SAMPLES, np.float32)
    one = basis.lay(300, user, [spoken(20, STREAM, 3.0, 2.8), spoken(24, STREAM, 3.0, 2.8)], [(3.0, 3.6)], SPEC)
    assert one["dropped"] == [24] and not replay(one["label"], one["fed"], SPEC)
    assert [event["type"] for event in one["events"]] == ["agent_turn", "user_aizuchi"]
    assert not one["events"][0]["yielded"] and one["events"][0]["tokens"] == 7 and one["heard"] == {}


def test_a_record_ends_before_the_se_of_an_agent_turn_behind_it_and_behind_its_last_user_turn():
    assert basis.kept(100, []) == 100 and basis.kept(100, [96, 120]) == 96 - LEAD - 2  # the SE behind the stretch
    user = [{"type": "user_turn", "start_f": 10, "end_f": 50}]
    assert basis.kept(100, (), user) == 51  # nothing shows what the agent did after the user's end
    assert basis.kept(100, (), [*user, {"type": "agent_backchannel", "se_f": 60, "ss_f": 62}]) == 100
    assert basis.kept(100, (), [*user, {"type": "agent_turn", "se_f": 40, "ss_f": 70}]) == 100  # it speaks on
    assert basis.kept(100, (), [{"type": "agent_turn", "se_f": 5, "ss_f": 30}, *user]) == 51
    assert basis.kept(100, (), [{"type": "user_turn", "start_f": 10, "end_f": 100}]) == 100  # speaks to the end


def test_the_end_behind_the_last_user_turn_at_its_boundaries():
    user = [{"type": "user_turn", "start_f": 10, "end_f": 50}]
    # an SS on the user's last frame reaches nothing past it; one a frame behind does, and the turn stays whole
    assert basis.kept(100, (), [*user, {"type": "agent_backchannel", "se_f": 45, "ss_f": 50}]) == 51
    assert basis.kept(100, (), [*user, {"type": "agent_turn", "se_f": 40, "ss_f": 51}]) == 100
    # an aizuchi under the agent's last turn is the last user turn
    under = [{"type": "agent_turn", "se_f": 55, "ss_f": 60}, {"type": "user_aizuchi", "start_f": 58, "end_f": 62}]
    assert basis.kept(100, (), [*user, *under]) == 63


def test_the_events_of_a_stretch_are_those_of_the_schema():
    user = np.zeros(300 * SAMPLES, np.float32)
    one = basis.lay(300, user, [spoken(20, STREAM, 3.0, 2.8)], [(2.3, 8.0)], SPEC)
    args = ("bs-001-000", "train", ["4a"], 1, 300, "persona_ja", "bs-001a", "bs-001b", -60.0)
    assert DialogueMeta(*args, one["events"], one["heard"], {}, basis.RIGHTS).events == one["events"]


def row(key, start, end, words, text="x"):
    return {"speaker": key, "start": start, "end": end, "text": text, "words": words}


def said(*timed):
    return [{"word": word, "start": start, "end": start + 0.2} for word, start in timed]


# Made-up pieces for the reader: g0/y_0_300 with two speakers, whose rows overlap and one has no length, and the
# two groups of g1, _c1 with three speakers and _c2 with two, that share the person pc.
PIECES = {("g0", "y_0_300"): ("pa", "pb"), ("g1", "y_0_500_c1"): ("pa", "pc", "pd"), ("g1", "y_0_500_c2"): ("pc", "pe")}
SEGMENTS = [
    {
        "tracks": {"pa": name("g0", "y_0_300", "pa"), "pb": name("g0", "y_0_300", "pb")},
        "transcript": [
            row("pb", 5.0, 7.0, said(("はい", 5.0))),
            row("pa", 1.0, 3.0, said(("今日", 1.0), ("は", 1.4))),
            row("pa", 2.5, 4.0, said(("晴れ", 2.6))),
            row("pa", 6.0, 6.0, []),
        ],
    },
    {
        "tracks": {k: name("g1", "y_0_500_c1", k) for k in PIECES["g1", "y_0_500_c1"]},
        "transcript": [
            row("pd", 0.5, 1.0, said(("うん", 0.5))),
            row("pa", 2.0, 3.0, said(("そう", 2.0))),
            row("pc", 4.0, 5.0, []),
        ],
    },
    {"tracks": {k: name("g1", "y_0_500_c2", k) for k in PIECES["g1", "y_0_500_c2"]}, "transcript": []},
]
READ = basis.index([name(*piece, key) for piece, keys in PIECES.items() for key in keys])


def numbers(folder, stem):
    """The number of the made-up piece and the speaker numbers of its keys."""
    for number, entry in READ["conversations"].items():
        tracks = {t.split(".spk_")[1].removesuffix(".flac"): int(w) for w, t in entry["tracks"].items()}
        if f"/{folder}/{stem}.spk_" in next(iter(entry["tracks"].values())):
            return int(number), tracks


def test_the_reader_keeps_times_and_speaker_numbers_of_every_piece_and_no_text():
    out = basis.read(SEGMENTS, READ)
    assert sorted(out) == sorted(map(int, READ["conversations"]))
    (two, k2), (three, k3), (other, _) = (numbers(*piece) for piece in PIECES)
    assert out[two]["segments"] == sorted([[k2["pa"], 1.0, 3.0], [k2["pa"], 2.5, 4.0], [k2["pb"], 5.0, 7.0]])
    rows = [(s, e) for who, s, e in out[two]["segments"] if who == k2["pa"]]
    assert basis.turns(rows) == [(1.0, 4.0)]  # the rows of one speaker that overlap are one turn
    assert out[three]["segments"] == sorted([[k3["pd"], 0.5, 1.0], [k3["pa"], 2.0, 3.0], [k3["pc"], 4.0, 5.0]])
    assert len(out[three]["echo"]) == 6 and out[other] == {"segments": [], "echo": [], "cuts": []}
    assert out[two]["cuts"] == out[three]["cuts"] == []
    assert {tuple(p[:2]) for p in out[two]["echo"]} == {(k2["pa"], k2["pb"]), (k2["pb"], k2["pa"])}
    plain = json.dumps(out, ensure_ascii=False)
    assert not [word for word in ("今日", "晴れ", "はい", "g0", "g1", "y_0", "pa", "pb", "pc") if word in plain]


def test_the_reader_refuses_a_segment_that_is_not_one_piece_without_naming_it():
    wrong = [
        {"tracks": {"pa": name("g0", "y_0_300", "pa"), "pz": name("g9", "y_0_1", "pz")}, "transcript": []},
        {"tracks": {"pa": name("g0", "y_0_300", "pa")}, "transcript": []},
        {**SEGMENTS[0], "transcript": [row("pq", 1.0, 2.0, [])]},
        # as many tracks as the piece, but one path twice and the track of pb missing
        {"tracks": {"pa": name("g0", "y_0_300", "pa"), "pb": name("g0", "y_0_300", "pa")}, "transcript": []},
    ]
    for segments in (
        [wrong[0], *SEGMENTS[1:]],
        [wrong[1], *SEGMENTS[1:]],
        [wrong[2], *SEGMENTS[1:]],
        [wrong[3], *SEGMENTS[1:]],
        [*SEGMENTS, SEGMENTS[0]],
        SEGMENTS[1:],
    ):
        with pytest.raises(ValueError) as error:
            basis.read(segments, READ)
        assert not [word for word in ("g0", "g9", "y_0", "pa", "pb", "pq", "pz") if word in str(error.value)]


def test_echo_is_the_share_of_rows_that_repeat_the_other_track_at_the_same_time():
    theirs = [[("今日", 1.0), ("は", 1.3), ("晴れ", 1.6)], [("うん", 9.0)]]
    mine = [
        [("今日", 1.1), ("は", 1.4), ("。", 1.5)],  # the other voice on this track: two of two words, 0.1 s later
        [("今日", 1.0), ("雨", 1.3), ("だ", 1.5), ("ね", 1.7)],  # one word of four
        [("うん", 9.5)],  # the same word 0.5 s later: a reply, no echo
        [("、", 3.0)],  # no word
    ]
    assert basis.echo(mine, theirs) == [True, False, False, False] and basis.echo([], theirs) == []
    assert basis.echoed([[1, 2, 0.25], [2, 1, 0.05], [3, 1, 0.01]]) == {frozenset((1, 2))}
    assert basis.echoed([[2, 1, 0.06]]) == {frozenset((1, 2))} and basis.echoed([[1, 2, 0.05]]) == set()
    assert basis.echo([[("今日", 1.0), ("雨", 1.3)]], [[("今日", 1.0)]]) == [True]  # half of the words
    assert basis.echo([[("今日", 1.0)]], [[("今日", 1.2)]]) == [True]  # the other track 0.2 s later
    assert basis.echo([[("今日", 1.0)]], [[("今日", 0.8)]]) == [True]  # or 0.2 s earlier
    assert basis.echo([[("今日", 1.0)]], [[("今日", 1.35)]]) == [False]  # 0.35 s: no longer the same moment
    assert basis.echo([[("今日。", 1.0)]], [[("今日", 1.0)]]) == [True]  # punctuation is no part of a word


def test_the_reader_cuts_every_echo_row_of_a_pair_under_the_share():
    # 20 rows each, 6 s apart; one more row of pa is pb's row 5 heard 0.05 s later
    keys = PIECES["g0", "y_0_300"]
    rows = []
    for k in range(20):
        rows.append(row("pa", 6.0 * k + 0.5, 6.0 * k + 2.0, said((f"a{k}", 6.0 * k + 0.5))))
        rows.append(row("pb", 6.0 * k + 3.0, 6.0 * k + 4.6, said((f"b{k}", 6.0 * k + 3.0), (f"c{k}", 6.0 * k + 3.5))))
    rows.append(row("pa", 33.05, 34.5, said(("b5", 33.05), ("c5", 33.55))))
    segments = [{**SEGMENTS[0], "tracks": {k: name("g0", "y_0_300", k) for k in keys}, "transcript": rows}]
    (two, k2), *_ = (numbers(*piece) for piece in PIECES)
    out = basis.read(segments + SEGMENTS[1:], READ)[two]
    assert sorted(share for *_, share in out["echo"]) == [0.0476, 0.05] and not basis.echoed(out["echo"])
    assert out["cuts"] == [[33.0, 34.6], [33.05, 34.5]]  # the row and its echo: times only
