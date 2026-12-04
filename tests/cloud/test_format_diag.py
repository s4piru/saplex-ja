"""Tests of the format diagnosis: the tabulations on a synthetic stream that is written by hand, the round trip
through the stream builder with stand-ins for the aligner and the tokenizer, and `scripts/format_diag.py` without a
provider.
"""

import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from saplex.cloud import format_diag, volume
from saplex.stream import IGNORE, Spec, build_agent_turn, replay, to_arrays

ROOT = Path(__file__).resolve().parents[2]
SPEC = Spec.from_first_id()
SS, SE, PAD, EPAD, P = SPEC.ss, SPEC.se, SPEC.pad, SPEC.epad, SPEC.pause
# One row per frame, as the authors' session records it: (fed, kind, sampled).
ROWS = [
    (SS, "ss", SS),  # 0
    (PAD, "pad", PAD),
    (PAD, "pad", PAD),
    (SE, "se", SE),  # 3: turn 1, two frames after the user's word of frames 0 and 1
    (EPAD, "pend", EPAD),
    (101, "content", 101),  # 5
    (102, "content", 102),
    (EPAD, "pause", P[0]),  # 7: a pause after a word
    (103, "content", 103),  # 8: one frame after 102
    (PAD, "pause", P[2]),  # 9: a pause after a word, frames 9 to 11
    (PAD, "pend", PAD),
    (EPAD, "pend", EPAD),
    (PAD, "pause", P[1]),  # 12: a chained pause, frames 12 and 13
    (EPAD, "pend", EPAD),
    (104, "content", 104),  # 14: five frames after 103
    (SS, "ss", SS),  # 15
    (PAD, "pad", PAD),
    (PAD, "pad", PAD),
    (SE, "se", SE),  # 18: turn 2, which the agent starts by itself after a silence of three frames
    (EPAD, "pend", EPAD),
    (EPAD, "pause", P[0]),  # 20: a pause as the first decision of a turn
    (105, "content", 105),  # 21: three frames after its SE
    (SS, "ss", SS),  # 22
    (PAD, "pad", PAD),
    (SE, "se", SE),  # 24: turn 3, one frame after the user's word of frames 22 and 23
    (EPAD, "pend", EPAD),
    (106, "content", 106),  # 26
    (PAD, "pause", P[3]),  # 27: frames 27 to 30, and the session is stopped after frame 28
    (PAD, "pend", PAD),
]
STREAM = dict(zip(("fed", "kinds", "sampled"), map(list, zip(*ROWS, strict=True)), strict=True))
KINDS = STREAM["kinds"]
USER = [(0, 1), (22, 23)]
# The audio of turn 1 from frame 8 to frame 19, so that it still sounds at the SE of turn 2; of turn 3 from frame 30.
SOUND = [8 <= j <= 19 or j >= 30 for j in range(32)]
LEVEL = [-20.0 if sound else -73.2 for sound in SOUND]
CODES = [[0] * 8, list(format_diag.SILENCE), [*format_diag.SILENCE[:7], 0]] + 29 * [list(format_diag.SILENCE)]


def test_the_synthetic_stream_is_legal_up_to_its_cut():
    label, fed = format_diag.to_label_fed(STREAM)
    assert fed == STREAM["fed"]
    assert [t for t, y in enumerate(label) if y == IGNORE] == [0, 4, 10, 11, 13, 19, 25, 28]
    assert replay(label, fed, SPEC) == [(29, format_diag.CUT)]
    whole = {key: values + [PAD, EPAD] for key, values in STREAM.items()} | {"kinds": KINDS + ["pend", "pend"]}
    assert replay(*format_diag.to_label_fed(whole), SPEC) == []


def test_turns_are_the_word_pieces_between_an_se_and_the_next_ss():
    assert format_diag.turns(KINDS) == [(3, [5, 6, 8, 14]), (18, [21]), (24, [26])]
    assert format_diag.turns(["ss", "pad", "se", "pend", "ss"]) == [(2, [])]


def test_a_pause_is_counted_by_the_decision_before_it():
    assert format_diag.before(KINDS, "pause") == {"content": 3, "pause": 1, "se": 1}
    assert format_diag.before(KINDS, "ss") == {"content": 2}  # the SS of frame 0 has no decision before it
    assert format_diag.before(KINDS, "se") == {"pad": 3}


def test_gaps_are_the_frames_between_two_word_pieces_of_one_turn():
    assert format_diag.gaps(KINDS) == {1: 1, 5: 1}  # the 16 frames from 105 back to 104 lie in two turns
    assert format_diag.gaps(["ss", "se", "pend", "content", *["pause", *["pend"] * 12] * 2, "content"]) == {26: 1}


def test_silences_count_the_words_of_the_user_between_an_ss_and_its_se():
    assert format_diag.silences(KINDS, USER) == [(3, 0), (2, 1)]  # the silence from frame 0 on is no silence of a turn
    assert format_diag.silences(KINDS, [(10, 15), (18, 30)]) == [(3, 2), (2, 1)]
    assert format_diag.silences(KINDS, [(10, 14), (19, 21), (25, 30)]) == [(3, 0), (2, 0)]


def test_se_to_word_counts_the_frames_to_the_first_word_piece():
    assert format_diag.se_to_word(KINDS) == {2: 2, 3: 1}
    assert format_diag.se_to_word(["ss", "se", "pend", "ss", "se", "pend"]) == {}


def test_user_end_to_se_counts_from_the_last_word_that_ended_before_the_se():
    assert format_diag.user_end_to_se(KINDS, USER) == [2, None, 1]
    assert format_diag.user_end_to_se(KINDS, []) == [None, None, None]
    # a word that still runs on the frame of the SE has not ended, and one that ends on frame 17 is answered at 18
    assert format_diag.user_end_to_se(KINDS, [(0, 3), (10, 17), (23, 24)]) == [None, 1, None]


def test_token_to_sound_counts_from_the_first_word_piece_to_the_first_sounding_frame():
    assert format_diag.token_to_sound(KINDS, SOUND) == [3, None, 4]
    assert format_diag.token_to_sound(KINDS, [False] * 32) == [None, None, None]
    assert format_diag.token_to_sound(KINDS, [j in (7, 20, 31) for j in range(32)]) == [2, -1, 5]
    assert format_diag.token_to_sound(["ss", "se", "pend", "ss"], [False, False, True, True]) == []


def test_levels_are_the_rms_of_the_whole_frames():
    pcm = np.zeros(4 * 1920 + 100, np.float32)
    pcm[1920 : 2 * 1920] = 0.5
    pcm[2 * 1920 : 3 * 1920] = 0.001
    pcm[3 * 1920 : 4 * 1920 : 2] = 0.1  # every second sample: 3 dB less than a constant 0.1
    assert format_diag.levels(pcm) == [-120.0, -6.0, -60.0, -23.0]


def tabulated():
    return format_diag.tabulate(STREAM, 0, LEVEL, CODES, USER, SPEC)


def test_tabulate_holds_every_tabulation_of_a_session():
    assert tabulated() == {
        "frames": 29,
        "kinds": {"ss": 3, "pad": 5, "se": 3, "pend": 7, "content": 6, "pause": 5},
        "replay": [format_diag.CUT],
        "violations": 0,
        "pause": {0: 2, 1: 1, 2: 1, 3: 1},
        "before_pause": {"content": 3, "pause": 1, "se": 1},
        "before_ss": {"content": 2},
        "gaps": {1: 1, 5: 1},
        "silences": [(3, 0), (2, 1)],
        "se_to_word": {2: 2, 3: 1},
        "user_end_to_se": {2: 1, None: 1, 1: 1},
        "token_to_sound": {3: 1, None: 1, 4: 1},
        "level": {-80: 18, -20: 14},
        "quiet": 18,
        "silence_codes": 30,
    }
    edge = format_diag.tabulate(STREAM, 0, [-60.1] * 4 + [-60.0] * 4 + [-59.9] + [-60.1] * 23, [], USER, SPEC)
    assert edge["token_to_sound"] == {3: 1, None: 2}  # only a frame above QUIET sounds
    assert (edge["level"], edge["quiet"], edge["silence_codes"]) == ({-70: 27, -60: 5}, 31, 0)


def test_histogram_has_a_line_per_name_and_their_sum():
    assert format_diag.histogram("Session", {"a": {2: 3, None: 1}, "b": Counter({1: 4, 2: 1})}) == (
        "| Session | 1 | 2 | none |\n| --- | --- | --- | --- |\n"
        "| a | 0 | 3 | 1 |\n| b | 4 | 1 | 0 |\n| all | 4 | 4 | 1 |\n"
    )
    assert format_diag.histogram("Session", {"a": {"content": 2}}) == (
        "| Session | content |\n| --- | --- |\n| a | 2 |\n| all | 2 |\n"
    )


def test_render_writes_the_tables_of_step_1():
    one = tabulated() | {"silences": [(3, 0), (2, 1), (5, 2)]}
    two = one | {"replay": ["fed != commit(label)", "frame 0 must be (IGNORE, SS)"], "violations": 2, "silences": []}
    text = format_diag.render({"start0/offline": one, "start0/server": two})
    assert [line for line in text.splitlines() if line.endswith(":")] == [
        "Sessions:",
        *(title + ":" for title in format_diag.STEP_1.values()),
        "Silences between an SS and the next SE:",
        "Frames that do not sound:",
    ]
    for line in (
        "| start0/offline | 29 | 3 | 6 | 5 | 7 | legal, cut in a pause | 0 |",
        "| start0/server | 29 | 3 | 6 | 5 | 7 | 2 violations | 2 |",
        "| Session | content | pause | se |",  # the decisions before a pause
        "| all | 6 | 2 | 2 |",
        "| Session | 1 | 2 | none |",  # from the user's end to the SE
        "| all | 2 | 2 | 2 |",
        "| start0/offline | 3 | 2 | 3 |",  # three silences, two with words of the user, one of 3 frames without
        "| start0/server | 0 | 0 | - |",
        "| Session | -80 | -20 |",  # the levels
        "| all | 36 | 28 |",
        "| Session | Frames of `agent.wav` | At or below -60 dBFS | With the codes of silence |",
        "| start0/server | 32 | 18 | 30 |",
    ):
        assert line in text.splitlines(), line
    assert text.count("| all |") == len(format_diag.STEP_1)


# Step 2. One turn of seven tokens: "Oh, you didn't go." with a silence of 0.72 s before its last word.
TEXT = ["Oh", ",", " you", " did", "n\u2019t", " go", "."]
PIECES = ["Oh", " ", " you", " did", "n't", " go", " "]
WORDS = ["Oh", "you", "didn't", "go"]
CLOCK = [(1.6, 1.76), (1.84, 2.0), (2.0, 2.48), (3.2, 3.36)]
REAL = [17, 19, 20, 22, 25, 37, 39]


def test_clean_leaves_what_the_aligner_keeps_and_the_length():
    assert [format_diag.clean(piece) for piece in TEXT] == PIECES
    assert format_diag.clean("\u201cwell-known\u201d \u2014 3.5 caf\u00e9s!\n") == " well known    3 5 caf\u00e9s  "
    assert format_diag.clean("don't") == "don't"


def test_wanted_places_a_token_by_the_time_of_its_word():
    real, cand, sil = format_diag.wanted(PIECES, CLOCK)
    # "Oh" starts in frame 20 and its comma sounds at its end, frame 22; "n't" starts in the middle of 2.0 to 2.48 s
    assert real == REAL
    assert cand == {2: 1, 3: 1, 5: 1}  # the first token of a word, but never token 0
    assert sil == [False, False, False, False, False, True, False]  # 0.72 s before "go", 0.08 s before "you"
    with pytest.raises(ValueError):
        format_diag.wanted(PIECES, CLOCK[:3])
    # A quotation mark sounds at the start of the word it stands before, and only the token with the first letter
    # of a word is a candidate. The cleaned tokens of: "Oh, "you" with a quotation mark in front, 0.64 s apart.
    quoted, clock = [" ", " Oh", " ", " ", "you", " "], [(1.6, 1.76), (2.4, 2.56)]
    sil = [False, False, False, False, True, False]
    assert format_diag.wanted(quoted, clock) == ([17, 17, 19, 27, 27, 29], {1: 1, 4: 1}, sil)
    # a silence is measured from the end of the word before: none after a long word, none of 0.56 s, one of 0.6 s
    assert format_diag.wanted(["a", " b", " c"], [(0.0, 0.72), (0.72, 0.8), (1.36, 1.44)])[2] == [False, False, False]
    assert format_diag.wanted(["a", " b"], [(0.0, 0.4), (1.0, 1.08)])[2] == [False, True]


def test_heads_are_the_tokens_that_follow_an_epad():
    rows, why = build_agent_turn([1, 2, 3, 4, 5, 6, 7], REAL, {2: 1, 3: 1, 5: 1}, [False] * 7, SPEC)
    assert why is None
    assert format_diag.heads(rows, SPEC) == {0: 17, 2: 20, 3: 22, 5: 37}  # the comma and "n't" head no group
    label, fed = format_diag.to_label_fed(STREAM)
    turn = [(t, label[t], fed[t]) for t in range(3, 15)]
    assert format_diag.heads(turn, SPEC) == {0: 5, 2: 8, 3: 14}  # of the synthetic stream of step 1
    # a silence inside a turn that the builder writes as SS ... SE: its frames are no tokens of the turn
    rows, why = build_agent_turn([1, 2, 3], [20, 21, 41], {2: 1}, [False, False, True], SPEC)
    assert why is None and [y for _, y, _ in rows].count(SE) == 2
    assert format_diag.heads(rows, SPEC) == {0: 20, 2: 41}


def recorded(turns, frames):
    """Built turns on one timeline, as the authors' session would record them."""
    label, fed = to_arrays([row for turn in turns for row in turn], frames, SPEC)
    names = {SPEC.ss: "ss", SPEC.se: "se", SPEC.pad: "pad", IGNORE: "pend"} | dict.fromkeys(SPEC.pause, "pause")
    kinds = ["ss", *(names.get(y, "content") for y in label[1:])]
    return {"fed": fed, "kinds": kinds, "sampled": [x if y == IGNORE else y for y, x in zip(label, fed, strict=True)]}


def test_round_trip_finds_the_heads_of_a_stream_that_our_builder_made():
    later = [(start + 4.0, end + 4.0) for start, end in CLOCK]
    first, _ = build_agent_turn([1, 2, 3, 4, 5, 6, 7], REAL, {2: 1, 3: 1, 5: 1}, [False] * 7, SPEC)
    second, _ = build_agent_turn([8, 9, 10, 11, 12, 13, 14], [f + 50 for f in REAL], {2: 1, 3: 1, 5: 1}, [0] * 7, SPEC)
    stream = recorded([first, second], 100)
    assert replay(*format_diag.to_label_fed(stream), SPEC) == []
    same = format_diag.round_trip(stream, [PIECES, PIECES], [CLOCK, later], SPEC)
    assert same == {
        "turns": 2,
        "reasons": {},
        "observed": 8,
        "word_start": 8,
        "punctuation": 0,
        "built": 8,
        "both": 8,
        "diff": {0: 8},
        "first": {3: 2},
        "later": {3: 6},
    }
    # The audio 0.16 s later: every built head is two frames after the observed one, 5 frames before its sound.
    shifted = [[(start + 0.16, end + 0.16) for start, end in clock] for clock in (CLOCK, later)]
    moved = format_diag.round_trip(stream, [PIECES, PIECES], shifted, SPEC)
    assert (moved["diff"], moved["first"], moved["later"]) == ({2: 8}, {5: 2}, {5: 6})
    # "you" 0.4 s later in turn 1, right before "didn't": the builder starts one group for both, five frames later.
    late = [CLOCK[0], (2.24, 2.4), (2.4, 2.48), CLOCK[3]]
    other = format_diag.round_trip(stream, [PIECES, PIECES], [late, later], SPEC)
    assert (other["observed"], other["word_start"], other["built"], other["both"]) == (8, 8, 7, 7)
    assert other["diff"] == {0: 6, 5: 1} and other["later"] == {3: 4, 8: 2}


def test_round_trip_counts_a_turn_that_the_builder_refuses_and_skips_one_without_a_word():
    first, _ = build_agent_turn([1, 2, 3, 4, 5], [20, 21, 22, 23, 24], {}, [False] * 5, SPEC)
    second, _ = build_agent_turn([6], [40], {}, [False], SPEC)
    stream = recorded([first, second], 50)
    # five tokens of one word that lasts no time: the fourth would be three frames late
    out = format_diag.round_trip(stream, [["a", "b", "c", "d", "e"], [" "]], [[(1.84, 1.84)], []], SPEC)
    assert (out["turns"], out["reasons"], out["observed"], out["word_start"]) == (1, {"token lag": 1}, 1, 1)
    assert (out["built"], out["both"], out["diff"], out["first"]) == (0, 0, {}, {3: 1})
    # the turn after the refused one is still built, and its only token, the last of the stream, heads a group
    out = format_diag.round_trip(stream, [["a", "b", "c", "d", "e"], ["go"]], [[(1.84, 1.84)], [(3.44, 3.52)]], SPEC)
    assert (out["turns"], out["reasons"], out["observed"]) == (2, {"token lag": 1}, 2)
    assert (out["built"], out["both"], out["diff"], out["first"]) == (1, 1, {0: 1}, {3: 2})


def test_round_trip_counts_an_observed_head_on_punctuation():
    turn, _ = build_agent_turn([1, 2, 3], [20, 24, 25], {1: 1}, [False] * 3, SPEC)  # "Oh", a pause, then ", you"
    out = format_diag.round_trip(recorded([turn], 40), [PIECES[:3]], [[(1.84, 1.92), (2.24, 2.4)]], SPEC)
    assert (out["observed"], out["word_start"], out["punctuation"]) == (2, 1, 1)
    assert (out["built"], out["both"], out["diff"]) == (2, 1, {0: 1})  # our builder starts the group on "you"
    assert (out["first"], out["later"]) == ({3: 1}, {})
    # a turn that starts with a mark: its head is no word start (the cleaned tokens of an opening mark, "Oh", ".")
    turn, _ = build_agent_turn([1, 2, 3], [20, 20, 21], {1: 1}, [False] * 3, SPEC)
    out = format_diag.round_trip(recorded([turn], 40), [[" ", "Oh", " "]], [[(1.84, 2.0)]], SPEC)
    assert (out["observed"], out["word_start"], out["punctuation"], out["first"]) == (1, 0, 1, {})


def aligner(times, calls):
    """In the place of Qwen3ForcedAligner: the words of a text at the times `times[text]`, in seconds of its audio."""

    def align(audio, text, language):
        calls.append((len(audio[0]), audio[1], text, language))
        items = zip(text.split(), times[text], strict=True)
        return [[SimpleNamespace(text=word, start_time=start, end_time=end) for word, (start, end) in items]]

    return SimpleNamespace(align=align)


def test_align_gives_the_aligner_every_turn_with_its_audio_and_builds_the_turns_again():
    first, _ = build_agent_turn([1, 2, 3, 4, 5, 6, 7], REAL, {2: 1, 3: 1, 5: 1}, [False] * 7, SPEC)
    second, _ = build_agent_turn([1, 2, 3, 4, 5, 6, 7], [f + 50 for f in REAL], {2: 1, 3: 1, 5: 1}, [0] * 7, SPEC)
    stream = recorded([first, second], 100)  # the SE of the turns on the frames 15 and 65
    tok = SimpleNamespace(decode=lambda ids: TEXT[ids[0] - 1])
    times, calls = {"Oh you didn't go": [(start - 1.2, end - 1.2) for start, end in CLOCK]}, []
    out = format_diag.align(stream, np.zeros(192000, np.float32), tok, aligner(times, calls), SPEC)
    text = "Oh you didn't go"
    assert calls == [(50 * 1920, 24000, text, "English"), (35 * 1920, 24000, text, "English")]
    assert (out["turns"], out["observed"], out["both"], out["diff"], out["first"]) == (2, 8, 8, {0: 8}, {3: 2})
    assert (out["word_start"], out["punctuation"]) == (8, 0)
    assert [word for word, _, _ in out["words"]] == 2 * WORDS
    assert out["words"][2][1:] == pytest.approx([2.0, 2.48]) and out["words"][6][1:] == pytest.approx([6.0, 6.48])
    assert (out["repaired"], out["audio_s"]) == (0, 8.0) and out["align_s"] >= 0

    def other(audio, text, language):  # it cleaned a word in another way
        return [[SimpleNamespace(text=word, start_time=0.0, end_time=0.08) for word in ("Oh", "you", "didnt", "go")]]

    with pytest.raises(RuntimeError, match="turn 0: the aligner returned 4 words for the 4"):
        format_diag.align(stream, np.zeros(192000, np.float32), tok, SimpleNamespace(align=other), SPEC)


def test_align_counts_the_words_with_a_start_off_the_grid_and_asks_nothing_for_a_turn_without_a_word():
    first, _ = build_agent_turn([1, 2, 3, 4, 5, 6, 7], REAL, {2: 1, 3: 1, 5: 1}, [False] * 7, SPEC)
    second, _ = build_agent_turn([7], [50], {}, [False], SPEC)  # a full stop and nothing else
    tok = SimpleNamespace(decode=lambda ids: TEXT[ids[0] - 1])
    times, calls = {"Oh you didn't go": [(0.4, 0.56), (0.653, 0.8), (0.8, 1.28), (2.0, 2.16)]}, []  # 0.653 s
    out = format_diag.align(
        recorded([first, second], 60), np.zeros(115200, np.float32), tok, aligner(times, calls), SPEC
    )
    assert (out["repaired"], out["turns"], len(out["words"]), len(calls)) == (1, 1, 4, 1)
    assert calls[0][0] == 33 * 1920  # from the SE of frame 15 to the SE of frame 48


def test_verify_compares_the_aligner_and_the_small_files_of_the_thinker_with_the_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(volume, "MOUNT", str(tmp_path))
    monkeypatch.setattr(volume, "HF_HOME", f"{tmp_path}/huggingface")
    aligner, thinker = (volume.snapshot(repo) for repo in (format_diag.ALIGNER, format_diag.THINKER))
    files = {aligner / "model.safetensors": b"aligner", thinker / "vocab.json": b"{}", thinker / "m.safetensors": b"w"}
    records = {"huggingface/hub/models--other/snapshots/1/config.json": {"size": 1, "sha256": "00"}}
    for path, data in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        records[str(path.relative_to(tmp_path))] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    lock = tmp_path / "models.json"
    lock.write_text(json.dumps(records), encoding="utf-8")
    format_diag.verify(lock)  # the record of another repository is not read

    (thinker / "m.safetensors").write_bytes(b"other weights")  # the weights of the thinker are not loaded
    format_diag.verify(lock)
    (aligner / "model.safetensors").write_bytes(b"other")
    with pytest.raises(RuntimeError, match=r"Qwen3-ForcedAligner-0.6B/.*model\.safetensors: sha256 is"):
        format_diag.verify(lock)
    (thinker / "vocab.json").unlink()
    with pytest.raises(RuntimeError, match=r"vocab\.json: missing"):
        format_diag.verify(lock)
    # a lock that pins the files of one repository only, or of the thinker only its weights, is refused
    one = {name: record for name, record in records.items() if "ForcedAligner" not in name}
    lock.write_text(json.dumps(one), encoding="utf-8")
    with pytest.raises(RuntimeError, match="has no record of Qwen/Qwen3-ForcedAligner-0.6B"):
        format_diag.verify(lock)
    for kept in ("ForcedAligner", "safetensors"):
        lock.write_text(json.dumps({name: record for name, record in records.items() if kept in name}), "utf-8")
        with pytest.raises(RuntimeError, match="has no record of Qwen/Qwen3-Omni-30B-A3B-Instruct"):
            format_diag.verify(lock)
    lock.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="has no record of Qwen/Qwen3-ForcedAligner-0.6B"):
        format_diag.verify(lock)


def session(audio_s, align_s, **more):
    counts = {"turns": 8, "reasons": {}, "observed": 40, "word_start": 33, "punctuation": 6, "built": 42, "both": 38}
    counts |= {"diff": {-2: 1, -1: 4, 0: 30, 1: 3}, "first": {3: 7, 4: 1}, "later": {2: 1, 3: 28, 4: 2}}
    return counts | {"words": [["a", 0.0, 0.08]] * 120, "repaired": 2, "audio_s": audio_s, "align_s": align_s} | more


def result():
    versions = {"torch": "2.8.0", "transformers": "4.57.6", "qwen-asr": "0.0.6", "device": "Tesla L4"}
    sessions = {"start0/offline": session(45.6, 4.0), "start0/server": session(45.44, 2.0, reasons={"token lag": 2})}
    seconds = {"verify": 8.04, "load": 21.96, "job": 40.0}
    return {"run": "20261203T200000Z", "versions": versions, "seconds": seconds, "sessions": sessions}


def test_estimate_scales_the_sessions_and_keeps_the_rest():
    assert format_diag.estimate(result(), 2) == pytest.approx(40.0)
    assert format_diag.estimate(result(), 6) == pytest.approx(34.0 + 6 * 3.0)


def test_render_round_trip_writes_the_tables_of_step_2():
    text = format_diag.render_round_trip(result(), 0.001, 6)
    lines = text.splitlines()
    assert lines[0] == (
        "Run `20261203T200000Z` on `Tesla L4` with torch 2.8.0, transformers 4.57.6 and qwen-asr 0.0.6: "
        "8.0 s for the hashes, 22.0 s for the load, 40.0 s in the job, $0.040 at list price."
    )
    assert "| start0/offline | 45.6 | 4.0 | 120 | 2 | 8 | 0 | 40 | 33 | 6 | 42 | 38 | 37 (92.5%) |" in lines
    assert "| start0/server | 45.4 | 2.0 | 120 | 2 | 8 | 2 token lag | 40 | 33 | 6 | 42 | 38 | 37 (92.5%) |" in lines
    assert [line for line in lines if line.endswith(":")] == [title + ":" for title in format_diag.STEP_2.values()]
    assert "| Session | -2 | -1 | 0 | 1 |" in lines and "| all | 2 | 8 | 60 | 6 |" in lines
    assert lines[-1] == "A run with 6 sessions takes about 52 s: $0.052."
    assert "A run with" not in format_diag.render_round_trip(result(), 0.001, 2)


# The script: its two jobs on a session folder of a temporary directory, and what its entry points ask and print.


@pytest.fixture
def script():
    return pytest.importorskip("format_diag")  # needs the extra `cloud`, which make setup does not install


@pytest.fixture
def mount(script, tmp_path, monkeypatch):
    """A volume of the runs with the synthetic stream of step 1 as the session `start0/offline`."""
    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(script, "runs", SimpleNamespace(commit=lambda: None))
    session = tmp_path / script.RUN / "start0" / "offline"
    session.mkdir(parents=True)
    (session / "stream.json").write_text(json.dumps(STREAM | {"ch0": STREAM["fed"]}), encoding="utf-8")
    (session / "meta.json").write_text(json.dumps({"validate_violations": 2}), encoding="utf-8")
    frames = np.arange(32, dtype=np.int32)
    np.savez_compressed(session / "codes.npz", agent_codes=np.array(CODES, np.int16), agent_frames=frames)
    script.replay.write_wav(session / "agent.wav", np.repeat(10 ** (np.array(LEVEL) / 20), 1920))
    return tmp_path


def test_tabulate_job_reads_a_session_of_the_volume(script, mount):
    out = script.tabulate_job.local(time.time() + 60, {"start0/offline": USER})
    assert out == {"start0/offline": tabulated() | {"violations": 2}}  # the count of `meta.json`
    with pytest.raises(TimeoutError):
        script.tabulate_job.local(time.time() - 1, {"start0/offline": USER})


def test_roundtrip_job_aligns_every_session_once_and_keeps_the_result(script, mount, monkeypatch):
    locked = []
    tok = SimpleNamespace(decode=lambda ids: TEXT[(ids[0] - 101) % 7])
    # The six tokens of the stream are "Oh, you did" and two turns of one. In seconds after the SE of each turn:
    times = {"Oh you did": [(0.32, 0.4), (0.56, 0.64), (1.12, 1.2)], "n't": [(0.48, 0.56)], "go": [(0.4, 0.48)]}
    versions = {"torch": "2.8.0", "transformers": "4.57.6", "qwen-asr": "0.0.6", "device": "cpu"}
    monkeypatch.setattr(script.format_diag, "verify", locked.append)
    monkeypatch.setattr(script.format_diag, "load", lambda: (aligner(times, []), tok, versions))
    with pytest.raises(TimeoutError):
        script.roundtrip_job.local("run1", time.time() - 1, ["start0/offline"])
    assert locked == [] and (mount / "M0-11" / "run1" / "attempt").exists()  # the attempt is taken, nothing is loaded

    result = script.roundtrip_job.local("run2", time.time() + 60, ["start0/offline"])
    assert locked == ["/root/locks/models.json"]
    assert (result["run"], result["versions"], list(result["sessions"])) == ("run2", versions, ["start0/offline"])
    assert set(result["seconds"]) == {"verify", "load", "job"}
    session = result["sessions"]["start0/offline"]
    assert (session["turns"], session["observed"], session["both"]) == (3, 5, 5)
    # "Oh" sounds in frame 7 and "you" in frame 10, two frames after their tokens: both are built one frame earlier
    assert (session["diff"], session["first"], session["later"]) == ({-1: 2, 0: 3}, {2: 1, 3: 2}, {2: 1, 3: 1})
    assert session["words"][3] == ["n't", pytest.approx(1.92), pytest.approx(2.0)]
    assert session["audio_s"] == pytest.approx(32 * 0.08)
    kept = json.loads((mount / "M0-11" / "run2" / "result.json").read_text(encoding="utf-8"))
    assert kept["sessions"]["start0/offline"]["words"] == session["words"]
    with pytest.raises(RuntimeError, match="attempted before"):
        script.roundtrip_job.local("run2", time.time() + 60, ["start0/offline"])


def test_roundtrip_job_stops_at_the_deadline_between_two_sessions(script, mount, monkeypatch):
    locked, calls = [], []
    deadline = time.time() + 60

    def load():
        assert locked == ["/root/locks/models.json"]  # the lock is compared before anything is loaded
        return None, None, {}

    def align(*args):  # the first session ends after the deadline
        calls.append(args)
        monkeypatch.setattr(time, "time", lambda: deadline + 1)
        return {}

    monkeypatch.setattr(script.format_diag, "verify", locked.append)
    monkeypatch.setattr(script.format_diag, "load", load)
    monkeypatch.setattr(script.format_diag, "align", align)
    with pytest.raises(TimeoutError):
        script.roundtrip_job.local("run1", deadline, ["start0/offline", "start0/offline"])
    assert len(calls) == 1


class Job:
    """In the place of a cloud function: it notes what it is asked and returns `result`."""

    object_id = "fc-1"

    def __init__(self, result):
        self.result, self.asked = result, []

    def with_options(self, **options):
        self.asked.append(options)
        return self

    def spawn(self, *arguments):
        self.asked.append(arguments)
        return self

    def get(self):
        return self.result

    def remote(self, *arguments):
        return self.spawn(*arguments).get()


def test_tabulate_gives_every_session_the_words_of_the_user_of_its_recording(script, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(script, "CARDS", tmp_path)
    with pytest.raises(SystemExit, match="git submodule update --init"):
        script.tabulate.info.raw_f()
    for k, name in enumerate(("a", "b", "c")):
        card = {"hz": 12.5, "words": {"user": [[k, k + 1, "Hi,", False], [k + 4, k + 9, "there.", False]], "agent": []}}
        (tmp_path / f"{name}.card.json").write_text(json.dumps(card), encoding="utf-8")
    one = tabulated()
    job = Job({"start0/offline": one})
    monkeypatch.setattr(script, "tabulate_job", job)
    began = time.time()
    script.tabulate.info.raw_f(minutes=5)
    options, (deadline, sessions) = job.asked
    assert options == {"timeout": 300} and began + 300 <= deadline <= time.time() + 300
    assert list(sessions) == [
        "start0/offline",
        "start0/server",
        "start1/offline",
        "start1/server",
        "start2/offline",
    ] + ["start2/server"]
    assert sessions["start0/server"] == [[0, 1], [4, 9]] and sessions["start2/offline"] == [[2, 3], [6, 11]]
    assert capsys.readouterr().out == format_diag.render({"start0/offline": one}) + "\n"


@pytest.mark.parametrize(
    ("options", "gpu", "names", "head"),
    [
        ({}, "L4", 1, "1.06 USD an hour at list price, at most 0.18 USD"),
        ({"sessions": 6, "minutes": 20}, "L4", 6, "1.06 USD an hour at list price, at most 0.35 USD"),
        ({"gpu": ""}, None, 1, "0.32 USD an hour at list price, at most 0.05 USD"),
    ],
)
def test_roundtrip_asks_for_the_first_sessions_and_prints_their_tables(
    script, options, gpu, names, head, monkeypatch, capsys
):
    counts = {"turns": 3, "reasons": {}, "observed": 5, "word_start": 5, "punctuation": 0, "built": 5, "both": 5}
    counts |= {"diff": {0: 5}, "first": {3: 3}, "later": {3: 2}, "words": [], "repaired": 0, "audio_s": 2.56}
    versions = {"torch": "2.8.0", "transformers": "4.57.6", "qwen-asr": "0.0.6", "device": "cpu"}
    seconds = {"verify": 1.0, "load": 2.0, "job": 4.0}
    result = {"run": "r", "versions": versions, "seconds": seconds, "sessions": {"s": counts | {"align_s": 1.0}}}
    job = Job(result)
    monkeypatch.setattr(script, "roundtrip_job", job)
    began = time.time()
    script.roundtrip.info.raw_f(**options)
    minutes = options.get("minutes", 10)
    first, (run_id, deadline, asked) = job.asked
    assert first == {"gpu": gpu, "timeout": 60 * minutes}
    assert asked == list(script.SESSIONS)[:names] and began + 60 * minutes <= deadline <= time.time() + 60 * minutes
    first, second, tables = capsys.readouterr().out.split("\n", 2)
    assert (first, second) == (f"run {run_id}: {head}", "function call fc-1") and re.fullmatch(r"\d{8}T\d{6}Z", run_id)
    usd = {"L4": 1.0572, None: 0.3172}[gpu] / 3600
    assert tables == format_diag.render_round_trip(result, usd, 6) + "\n"


def test_roundtrip_refuses_a_count_of_sessions_that_the_run_did_not_leave(script, monkeypatch, capsys):
    monkeypatch.setattr(script, "roundtrip_job", None)  # anything that is spawned fails
    for sessions in (0, 7):
        with pytest.raises(SystemExit, match="1 to 6"):
            script.roundtrip.info.raw_f(sessions=sessions)
    assert capsys.readouterr().out == ""


def test_the_sessions_are_the_six_of_the_full_run_of_m0_10(script):
    assert script.RUN == "M0-10/20261203T162915Z" and len(script.SESSIONS) == 6
    assert list(script.SESSIONS.items())[:3] == [("start0/offline", 0), ("start0/server", 0), ("start1/offline", 1)]


def test_the_image_of_the_script_installs_the_extra_align():
    pins = re.findall(r'"([A-Za-z_-]+==[0-9.]+)"', (ROOT / "scripts" / "format_diag.py").read_text(encoding="utf-8"))
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert pins and pins == re.findall(r'"([^"]+)"', project.partition("align = [")[2].partition("]")[0])
