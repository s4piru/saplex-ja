"""Tests of `saplex.eval.paired`: the exact test of McNemar, the paired bootstrap, and the table of two runs."""

import json

import pytest

from saplex.eval import native, outcomes, paired


def test_mcnemar_is_the_exact_two_sided_test_over_the_pairs_that_differ():
    first = [True] * 8 + [False] + [True] * 5 + [False] * 4
    second = [False] * 8 + [True] + [True] * 5 + [False] * 4
    # 9 pairs differ, 1 of them for the second: 2 * (C(9, 0) + C(9, 1)) / 2 ** 9
    assert paired.mcnemar(first, second) == {"only_first": 8, "only_second": 1, "p": 20 / 512}
    assert paired.mcnemar(second, first) == {"only_first": 1, "only_second": 8, "p": 20 / 512}
    assert paired.mcnemar([True, False] * 3, [False, True] * 3) == {"only_first": 3, "only_second": 3, "p": 1.0}
    assert paired.mcnemar([True, False], [True, False]) == {"only_first": 0, "only_second": 0, "p": 1.0}
    assert paired.mcnemar([False] * 6, [True] * 6)["p"] == 2 / 64


def test_the_bootstrap_gives_the_interval_of_the_difference_over_resampled_items():
    always = [[(False, True)]] * 20
    assert paired.interval(always, paired.rate) == (1.0, 1.0)
    shifted = [[(0.1 * k, 0.1 * k + 0.5)] for k in range(30)]  # every draw has the same pairs on both sides
    assert paired.interval(shifted, paired.median) == pytest.approx((0.5, 0.5))
    better = [[(False, True)]] * 30 + [[(True, True)]] * 40 + [[(False, False)]] * 30  # 0.4 against 0.7
    low, high = paired.interval(better, paired.rate)
    assert 0.2 < low < 0.3 < high < 0.4 and paired.interval(better, paired.rate) == (low, high)  # the same draws
    assert paired.interval(better, paired.rate, seed=1) != (low, high)
    same = [[(True, False)]] * 10 + [[(False, True)]] * 10 + [[(True, True)]] * 30
    low, high = paired.interval(same, paired.rate)
    assert low < 0 < high  # no clear difference: a tie


def test_the_bootstrap_draws_an_item_with_all_its_turns():
    # 30 of 100 turns are better: in 3 whole conversations of 10, or spread over single turns.
    whole = [[(False, True)] * 10] * 3 + [[(True, True)] * 10] * 7
    single = [[(False, True)]] * 30 + [[(True, True)]] * 70
    wide, narrow = paired.interval(whole, paired.rate), paired.interval(single, paired.rate)
    assert wide[0] < narrow[0] < 0.3 < narrow[1] < wide[1]


def rows(answered, delays):
    return [
        {"id": f"c-{k // 2}", "turn": k % 2, "answered": yes, "delay_s": delay, "text": "はい"}
        for k, (yes, delay) in enumerate(zip(answered, delays, strict=True))
    ]


def test_the_table_pairs_the_rows_by_item_and_turn_and_scores_every_outcome_of_both():
    first = rows([False, True, False, True, False, True], [None, 0.56, None, 0.64, None, 0.72])
    second = rows([True, True, True, True, False, False], [0.96, 1.04, 1.12, 0.8, None, None])
    second.append({"id": "c-9", "turn": 0, "answered": True, "delay_s": 0.5, "text": ""})  # in the second alone
    found = {(row["outcome"], row["by"], row["value"]): row for row in paired.table(first, second)}
    # No first turn was answered in the first run: there is no delay to pair.
    assert list(found) == [
        ("answered", None, None),
        ("delay_s", None, None),
        ("answered", "turn", 0),
        ("answered", "turn", 1),
        ("delay_s", "turn", 1),
    ]
    answered = found["answered", None, None]
    assert (answered["pairs"], answered["first"], answered["second"]) == (6, 0.5, 4 / 6)
    assert answered["diff"] == pytest.approx(1 / 6) and answered["low"] <= answered["diff"] <= answered["high"]
    assert (answered["only_first"], answered["only_second"], answered["p"]) == (1, 2, 1.0)
    delay = found["delay_s", None, None]  # the two turns that both answered; a median has no test of McNemar
    assert (delay["pairs"], delay["first"], delay["second"], "p" in delay) == (2, 0.56, 0.8, False)
    assert delay["diff"] == pytest.approx(0.24) and delay["low"] <= delay["diff"] <= delay["high"]
    assert (found["answered", "turn", 0]["first"], found["answered", "turn", 0]["second"]) == (0.0, 2 / 3)
    assert found["answered", "turn", 1]["only_first"] == 1 and found["delay_s", "turn", 1]["pairs"] == 2
    assert paired.table(first, []) == []


def test_the_test_of_a_rate_counts_items_not_their_turns():
    # 20 conversations of two turns, both answered in the second run alone: 20 items, not 40 turns.
    found = paired.table(rows([False] * 40, [None] * 40), rows([True] * 40, [0.5] * 40))[0]
    assert (found["pairs"], found["only_first"], found["only_second"]) == (40, 0, 20) and found["p"] == 2 / 2**20


def test_the_table_has_the_facts_by_type_and_distance_where_the_rows_have_them():
    def facts(right):
        kinds = [("number", "same"), ("number", "later"), ("name", "same"), ("name", "later")]
        scored = [
            {"id": f"f-{k}", "turn": 1, "right": yes, "type": kind, "distance": distance}
            for k, (yes, (kind, distance)) in enumerate(zip(right, kinds, strict=True))
        ]
        return [{"id": "f-0", "turn": 0, "answered": True}] + scored  # a turn without a check has no `right`

    found = paired.table(facts([False, False, True, True]), facts([True, False, True, False]))
    kept = {(row["outcome"], row["by"], row["value"]): (row["pairs"], row["first"], row["second"]) for row in found}
    assert kept["right", None, None] == (4, 0.5, 0.5) and kept["answered", None, None] == (1, 1.0, 1.0)
    assert kept["right", "type", "number"] == (2, 0.0, 0.5) and kept["right", "type", "name"] == (2, 1.0, 0.5)
    assert kept["right", "distance", "same"] == (2, 0.5, 1.0) and kept["right", "distance", "later"] == (2, 0.5, 0.0)
    assert ("right", "turn", 0) not in kept and kept["right", "turn", 1] == (4, 0.5, 0.5)


def result(*runs):
    return {"engine": "saplex-ja", "runs": [{"name": name, "how": how, "rows": some} for name, how, some in runs]}


def test_the_runs_of_one_name_are_compared_within_a_result_or_across_two_with_the_same_settings():
    on, off = rows([True, True], [0.96, 1.04]), rows([False, True], [None, 0.56])
    one = result(("e11-ojt", {"nudge": 0}, off), ("e11-ojt", {}, on), ("E3", {}, on))
    assert [(a["how"], b["how"]) for a, b in paired.matched(one, one)] == [({"nudge": 0}, {})]
    other = result(("e11-ojt", {}, on), ("E3", {}, off), ("e11-ojt", {"nudge": 0}, on))
    found = paired.matched(one, other)
    assert [(a["name"], a["how"], b["how"]) for a, b in found] == [
        ("e11-ojt", {"nudge": 0}, {"nudge": 0}),
        ("e11-ojt", {}, {}),
        ("E3", {}, {}),
    ]
    assert paired.matched(one, other, [2, 0]) == [(one["runs"][2], other["runs"][0])]


def test_the_command_prints_the_table_of_every_pair_of_runs(tmp_path, capsys):
    on, off = rows([True, True], [0.96, 1.04]), rows([False, True], [None, 0.56])
    (tmp_path / "result.json").write_text(json.dumps(result(("e11-ojt", {"nudge": 0}, off), ("e11-ojt", {}, on))))
    paired.main([str(tmp_path / "result.json"), str(tmp_path / "result.json")])
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == [
        'e11-ojt {"nudge": 0} against e11-ojt {}',
        "outcome by pairs first second diff [low, high] only_first only_second p",
    ]
    # Both turns are of one conversation, which every draw has whole.
    assert lines[2] == "answered all 2 0.500 1.000 +0.500 [+0.500, +0.500] 0 1 1.0000"
    assert lines[3] == "delay_s all 1 0.560 1.040 +0.480 [+0.480, +0.480]"
    assert [line.split()[:2] for line in lines[4:]] == [
        ["answered", "turn=0"],
        ["answered", "turn=1"],
        ["delay_s", "turn=1"],
    ]
    (tmp_path / "other.json").write_text(json.dumps(result(("e11-ojt", {}, off))))
    paired.main([str(tmp_path / "result.json"), str(tmp_path / "other.json"), "--runs", "1,0"])
    assert capsys.readouterr().out.splitlines()[2].startswith("answered all 2 1.000 0.500 -0.500")


def test_a_result_of_native_mode_is_paired_with_the_rows_of_a_plan(tmp_path, capsys):
    items = [
        {"id": f"f-{k}", "checks": [{"turn": 1, "type": "number", "distance": "next", "answer": ["七個"]}]}
        for k in range(3)
    ]
    found = native.facts(lambda talks: ["七個です"] * len(talks), items, [["a", "b"]] * 3, 8)
    (tmp_path / "native.json").write_text(json.dumps({"sets": [{"name": "facts-x"} | found]}))
    mouth = [
        row
        for item in items
        for row in outcomes.turns(
            {
                "turns": [[13, 20], [60, 70]],
                "loud": [0] * 200,
                "said": ["", "はい", "八個"],
                "frames": None,
                "id": item["id"],
            },
            2,
            item["checks"],
        )
    ]
    (tmp_path / "mouth.json").write_text(json.dumps(result(("facts-x", {}, mouth))))
    paired.main([str(tmp_path / "mouth.json"), str(tmp_path / "native.json")])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "facts-x {} against facts-x {}"
    assert lines[2] == "right all 3 0.000 1.000 +1.000 [+1.000, +1.000] 0 3 0.2500"
    paired.main([str(tmp_path / "native.json"), str(tmp_path / "native.json"), "--runs", "0,0"])
    assert capsys.readouterr().out.splitlines()[2].startswith("right all 3 1.000 1.000")


def test_the_command_ends_when_no_runs_or_no_items_are_paired(tmp_path):
    on, off = rows([True, True], [0.96, 1.04]), rows([False, True], [None, 0.56])
    (tmp_path / "a.json").write_text(json.dumps(result(("e11-ojt", {}, on))))
    (tmp_path / "b.json").write_text(json.dumps(result(("e11-ojt", {"nudge": 0}, off))))
    with pytest.raises(SystemExit, match="--runs"):
        paired.main([str(tmp_path / "a.json"), str(tmp_path / "b.json")])
    other = [row | {"id": "x-" + row["id"]} for row in off]
    (tmp_path / "c.json").write_text(json.dumps(result(("e11-ojt", {}, other))))
    with pytest.raises(SystemExit, match="share no item"):
        paired.main([str(tmp_path / "a.json"), str(tmp_path / "c.json")])


def test_the_cer_of_two_transcripts_differs_with_an_interval_over_clips_that_are_drawn_whole():
    same = [("あいうえお", "あいうえお")] * 20
    worse = [("あいうえお", "あいうえ")] * 20  # one error in five characters, in every clip
    found = paired.cer_shift(same, worse)
    assert found == {"first": 0.0, "second": 0.2, "diff": 0.2, "low": pytest.approx(0.2), "high": pytest.approx(0.2)}
    assert paired.cer_shift(worse, same)["diff"] == -0.2 and paired.cer_shift(worse, worse)["low"] == 0.0
    # One long clip holds all the errors: a draw without it has none, a draw with it twice has many.
    long = [("あ" * 100, "い" * 100)] + [("あいうえお", "あいうえお")] * 19
    found = paired.cer_shift([("あ" * 100, "あ" * 100)] + same[1:], long)
    assert found["diff"] == pytest.approx(100 / 195) and found["low"] == 0.0 and found["high"] > 0.65
    with pytest.raises(ValueError):
        paired.cer_shift(same, worse[1:])


def test_the_clips_of_one_group_are_drawn_together_which_widens_the_interval_of_clips_that_agree():
    # Ten dialogues of four windows: in half of them every window gains an error, in the others none does.
    first = [("あいうえお", "あいうえお")] * 40
    second = [("あいうえお", "あいうえ" if at % 8 < 4 else "あいうえお") for at in range(40)]
    alone = paired.cer_shift(first, second)
    assert paired.cer_shift(first, second, list(range(40))) == alone  # a group for each clip: the same draws
    assert paired.cer_shift(first, second, [f"clip {at}" for at in range(40)]) == alone
    grouped = paired.cer_shift(first, second, [at // 4 for at in range(40)])
    assert (grouped["first"], grouped["second"], grouped["diff"]) == (alone["first"], alone["second"], alone["diff"])
    assert grouped["low"] < alone["low"] < 0.1 < alone["high"] < grouped["high"]
    assert grouped["high"] - grouped["low"] > 1.5 * (alone["high"] - alone["low"])
    with pytest.raises(ValueError):
        paired.cer_shift(first, second, [0] * 39)


def test_capped_errors_leave_what_was_written_beyond_a_reference_out_of_the_gap():
    # The first errs once in each of 20 clips. The second hears 19 right and writes 30 characters on in the last.
    first = [("あいうえお", "あいうえ")] * 20
    second = [("あいうえお", "あいうえお")] * 19 + [("あいうえお", "あいうえお" + "か" * 30)]
    found = paired.cer_shift(first, second)
    assert (found["first"], found["second"], found["diff"]) == (0.2, 0.3, pytest.approx(0.1))  # worse by one clip
    capped = paired.cer_shift(first, second, cap=True)  # that clip counts as its 5 characters: 5 errors of 100
    assert (capped["first"], capped["second"], capped["diff"]) == (0.2, 0.05, pytest.approx(-0.15))
    assert capped["high"] < 0 < found["high"]
    assert paired.cer_shift(first, first, cap=True) == paired.cer_shift(first, first)  # no clip beyond its length
