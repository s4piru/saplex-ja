"""The report of the quality gates for what the fourth job of a run returned."""

from quality_report import merge, render

FAILED = ["kana CER above the gate", "its end is not heard"]
ITEMS = [[f"00{n:02d}-01", "statement", "a000", [[]]] for n in range(30)]
ITEMS += [[f"00{n:02d}-00", "question", f"u{n // 10:03d}", [[]]] for n in range(27)]
ITEMS += [["0027-00", "short", "u002", [["not its word"], []]], ["0028-00", "question", "u002", [FAILED] * 3]]
ITEMS += [["0029-00", "question", "u002", [["not made"], ["sound before its first word"], FAILED[:1]]]]
RESULT = {"items": ITEMS, "rows": [["0000", 2, 4], ["0001", 3, 3]], "frames": [600], "dropped": {"d3b-000001": ["x"]}}
RESULT |= {"late": [3, 1000], "set": ["2 of 60 utterances rejected (all), above 5%"], "spent": [1200.0, 0.0003]}


def test_render_gives_the_three_tables_of_the_report():
    first, second, third = (part.splitlines() for part in render(RESULT).split("\n\n"))
    assert first == [
        "| Rejected (a slice under 20 is not judged) | Utterances | Rejected |",
        "| --- | --- | --- |",
        "| all | 60 | 2 (3.3%) |",
        "| ordinary | 60 | 2 (3.3%) |",
        "| backchannel | 0 | - |",
        "| stop phrase | 0 | - |",
        "| a000 | 30 | 0 (0.0%) |",
        "| the user voices | 30 | 2 (6.7%) |",
        "| u002 | 10 | 2 (20.0%) |",  # a voice with more than a tenth of its utterances rejected
    ]
    assert second[2:] == [
        "| kana CER above the gate | 4 |",
        "| its end is not heard | 3 |",
        "| not its word | 1 |",
        "| not made | 1 |",
        "| sound before its first word | 1 |",
    ]
    assert third[2:] == [
        "| Utterances, and clips made in up to 3 tries | 60, 65 |",
        "| Utterances whose first clip has a finding | 3 (5.0%) |",
        "| Dialogues, records, records dropped by their gates | 2, 1, 1 |",
        "| Exchanges in the records, of those of the scripts | 5 (71.4%) |",
        "| Tokens more than one frame late | 3 (0.3%) |",
        "| Records in train, dev, sealed | 0, 0, 0 |",
        "| Gates of the set that fail | 2 of 60 utterances rejected (all), above 5% |",
        "| Seconds and list price of an accepted utterance | 20.7 s, $0.0062 |",
    ]
    assert "| Tokens more than one frame late | - |" in render(RESULT | {"late": [0, 0], "set": []})


def test_merge_makes_one_set_of_several_runs_and_judges_it_again():
    other = [[f"01{n:02d}-00", "question", "u185", [[]]] for n in range(60)] + [["0160-00", "question", "u003", [[]]]]
    second = {"items": other, "rows": [["0100", 1, 1]], "frames": [700, 800], "dropped": {}, "late": [0, 500]}
    second |= {"set": [], "spent": [800.0, 0.0003], "manifest": [["d1b-000100", "dev", "u185"]]}
    first = RESULT | {"manifest": [["d1b-000000", "train", "u000"], ["d1b-000001", "train", "u001"]]}
    whole = merge([first, second])
    assert len(whole["items"]) == 121 and whole["frames"] == [600, 700, 800] and len(whole["rows"]) == 3
    assert whole["late"] == [3, 1500] and whole["spent"] == [2000.0, 0.0003] and whole["dropped"] == RESULT["dropped"]
    assert whole["set"] == []  # 2 of 121 are rejected: the gate that the first run failed alone passes
    tables = render(whole)
    assert "| Records in train, dev, sealed | 2, 1, 0 |" in tables and "| all | 121 | 2 (1.7%) |" in tables
    leak = merge([first, second | {"manifest": [["d1b-000100", "dev", "u000"]]}])
    assert leak["set"] == ["speaker u000: in dev (d1b-000100), train (d1b-000000)"]
    assert merge([RESULT])["manifest"] == [] and merge([RESULT])["set"] == []  # judged from its items, not copied
