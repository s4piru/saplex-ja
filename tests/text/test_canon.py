import json

import pytest

from saplex.text import canon

PAD = 90
TOKENS = dict(enumerate(text.encode() for text in "、 ， 1 １ 〜 ～ ~ … ... ・・・ 「 」 ( カ ｶ 橋 箸 は 。 .".split()))
TOKENS |= {20: b"\xe3\x81", 21: "ガ".encode(), 22: "ｶﾞ".encode(), 23: "！".encode(), 24: b"!", 25: "『".encode()}
COUNTS = {0: 9, 2: 5, 4: 3, 6: 7, 7: 2, 10: 4, 13: 6, 15: 1, 16: 1, 17: 8, 18: 9, 21: 2, 24: 3}


def test_fold_joins_the_widths_the_wave_dashes_and_the_ellipses_and_nothing_else():
    assert canon.fold("１，ｶﾞ！") == "1,ガ!" and canon.fold("～") == canon.fold("~") == "〜"
    assert canon.fold("...") == canon.fold("‥") == canon.fold("・・・") == canon.fold("……") == "…"
    assert canon.fold("3.14") == "3.14" and canon.fold("、") != canon.fold(",") and canon.fold("。") != canon.fold(".")
    assert canon.fold("橋") != canon.fold("箸") and canon.fold("①") == "①" and canon.fold("㍻") == "㍻"


def test_only_brackets_and_quotation_marks_are_silent():
    assert all(canon.silent(text) for text in ("「", "』", "（", ")", "“”", '"', "＇"))
    assert not any(canon.silent(text) for text in ("", "、", "は", "「は」", "…", "1"))


def test_a_token_never_read_becomes_its_most_read_twin_or_pad():
    table = canon.build(TOKENS, COUNTS, PAD)
    assert table == {
        "c1": {
            3: ["curly", 2],  # １ -> 1
            5: ["curly", 6],  # ～ -> ~, read 7 times, not 〜, read 3 times
            8: ["curly", 7],  # ... -> …
            9: ["curly", 7],
            11: ["PAD", PAD],  # 」 was never read; 「 was, and stays
            12: ["PAD", PAD],
            14: ["curly", 13],  # ｶ -> カ
            22: ["curly", 21],  # ｶﾞ -> ガ
            23: ["curly", 24],  # ！ -> !
            25: ["PAD", PAD],
        },
        "space": {},
        "punct": [],
    }
    assert 1 not in table["c1"]  # "，" is "," in another width; no "," was read, and "、" is another sign
    assert 19 not in table["c1"] and 20 not in table["c1"]  # "." has no twin; half a character is no text
    assert json.loads(json.dumps(table))["c1"]["3"] == ["curly", 2]  # the file of the authors' loader


def test_a_mapping_that_changes_the_word_or_its_sound_is_refused():
    fine = {"c1": {3: ["curly", 2], 11: ["PAD", PAD]}, "space": {}, "punct": []}
    assert canon.checked(fine, TOKENS, PAD) is fine
    for wrong in ({15: ["curly", 16]}, {17: ["PAD", PAD]}, {11: ["PAD", 0]}, {1: ["curly", 0]}, {3: ["dash", 2]}):
        with pytest.raises(ValueError, match="another word or another sound"):
            canon.checked({"c1": wrong, "space": {}, "punct": []}, TOKENS, PAD)


def test_the_rows_of_the_hook_are_the_table_and_every_other_id_itself():
    table = {"c1": {"3": ["curly", 2], 11: ["PAD", PAD]}, "space": {}, "punct": []}
    assert canon.rows(table, 13) == [0, 1, 2, 2, 4, 5, 6, 7, 8, 9, 10, PAD, 12]
