"""Tests of scripts/compare_units.py on made-up timings and on a made-up run."""

import sys
from pathlib import Path

from compare_units import HEAD, compare, sets, tally

from saplex.cloud import voice_bank
from saplex.datagen.schema import TokenTiming
from saplex.datagen.streams import Rejection

sys.path.insert(0, str(Path(__file__).parent / "cloud"))
from test_voice_bank import RATES, folder, heard  # noqa: E402

TIMING = TokenTiming([0.0, 0.3, 0.5, 0.9, 1.5], [3], [1, 4], [], 1.0)


def test_sets_are_the_bunsetsu_the_morphemes_and_the_starts_behind_punctuation():
    spans = [(0, 2), (2, 3), (3, 4), (4, 6), (6, 7)]  # はい|で|、|行く|よ: で and よ start a morpheme, 行く a bunsetsu
    found = sets(TIMING, "はいで、行くよ", spans)
    assert found["bunsetsu"] == TIMING
    assert (found["morpheme"].bunsetsu_starts, found["morpheme"].morph_starts) == ([1, 3, 4], [])
    assert (found["punctuation"].bunsetsu_starts, found["punctuation"].morph_starts) == ([3], [])


def test_tally_pools_the_tokens_of_the_replies_that_were_built():
    built = [
        (TIMING, ([], [], [], {"clip": 3, "starts": [0, 3], "offset": [0, -2, -5, 0, 1]})),
        (TIMING, ([], [], [], {"clip": 3, "starts": [0], "offset": [0, -1, -1, 2, 1]})),
        (TIMING, Rejection("token lag")),
    ]
    assert tally(built) == ["3 (1 token lag)", "3.33", "20.00% / 10.00%", "0 / 2 / 5 / 5", "1 (50.0%)"]
    assert tally(built[2:]) == ["1 (1 token lag)", "-", "-", "-", "-"]


def test_compare_builds_every_reply_that_passes_with_the_three_sets(tmp_path):
    replies = voice_bank.lines(folder(tmp_path), 4)[:4]
    made, cells, rows = voice_bank.plan(replies, [0], 0, 0, 0)
    clips, found = heard(made, cells, rows, RATES, {})
    spans = {"はい、こんにちは。": [(0, 3), (3, 9)], "三本ですね。わかりました。": [(0, 13)]}
    by_id = {row["id"]: row for row in replies}
    seen = [{"file": clip["file"], "spans": spans[by_id[clip["row"]]["display"]]} for clip in clips[1:]]
    lines = compare(replies, clips, found, seen, {}).splitlines()
    assert lines[0] == "| " + " | ".join(HEAD) + " |" and len(lines) == 2 + 3 * 2
    # The words of the made-up run spell the text of the engine: no word of 三本 is found in the text.
    assert (
        lines[2]
        == "| bunsetsu | 6.5 to 7.5 | 4 (2 alignment confidence) | 1.00 | 0.00% / 0.00% | 0 / 0 / 0 / 0 | 0 (0.0%) |"
    )
    assert lines[3] == lines[2].replace("6.5 to 7.5", "all")
    assert lines[6].startswith("| punctuation | 6.5 to 7.5 | 4 (2 alignment confidence) | 1.00 |")  # こんにちは
