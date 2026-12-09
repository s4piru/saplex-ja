"""The second hearing of the replies and the comparison of the two timings."""

import sys
from types import SimpleNamespace

import pytest
from test_tts_bakeoff import Job
from test_voice_bank import RATES, folder, heard

from saplex.cloud import onsets, tts_bakeoff, voice_bank

REPLY = {"id": "0000-01", "display": "一人で行く。", "reading": "ヒトリデイク", "ids": [1, 2, 3, 4, 5]}
PIECES = {1: "一人", 2: "で", 3: "行", 4: "く", 5: "。"}


class Aligner:
    """Every text without its commas is cut into words of two characters, 0.2 s each from 0.1 s on."""

    def __init__(self):
        self.calls = []

    def align(self, audio, text, language):
        self.calls.append((len(audio), text))
        text = [t.replace("、", "") for t in text]
        word = SimpleNamespace
        return [
            [
                word(text=t[k : k + 2], start_time=round(0.1 + 0.1 * k, 2), end_time=round(0.3 + 0.1 * k, 2))
                for k in range(0, len(t), 2)
            ]
            for t in text
        ]


TOK = SimpleNamespace(decode=lambda ids: "".join(PIECES[k] for k in ids))


def test_second_times_the_reading_in_hiragana_and_finds_the_characters_of_the_tokens(tmp_path):
    clips = [REPLY | {"file": f"line/a000/{k}.wav"} for k in range(3)]
    aligner, read = Aligner(), []
    rows = onsets.second(tmp_path, 2e9, aligner, TOK, clips, 2, lambda path: read.append(path) or [0.0])
    assert (
        aligner.calls == [(2, ["ひとりで、いく"] * 2), (1, ["ひとりで、いく"])]
        and read[0] == tmp_path / "line/a000/0.wav"
    )
    assert rows[2] == {
        "file": "line/a000/2.wav",
        "kana": [["ひと", 0.1, 0.3], ["りで", 0.3, 0.5], ["いく", 0.5, 0.7]],
        "spans": [(0, 2), (2, 3), (3, 4), (4, 5), (5, 6)],
    }
    with pytest.raises(TimeoutError):
        onsets.second(tmp_path, 0, aligner, TOK, clips, 2, lambda path: [0.0])
    with pytest.raises(RuntimeError, match="spell '一人で', not '一人で行く。'"):
        onsets.second(tmp_path, 2e9, aligner, TOK, [clips[0] | {"ids": [1, 2]}], 2, lambda path: [0.0])


def test_second_hears_a_batch_that_the_gpu_does_not_hold_in_halves(tmp_path, monkeypatch):
    class Full(Exception):
        pass

    cuda = SimpleNamespace(empty_cache=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, OutOfMemoryError=Full))
    aligner = Aligner()
    align = aligner.align

    def small(audio, text, language):  # more than one clip does not fit
        if len(audio) > 1:
            raise Full
        return align(audio, text, language)

    aligner.align = small
    clips = [REPLY | {"file": f"line/a000/{k}.wav"} for k in range(3)]
    rows = onsets.second(tmp_path, 2e9, aligner, TOK, clips, 4, lambda path: [0.0])
    assert [row["file"] for row in rows] == [clip["file"] for clip in clips] and [n for n, _ in aligner.calls] == [
        1
    ] * 3


def test_timings_and_render_compare_the_two_hearings_of_the_replies_that_pass(tmp_path):
    found = [{"file": f"line/a000/{k}.wav", "row": "0000-01", "passes": k < 2} for k in range(3)]
    words = [["一人", 0.1, 0.4], ["で", 0.4, 0.5], ["行く", 0.5, 0.7]]
    heard = [{"file": clip["file"], "words": words} for clip in found]
    seen = onsets.second(tmp_path, 2e9, Aligner(), TOK, [REPLY | {"file": clip["file"]} for clip in found], 4, str)
    seen[1]["kana"][2] = ["いく", 0.9, 1.1]  # the second clip: 行く 0.4 s later by its reading
    pairs = onsets.timings([REPLY], found, heard, seen)
    assert len(pairs) == 2 and pairs[0][0].onset_s == [0.1, 0.4, 0.5, 0.6, 0.7]
    assert pairs[0][1].onset_s == [0.1, 0.4, 0.5, 0.6, 0.7] and pairs[1][1].onset_s == [0.1, 0.4, 0.9, 1.0, 1.1]
    assert onsets.render(found, pairs).splitlines()[2:] == [
        "| Clips, and those that pass the gate of the agent | 3, 2 |",
        "| Tokens, and heads of groups (first token, bunsetsu starts) | 10, 4 |",
        "| Heads of groups within one frame (`agreement`) | 75.0% |",
        "| Heads of groups at the same time | 3 (75.0%) |",
        "| Heads of groups: median and 95th percentile of the difference, s | 0.000, 0.400 |",
        "| All tokens within one frame | 7 (70.0%) |",
        "| Tokens with the onset of the token before, by the text | 0 (0.0%) |",
        "| Replies with a confidence below 1: by the text, by the reading | 0, 0 |",
    ]


def test_onsets_runs_the_three_jobs_for_the_replies_and_prints_the_table(tmp_path, monkeypatch, capsys):
    script = pytest.importorskip("tts_bakeoff")
    with pytest.raises(SystemExit, match="run it with SAPLEX_TASK=M1-05"):
        script.onsets.info.raw_f(scripts=str(tmp_path))
    replies = voice_bank.lines(folder(tmp_path), 4)[:4]
    made, cells, rows = voice_bank.plan(replies, [0], 0, 0, 0)
    clips, found = heard(made, cells, rows, RATES, {})
    first = Job({"run": "run8", "clips": clips, "batches": [1, 1], "gpu": "NVIDIA L4", "seconds": {"job": 60.0}})
    second = Job({"rows": found, "seconds": {"job": 30.0}})
    spans = {"0000-01": [(0, 3), (3, 9)], "0000-03": [(0, 13)]}
    seen = [{"file": c["file"], "kana": [], "spans": spans[c["row"][:2] + "00" + c["row"][4:]]} for c in clips[1:]]
    third = Job({"rows": seen, "seconds": {"job": 10.0}})
    for name, job in (("TASK", "M1-05"), ("synthesize_job", first), ("recognize_job", second), ("second_job", third)):
        monkeypatch.setattr(script, name, job)
    script.onsets.info.raw_f(scripts=str(tmp_path), lines=4, minutes=20)
    assert first.asked[1][2:4] == (made, cells)
    options, (run, _, deadline, asked, batch) = third.asked
    assert (options["gpu"], run, batch) == ("L4", "run8", 16) and options["timeout"] <= 1200
    assert asked[0] == {
        "file": "line/a000/0000-01.wav",
        "display": "はい、こんにちは。",
        "reading": "ハイコンニチワ",
    } | {"ids": [1, 2]}
    assert [clip["file"] for clip in asked] == [clip["file"] for clip in clips[1:]]  # not the reference
    out = capsys.readouterr().out.splitlines()
    assert out[3] == "Run `run8` on `NVIDIA L4`: 100 s for the three jobs, $0.03 at list price."
    passing = len(tts_bakeoff.tabulate(rows, clips, found)) - 1
    assert out[7] == f"| Clips, and those that pass the gate of the agent | 4, {passing} |"
