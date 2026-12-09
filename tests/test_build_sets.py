"""Tests of `scripts/build_sets.py` that need no provider: what its entry point starts, makes again and stores."""

import pytest

from saplex.datagen import tts
from saplex.text.kana import count_morae, to_kana

build_sets = pytest.importorskip("build_sets")  # needs the extra `cloud`, which make setup does not install

WRONG = "e11-dev-000-0"  # the designed clip of this row is heard wrong at the first try, the Open JTalk one always


def made(file, voice, row, morae) -> dict:
    """A clip at 8 morae a second."""
    clip = {"file": file, "cell": "line", "voice": voice, "row": row, "samples": morae * tts.RATE // 8}
    return clip | {"capped": False, "similarity": 0.9}


class Jobs:  # in the place of the four cloud functions
    def __init__(self):
        self.spoken, self.heard, self.packed, self.saved = [], [], [], []

    def starmap(self, parts):  # speak
        cells = [cell for *_, part in parts for cell in part]
        self.spoken.append([(cell["voice"], cell["seed"], [row["id"] for row in cell["rows"]]) for cell in cells])
        clips = [
            made(f"line/{cell['voice']}/{row['id']}.wav", cell["voice"], row["id"], row["morae"])
            for cell in cells
            for row in cell["rows"]
        ]
        yield {"clips": clips, "seconds": 100.0}

    def spawn(self, run, rows):  # jtalk
        self.said = [made(f"ojt/{row['id']}.wav", "user", row["id"], count_morae(to_kana(row["text"]))) for row in rows]
        return self

    def get(self):
        return {"clips": self.said, "seconds": 36.0}

    def map(self, runs, parts):  # hear
        self.heard.append([len(part) for part in parts])
        for part in parts:
            rows = []
            for clip in part:
                wrong = WRONG in clip["file"] and (len(self.heard) == 1 or clip["file"].startswith("ojt"))
                text = "ぜんぜん違うことを言っています。" if wrong else clip["text"]
                rows.append(
                    {
                        "file": clip["file"],
                        "heard": text,
                        "words": [[text[:-1], 0.1, 3.9]],
                        "level": -20.0,
                        "before": None,
                    }
                )
            yield {"rows": rows, "seconds": 50.0}

    def remote(self, *arguments):  # pack
        self.packed.append(arguments)
        return {"rows": [["e11-dev-voices", "1 of 1", 5, 1, "0.3"]], "same": [8, 8], "seconds": 4.0}


def test_main_makes_a_failed_clip_again_and_stores_what_passed(monkeypatch, capsys):
    jobs = Jobs()
    for name in ("speak", "jtalk", "hear", "pack"):
        monkeypatch.setattr(build_sets, name, jobs)
    monkeypatch.setattr(build_sets, "left", lambda run: {"line": {}, "ojt": {}, "seed": 0})
    monkeypatch.setattr(
        build_sets, "save", lambda run, state: jobs.saved.append((state["seed"], len(state["line"]), len(state["ojt"])))
    )
    build_sets.main.info.raw_f(count=1, out="pilot", run="")
    first, second = jobs.spoken
    # 8 sets of one item in the designed voices: 5 questions, a fact, 2 clips of E4 and a monologue for each split.
    clips = sum(len(rows) for _, _, rows in first)
    assert [seed for _, seed, _ in first] == [1] * 8 and second == [("u180", 2, [WRONG])]
    assert {voice for voice, _, _ in first} == {"u180", "u181", "u182", "u183", "u190", "u191", "u192", "u193"}
    assert jobs.heard == [[17, 17, 16], [1]] and clips == 25  # every clip is heard, in three jobs
    assert jobs.saved == [(1, clips - 1, clips - 1), (2, clips, clips - 1)]
    ((run, out, planned, state, references),) = jobs.packed
    assert out == "pilot" and len(planned) == 16 and all(len(one["items"]) == 1 for one in planned)
    assert state["line"][WRONG] == {
        "file": f"line/u180/{WRONG}.wav",
        "text": "今日の夕ご飯は何を作ればいいと思いますか。",
    }
    assert WRONG not in state["ojt"] and state["ojt"]["e11-dev-000-1"]["file"] == "ojt/e11-dev-000-1.wav"
    assert sorted(references) == sorted({voice for voice, _, _ in first}) and references["u180"].endswith(
        "u180/reference.wav"
    )
    printed = capsys.readouterr().out
    assert f"run {run}: {clips} clips (line), {clips} clips (ojt)" in printed
    assert "try 1: 1 clips to make (line), 1 clips to make (ojt)" in printed
    # 100 + 150 + 100 + 50 s of L4 jobs at 1.0572 USD an hour, 40 s of CPU jobs at 0.3172
    assert "400 s of L4 jobs and 40 s of CPU jobs, $0.12 at list price" in printed
    assert "Reference clips the same as the registry's: 8 of 8." in printed and "| e11-dev-voices | 1 of 1 |" in printed
    assert (
        f"not passed (ojt): {WRONG} 今日の夕ご飯は何を作ればいいと思いますか。" in printed
        and "kana CER above the gate" in printed
    )


def test_a_run_that_goes_on_makes_only_what_is_missing_or_has_another_text(monkeypatch):
    rows = [{"id": "a", "text": "一"}, {"id": "b", "text": "二"}, {"id": "c", "text": "三"}]
    state = {"line": {"a": {"file": "line/u180/a.wav", "text": "一"}, "b": {"file": "line/u180/b.wav", "text": "に"}}}
    assert build_sets.missing(state, "line", rows) == rows[1:]
