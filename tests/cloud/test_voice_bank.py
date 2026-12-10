"""The run of the voice bank: the utterances it takes, its plan, and what it keeps of the clips."""

import json

import pytest
from test_tts_bakeoff import Job

from saplex.cloud import tts_bakeoff, voice_bank
from saplex.datagen import tts, voices
from saplex.datagen.schema import Utterance
from saplex.text.kana import count_morae, to_kana


def folder(tmp_path, scripts=3):
    """A text generation run: `scripts` scripts of two exchanges, the second one with a number in each utterance."""
    (tmp_path / "scripts").mkdir(exist_ok=True)
    rows = []
    for number in range(scripts):
        family = f"run-{number:04d}"
        turns = [
            Utterance("user", "こんにちは。", "コンニチワ", None, "short", ""),
            Utterance("agent", "はい、こんにちは。", "ハイコンニチワ", [1, 2], "statement", ""),
            Utterance("user", "三本ください。", "サンボンクダサイ", None, "statement", ""),
            Utterance("agent", "三本ですね。わかりました。", "サンボンデスネワカリマシタ", [3], "statement", ""),
        ]
        (tmp_path / "scripts" / f"{family}.jsonl").write_text("".join(turn.to_json() + "\n" for turn in turns), "utf-8")
        rows += [{"family": family, "turn": turn, "span": "三本", "reading": "サンボン"} for turn in (2, 3)]
    (tmp_path / "readings.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), "utf-8")
    return tmp_path


def test_a_monologue_is_a_row_for_each_of_its_sentences_and_the_bank_has_what_the_thinker_writes_short(tmp_path):
    (tmp_path / "scripts").mkdir()
    turns = [
        Utterance("user", "昨日は三本買いました。えーと、安かったので！それで…", "キノウワ", None, "monologue", ""),
        Utterance("agent", "三本ですね。わかりました。", "サンボンデスネワカリマシタ", [3], "statement", ""),
    ]
    (tmp_path / "scripts" / "run-0000.jsonl").write_text("".join(turn.to_json() + "\n" for turn in turns), "utf-8")
    spans = [{"family": "run-0000", "turn": 0, "span": "三本", "reading": "サンボン"}]
    (tmp_path / "readings.jsonl").write_text("".join(json.dumps(row) + "\n" for row in spans), "utf-8")
    reply, *said = voice_bank.lines(tmp_path, 10)
    assert reply["id"] == "0000-01" and reply["text"] == "三本ですね。わかりました。"
    assert [(row["id"], row["text"]) for row in said] == [
        ("0000-00.00", "昨日はさんぼん買いました。"),
        ("0000-00.01", "えーと、安かったので！"),
        ("0000-00.02", "それで…"),
    ]
    assert all((row["display"], row["reading"], row["kind"]) == (row["text"], "", "monologue") for row in said)
    # The bank of stage 4b: the agent's items with the ids of the text run, the users' clips by their voice.
    (tmp_path / "result.json").write_text(json.dumps({"backchannels": {"はい": [1, 2], "うん": [7]}}), "utf-8")
    clips = {
        "a": {
            "はい": ["M1-04/run/bc0/a000/ab00.wav", "M1-04/run/bc1/a000/ab00.wav"],
            "そうですね": ["x.wav"],
            "うん": [],
        },
        "u": {
            "うん": ["M1-04/run/bc/u000/ub01.wav", "M1-04/run/bc/u007/ub01.wav"],
            "へえ": ["M1-04/run/bc/u007/ub06.wav"],
        },
    }
    assert voice_bank.bank(tmp_path, clips) == {
        "a": [["はい", [1, 2], "M1-04/run/bc0/a000/ab00.wav"], ["はい", [1, 2], "M1-04/run/bc1/a000/ab00.wav"]],
        "u": {
            "u000": [["うん", "M1-04/run/bc/u000/ub01.wav"]],
            "u007": [["うん", "M1-04/run/bc/u007/ub01.wav"], ["へえ", "M1-04/run/bc/u007/ub06.wav"]],
        },
        "stop": {},
    }
    clips["stop"] = {"待って": ["M7-C8/run/stop/u007/sb01.wav"]}  # the stop phrases of a voice, by the voice
    assert voice_bank.bank(tmp_path, clips)["stop"] == {"u007": [["待って", "M7-C8/run/stop/u007/sb01.wav"]]}
    (tmp_path / "result.json").write_text(json.dumps({"run": "run"}), "utf-8")  # dialogues: no item of the agent
    assert voice_bank.bank(tmp_path, clips)["a"] == [] and voice_bank.bank(tmp_path, clips)["u"]["u000"]


def test_lines_takes_the_utterances_of_both_roles_with_the_fixed_readings_in_hiragana(tmp_path):
    rows = voice_bank.lines(folder(tmp_path), 4)
    assert [row["id"] for row in rows] == [
        "0000-01",
        "0000-03",
        "0001-01",
        "0001-03",
        "0000-00",
        "0000-02",
        "0001-00",
        "0001-02",
    ]
    assert [row["role"] for row in rows] == ["agent"] * 4 + ["user"] * 4
    assert rows[1] == {
        "id": "0000-03",
        "role": "agent",
        "kind": "statement",
        "display": "三本ですね。わかりました。",
        "reading": "サンボンデスネワカリマシタ",
        "ids": [3],
        "text": "さんぼんですね。わかりました。",
        "heard": None,
        "fits": True,  # the last turn of its script: nothing follows it
    }
    assert rows[4]["text"] == "こんにちは。" and rows[5]["text"] == "さんぼんください。"
    (tmp_path / "heard.json").write_text(json.dumps({"run-0001": {"1": 2}}), "utf-8")  # a run of stage 4a
    assert [row["heard"] for row in voice_bank.lines(tmp_path, 4)] == [None, None, 2, None, None, None, None, None]
    assert [row["fits"] for row in voice_bank.lines(tmp_path, 4)] == [False, True, False, True] + [False] * 4
    (tmp_path / "fits.json").write_text(json.dumps({"run-0000": {"1": True}, "run-0001": {"1": False}}), "utf-8")
    assert [row["fits"] for row in voice_bank.lines(tmp_path, 4)] == [True, True, False, True] + [False] * 4
    assert [row["id"] for row in voice_bank.lines(tmp_path, 2)] == [
        "0000-01",
        "0001-03",
        "0000-00",
        "0001-02",
    ]  # spread


def test_plan_gives_every_candidate_the_replies_and_the_first_user_voices_the_utterances(tmp_path):
    spoken = voice_bank.lines(folder(tmp_path), 4)
    made, cells, rows = voice_bank.plan(spoken, [0, 3], 5, 2, 2)
    assert [(who["id"], who["seed"]) for who in made] == [("a000", 0), ("a003", 3)] + [(f"u00{n}", n) for n in range(5)]
    assert all(who["description"] == voices.AGENT and who["text"] == voices.REFERENCE["a"] for who in made[:2])
    assert [who["description"] for who in made[2:]] == voices.descriptions(5) and made[2]["morae"] == 27
    found = [(cell["name"], cell["voice"], cell["icl"], cell["seed"], len(cell["rows"])) for cell in cells]
    assert found == [
        *(("line", "a000", False, 1, 4), ("bc0", "a000", False, 1, 20), ("bc1", "a000", False, 2, 20)),
        *(("line", "a003", False, 1, 4), ("bc0", "a003", False, 1, 20), ("bc1", "a003", False, 2, 20)),
        *(("line", "u000", True, 1, 2), ("bc", "u000", True, 1, 15)),
        *(("line", "u001", True, 1, 2), ("bc", "u001", True, 1, 15)),
    ]
    # The engine gets the text with the reading, the limit of a clip follows from the morae of the script's reading.
    assert cells[0]["rows"] == [  # the shortest first
        {"id": "0000-01", "text": "はい、こんにちは。", "morae": 7},
        {"id": "0001-01", "text": "はい、こんにちは。", "morae": 7},
        {"id": "0000-03", "text": "さんぼんですね。わかりました。", "morae": 13},
        {"id": "0001-03", "text": "さんぼんですね。わかりました。", "morae": 13},
    ]
    assert [row["id"] for row in cells[6]["rows"]] == ["0000-00", "0001-00"]  # every second utterance
    assert cells[1]["rows"][0] == {"id": "ab00", "text": "はい。", "morae": 2}
    assert cells[7]["rows"][:2] == [
        {"id": "ub00", "text": "はい。", "morae": 2},
        {"id": "ub01", "text": "うん。", "morae": 2},
    ]
    assert len(rows) == 8 + 20 + 15 and len({row["id"] for row in rows}) == 43
    assert rows[8] == {"id": "ab00", "kind": "backchannel", "display": "はい。", "reading": "", "text": "はい。"} | {
        "target": "",
        "yomi": "",
    }
    # A voice without an utterance has no empty cell: one utterance of a user, three voices that speak.
    few = voice_bank.plan(spoken[:5], [0], 3, 3, 1)[1]
    assert [(cell["name"], cell["voice"]) for cell in few][2:] == [
        ("line", "u000"),
        ("bc", "u000"),
        ("bc", "u001"),
        ("bc", "u002"),
    ]


def heard(made, cells, rows, rates, tails, wrong=()):
    """What the two jobs return for a plan: every voice speaks at its rate of `rates` and leaves its tail of `tails`
    (0.2 s if it has none), and the recognizer hears every text but those of the files that start with `wrong`."""
    by_id, clips, found = {row["id"]: row for row in rows}, [], []

    def add(cell, voice, row, text):
        file = f"{cell}/{voice}/{row}.wav"
        speech = count_morae(to_kana(text)) / rates[voice]
        samples = round(tts.RATE * (0.1 + speech + tails.get(voice, 0.2)))
        clip = {"file": file, "cell": cell, "voice": voice, "row": row, "seed": 1, "samples": samples}
        clips.append(clip | {"capped": False, "similarity": 1.0, "rows": 1, "seconds": 1.0})
        found.append(
            {
                "file": file,
                "heard": "ちがいます。" if file.startswith(wrong) else text,
                "words": [[text, 0.1, 0.1 + speech]],
            }
        )

    for who in made:
        add("reference", who["id"], "reference", who["text"])
    for cell in cells:
        for row in cell["rows"]:
            add(cell["name"], cell["voice"], row["id"], by_id[row["id"]]["text"])
    return clips, found


RATES = {"a000": 7.2, "a001": 6.8, "a002": 8.0, "u000": 8.0, "u001": 10.0, "u002": 7.0, "u003": 6.6}


def chosen(tmp_path, tails, wrong, rates=RATES):
    spoken = voice_bank.lines(folder(tmp_path), 4)
    made, cells, rows = voice_bank.plan(spoken, [0, 1, 2], 4, 3, 2)
    clips, found = heard(made, cells, rows, rates, tails, wrong)
    return voice_bank.select(tts_bakeoff.tabulate(rows, clips, found), made, "M1-04/run")


def test_select_takes_the_candidate_nearest_to_the_band_and_the_user_voices_that_are_heard_in_their_band(tmp_path):
    wrong = ("reference/u002/", "bc1/a001/ab03", "bc/u000/ub14", "line/a001/0000-01")
    registry, bank, text = chosen(tmp_path, {"a000": 0.8}, wrong)
    # a000 is inside the band but leaves 0.8 s at its end; a001 is 0.2 below the band and a002 0.5 above it.
    # u001 speaks too fast, u002 is not heard as written; u003 speaks no clip but is a voice.
    assert [voice.id for voice in registry] == ["a001", "u000", "u003"]
    assert registry[0] == voices.Voice(
        "a001", voices.AGENT, 1, voices.REFERENCE["a"], "M1-04/run/reference/a001/reference.wav"
    )
    assert registry[1].description == voices.descriptions(1)[0] and registry[2].seed == 3
    assert (
        list(bank) == ["a", "u"]
        and list(bank["a"]) == voices.BACKCHANNELS["a"]
        and list(bank["u"]) == voices.BACKCHANNELS["u"]
    )
    assert bank["a"]["はい"] == ["M1-04/run/bc0/a001/ab00.wav", "M1-04/run/bc1/a001/ab00.wav"]
    assert bank["a"]["うんうん"] == ["M1-04/run/bc0/a001/ab03.wav"]  # the second variant was not heard
    assert bank["u"]["はい"] == ["M1-04/run/bc/u000/ub00.wav"] and bank["u"]["ふうん"] == []  # u001 is not registered
    lines = text.splitlines()
    assert (
        lines[0]
        == "| Agent candidate | Seed | Replies that pass | Morae a second | Longest tail s | Backchannels that pass |"
    )
    assert lines[2:5] == [
        "| a000 | 0 | 4 (100.0%) | 7.20 | 0.80 | 40 (100.0%) |",
        "| a001 | 1 | 3 (75.0%) | 6.80 | 0.20 | 39 (97.5%) |",
        "| a002 | 2 | 4 (100.0%) | 8.00 | 0.20 | 40 (100.0%) |",
    ]
    assert lines[6:] == [
        "| What the run leaves |  |",
        "| --- | --- |",
        "| The agent | `a001` |",
        "| User voices designed | 4 |",
        "| Reference heard as written | 3 |",
        "| Of these inside 6.5 to 9.5 morae a second | 2 |",
        "| User voices registered | 2 |",
        "| User utterances that pass, registered voices | 2 (100.0%) |",
        "| User backchannels that pass, registered voices | 14 (93.3%) |",
        "| Clips of a backchannel in the bank, fewest and most: agent | 1 and 2 |",
        "| Clips of a backchannel in the bank, fewest and most: user | 0 and 1 |",
    ]


def test_select_takes_a_candidate_with_a_long_tail_only_if_every_candidate_has_one(tmp_path):
    registry, _, _ = chosen(tmp_path, {}, ())
    assert registry[0].id == "a000"  # no long tail anywhere: the one inside the band
    registry, _, _ = chosen(tmp_path, {"a000": 0.51, "a001": 0.6, "a002": 0.7}, ())
    assert registry[0].id == "a000"
    registry, _, _ = chosen(tmp_path, {"a000": 0.45}, (), RATES | {"a000": 7.6, "a001": 7.75, "a002": 6.7})
    assert registry[0].id == "a000"  # 0.45 s is no long tail, and 0.1 above the band is nearer than 0.3 below it


def test_no_more_than_two_hundred_user_voices_are_registered(tmp_path):
    made, cells, rows = voice_bank.plan(voice_bank.lines(folder(tmp_path), 4), [0], 230, 1, 1)
    rates = {who["id"]: 8.0 for who in made} | {"a000": 7.2, "u004": 9.6}
    clips, found = heard(made, cells, rows, rates, {})
    registry, _, text = voice_bank.select(tts_bakeoff.tabulate(rows, clips, found), made, "M1-04/run")
    assert (
        len(registry) == 201 and [voice.id for voice in registry[4:6]] == ["u003", "u005"] and registry[-1].id == "u200"
    )
    assert "| Of these inside 6.5 to 9.5 morae a second | 229 |\n| User voices registered | 200 |\n" in text


@pytest.fixture
def script():
    return pytest.importorskip("tts_bakeoff")  # needs the extra `cloud`, which make setup does not install


def test_bank_runs_the_two_jobs_and_writes_the_registry_and_the_bank(script, tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit, match="run it with SAPLEX_TASK=M1-04"):
        script.bank.info.raw_f(scripts=str(tmp_path))  # the folder and the tag of the bake-off
    spoken = voice_bank.lines(folder(tmp_path), 4)
    made, cells, rows = voice_bank.plan(spoken, [0, 1], 3, 2, 1)
    clips, found = heard(made, cells, rows, RATES, {})
    seconds = {"job": 100.0}
    first = Job({"run": "run7", "clips": clips, "batches": [9, 9], "gpu": "NVIDIA L4", "seconds": seconds})
    second = Job({"rows": found, "seconds": {"job": 50.0}})
    (tmp_path / "configs").mkdir()
    for name, value in (("TASK", "M1-04"), ("CONFIGS", tmp_path / "configs"), ("synthesize_job", first)):
        monkeypatch.setattr(script, name, value)
    monkeypatch.setattr(script, "recognize_job", second)
    script.bank.info.raw_f(scripts=str(tmp_path), seeds="0,1", lines=4, users=3, minutes=20)
    options, (run_id, deadline, voices_, cells_, batch) = first.asked
    assert (options["gpu"], options["timeout"], batch) == ("L4", 1200, 16) and (voices_, cells_) == (made, cells)
    assert second.asked[1][3] == tts_bakeoff.asked(rows, clips)
    registry = voices.load(tmp_path / "configs" / "voices.jsonl")
    assert (
        list(registry) == ["a000", "u000", "u002"]
        and registry["u002"].clip == "M1-04/run7/reference/u002/reference.wav"
    )
    bank = json.loads((tmp_path / "configs" / "backchannels.json").read_text(encoding="utf-8"))
    assert bank["a"]["はい"] == ["M1-04/run7/bc0/a000/ab00.wav"] and bank["u"]["うん"] == [
        "M1-04/run7/bc/u000/ub01.wav"
    ]
    out = capsys.readouterr().out.splitlines()
    assert out[0].endswith(": 87 clips, 1.06 USD an hour at list price, at most 0.37 USD for the two jobs")
    assert out[3] == (
        "Run `run7` on `NVIDIA L4`: 87 clips in 9 of 9 batches; 100 s of synthesis and 50 s of recognition, "
        "$0.04 at list price."
    )
    assert out[5].startswith("| Agent candidate | Seed |") and "| The agent | `a000` |" in out


def test_backs_adds_the_clips_that_pass_behind_the_bank_for_train_voices_alone(script, tmp_path, monkeypatch, capsys):
    registry = {
        name: voices.Voice(name, text, int(name[1:]), voices.REFERENCE[name[0]], f"M1-04/run/reference/{name}/r.wav")
        for name, text in (("a000", voices.AGENT), ("u000", "二十代の女性。"), ("u001", "四十代の男性。"))
    }
    registry["u185"] = voices.Voice(
        "u185", "三十代の女性。", 185, voices.REFERENCE["u"], "M1-04/run/reference/u185/r.wav"
    )
    old = {"a": {}, "u": {"うん": ["M1-04/run/bc/u000/ub01.wav"]}}
    assert voice_bank.lacking(registry, old) == ["u001"]  # neither the agent nor a dev voice (u185)
    assert [row["id"] for row in voice_bank.items("s")] == ["sb00", "sb01"] and len(voice_bank.items("u")) == 15
    (tmp_path / "configs").mkdir()
    voices.save(tmp_path / "configs" / "voices.jsonl", list(registry.values()))
    (tmp_path / "configs" / "backchannels.json").write_text(json.dumps(old, ensure_ascii=False), "utf-8")
    jobs, wrong = {}, ["bc/u001/ub01"]

    def both(rows, made, cells, gpu, batch, minutes):
        jobs.update(made=made, cells=cells)
        clips, found = heard(made, cells, rows, {"u000": 8.0, "u001": 8.0}, {}, wrong=tuple(wrong))
        run = {"run": "run9", "clips": clips, "gpu": "NVIDIA L4", "seconds": {"job": 100.0}}
        return run, {"rows": found, "seconds": {"job": 20.0}}, 0.001

    for name, value in (("TASK", "M7-C8"), ("CONFIGS", tmp_path / "configs"), ("both", both)):
        monkeypatch.setattr(script, name, value)
    script.backs.info.raw_f()
    assert [who["id"] for who in jobs["made"]] == ["u000", "u001"]  # train voices only
    cells = [(cell["name"], cell["voice"], len(cell["rows"])) for cell in jobs["cells"]]
    assert cells == [("bc", "u001", 14), ("stop", "u000", 2), ("stop", "u001", 2)]  # no ほんと
    bank = json.loads((tmp_path / "configs" / "backchannels.json").read_text(encoding="utf-8"))
    assert bank["u"]["うん"] == ["M1-04/run/bc/u000/ub01.wav"]  # u001's うん did not pass; the old clip stays first
    assert bank["u"]["はい"] == ["M7-C8/run9/bc/u001/ub00.wav"] and "ほんと" not in bank["u"]
    assert bank["stop"]["待って"] == ["M7-C8/run9/stop/u000/sb01.wav", "M7-C8/run9/stop/u001/sb01.wav"]
    assert capsys.readouterr().out.strip().endswith("of 2 train voices 2 have backchannels and 2 stop phrases.")
    # Again after a run that lost u001's stop phrases: only a voice without any gets them; the lists stay in order.
    bank["stop"] = {item: [file for file in files if "/u001/" not in file] for item, files in bank["stop"].items()}
    (tmp_path / "configs" / "backchannels.json").write_text(json.dumps(bank, ensure_ascii=False), "utf-8")
    assert voice_bank.lacking(registry, bank, "stop") == ["u001"]
    script.backs.info.raw_f()
    assert [(cell["name"], cell["voice"]) for cell in jobs["cells"]] == [("stop", "u001")]
    assert [who["id"] for who in jobs["made"]] == ["u001"]  # no reference made again for a voice that has all
    again = json.loads((tmp_path / "configs" / "backchannels.json").read_text(encoding="utf-8"))
    assert again["stop"]["待って"] == ["M7-C8/run9/stop/u000/sb01.wav", "M7-C8/run9/stop/u001/sb01.wav"]
    capsys.readouterr()
    # A run in which no stop phrase passes leaves the bank without them and says so.
    del again["stop"]
    (tmp_path / "configs" / "backchannels.json").write_text(json.dumps(again, ensure_ascii=False), "utf-8")
    wrong.append("stop/")
    script.backs.info.raw_f()
    assert "stop" not in json.loads((tmp_path / "configs" / "backchannels.json").read_text(encoding="utf-8"))
    assert capsys.readouterr().out.strip().endswith("of 2 train voices 2 have backchannels and 0 stop phrases.")
    wrong.remove("stop/")
    script.backs.info.raw_f()  # the stop phrases again
    with pytest.raises(SystemExit, match="nothing to make"):  # and then nothing is left to make
        script.backs.info.raw_f()
    found = [{"voice": "u001", "cell": "reference", "passes": False}]
    found.append({"voice": "u001", "cell": "bc", "row": "ub00", "passes": True, "file": "bc/u001/ub00.wav"})
    assert voice_bank.add(old, found, "M7-C8/r") == old  # a voice whose reference fails gets nothing
