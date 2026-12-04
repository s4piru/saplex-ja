"""Real records: the plan of the dialogues, their turns from the clips, and the records with a made-up codec."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import tomllib
from test_tts_bakeoff import Job
from test_voice_bank import RATES, folder, heard

from saplex.cloud import records, tts_bakeoff, voice_bank
from saplex.datagen import shards, voices
from saplex.datagen.encode import SAMPLES
from saplex.stream import Spec, replay

SPEC = Spec.from_first_id()
CFG = tomllib.loads((Path(__file__).parents[2] / "configs" / "data" / "timeline.toml").read_text(encoding="utf-8"))
REGISTRY = {
    name: voices.Voice(
        name, text, int(name[1:]), voices.REFERENCE[name[0]], f"M1-04/run/reference/{name}/reference.wav"
    )
    for name, text in (
        ("a000", voices.AGENT),
        ("u000", "二十代の女性。"),
        ("u001", "四十代の男性。"),
        ("u002", "六十代の男性。"),
    )
}
WORDS = {
    "こんにちは。": [["こんにちは", 0.1, 0.7]],
    "はい、こんにちは。": [["はい", 0.2, 0.5], ["こんにちは", 0.8, 1.4]],
    "三本ください。": [["三本", 0.1, 0.5], ["ください", 0.5, 1.0]],
    "三本ですね。わかりました。": [["三本", 0.1, 0.5], ["ですね", 0.5, 0.9], ["わかりました", 1.3, 2.0]],
}
SPANS = {"はい、こんにちは。": [(0, 3), (3, 9)], "三本ですね。わかりました。": [(0, 13)]}


def run(tmp_path, count=2, wrong=()):
    """The plan of `count` dialogues and what the jobs leave for it: every clip lasts 2.5 s, and the clips whose
    file starts with `wrong` do not pass."""
    made, cells, dialogues = records.plan(voice_bank.lines(folder(tmp_path), 10**9), REGISTRY, count)
    by_id = {row["id"]: row for _, script in dialogues.values() for row in script}
    found = {
        row: {"file": f"line/{cell['voice']}/{row}.wav", "voice": cell["voice"]}
        for cell in cells
        for row in (r["id"] for r in cell["rows"])
    }
    for clip in found.values():
        clip["passes"] = not clip["file"].startswith(wrong)
    words = {clip["file"]: WORDS[by_id[row]["display"]] for row, clip in found.items()}
    spans = {clip["file"]: SPANS[by_id[row]["display"]] for row, clip in found.items() if clip["voice"] == "a000"}
    return made, cells, dialogues, found, words, spans


def read(file):
    """A clip of 2.5 s: the agent sounds all through it, a user for the first second."""
    return np.concatenate([np.full(24000, 0.1, np.float32), np.full(36000, 0.1 * ("a000" in file), np.float32)])


@contextmanager
def stream():
    """In the place of the codec: the code of a frame grows with its largest sample and with its pitch, and is
    the same in all 8 codebooks."""

    def step(pcm):
        frames = np.abs(pcm).reshape(2, -1, SAMPLES)
        moved = np.abs(np.diff(pcm, axis=1, append=0.0)).reshape(2, -1, SAMPLES)
        return np.repeat(np.rint(1000 * (frames.max(axis=2) + moved.mean(axis=2)))[:, None, :], 8, axis=1)

    yield step


def test_plan_gives_every_dialogue_a_user_voice_of_the_registry_and_the_agent_every_reply(tmp_path):
    made, cells, dialogues, *_ = run(tmp_path)
    assert [who["id"] for who in made] == ["a000", "u000", "u001"] and made[1]["description"] == "二十代の女性。"
    assert made[0] == voice_bank.voice("a", 0, voices.AGENT)
    found = [(cell["name"], cell["voice"], cell["icl"], [row["id"] for row in cell["rows"]]) for cell in cells]
    assert found == [
        ("line", "a000", False, ["0000-01", "0001-01", "0000-03", "0001-03"]),  # the shortest first
        ("line", "u000", True, ["0000-00", "0000-02"]),
        ("line", "u001", True, ["0001-00", "0001-02"]),
    ]
    assert list(dialogues) == ["0000", "0001"] and dialogues["0001"][0] == "u001"
    assert [row["id"] for row in dialogues["0001"][1]] == ["0001-00", "0001-01", "0001-02", "0001-03"]
    assert len(records.plan(voice_bank.lines(tmp_path, 10**9), REGISTRY, 9)[2]) == 3  # no more than there are


def test_turns_end_before_the_first_exchange_that_cannot_be_used(tmp_path):
    _, _, dialogues, found, words, spans = run(tmp_path)
    said = records.turns(dialogues["0000"][1], found, words, spans, read, SPEC)
    assert [(turn.role, turn.kind, turn.speech) for turn in said] == [
        ("user", "short", (0.1, 0.7)),
        ("agent", "statement", (0.2, 1.4)),
        ("user", "statement", (0.1, 1.0)),
        ("agent", "statement", (0.1, 2.0)),
    ]
    assert said[0].stream is None and said[1].stream[3]["starts"] == [0, 1] and len(said[3].pcm) == 60000
    *_, found, words, spans = run(tmp_path, wrong=("line/u000/0000-02",))
    assert len(records.turns(dialogues["0000"][1], found, words, spans, read, SPEC)) == 2
    assert records.turns(dialogues["0000"][1], {}, words, spans, read, SPEC) == []
    lost = words | {"line/a000/0000-01.wav": [["ちがう", 0.2, 0.5]]}
    assert records.turns(dialogues["0000"][1], found, lost, spans, read, SPEC) == []  # rejected: no word is found


def test_build_makes_a_record_of_every_dialogue_with_an_exchange(tmp_path):
    _, _, dialogues, found, words, spans = run(tmp_path, wrong=("line/u001/0001-00",))
    gen = {"audio": "M1-08/run"}
    made, test, rows = records.build(
        dialogues, "a000", found, words, spans, read, CFG, SPEC, stream, lambda *pcm: b"fLaC", gen
    )
    assert rows == [["0000", 2, 2], ["0001", 0, 2]] and len(made) == 1
    one = made[0]
    meta = one["meta"]
    assert (meta.id, meta.seed, meta.agent_voice, meta.user_voice) == ("d3b-000000", 0, "a000", "u000")
    assert (meta.split, meta.stage, meta.rights_id, meta.gen, one["audio"]) == (
        "train",
        ["3b"],
        records.RIGHTS,
        gen,
        b"fLaC",
    )
    assert [event["type"] for event in meta.events] == ["user_turn", "agent_turn"] * 2
    assert not replay(one["label"], one["fed"], SPEC) and len(one["label"]) == meta.frames
    assert one["user_codes"].shape == one["agent_codes"].shape == (meta.frames, 8)
    start, end = meta.events[1]["se_f"], meta.events[2]["start_f"]  # the reply sounds on the agent's channel only
    ours, theirs = (one[name][start + 6 : end - 2, 0] for name in ("agent_codes", "user_codes"))
    assert 100 <= ours.max() <= 101 and theirs.max() < 100
    assert test[0].shape == test[1].shape == (25, 8) and test[0].min() > 300 and not test[1].any()
    shards.write_shard(made, tmp_path / "a.tar", test)
    assert [back["meta"] for back in shards.read_shard(tmp_path / "a.tar")] == [meta]


def test_render_gives_the_numbers_of_the_report():
    result = {"rows": [["0000", 2, 4], ["0001", 0, 2], ["0002", 3, 3]], "frames": [600, 900], "bytes": 3_000_000}
    result |= {"audio": 2_400_000, "same": 2, "seconds": {"job": 30.0}, "device": "NVIDIA L4"}
    assert records.render(result).splitlines()[2:] == [
        "| Dialogues, and records (a dialogue with a usable exchange) | 3, 2 |",
        "| Exchanges in the records, of those of the scripts | 5 (55.6%) |",
        "| Frames, minutes | 1500, 2.0 |",
        "| Records read back from the shard as written | 2 of 2 |",
        "| Shard, MB a minute of dialogue: with the audio, codes and streams alone | 1.50, 0.300 |",
        "| Fourth job on `NVIDIA L4`, s a minute of dialogue | 15.0 |",
    ]


def test_records_runs_the_four_jobs_for_whole_dialogues(tmp_path, monkeypatch, capsys):
    script = pytest.importorskip("tts_bakeoff")
    with pytest.raises(SystemExit, match="run it with SAPLEX_TASK=M1-08"):
        script.records.info.raw_f(scripts=str(tmp_path))
    made, cells, dialogues, *_ = run(tmp_path)
    rows = [row | {"target": "", "yomi": ""} for _, lines in dialogues.values() for row in lines]
    clips, found = heard(made, cells, rows, RATES | {"u000": 8.0, "u001": 8.0}, {})
    voices.save(tmp_path / "voices.jsonl", list(REGISTRY.values()))
    first = Job({"run": "run9", "clips": clips, "batches": [1, 1], "gpu": "NVIDIA L4", "seconds": {"job": 60.0}})
    second = Job({"rows": found, "seconds": {"job": 20.0}})
    seen = [
        {"file": clip["file"], "kana": [], "spans": [[0, 1]]} for clip in clips if clip["file"].startswith("line/a000")
    ]
    third = Job({"rows": seen, "seconds": {"job": 10.0}})
    result = {"rows": [["0000", 2, 2], ["0001", 1, 2]], "frames": [600, 900], "bytes": 3_000_000, "audio": 2_400_000}
    fourth = Job(result | {"same": 2, "seconds": {"job": 30.0}, "device": "NVIDIA L4"})
    jobs = (("synthesize_job", first), ("recognize_job", second), ("second_job", third), ("records_job", fourth))
    for name, job in (("TASK", "M1-08"), ("CONFIGS", tmp_path), *jobs):
        monkeypatch.setattr(script, name, job)
    script.records.info.raw_f(scripts=str(tmp_path), minutes=20)
    assert first.asked[1][2:4] == (made, cells)
    assert [one["file"] for one in third.asked[1][2]] == [one["file"] for one in seen]  # only the replies
    options, (run_id, deadline, asked, agent, by_row, words, spans) = fourth.asked
    assert (options["gpu"], run_id, agent, asked) == ("L4", "run9", "a000", dialogues)
    assert set(by_row) == {row["id"] for row in rows} and by_row["0000-01"]["file"] == "line/a000/0000-01.wav"
    assert by_row == {clip["row"]: clip for clip in tts_bakeoff.tabulate(rows, clips, found) if clip["cell"] == "line"}
    assert words["line/u001/0001-00.wav"] == found[-2]["words"] or len(words) == 8
    assert spans == {one["file"]: [[0, 1]] for one in seen}
    out = capsys.readouterr().out.splitlines()
    assert out[3] == "Run `run9` on `NVIDIA L4`: 120 s for the four jobs, $0.04 at list price."
    assert out[7] == "| Dialogues, and records (a dialogue with a usable exchange) | 2, 2 |"
