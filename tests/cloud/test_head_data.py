"""Head data: the user's turns of a source record, what the head hears of them through the runtime's own rule, the
check of a reading, the records, and the labels. A made-up head, codec and mouth stand for the models."""

import json
import sys
import zlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tomllib
from test_records import CFG, NARROW, SPEC, TOKENS, read, run, stream

from saplex.cloud import head_data, records
from saplex.datagen import shards, timeline
from saplex.datagen.encode import SAMPLES
from saplex.serve.engines import head as engines_head
from saplex.serve.engines import script
from saplex.serve.engines.head import Beside
from saplex.stream import replay

READING = "三本ですね。わかりました。"
VOCABULARY = TOKENS | {5: "、".encode()}

TIMING = tomllib.loads((Path(__file__).parents[2] / "configs" / "data" / "timeline.toml").read_text("utf-8"))


class Head:
    """In the place of the thinker: every token of a script is the number of frames that the head heard of the
    turn, 1000 more for every window of it that it heard before. An answer has the slices of the served head's
    (features, a window of the ear, four slices of 12 layers, a token a slice), and `said` its slots as `Head`
    has them: 500 behind the turn, and one for every token that a slice has read."""

    def __init__(self):
        self.written, self.done, self.said, self.windows = [], False, 0, 0

    def clear(self):
        self.written, self.done, self.said, self.windows = [], False, 0, 0

    def turn(self):
        self.windows = 0
        yield from ()

    def listen(self, wave, rate):
        yield "hear"
        self.windows += 1

    def answer(self, wave, most, rate):
        yield from ["mel", "hear", "read", "read", "read", "read"]
        self.said = 500
        for _ in range(12):
            self.written.append(len(wave) // SAMPLES + 1000 * self.windows)
            yield "step"
            self.said += 1
        self.done = True


def clip(frames, kind="question", offset=3, quiet=()):
    user = np.full((frames, SAMPLES), 0.1, np.float32)
    user[list(quiet)] = 0
    return {"user": user, "tail": silence(3), "kind": kind, "offset": offset}


def silence(frames):
    return np.zeros((frames, SAMPLES), np.float32)


def drawn(offset, kind):
    """Whether `timeline.se_offset` may draw `offset` behind a user's turn of the kind `kind` with the table: from
    its row of the kind, or as a late start."""
    low, _, high = TIMING["se_offset"]["trailing" if kind in timeline.TRAILING else "clear"]
    late = TIMING["se_offset"]["late"]
    return low <= offset <= high or late[0] <= offset <= late[1]


@pytest.fixture
def source(tmp_path, monkeypatch):
    """A shard with a dialogue of two exchanges, whose audio is its samples as they are, composed as on main with
    its delay table (NARROW): the draws of the wide one give its room -47 dBFS, with frames that are loud to the
    rule beside the user's speech. The head data draws its own SE (`parts`) from TIMING."""

    def unpacked(file, dtype, always_2d):
        return np.frombuffer(file.read(), np.float32).reshape(-1, 2), 24000

    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=unpacked))
    _, _, dialogues, found, words, spans = run(tmp_path, 1)
    pack = lambda user, agent: np.stack([user, agent], 1).astype(np.float32).tobytes()  # noqa: E731
    cfg = CFG | NARROW
    made, test, *_ = records.build(dialogues, "a000", found, words, spans, read, cfg, SPEC, stream, pack, {}, TOKENS)
    (tmp_path / "shards").mkdir()
    shards.write_shard(made, tmp_path / "shards" / "000000.tar", test)
    return next(shards.read_shard(tmp_path / "shards" / "000000.tar")), found, words, spans


def test_folders_are_on_the_volume_of_their_pool():
    names = ["M2-04/a", "M7-A3/b/003", "/data/user-side/records/c", "M2-04/a", "M7-B4/d/train-000", "M7-D2/e"]
    assert [(name, pool, str(path)) for name, pool, path in head_data.folders(names)] == [
        ("M2-04/a", "plain", "/runs/M2-04/a/shards"),
        ("M7-A3/b/003", "processed", "/runs/M7-A3/b/003/shards"),
        ("/data/user-side/records/c", "real", "/data/user-side/records/c/shards"),
        ("M7-B4/d/train-000", "fact", "/runs/M7-B4/d/train-000"),
        ("M7-D2/e", "recall", "/runs/M7-D2/e"),
    ]


def facts(tmp_path, monkeypatch):
    """A folder of five fresh questions on the volume of the runs, with its audio on the data volume; the names
    of the files that are read."""
    folder = tmp_path / "runs" / "M7-B4" / "run" / "train-000"
    folder.mkdir(parents=True)
    row = {"source": "synthetic", "kind": "plain", "split": "train", "voice": "u007", "seed": 5}
    rows = [row | {"id": "f-0"}, row | {"id": "f-1", "kind": "processed"}, row | {"id": "f-2"}]
    rows += [row | {"id": "f-3", "source": "reazonspeech"}, row | {"id": "f-4", "split": "dev"}]
    (folder / "meta.json").write_text(json.dumps(rows), encoding="utf-8")
    np.savez(folder / "train.npz", ends=np.array([10, 20, 32, 40, 50]))
    wave = np.zeros(50 * 1280, np.float32)  # 16 kHz: the third utterance speaks in its frames 3 to 8
    wave[23 * 1280 : 29 * 1280] = 0.1 * np.sin(np.arange(6 * 1280))
    asked = []

    def unpacked(file, start, stop, dtype):
        asked.append(file)
        return wave[start:stop], 16000

    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=unpacked))
    monkeypatch.setattr(head_data.commonvoice, "MOUNT", str(tmp_path / "data"))
    monkeypatch.setattr(head_data.volume, "RUNS_MOUNT", str(tmp_path / "runs"))
    return asked


def test_a_folder_of_fresh_questions_gives_its_plain_utterances_as_one_turn_each(tmp_path, monkeypatch):
    asked = facts(tmp_path, monkeypatch)
    ((_, pool, folder),) = head_data.folders(["M7-B4/run/train-000"])
    silent, spoken = head_data.stored("M7-B4/run/train-000", pool, folder)
    assert asked == [str(tmp_path / "data" / "fresh" / "M7-B4" / "run" / "train-000" / "audio.flac")] * 2
    assert [one["meta"].id for one in (silent, spoken)] == ["f-0", "f-2"]
    meta = spoken["meta"]
    assert (meta.split, meta.user_voice, meta.frames, meta.rights_id) == ("train", "u007", 12, "synthetic-ja-v0")
    ((wave,), kinds) = spoken["waves"], spoken["kinds"]
    assert wave.shape == (12 * SAMPLES,) and wave.dtype == np.float32 and kinds == ["statement"]
    assert head_data.parts(silent, TIMING) == ([], None)  # nobody speaks in it
    (one,), quiet = head_data.parts(spoken, TIMING)
    loud = np.abs(one["user"]).max(1) > 1 / 128  # its speech (the resampling rings into a frame beside it)
    assert one["kind"] == "statement" and drawn(one["offset"], "statement") and loud[0] and loud[-1]
    assert 6 <= len(loud) <= 8
    assert not quiet(9).any() and quiet(9).shape == (9, SAMPLES)


ASKED = {"type": "number", "surface": "三人", "forms": ["三人", "3人", "３人", "三"]}


def recall(tmp_path, monkeypatch, pause=0.0):
    """A run of `users` with one record, a statement of 1.0 s and a question of 0.4 s (with `pause`, of 0.4 s of
    speech, `pause` s of silence and 0.4 s), processed by a chain that keeps the samples; the files that are read
    and the chains drawn."""
    folder = tmp_path / "runs" / "M7-D2" / "run"
    folder.mkdir(parents=True)
    record = {"id": "k000000-0", "voice": "u007", "kind": "processed", "seed": 9, "asked": ASKED}
    record["files"] = ["M7-D2/run-b1/line/u007/k000000-0-0.wav", "M7-D2/run-b1/line/u007/k000000-0-1.wav"]
    cfg = {"processed": {"level_dbfs": [-20.0, -20.0]}, "real": {}}
    (folder / "turns.json").write_text(json.dumps({"cfg": cfg, "records": [record]}), encoding="utf-8")
    question = np.full(9600, 0.1, np.float32)
    question = np.concatenate([question, np.zeros(round(pause * 24000), np.float32), question]) if pause else question
    said = {record["files"][0]: np.full(24000, 0.1, np.float32), record["files"][1]: question}
    read, chained = [], []

    def clip(file, dtype):
        read.append(file)
        return said[str(Path(file).relative_to(tmp_path / "runs"))], 24000

    def chain(wave, spans, seed, cfg):
        chained.append((seed, cfg))
        return wave, [{"step": "level"}]

    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=clip))
    monkeypatch.setattr(head_data.volume, "RUNS_MOUNT", str(tmp_path / "runs"))
    monkeypatch.setattr(head_data.fresh.augment, "process", chain)
    return read, chained, cfg


def test_a_run_of_users_gives_a_statement_and_its_question_in_one_voice_and_one_chain(tmp_path, monkeypatch):
    read, chained, cfg = recall(tmp_path, monkeypatch)
    asked = ASKED
    ((_, pool, where),) = head_data.folders(["M7-D2/run"])
    (one,) = head_data.stored("M7-D2/run", pool, where)
    assert (pool, one["meta"].id, one["meta"].user_voice, one["kinds"], one["asked"]) == (
        "recall",
        "k000000-0",
        "u007",
        ["statement", "question"],
        asked,
    )
    assert chained == [(9, cfg["processed"])] * 2 and len(read) == 2
    turns, quiet = head_data.parts(one, TIMING)
    # 0.3 s of silence before the speech (fresh.PAD): 1.0 s of speech touches 14 frames, 0.4 s six
    assert [(part["kind"], len(part["user"])) for part in turns] == [("statement", 14), ("question", 6)]
    assert all(drawn(part["offset"], part["kind"]) for part in turns) and not quiet(3).any()


def test_a_question_is_answered_by_its_detail_or_a_number_by_its_bare_numeral():
    seven = {"type": "number", "surface": "七人", "forms": ["七人", "7人", "７人", "七"]}
    assert head_data.answered("七人です。", seven) and head_data.answered("七。", seven)
    assert head_data.answered("7人ですね。", seven) and not head_data.answered("十七。", seven)
    assert not head_data.answered("八人です。", seven) and not head_data.answered("はい。", seven)
    for other in ("7時からです。", "七冊です。", "はい、5時7分ですね。", "七月七日です。", "7ページです。"):
        assert not head_data.answered(other, seven)  # the numeral with another counter: another detail
    assert head_data.answered("七です。", seven)
    thirty = {"type": "number", "surface": "30分間", "forms": ["三十分間", "30分間", "３０分間", "三十", "30", "３０"]}
    assert head_data.answered("30分です。", thirty) and head_data.answered("三十分ですね。", thirty)
    assert not head_data.answered("30秒です。", thirty)
    books = {"type": "number", "surface": "3冊", "forms": ["三冊", "3冊", "３冊", "三", "3", "３"]}
    assert not head_data.answered("3月23日です。", books)
    time = {"type": "time", "surface": "三時", "forms": ["三時", "3時", "３時"]}
    assert head_data.answered("三時です。", time) and not head_data.answered("三。", time)
    name = {"type": "name", "surface": "浅野", "forms": ["浅野", "あさの", "アサノ"]}
    assert head_data.answered("浅野さんです。", name) and not head_data.answered("佐藤さん。", name)


def test_write_plans_no_record_of_another_run_and_no_question_whose_script_does_not_answer(tmp_path, monkeypatch):
    seven = {"type": "number", "surface": "七人", "forms": ["七人", "7人", "７人", "七"]}
    said = {10: "七人です。", 11: "七人です。", 12: "はい。"}  # by the frames of the question: the script of each
    made = []
    for k, frames in enumerate(said):
        waves = [np.full(n * SAMPLES, 0.1, np.float32) for n in (14, frames)]
        meta = head_data.meta_of(f"k00000{k}-0", 0, "u007", 14 + frames)
        made.append({"meta": meta, "waves": waves, "kinds": ["statement", "question"], "asked": seven})
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())  # nothing of it is reached
    monkeypatch.setattr(head_data.textgen, "verify", lambda lock: None)
    monkeypatch.setattr(head_data.japanese, "vocabulary", lambda: {})
    monkeypatch.setattr(head_data.japanese, "load", lambda graph: (None, None, None))
    monkeypatch.setattr(head_data.japanese, "text", lambda tokens, ids: "".join(map(chr, ids)))
    monkeypatch.setattr(engines_head, "Head", lambda *args: SimpleNamespace(open=lambda: None))
    monkeypatch.setattr(engines_head, "Beside", lambda *args: None)
    monkeypatch.setattr(head_data, "stored", lambda name, pool, folder: iter(made))
    scripts = lambda beside, clips, steps, quiet, rng: [[], [*map(ord, said[len(clips[-1]["user"])])]]  # noqa: E731
    monkeypatch.setattr(head_data, "hear", scripts)

    def stop(graph):
        raise RuntimeError("the scripts are heard")

    monkeypatch.setattr(head_data.textgen, "load_simulator", stop)
    taken = {("M7-D2/run", "k000000-0")}
    with pytest.raises(RuntimeError, match="heard"):
        head_data.write(tmp_path, lambda: None, 9e9, "lock", "p", ["M7-D2/run"], 3, 0, TIMING, taken)
    planned = json.loads((tmp_path / "plans" / "0000.json").read_text(encoding="utf-8"))
    assert [(one["id"], one["pool"], one["asked"]) for one in planned] == [("k000001-0", "recall", "number")]


def test_served_hears_the_items_of_the_measure_as_a_record_and_compares_the_last_script(monkeypatch):
    loud = np.full(24 * 1920, 0.1, np.float32)  # 24 frames of speech
    paused = np.concatenate([loud[: 10 * 1920], np.zeros(9 * 1920, np.float32), loud[: 10 * 1920]])
    items = [
        ("set", {"id": f"i{k}", "checks": [{"turn": 1}], "clips": [{"pcm": loud}, {"pcm": pcm}]})
        for k, pcm in (
            (0, loud),
            (1, paused),
        )
    ]
    stored = [{"set": "set", "id": "i0", "pauses": 0, "before": {"ids": [27] * 12}}]
    stored += [{"set": "set", "id": "i1", "pauses": 1, "before": {"ids": [11] * 12}}, {"set": "set", "id": "i2"}]
    rows = head_data.served(Beside(Head(), lambda token: None, 24000), items, stored)
    # The last turn is heard from its first loud frame with 3 quiet frames: 24 + 3, and 10 + 3 behind the pause of
    # 9 quiet frames, behind which the script of the first 10 frames has 6 tokens (5 in the cache).
    assert [(row["id"], row["same"], row["tokens"], row["stored"]) for row in rows] == [
        ("i0", True, 12, 12),
        ("i1", False, 12, 12),
    ]
    assert [row["ids"][0] for row in rows] == [27, 13] and [row["stopped"] for row in rows] == [[], [6]]


def test_the_head_data_draws_the_mouths_se_as_the_composed_dialogues_do(source, tmp_path, monkeypatch):
    """The SE of a turn is drawn from `se_offset` of the timeline's table by `timeline.se_offset`, for every pool,
    from a seed of the record and the exchange: another table is another SE, with no other change."""
    exchanges, _ = head_data.parts(source[0], TIMING)
    for k, part in enumerate(exchanges):
        rng = np.random.default_rng(zlib.crc32(f"{source[0]['meta'].id}:{k}".encode()))
        assert part["offset"] == timeline.se_offset(part["kind"], rng, TIMING)
    shifted = {"clear": [9, 9, 10], "trailing": [14, 15, 16], "late_share": 0.0}  # no late start: checked below
    later = TIMING | {"se_offset": TIMING["se_offset"] | shifted}
    again, _ = head_data.parts(source[0], later)
    assert all(9 <= part["offset"] <= 10 for part in again)  # a turn `short` and one `statement`: both clear
    assert [part["user"].tobytes() for part in again] == [part["user"].tobytes() for part in exchanges]
    (made,), _ = built(tmp_path, source, ["read", "self"], timing=later)
    users = [event for event in made["meta"].events if event["type"] == "user_turn"]
    agents = [event for event in made["meta"].events if event["type"] == "agent_turn"]
    assert [agent["se_f"] - user["end_f"] for user, agent in zip(users, agents, strict=True)] == [
        part["offset"] for part in again
    ]
    late = TIMING | {"se_offset": TIMING["se_offset"] | {"late_share": 1.0, "late": [30, 30]}}
    assert [part["offset"] for part in head_data.parts(source[0], late)[0]] == [30] * len(exchanges)  # all late
    recall(tmp_path, monkeypatch)
    ((_, pool, where),) = head_data.folders(["M7-D2/run"])
    turns, _ = head_data.parts(next(head_data.stored("M7-D2/run", pool, where)), later)
    assert all(9 <= part["offset"] <= 10 for part in turns) and len(turns) == 2  # a statement and its question


def test_stored_leaves_out_the_records_that_left_out_json_names(tmp_path, monkeypatch):
    (tmp_path / "000000.tar").write_bytes(b"")
    made = [{"meta": SimpleNamespace(id=one, split="train"), "audio": b"x"} for one in ("d3b-000072", "d3b-000073")]
    monkeypatch.setattr(head_data.shards, "read_shard", lambda path: iter(made))
    monkeypatch.setitem(sys.modules, "soundfile", None)  # shards need no audio library
    name = "/data/user-side/records/20261210T005137Z-3b"  # a dialogue of a speaker of a held clip (M7-C1)
    assert [one["meta"].id for one in head_data.stored(name, "real", tmp_path)] == ["d3b-000072"]
    assert len(list(head_data.stored("/data/user-side/records/other", "real", tmp_path))) == 2


def test_build_goes_on_behind_a_plan_whose_source_is_no_longer_read(tmp_path, source):
    planned = plans(tmp_path, source[0], ["self", "read"])
    (one,), counts = built(tmp_path, source, [], planned=[planned[0] | {"id": "gone"}, *planned])
    assert counts["no source"] == 1 and counts["kept"] == 1 and one["meta"].id == "h-000001"


def test_build_leaves_out_a_planned_record_that_left_out_json_names_now(tmp_path, source, monkeypatch):
    held = lambda name: {source[0]["meta"].id} if name == str(tmp_path) else set()  # noqa: E731
    monkeypatch.setattr(head_data, "left_out", held)
    made, counts = built(tmp_path, source, ["self", "read"])
    assert made == [] and counts["no source"] == 1 and counts["kept"] == 0


def test_a_script_is_counted_by_what_it_has_to_copy():
    assert head_data.kinds_of("七") == ["number"] and head_data.kinds_of("18時半です。") == ["time"]
    assert head_data.kinds_of("1月31日に3人で東京へ行きます。") == ["time", "number", "name"]
    assert head_data.kinds_of("はい、そうですね。") == ["plain"]


def test_parts_cuts_the_users_turns_of_a_record_at_its_frames(source):
    record = source[0]
    exchanges, quiet = head_data.parts(record, TIMING)
    events = record["meta"].events
    assert [part["kind"] for part in exchanges] == ["short", "statement"]
    for part, asked in zip(exchanges, events[0::2], strict=True):
        loud = np.abs(part["user"]).max(1) > 1 / 128
        assert (
            loud[0] and loud[-1] and len(loud) in (14, 16) and loud.all()
        )  # the second of speech of the stand-in, not the room behind
        assert asked["start_f"] <= part["last"] and drawn(part["offset"], part["kind"])  # not the SE of the source
        assert [part["rows"][0][1], part["rows"][-1][1]] == [SPEC.se, SPEC.ss] and part["rows"][0][0] == 0
        assert np.abs(part["pcm"][-1]) > 0 and len(part["pcm"]) > 24000
    assert quiet(30).shape == (30, SAMPLES) and 0 < np.abs(quiet(30)).max() <= 1 / 128  # the room, never loud
    noisy = record | {"audio": (np.frombuffer(record["audio"], np.float32) + 0.01).tobytes()}
    assert head_data.parts(noisy, TIMING)[0] == []  # no frame is quiet to the rule: no turn ends
    wave = np.frombuffer(record["audio"], np.float32).reshape(-1, SAMPLES, 2).copy()
    wave[::4, 0, 0] = 0.01  # a click every fourth frame: the turns end, but no frame has quiet neighbours
    assert head_data.parts(record | {"audio": wave.tobytes()}, TIMING)[0] == []
    glued = head_data.glued(exchanges, [{"kind": "none", "glue": 2}], quiet)
    assert len(glued) == 1 and len(glued[0]["user"]) == sum(len(part["user"]) for part in exchanges) + 4
    assert glued[0]["kind"] == "short" and glued[0]["offset"] == exchanges[1]["offset"] and len(glued[0]["tail"]) == 3


def test_the_head_hears_a_turn_as_the_runtime_gives_it(monkeypatch):
    monkeypatch.setattr(head_data, "FED", (1.0, 8, 3))
    beside = Beside(Head(), lambda token: None, 24000)
    clips = [clip(20), clip(20), clip(20), clip(20), clip(130, quiet=range(60, 64)), clip(script.CAP + 1)]
    kinds = ["self", "early", "cut", "read", "read", "none"]
    steps = [{"kind": kind, "glue": 1} | ({"early": 3} if kind == "early" else {}) for kind in kinds]
    found = head_data.hear(beside, clips, steps, silence, np.random.default_rng(0))
    # 3 quiet frames behind a turn; 1 if the mouth has delegated before it ends, or its delegation has gone over
    assert [one and set(one) for one in found] == [{23}, {21}, {23}, {21}, {1033}, None]
    assert steps[2]["fed"] == 8 and "fed" not in steps[3]
    again = head_data.hear(beside, clips, steps, silence)  # the cut script of the plan, without a new draw
    assert again == found
    late = Beside(Head(), lambda token: None, 24000, prefill=False)
    assert head_data.hear(late, clips, steps, silence) == found


def test_a_delegation_on_the_last_frame_of_a_clip_does_not_go_over_to_the_next_turn():
    beside = Beside(Head(), lambda token: None, 24000)
    clips = [clip(20, offset=11), clip(20)]  # DELEGATE on the last of the 20 + 3 + 10 frames of the first clip
    found = head_data.hear(beside, clips, [{"kind": "read", "glue": 1}] * 2, silence)
    assert [set(one) for one in found] == [{23}, {23}] and not beside.asked  # both written at the 3rd quiet frame


def test_a_cut_script_stays_with_the_head_as_far_as_it_was_written(monkeypatch):
    monkeypatch.setattr(head_data, "FED", (1.0, 8, 3))
    beside = Beside(Head(), lambda token: None, 24000)
    head_data.hear(beside, [clip(20)], [{"kind": "cut", "glue": 1}], silence, np.random.default_rng(0))
    assert beside.head.said == 500 + 8 + 1 and beside.asked
    head_data.hear(beside, [clip(20)], [{"kind": "read", "glue": 1}], silence, np.random.default_rng(0))
    assert beside.head.said == 500 + 12 and not beside.asked


def test_a_script_that_the_user_goes_on_behind_stays_as_far_as_the_served_head_writes_it():
    beside = Beside(Head(), lambda token: None, 24000)
    kept, turn = [], beside.head.turn

    def watched():  # what the head has of the turn before when a turn opens
        kept.append(beside.head.said)
        yield from turn()

    beside.head.turn = watched
    clips = [clip(60, quiet=range(20, 28)), clip(60, quiet=range(20, 46))]  # pauses of 8 and 26 frames
    found = head_data.hear(beside, clips, [{"kind": "read", "glue": 1}] * 2, silence)
    # The script starts behind 3 quiet frames: the features and a window of the ear in that frame, a slice of 12
    # layers in each of the next four (the last gives the first token), then two tokens a frame. When the user
    # goes on behind 8 quiet frames, 3 tokens are in the cache and a 4th is written; behind 26 all 12 are.
    assert kept == [0, 500 + 3, 500 + 12, 500 + 12]
    assert [len(one) for one in found] == [4, 12, 12, 12]


def test_the_served_clock_gives_the_head_what_a_frame_leaves_it():
    beside = Beside(Head(), lambda token: None, 24000)
    served = head_data.Served(beside)
    beside.turn = script.Turn(frames=1, quiet=script.LIKELY, script=True)
    beside.jobs = [[beside.head.answer(np.zeros(SAMPLES, np.float32), 40, 24000), None]]
    kinds = []
    for _ in range(7):
        served.frame()
        kinds.append((beside.head.said, len(beside.head.written)))
    assert kinds == [(0, 0), (0, 0), (0, 0), (0, 0), (501, 2), (503, 4), (505, 6)]
    assert served() <= head_data.FRAME_S and beside.costs == head_data.BUDGETS


def test_a_reading_is_faithful_if_it_has_the_numbers_and_the_names_of_the_script():
    assert head_data.faithful("会議は15時から、3階です。", "会議は十五時から、三階ですよ。")
    assert not head_data.faithful("会議は15時からです。", "会議は五時からです。")  # another number
    assert not head_data.faithful("会議は15時からです。", "会議は十五分からです。")  # another counter
    assert not head_data.faithful("1500円です。", "千円です。") and head_data.faithful(
        "1,500円です。", "千五百円です。"
    )
    assert head_data.faithful("東京に行きます。", "とうきょうに行きますね。")  # a name, as it is read
    assert not head_data.faithful("東京に行きます。", "大阪に行きますね。")
    assert not head_data.faithful("虹が出ます。", "にじがでますよ。") and head_data.faithful(
        "にじです。", "にじですよ。"
    )
    assert head_data.ends({1: "は".encode(), 2: "い、".encode(), 3: b"\xe4"}, [1, 2, 3]) == [1, 3, 3]


def test_readings_keeps_what_passes_the_filters(monkeypatch):
    tokens = {ord(char): char.encode() for char in "はい、そうです。三時ごろ3"}
    monkeypatch.setattr(head_data.textgen, "read", lambda displays, ask: [("ハイソーデス", [])] * len(displays))
    answers = {"はい。": "はい、そうです。", "3時です。": "はい、そうです。", "そう": "", "です": "はい3"}
    asked = []

    def ask(conversations, limit):
        asked.extend(conversation[0]["content"] for conversation in conversations)
        return [answers[conversation[0]["content"].rsplit("：", 1)[1]] for conversation in conversations]

    tok = lambda text: {"input_ids": [ord(char) for char in text]}  # noqa: E731
    rows, why = head_data.readings(list(answers), tok, tokens, ask)
    assert rows[1:] == [None, None, None] and why == {"kept": 1, "detail": 1, "cut": 1, "characters": 1}
    assert rows[0] == {"display": "はい、そうです。", "ids": [ord(c) for c in "はい、そうです。"]} | {
        "reading": "ハイソーデス",
        "text": "はい、そうです。",
    }
    assert asked[0].startswith("次の「答え」は") and asked[0].endswith("答え：はい。")


def plans(tmp_path, record, kinds, written=(3,)):
    steps = [{"kind": kind, "glue": 1} | ({"row": "r"} if kind == "read" else {}) for kind in kinds]
    return [
        {"folder": str(tmp_path), "pool": "plain", "id": record["meta"].id, "steps": steps}
        | {"scripts": [[1, 2], list(written)], "turns": [1, 1]}
    ]


def built(tmp_path, source, kinds, selves=(), passes=True, written=(3,), planned=None, first=0, timing=TIMING):
    record, found, words, spans = source
    file = found["0000-03"]["file"]  # the clip of the stand-in for the reading
    rows = {"r": {"id": "r", "display": READING, "reading": "サンボンデスネワカリマシタ", "ids": [3]}}
    clips = {"r": {"file": file, "passes": passes, "voice": "a000"}}
    fillers, counts = {name: [([1, 2], np.full(9600, 0.2, np.float32))] for name in ("はい", "そうですね")}, Counter()
    pack = lambda user, agent: np.stack([user, agent], 1).astype(np.float32).tobytes()  # noqa: E731
    planned, gen = planned or plans(tmp_path, record, kinds, written), {"audio": "M7-D2/a"}
    made = head_data.build(
        planned,
        rows,
        clips,
        words,
        spans,
        read,
        fillers,
        set(selves),
        SPEC,
        timing,
        stream,
        pack,
        gen,
        VOCABULARY,
        0,
        first,
        counts,
    )
    return list(made), counts


def test_build_makes_a_head_record_of_a_plan(tmp_path, source):
    (one,), counts = built(tmp_path, source, ["self", "read"])
    meta = one["meta"]
    assert counts == {"kept": 1, "turn self": 1, "turn read": 1, "script whole": 1} | {
        "script number": 1,
        "script short": 1,
    }
    assert (meta.id, meta.split, meta.stage, meta.user_voice) == ("h-000000", "train", ["head"], "u000")
    assert meta.gen == {"audio": "M7-D2/a", "source": f"{tmp_path}:{source[0]['meta'].id}", "pool": "plain"}
    assert not replay(one["label"], one["fed"], SPEC) and len(one["label"]) == meta.frames
    kinds = [event.get("head", event["type"]) for event in meta.events]
    assert kinds == ["user_turn", "self", "user_turn", "read", "script"]
    last, told = meta.events[2]["end_f"], meta.events[4]
    # SCRIPT is fed in the frame in which the turn has ended (END quiet frames) and the head knows of DELEGATE
    # (sampled two frames behind the SE, known a frame later), and read before the next one.
    due = max(last + script.END, meta.events[3]["se_f"] + 3) + 1
    (start, first), (fed, token), (end, mark) = one["script"].tolist()  # the first token may be late (`head.SLOW`)
    assert (start, first, token, mark) == (due, script.SCRIPT, 3, script.CONFIRMED) and start < fed < end
    assert (told["start_f"], told["tokens"], told["confirmed"]) == (due, 1, True)
    said = one["label"].index(3)  # the reading, behind its script
    assert said >= fed and one["label"].count(script.DELEGATE) == 1 and one["label"].count(3) == 1
    asks = one["label"].index(script.DELEGATE)  # a filler and the comma that closes it, then a pause
    assert meta.events[3]["filler"] in (3, 6)
    for at in (1, 8)[: meta.events[3]["filler"] // 3]:  # a second one 3 frames before its sound, as the first
        assert one["label"][asks + at : asks + at + 3] == [1, 2, 5] and one["label"][asks + at + 3] in SPEC.pause
    user, agent = np.frombuffer(one["audio"], np.float32).reshape(-1, 2).T
    theirs = head_data.parts(source[0], TIMING)[0][1]["user"]  # the frames that the head heard, bit for bit
    start = meta.events[2]["start_f"]
    assert np.array_equal(user.reshape(-1, SAMPLES)[start : start + len(theirs)], theirs)
    assert np.abs(agent[(said + 4) * SAMPLES : (said + 8) * SAMPLES]).max() > 0  # the reading sounds
    shards.write_shard([one], tmp_path / "head.tar", (one["user_codes"][:50], one["agent_codes"][:50]))


def test_build_lets_the_filler_of_twice_follow_another_one_in_its_share_of_the_turns(tmp_path, source, monkeypatch):
    monkeypatch.setattr(head_data, "TWICE", ("そうですね", 0.5, 0.15))
    found = {}
    for first in range(12):
        (one,), _ = built(tmp_path, source, ["self", "read"], first=first)
        asks, pieces = one["label"].index(script.DELEGATE), one["meta"].events[3]["filler"]
        found[pieces] = one["label"][asks + 1 : asks + 12]
        assert not replay(one["label"], one["fed"], SPEC)
        agent = np.frombuffer(one["audio"], np.float32).reshape(-1, 2)[:, 1].reshape(-1, SAMPLES)
        sounds = np.abs(agent[asks + 4 : asks + 11]).max(1) > 0  # the first filler, 3 frames behind its word piece
        assert pieces == 3 or sounds.tolist() == [True] * 5 + [False, True]  # 0.4 s, and 0.15 s later the second
    assert set(found) == {3, 6} and found[3][:3] == [1, 2, 5] and found[3][3] in SPEC.pause
    # a pause behind each comma: the second filler stands 3 frames before the frame in which it sounds most
    assert found[6][:10] == [1, 2, 5, SPEC.pause[3], -100, -100, -100, 1, 2, 5] and found[6][10] in SPEC.pause


def test_build_makes_a_record_of_an_utterance_of_facts(tmp_path, source, monkeypatch):
    facts(tmp_path, monkeypatch)
    step = {"kind": "read", "glue": 1, "row": "r"}
    planned = [{"folder": "M7-B4/run/train-000", "pool": "fact", "id": "f-2", "steps": [step]}]
    planned[0] |= {"scripts": [[3]], "turns": [1]}
    (one,), counts = built(tmp_path, source, [], planned=planned)
    meta = one["meta"]
    assert counts == {"kept": 1, "turn read": 1, "script whole": 1, "script number": 1, "script short": 1}
    assert meta.gen == {"audio": "M7-D2/a", "source": "M7-B4/run/train-000:f-2", "pool": "fact"}
    assert (meta.user_voice, meta.agent_voice, meta.stage) == ("u007", "a000", ["head"])
    assert [event.get("head", event["type"]) for event in meta.events] == ["user_turn", "read", "script"]
    assert not replay(one["label"], one["fed"], SPEC) and one["label"].count(script.DELEGATE) == 1
    user = np.frombuffer(one["audio"], np.float32).reshape(-1, 2)[:, 0].reshape(-1, SAMPLES)
    spoken = list(head_data.stored(*head_data.folders(["M7-B4/run/train-000"])[0]))[1]
    (theirs,), _ = head_data.parts(spoken, TIMING)
    start = meta.events[0]["start_f"]
    assert np.array_equal(user[start : start + len(theirs["user"])], theirs["user"])  # as the head heard it
    assert not user[:start].any()  # silence around it


def test_build_counts_the_question_of_a_record_of_recall_and_the_short_scripts_behind_a_stop(
    tmp_path, source, monkeypatch
):
    recall(tmp_path, monkeypatch, pause=0.8)
    steps = [{"kind": "read", "glue": 1, "row": "r"}, {"kind": "read", "glue": 1, "row": "r"}]
    planned = [{"folder": "M7-D2/run", "pool": "recall", "id": "k000000-0", "steps": steps, "asked": "number"}]
    planned[0] |= {"scripts": [[3], [3], [3]], "turns": [1, 2]}  # the user goes on behind a pause in the question
    (one,), counts = built(tmp_path, source, [], planned=planned)
    assert counts == {"kept": 1, "turn read": 2, "script whole": 2, "script number": 2, "script short": 2} | {
        "script short behind a stop": 1,
        "asked number": 1,
        "asked short": 1,
    }
    assert one["meta"].gen["pool"] == "recall" and one["meta"].user_voice == "u007"
    assert [event.get("head", event["type"]) for event in one["meta"].events] == [
        "user_turn",
        "read",
        "user_turn",
        "read",
        "script",
        "script",
    ]


def test_build_lets_the_mouth_answer_by_itself_where_the_labels_say_so(tmp_path, source):
    (one,), counts = built(tmp_path, source, ["self", "read"], [(0, 1)])
    assert counts["turn read"] == 1  # the script has a number: the turn stays delegated
    (one,), counts = built(tmp_path, source, ["self", "read"], [(0, 1)], written=(1, 2))
    assert counts == {"kept": 1, "turn self": 2} and one["script"].shape == (0, 2)
    assert one["label"].count(3) == 1 and script.DELEGATE not in one["label"]
    assert not replay(one["label"], one["fed"], SPEC)


def test_build_leaves_out_a_plan_whose_turns_of_the_rule_it_hears_otherwise(tmp_path, source):
    planned = plans(tmp_path, source[0], ["self", "read"])
    planned[0] |= {"scripts": [[1, 2], [1, 2], [3]], "turns": [2, 1]}  # `write` heard the first clip as two turns
    made, counts = built(tmp_path, source, [], planned=planned)
    assert made == [] and counts == {"turns differ": 1}  # else the mouth reads [3] behind the script [1, 2]


def test_build_ends_a_record_before_a_reading_without_a_clip(tmp_path, source):
    (one,), counts = built(tmp_path, source, ["self", "read"], passes=False)
    assert counts == {"kept": 1, "turn self": 1}
    made, counts = built(tmp_path, source, ["read", "read"], passes=False)
    assert made == [] and counts == {"no reading": 1}


def test_margins_gives_the_turns_that_a_script_helps_too_little():
    turns = [[0, 1, 2.0, 2.4, 10], [0, 2, 1.0, 3.0, 12], [3, 0, 2.0, 1.9, 8]]
    assert head_data.margins(turns, 0.5) == [(0, 1), (3, 0)] and head_data.margins(turns, 0.0) == [(3, 0)]
    assert head_data.margins(turns, 0.5, 2.0) == [(3, 0)] and head_data.margins(turns, 9.0, 2.5) == [(0, 1), (3, 0)]
    # with `alone` the loss without the script decides, whether the script helps or not (decision 0114)
    assert head_data.margins([[0, 0, 0.4, 0.5, 10], [0, 1, 0.9, 0.5, 10], [0, 2, 0.4, 1.5, 10]], 0.0, 1.0) == [
        (0, 0),
        (0, 1),
    ]


def test_label_goes_on_from_the_parts_of_a_start_with_the_same_set_and_pack_alone(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setattr(head_data, "ROOT", str(tmp_path))
    (tmp_path / "set" / "shards").mkdir(parents=True)
    (tmp_path / "set" / "shards" / "000000.tar").touch()
    out = tmp_path / "run"

    def label(pack, name="set"):
        return head_data.label(out, lambda: None, 0.0, None, [], name, pack, SPEC, 0)

    head_data.started(out / "label.json", {"set": "set", "pack": "M4-03/a"}, out / "labels")
    (out / "labels").mkdir()
    (out / "labels" / "000000.json").write_text("[[0, 1, 2.0, 2.5, 9]]", encoding="utf-8")  # a part that is done
    assert label("M4-03/a") == {"set": "set", "pack": "M4-03/a", "read": 1, "left": 0, "deciles": [0.5] * 9}
    assert json.loads((out / "labels.json").read_text(encoding="utf-8"))["pack"] == "M4-03/a"
    for pack, name in (("M7-C2/b", "set"), ("M4-03/a", "other")):  # the part is of another mouth, or set
        with pytest.raises(ValueError, match="label.json"):
            label(pack, name)
    (out / "label.json").unlink()  # nor are parts of a start that did not say what it was started with
    with pytest.raises(ValueError, match="label.json"):
        label("M4-03/a")


@pytest.mark.torch
def test_gains_reads_the_loss_of_a_reading_with_and_without_its_script(tmp_path, source):
    torch = pytest.importorskip("torch")

    class Mouth:
        """Its hidden state is the sum of what it has read, and a token is the likelier the more of it."""

        pin, ear = torch.zeros(1), None

        def embed(self, ids):
            return torch.nn.functional.one_hot(ids % 64, 64).float()

        def hear(self, codes):
            return torch.zeros(*codes.shape[:-1], 64)

        def fuse(self, user, tokens):
            return tokens

        def __call__(self, embeds):
            return embeds.float().cumsum(1)

        def logits(self, hidden):
            return 4 * hidden[..., torch.arange(152000) % 64]

    (one,), _ = built(tmp_path, source, ["self", "read"])
    (found,) = head_data.gains(Mouth(), one, [7, 8, 9], SPEC, 0)
    exchange, helped, alone, count = found
    assert (exchange, count) == (1, 1) and alone - helped == pytest.approx(4, abs=0.2)  # the script has the token
    other = one | {"script": np.where(one["script"] == 3, 5, one["script"])}  # a script without the token
    (found,) = head_data.gains(Mouth(), other, [7, 8, 9], SPEC, 0)
    assert found[1] == pytest.approx(found[2]) == pytest.approx(alone)
