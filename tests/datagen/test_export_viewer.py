"""The files of the listening viewer: what the page reads of a record."""

import dataclasses
import json

import numpy as np
from export_viewer import export, strip, write
from test_schema import META

from saplex.datagen.shards import write_shard
from saplex.stream import IGNORE, Spec

SPEC = Spec.from_first_id()
TOKENS = {1: "はい".encode(), 2: "、三".encode()[:5], 3: "三".encode()[2:] + "本".encode()}
LABEL = [IGNORE, SPEC.pad, SPEC.se, IGNORE, 1, SPEC.pause[2], 2, 3, SPEC.ss, SPEC.pad]
FED = [SPEC.ss, SPEC.pad, SPEC.se, SPEC.epad, 1, SPEC.pause[2], 2, 3, SPEC.ss, SPEC.pad]
EVENTS = [{"type": "user_turn", "start_f": 0, "end_f": 1}, {"type": "agent_turn", "se_f": 2, "ss_f": 8}]


def record(name, audio=b"fLaC"):
    meta = dataclasses.replace(META, id=name, frames=10, events=EVENTS)
    codes = np.zeros((10, 8), "int16")
    return {"meta": meta, "label": LABEL, "fed": FED, "cls": [0] * 10, "user_codes": codes, "agent_codes": codes} | {
        "audio": audio
    }


def test_strip_gives_every_frame_its_text_and_class():
    assert strip(LABEL, TOKENS, SPEC) == [
        ["", 0],
        ["", 1],
        ["SE", 5],
        ["", 0],
        ["はい", 2],
        ["P2", 3],
        ["、", 2],  # the token ends inside 三
        ["三本", 2],
        ["SS", 4],
        ["", 1],
    ]
    assert strip(FED, TOKENS, SPEC)[:4] == [["SS", 4], ["", 1], ["SE", 5], ["EPAD", 1]]


def test_export_has_what_the_page_reads():
    found = export(record("d3b-000001"), TOKENS, SPEC)
    assert list(found) == ["id", "frames", "frame_s", "voices", "events", "label", "fed"]
    assert (found["id"], found["frames"], found["frame_s"]) == ("d3b-000001", 10, 0.08)
    assert found["voices"] == {"user": META.user_voice, "agent": META.agent_voice} and found["events"] == EVENTS
    assert len(found["label"]) == len(found["fed"]) == 10 and found["fed"][4] == ["はい", 2]
    assert json.loads(json.dumps(found, ensure_ascii=False)) == found


def test_write_takes_the_first_records_with_audio(tmp_path):
    tone = (np.arange(200, dtype="int16").reshape(25, 8), np.zeros((25, 8), "int16"))
    write_shard(
        [record("d3b-000001"), record("d3b-000002", None), record("d3b-000003"), record("d3b-000004")],
        tmp_path / "a.tar",
        tone,
    )
    assert write(tmp_path / "a.tar", TOKENS, tmp_path / "data", 2) == ["d3b-000001", "d3b-000003"]
    assert sorted(path.name for path in (tmp_path / "data").iterdir()) == [
        "d3b-000001.flac",
        "d3b-000001.json",
        "d3b-000003.flac",
        "d3b-000003.json",
        "index.json",
    ]
    assert json.loads((tmp_path / "data" / "index.json").read_text()) == ["d3b-000001", "d3b-000003"]
    assert json.loads((tmp_path / "data" / "d3b-000003.json").read_text(encoding="utf-8"))["label"][7] == ["三本", 2]
    assert (tmp_path / "data" / "d3b-000001.flac").read_bytes() == b"fLaC"
