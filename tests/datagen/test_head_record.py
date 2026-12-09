"""Tests of the head record: the scripts of a record as rows and events, what is refused, and the shard."""

import dataclasses

import numpy as np
import pytest
from test_schema import META
from test_shards import TEST

from saplex.datagen.head import CLASS, with_scripts
from saplex.datagen.shards import read_shard, write_shard
from saplex.datagen.streams import classes
from saplex.serve.engines.script import CONFIRMED, DELEGATE, SCRIPT
from saplex.stream import IGNORE, Spec, replay

SPEC = Spec.from_first_id()
PAD, SE, SS, EPAD = SPEC.pad, SPEC.se, SPEC.ss, SPEC.epad
# The user speaks, the mouth takes the floor, delegates, fills (21, 22), waits and reads (31 to 33); then the user
# speaks over a second answer, whose script is cut, and the mouth yields.
LABEL = [IGNORE, PAD, PAD, SE, IGNORE, DELEGATE, 21, 22, SPEC.pause[2], IGNORE, IGNORE, 31, 32, 33, SS, PAD]
LABEL += [SE, IGNORE, DELEGATE, 21, SPEC.pause[0], 41, SS, PAD]
FED = [SS, PAD, PAD, SE, EPAD, DELEGATE, 21, 22, PAD, PAD, EPAD, 31, 32, 33, SS, PAD]
FED += [SE, EPAD, DELEGATE, 21, EPAD, 41, SS, PAD]
WHOLE, CUT = ([7, 8, 9, 10, 11, 12], [31, 32, 33, 34]), ([20, 21, 22], [41, 42])


def record(label=LABEL, fed=FED):
    frames = len(label)
    codes = np.zeros((frames, 8), np.int16)
    meta = dataclasses.replace(META, id="head-000001", stage=["head"], frames=frames, heard_tokens={})
    streams = {"label": label, "fed": fed, "cls": classes(label, SPEC)}
    return {"meta": meta, "user_codes": codes, "agent_codes": codes, "audio": None} | streams


def test_the_stand_in_is_a_legal_stream_and_delegate_has_a_class_of_its_own():
    assert not replay(LABEL, FED, SPEC)
    assert [kind for kind, token in zip(classes(LABEL, SPEC), LABEL, strict=True) if token == DELEGATE] == [CLASS] * 2


def test_the_scripts_become_rows_in_the_order_read_and_an_event_each():
    made = with_scripts(record(), [WHOLE, CUT])
    rows = [[7, SCRIPT], [8, 31], [9, 32], [10, 33], [11, 34], [12, CONFIRMED], [20, SCRIPT], [21, 41], [22, 42]]
    assert made["script"].dtype == np.int32 and made["script"].tolist() == rows
    assert made["meta"].events[: len(META.events)] == META.events
    assert made["meta"].events[len(META.events) :] == [
        {"type": "script", "start_f": 7, "end_f": 12, "tokens": 4, "confirmed": True},
        {"type": "script", "start_f": 20, "end_f": 22, "tokens": 2, "confirmed": False},
    ]
    assert made["label"] == LABEL  # the streams are the record's


def test_a_record_without_a_script_has_no_row():
    label = [IGNORE, PAD, SE, IGNORE, 21, SS]
    made = with_scripts(record(label, [SS, PAD, SE, EPAD, 21, SS]), [])
    assert made["script"].shape == (0, 2) and made["meta"].events == META.events


def test_a_delegation_without_an_answer_goes_over_to_the_next_script():
    label = [*LABEL[:16], SE, IGNORE, 21, 22, SPEC.pause[0], 41, SS, PAD]  # the second turn does not delegate
    fed = [*FED[:16], SE, EPAD, 21, 22, EPAD, 41, SS, PAD]
    cut = (WHOLE[0][:3], WHOLE[1][:2])
    assert len(with_scripts(record(label, fed), [cut, CUT])["script"]) == 6
    with pytest.raises(ValueError, match="before frame 20 is not delegated"):
        with_scripts(record(label, fed), [WHOLE, CUT])  # the first was confirmed: the delegation is answered


@pytest.mark.parametrize(
    ("scripts", "error"),
    [
        ([([7, 8, 9], [31, 32, 33])], "3 frames for a script of 3 tokens"),
        ([([7, *range(8, 50)], list(range(41)))], "at most 40"),
        ([([7, 8], [SCRIPT])], "word pieces alone"),
        ([([6, 7], [31])], "before frame 6 is not delegated"),  # DELEGATE is fed in frame 5: the head knows at 6
        ([([7, 9, 9], [31, 32])], "rising frames"),
        ([([7, 8], [31]), ([8, 9], [32])], "rising frames"),
        ([([22, 23, 24], [41])], "rising frames from 1 to T - 1"),
    ],
)
def test_a_script_that_the_runtime_cannot_feed_is_refused(scripts, error):
    with pytest.raises(ValueError, match=error):
        with_scripts(record(), scripts)


def test_delegate_outside_its_class_or_fed_as_another_token_is_refused():
    one = record()
    with pytest.raises(ValueError, match="DELEGATE is a word piece of the class 6"):
        with_scripts(one | {"cls": [2 if kind == CLASS else kind for kind in one["cls"]]}, [WHOLE])
    fed = [21 if token == DELEGATE else token for token in FED]
    with pytest.raises(ValueError, match="DELEGATE is a word piece of the class 6"):
        with_scripts(record(fed=fed), [])


def test_a_shard_keeps_the_script_of_a_head_record_and_gives_other_records_none(tmp_path):
    head, plain = with_scripts(record(), [WHOLE, CUT]), record()
    plain["meta"] = dataclasses.replace(plain["meta"], id="d3b-000002")
    write_shard([head, plain], tmp_path / "000000.tar", TEST)
    found = list(read_shard(tmp_path / "000000.tar"))
    assert found[0]["script"].dtype == np.int32 and np.array_equal(found[0]["script"], head["script"])
    assert found[0]["meta"] == head["meta"] and "script" not in found[1]
    with pytest.raises(ValueError, match=r"script is int64 \(3,\), expected int32 \(P, 2\)"):
        write_shard([head | {"script": [1, 2, 3]}], tmp_path / "000001.tar", TEST)
