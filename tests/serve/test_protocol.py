"""Tests of wire protocol v2 (docs/spec/07-serving.md). The vectors are shared with the web client."""

import json
from pathlib import Path

import numpy as np
import pytest

from saplex.serve.protocol import (
    AGENT,
    MAX_CONTROL_BYTES,
    MIC,
    MIC_SAMPLES,
    pack_audio,
    pack_control,
    unpack_audio,
    unpack_control,
)

VECTORS = json.loads((Path(__file__).parent / "protocol_vectors.json").read_text(encoding="utf-8"))
HELLO = {"type": "hello", "v": 2, "ticket": "t", "head": False}


def test_the_kinds_are_those_of_spec_07():
    assert {"mic": MIC, "agent": AGENT} == VECTORS["kinds"] == {"mic": 1, "agent": 2}


@pytest.mark.parametrize("vector", VECTORS["audio"], ids=lambda vector: vector["hex"][:8] + "-" + str(vector["seq"]))
def test_an_audio_packet_is_packed_and_unpacked_as_the_shared_vectors_say(vector):
    data = bytes.fromhex(vector["hex"])
    samples = np.array(vector["samples"], np.int16)
    assert pack_audio(vector["kind"], vector["seq"], vector["first_sample"], samples) == data
    kind, seq, first_sample, pcm = unpack_audio(data)
    assert (kind, seq, first_sample) == (vector["kind"], vector["seq"], vector["first_sample"])
    assert pcm.dtype == np.int16 and np.array_equal(pcm, samples)


def test_the_header_has_16_bytes_and_a_mic_packet_976():
    packet = pack_audio(MIC, 0, 0, np.zeros(MIC_SAMPLES, np.int16))
    assert (len(packet), len(packet) - 2 * MIC_SAMPLES) == (976, 16)


def test_a_packet_survives_the_round_trip_at_the_ends_of_every_field():
    rng = np.random.default_rng(0)
    for kind in (MIC, AGENT):
        for seq, first_sample in [(0, 0), (2**32 - 1, 2**64 - 1), (7, 2**32), (2**16, 2**16)]:
            samples = rng.integers(-(2**15), 2**15, 1920, dtype=np.int16)
            got = unpack_audio(pack_audio(kind, seq, first_sample, samples))
            assert got[:3] == (kind, seq, first_sample) and np.array_equal(got[3], samples)


@pytest.mark.parametrize("vector", VECTORS["malformed_audio"], ids=lambda vector: vector["why"])
def test_a_malformed_audio_packet_is_refused(vector):
    with pytest.raises(ValueError):
        unpack_audio(bytes.fromhex(vector["hex"]))


@pytest.mark.parametrize("message", VECTORS["client_control"] + VECTORS["server_control"], ids=lambda m: m["type"])
def test_a_control_message_is_a_json_object_whose_type_names_it(message):
    assert json.loads(pack_control(**message)) == message


@pytest.mark.parametrize("message", VECTORS["client_control"], ids=lambda message: message["type"])
def test_a_control_message_of_a_client_is_unpacked(message):
    assert unpack_control(json.dumps(message)) == message


@pytest.mark.parametrize(
    "text",
    [
        "",
        "hello",
        "null",
        "[]",
        '["hello"]',
        "{}",
        '{"type": "hello"}',
        '{"type": "hello", "v": 2, "head": false}',
        '{"type": "hello", "ticket": "t", "head": false}',
        '{"v": 2, "ticket": "t", "head": false}',
        '{"type": "hello", "v": 2, "ticket": "t"}',  # no choice of the head
        '{"type": "hello", "v": 1, "ticket": "t"}',  # the hello of an old client, of version 1
        '{"type": "hello", "v": 1, "ticket": "t", "head": false}',
        '{"type": "hello", "v": 2, "ticket": "t", "head": false, "more": 0}',
        '{"type": "hello", "v": 0, "ticket": "t", "head": false}',
        '{"type": "hello", "v": 3, "ticket": "t", "head": false}',
        '{"type": "hello", "v": true, "ticket": "t", "head": false}',
        '{"type": "hello", "v": 2.0, "ticket": "t", "head": false}',
        '{"type": "hello", "v": "2", "ticket": "t", "head": false}',
        '{"type": "hello", "v": 2, "ticket": null, "head": false}',
        '{"type": "hello", "v": 2, "ticket": 7, "head": false}',
        '{"type": "hello", "v": 2, "ticket": ["t"], "head": false}',
        '{"type": "hello", "v": 2, "ticket": "t", "head": null}',
        '{"type": "hello", "v": 2, "ticket": "t", "head": 1}',
        '{"type": "hello", "v": 2, "ticket": "t", "head": 0}',
        '{"type": "hello", "v": 2, "ticket": "t", "head": "on"}',
        '{"type": "end", "v": 2}',
        '{"type": "end", "head": true}',
        '{"type": "end", "ticket": "t"}',
        '{"type": "closed", "reason": "end"}',
        '{"type": "ready"}',
        '{"type": "End"}',
        '{"type": "hello", "v": 2, "ticket": "t", "head": false',
        "[" * MAX_CONTROL_BYTES,
    ],
)
def test_a_text_that_is_neither_hello_nor_end_is_refused(text):
    with pytest.raises(ValueError):
        unpack_control(text)


def test_a_control_message_has_at_most_1024_bytes():
    def hello(ticket_length):
        return json.dumps(HELLO | {"ticket": "t" * ticket_length})

    fits = MAX_CONTROL_BYTES - len(json.dumps(HELLO)) + 1  # the longest ticket of a hello of 1024 bytes
    assert MAX_CONTROL_BYTES == 1024 and len(hello(fits)) == 1024
    assert unpack_control(hello(fits))["ticket"] == "t" * fits
    with pytest.raises(ValueError, match="at most 1024 bytes"):
        unpack_control(hello(fits + 1))
    with pytest.raises(ValueError, match="at most 1024 bytes"):  # bytes, not characters: U+3042 has three
        unpack_control(json.dumps(HELLO | {"ticket": "\u3042" * (fits // 3 + 1)}, ensure_ascii=False))


def test_a_text_nested_deeper_than_the_interpreter_follows_is_refused(monkeypatch):
    # Where the interpreter gives up depends on its version (Python 3.12 parses 1024 brackets and gives up before
    # 100 000), so the test raises the error itself.
    def loads(text):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(json, "loads", loads)
    with pytest.raises(ValueError, match="one flat JSON object"):
        unpack_control('{"type": "end"}')


def test_an_error_never_quotes_the_message_because_it_may_hold_a_ticket():
    for text in ('{"type": "hello", "v": 1, "ticket": "SECRET"}', '{"type": "hello", "v": 2, "ticket": "SECRET"'):
        with pytest.raises(ValueError) as caught:
            unpack_control(text)
        assert "SECRET" not in str(caught.value)
