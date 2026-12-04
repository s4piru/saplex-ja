"""Tests of the records of the data pipeline: the JSON round trip and what a record refuses when it is made, read
or written. No file, no network.
"""

import json
from dataclasses import fields, replace

import pytest

from saplex.datagen.schema import DialogueMeta, TokenTiming, Utterance

USER = Utterance(
    role="user",
    display="明日は何時に出ますか",
    reading="アシタワナンジニデマスカ",
    token_ids=None,
    kind="question",
    voice="u137",
)
AGENT = Utterance(
    role="agent",
    display="九時に出ます。",
    reading="クジニデマス",
    token_ids=[105062, 13072, 20834, 1773],
    kind="statement",
    voice="f01",
)
TIMING = TokenTiming(onset_s=[0.0, 0.31, 0.31, 0.74], bunsetsu_starts=[3], morph_starts=[1], confidence=0.93)
META = DialogueMeta(  # the meta.json of design-plan 5.7 with the two fields that spec 03 adds
    id="d3b-000123",
    split="train",
    stage=["3b", "4a"],
    seed=123,
    frames=1498,
    persona="ja_default_v1",
    agent_voice="f01",
    user_voice="u137",
    noise_dbfs=-58.2,
    events=[
        {"type": "user_turn", "start_f": 12, "end_f": 96, "kind": "question", "pause": [[40, 58]]},
        {"type": "agent_turn", "se_f": 98, "first_tok_f": 100, "ss_f": 171, "yielded": False},
        {"type": "barge_in", "user_start_f": 140, "cut_f": 153},
        {"type": "user_aizuchi", "start_f": 120, "end_f": 124},
        {"type": "agent_backchannel", "se_f": 300, "ss_f": 303},
    ],
    heard_tokens={"1": [14, 12]},
    gen={
        "user_llm": "gemma-4-31b@0f3a",
        "tts": "qwen3-tts@77c1",
        "aligner": "qwen3-forced-aligner@5d20",
        "code_rev": "d551f48",
    },
    rights_id="synthetic-v1",
)
RECORDS = [USER, AGENT, TIMING, META]
FIELDS = [(record, field.name) for record in RECORDS for field in fields(record)]


def name(record):
    return type(record).__name__


def written(record, **changes):
    """The line of `record` with some fields replaced, as another job could have written it."""
    return json.dumps(vars(record) | changes)


@pytest.mark.parametrize("record", RECORDS, ids=name)
def test_a_record_comes_back_from_its_line_of_json(record):
    text = record.to_json()
    assert type(record).from_json(text) == record
    assert list(json.loads(text)) == [field.name for field in fields(record)]
    assert text.isascii() and "\n" not in text


def test_a_line_break_in_a_text_does_not_break_the_line():
    spoken = replace(USER, display="はい。\nそうです。")
    assert "\n" not in spoken.to_json()
    assert Utterance.from_json(spoken.to_json()) == spoken


@pytest.mark.parametrize("record", RECORDS, ids=name)
def test_an_unknown_field_is_named(record):
    with pytest.raises(ValueError, match=rf"^{name(record)}: unknown fields \['audio'\], missing fields \[\]$"):
        type(record).from_json(written(record, audio="a.wav"))


@pytest.mark.parametrize(("record", "field"), FIELDS, ids=lambda value: value if type(value) is str else name(value))
def test_a_missing_field_is_named(record, field):
    rest = {key: value for key, value in vars(record).items() if key != field}
    with pytest.raises(ValueError, match=rf"^{name(record)}: unknown fields \[\], missing fields \['{field}'\]$"):
        type(record).from_json(json.dumps(rest))


@pytest.mark.parametrize(("record", "field"), FIELDS, ids=lambda value: value if type(value) is str else name(value))
def test_a_field_of_another_type_is_named(record, field):
    other = 1 if type(getattr(record, field)) is str else "x"
    with pytest.raises(ValueError, match=rf"^{name(record)}\.{field}: expected .*, got {other!r}$"):
        type(record).from_json(written(record, **{field: other}))


@pytest.mark.parametrize("text", ["[]", '"d3b-000123"', "null", "{", ""])
def test_a_text_that_is_no_json_object_is_refused(text):
    with pytest.raises(ValueError):
        DialogueMeta.from_json(text)


@pytest.mark.parametrize(
    ("record", "field", "value"),
    [
        (AGENT, "token_ids", [105062, True]),  # a bool is no int
        (AGENT, "token_ids", [105062, 13072.0]),  # a float is no int
        (META, "seed", True),
        (META, "frames", 1498.0),
        (META, "stage", "3b"),  # a text is no list of texts
        (META, "stage", ["3b", 4]),
        (TIMING, "confidence", 1),  # an int is no float
        (TIMING, "onset_s", [0, 0.31, 0.31, 0.74]),
        (TIMING, "onset_s", [0.0, 0.31, 0.31, float("nan")]),  # json writes and reads NaN and Infinity
        (META, "noise_dbfs", float("-inf")),
        (META, "events", [{"type": "user_turn", "start_f": float("inf")}]),
        (META, "events", [["type", "user_turn"]]),
        (META, "heard_tokens", {"1": [14.0, 12]}),
        (META, "heard_tokens", {"1": 14}),
        (META, "gen", {"tts": 3}),
        (META, "gen", ["qwen3-tts@77c1"]),
        (USER, "token_ids", False),
    ],
)
def test_types_are_exact_and_numbers_finite(record, field, value):
    with pytest.raises(ValueError, match=rf"^{name(record)}\.{field}: expected "):
        type(record).from_json(written(record, **{field: value}))


@pytest.mark.parametrize(
    ("record", "field", "value"),
    [
        (META, "stage", ("3b", "4a")),  # json would write a list
        (META, "events", [{"type": "user_turn", "pause": [(40, 58)]}]),
        (META, "gen", {1: "gemma-4-31b@0f3a"}),  # json would write the key "1"
        (META, "events", [{"type": "user_turn", 12: 96}]),
        (AGENT, "token_ids", range(4)),
    ],
)
def test_what_json_would_change_cannot_be_put_into_a_record(record, field, value):
    with pytest.raises(ValueError, match=rf"^{name(record)}\.{field}: expected "):
        replace(record, **{field: value})


@pytest.mark.parametrize(
    ("record", "changes", "message"),
    [
        (USER, {"role": "system"}, r"Utterance\.role: expected one of \('user', 'agent'\), got 'system'"),
        (USER, {"kind": "greeting"}, r"Utterance\.kind: expected one of \('question', .*\), got 'greeting'"),
        (USER, {"token_ids": [105062]}, r"Utterance\.token_ids: expected a list for the agent and None for the user"),
        (AGENT, {"token_ids": None}, r"Utterance\.token_ids: expected a list for the agent and None for the user"),
        (TIMING, {"onset_s": [0.0, 0.5, 0.31, 0.74]}, r"TokenTiming\.onset_s: expected seconds from 0 that never go"),
        (TIMING, {"onset_s": [-0.01, 0.31, 0.31, 0.74]}, r"TokenTiming\.onset_s: expected seconds from 0 that never"),
        (TIMING, {"bunsetsu_starts": [0, 3]}, r"TokenTiming\.bunsetsu_starts: expected rising indices of the tokens 1"),
        (TIMING, {"bunsetsu_starts": [3, 4]}, r"TokenTiming\.bunsetsu_starts: expected rising indices of the tokens 1"),
        (TIMING, {"bunsetsu_starts": [3, 2]}, r"TokenTiming\.bunsetsu_starts: expected rising indices"),
        (TIMING, {"bunsetsu_starts": [3, 3]}, r"TokenTiming\.bunsetsu_starts: expected rising indices"),
        (TIMING, {"morph_starts": [-1]}, r"TokenTiming\.morph_starts: expected rising indices of the tokens 1 to 3"),
        (TIMING, {"morph_starts": [2, 1]}, r"TokenTiming\.morph_starts: expected rising indices"),
        (
            TIMING,
            {"morph_starts": [1, 3]},
            r"TokenTiming\.morph_starts: the tokens \[3\] are tier 1 candidates already",
        ),
        (TIMING, {"confidence": 1.01}, r"TokenTiming\.confidence: expected 0 to 1, got 1\.01"),
        (TIMING, {"confidence": -0.01}, r"TokenTiming\.confidence: expected 0 to 1, got -0\.01"),
        (META, {"split": "test"}, r"DialogueMeta\.split: expected one of \('train', 'dev', 'sealed'\), got 'test'"),
        (META, {"events": [{"start_f": 12}]}, r"DialogueMeta\.events: expected a type of "),
        (META, {"events": [{"type": "noise"}]}, r"DialogueMeta\.events: expected a type of "),
        (META, {"events": [{"type": ["agent_turn"]}]}, r"DialogueMeta\.events: expected a type "),
        (META, {"heard_tokens": {"0": [14, 12]}}, r"DialogueMeta\.heard_tokens: expected .*agent_turn"),  # a user turn
        (META, {"heard_tokens": {"5": [14, 12]}}, r"DialogueMeta\.heard_tokens: expected "),  # no such event
        (META, {"heard_tokens": {"01": [14, 12]}}, r"DialogueMeta\.heard_tokens: expected "),  # not as str writes 1
        (META, {"heard_tokens": {"se_f": [14, 12]}}, r"DialogueMeta\.heard_tokens: expected "),
        (META, {"heard_tokens": {"1": [14]}}, r"DialogueMeta\.heard_tokens: expected "),
        (META, {"heard_tokens": {"1": [14, 12, 2]}}, r"DialogueMeta\.heard_tokens: expected "),
        (META, {"heard_tokens": {"1": [12, 14]}}, r"DialogueMeta\.heard_tokens: expected .* with heard <= fed"),
        (META, {"heard_tokens": {"1": [14, -1]}}, r"DialogueMeta\.heard_tokens: expected "),
    ],
)
def test_a_broken_rule_is_named_when_a_record_is_made_and_when_it_is_read(record, changes, message):
    with pytest.raises(ValueError, match="^" + message):
        replace(record, **changes)
    with pytest.raises(ValueError, match="^" + message):
        type(record).from_json(written(record, **changes))


@pytest.mark.parametrize(
    "record",
    [
        TokenTiming(onset_s=[], bunsetsu_starts=[], morph_starts=[], confidence=0.0),
        TokenTiming(onset_s=[0.0, 0.0, 0.5], bunsetsu_starts=[1, 2], morph_starts=[], confidence=1.0),
        replace(TIMING, bunsetsu_starts=[], morph_starts=[1, 2, 3]),
        replace(META, split="dev", heard_tokens={}),
        replace(META, split="sealed", heard_tokens={"1": [14, 14]}),
        replace(META, heard_tokens={"1": [14, 0]}),
        replace(META, events=[], heard_tokens={}, stage=[], gen={}),
    ],
    ids=name,
)
def test_the_edges_of_the_rules_are_inside(record):
    assert type(record).from_json(record.to_json()) == record


def test_a_record_that_was_changed_after_it_was_made_is_not_written():
    meta = replace(META, events=list(META.events))
    meta.events.append({"type": "noise"})
    with pytest.raises(ValueError, match=r"^DialogueMeta\.events: expected a type of "):
        meta.to_json()
    timing = replace(TIMING)
    timing.confidence = 93
    with pytest.raises(ValueError, match=r"^TokenTiming\.confidence: expected float, got 93$"):
        timing.to_json()


def test_an_error_quotes_only_the_start_of_a_long_value():
    with pytest.raises(ValueError) as error:
        replace(AGENT, token_ids=[1.5] * 1000)
    assert str(error.value) == "Utterance.token_ids: expected list[int] | None, got " + repr([1.5] * 1000)[:60]
