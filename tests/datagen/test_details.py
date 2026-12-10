"""The questions of stage 1b: unique, details in every spelling, a share in minimal pairs, no frame that dominates."""

import json
from collections import Counter
from pathlib import Path

from saplex.datagen import details, fresh
from saplex.eval import sets

FACTS = json.loads((Path(__file__).resolve().parents[2] / "configs" / "eval" / "facts_v2.json").read_text("utf-8"))
FOUND = fresh.marks(FACTS, extra=fresh.question_texts(FACTS))
# The word of a question for the slot that it asks back; of another number, 何 and the counter.
WORDS = {"T": "何時", "D": "何月何日", "P": "誰", "L": "どこ", "K": "何という名前", "N円": "いくら"}


def draw(count=1500, seed=0):
    return details.questions(count, seed, lambda text: bool(fresh.overlaps(text, FOUND)))


def test_questions_are_unique_and_every_detail_is_in_its_text_in_every_spelling():
    rows, _ = draw()
    assert len(rows) == 1500 and len({row["text"] for row in rows}) == 1500
    assert {len(row["details"]) for row in rows} == {1, 2, 3}
    for row in rows:
        assert row["text"].count(details.MARK) == 0
        assert row["frame"].count(details.MARK) == len(row["details"])
        for one in row["details"]:
            assert one["surface"] in row["text"] and one["surface"] in one["forms"]
            assert sets.right(row["text"], one["forms"])
    numbers = [one for row in rows for one in row["details"] if one["type"] == "number"]
    assert any(one["surface"].isascii() is False and any(c.isdigit() for c in one["forms"][1]) for one in numbers)


def test_a_tenth_to_a_fifth_of_the_questions_are_minimal_pairs_that_differ_in_one_detail():
    rows, _ = draw()
    by_pair = {}
    for row in rows:
        if row["pair"]:
            by_pair.setdefault(row["pair"]["id"], []).append(row)
    assert 0.10 <= sum(map(len, by_pair.values())) / len(rows) <= 0.20
    for first, second in by_pair.values():
        assert (first["pair"]["role"], second["pair"]["role"]) == ("a", "b") and first["frame"] == second["frame"]
        different = [k for k, (a, b) in enumerate(zip(first["details"], second["details"], strict=True)) if a != b]
        assert different == [first["pair"]["changed"]] and first["text"] != second["text"]


def test_no_frame_dominates_and_the_draw_is_deterministic():
    rows, _ = draw(4000)
    assert max(Counter(row["frame"] for row in rows).values()) <= 0.005 * len(rows)
    assert len({row["topic"] for row in rows}) >= 8
    assert draw(200, 1)[0] == draw(200, 1)[0] != draw(200, 2)[0]


def test_a_question_that_the_check_refuses_is_drawn_again():
    rows, numbers = details.questions(300, 0, lambda text: "山本" in text or "七時" in text)
    assert len(rows) == 300 and not [row for row in rows if "山本" in row["text"] or "七時" in row["text"]]
    assert numbers["overlap"] > 0


def test_a_statement_is_asked_back_for_a_detail_whose_slot_no_other_detail_has(monkeypatch):
    drawn, original = {}, details.draw

    def drawing(rng):  # the plans, by their details: the slots of each
        plan = original(rng)
        drawn[id(plan["details"])] = plan
        return plan

    monkeypatch.setattr(details, "draw", drawing)
    rows = details.recalls(400, 0, lambda text: bool(fresh.overlaps(text, FOUND)))
    assert len({row["text"] for row in rows}) == 400 and [row["id"] for row in rows[:2]] == ["k000000", "k000001"]
    for row in rows:
        assert row["asked"] in row["details"] and not row["text"].endswith(tuple(details.ASKS))
        assert all(sets.right(row["text"], one["forms"]) for one in row["details"])
        assert row["question"].endswith(details.TAILS) and not fresh.overlaps(row["question"], FOUND)
        slots = details.kinds(drawn[id(row["details"])]["clauses"])
        slot = slots[next(k for k, one in enumerate(row["details"]) if one is row["asked"])]
        assert slots.count(slot) == 1  # no other detail of the statement answers the question
        assert WORDS.get(slot if slot == "N円" else slot[0], "何" + slot[1:]) in row["question"]
    asked = Counter(row["asked"]["type"] for row in rows)
    assert min(asked.values()) > 40 and set(asked) == {"number", "time", "name"}
    counted = [row for row in rows if row["asked"]["type"] == "number" and "円" not in row["asked"]["surface"]]
    assert all("何" in row["question"] for row in counted)  # by its counter: 何人, 何冊
    again = details.recalls(400, 0, lambda text: "でしたか" in text or bool(fresh.overlaps(text, FOUND)))
    assert not [row for row in again if "でしたか" in row["question"]] and details.recalls(3, 1) != rows[:3]
