"""Tests of `saplex.eval.native` with stand-ins for the thinker: the conversation is built turn by turn, the reply
to the checked clip is scored, a sealed set needs a gate, and the rows carry what pairing by item needs."""

import io
import json
import time
import wave
from collections import Counter
from pathlib import Path

import pytest

from saplex.eval import native, sets

ROOT = Path(__file__).resolve().parents[2]
AUDIO = "<|audio_start|>" + "<|audio_pad|>" * 2 + "<|audio_end|>"


def item(name, texts, turn, kind="number", answer=("七個", "7個"), distance="next"):
    clips = [{"file": f"clips/{name}-{k}.wav", "text": text, "role": "question"} for k, text in enumerate(texts)]
    checks = [{"turn": turn, "type": kind, "answer": list(answer), "distance": distance}]
    return {"id": name, "voice": "v", "clips": clips, "checks": checks}


def tok(text):
    return {"input_ids": [native.japanese.AUDIO] * text.count("<|audio_pad|>")}


def stored(folder, kind, items, split="dev"):
    """A stored set whose clips hold their own text in the place of audio."""
    index = {"name": folder.name, "kind": kind, "group": "open-jtalk", "split": split, "variant": "plain"}
    native.store(folder, index | {"items": items}, lambda text: text.encode("utf-16-le"))
    return str(folder)


@pytest.fixture
def thinker(monkeypatch):
    """In the place of the thinker: a clip is its text, it has as many placeholders as characters, and the reply
    to a conversation repeats its last clip behind the number of its turns. Returns the calls of the model."""
    calls = {"load": 0, "prompts": [], "heard": []}
    japanese = native.japanese
    monkeypatch.setattr(japanese, "verify", lambda lock, weights: calls.update(weights=weights))
    monkeypatch.setattr(japanese, "vocabulary", lambda: {})
    monkeypatch.setattr(japanese, "load", lambda stand_in: calls.update(load=calls["load"] + 1) or ("lm", tok, "ex"))
    monkeypatch.setattr(
        japanese, "decode", lambda data: (wave.open(io.BytesIO(data)).readframes(10**6).decode("utf-16-le"),)
    )
    monkeypatch.setattr(japanese, "features", lambda lm, extractor, clips: ([len(clip) for clip in clips], clips))
    monkeypatch.setattr(japanese, "text", lambda tokens, ids: ids)

    def generate(lm, tok, prompts, audio):
        calls["prompts"].append(prompts)
        turns, clips = [one.count("<|im_start|>user") for one in prompts], iter(audio)
        return [f"{count}:{[next(clips) for _ in range(count)][-1]}" for count in turns]

    def transcribe(lm, tok, extractor, clips):
        calls["heard"].append(clips)
        return [clip.replace("七", "7") for clip in clips]

    monkeypatch.setattr(japanese, "generate", generate)
    monkeypatch.setattr(japanese, "transcribe", transcribe)
    return calls


def test_a_conversation_is_the_persona_then_audio_and_replies_in_turn():
    assert native.prompt("役\n割", [2], []) == (
        f"<|im_start|>system\n役\n割<|im_end|>\n<|im_start|>user\n{AUDIO}<|im_end|>\n<|im_start|>assistant\n"
    )
    assert native.prompt("役", [2, 1, 2], ["はい。", "ええ。"]) == (
        f"<|im_start|>system\n役<|im_end|>\n<|im_start|>user\n{AUDIO}<|im_end|>\n<|im_start|>assistant\nはい。<|im_end|>\n"
        "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\nええ。<|im_end|>\n"
        f"<|im_start|>user\n{AUDIO}<|im_end|>\n<|im_start|>assistant\n"
    )


def test_conversations_are_held_turn_by_turn_in_batches():
    batches = []

    def reply(talks):
        batches.append(talks)
        return [f"{clips[-1]}!" for clips, _ in talks]

    said = native.converse(reply, [["a1"], ["b1", "b2", "b3"], ["c1", "c2"]], 2)
    assert said == [["a1!"], ["b1!", "b2!", "b3!"], ["c1!", "c2!"]]
    assert batches == [
        [(["a1"], []), (["b1"], [])],  # the first turn of the first two conversations
        [(["b1", "b2"], ["b1!"])],  # the first one has ended; the second one goes on with its reply behind it
        [(["b1", "b2", "b3"], ["b1!", "b2!"])],
        [(["c1"], [])],
        [(["c1", "c2"], ["c1!"])],
    ]


def test_a_batch_gives_every_conversation_the_placeholders_of_its_own_clips(thinker):
    talks = [(["ab", "c"], ["はい。"]), (["def"], [])]
    assert native.write("lm", tok, "ex", {}, "役", talks) == ["2:c", "1:def"]
    (prompts,) = thinker["prompts"]
    assert prompts[0] == native.prompt("役", [2, 1], ["はい。"]) and prompts[1] == native.prompt("役", [3], [])
    with pytest.raises(RuntimeError, match="do not have the placeholders"):  # a reply spells a placeholder
        native.write("lm", tok, "ex", {}, "役", [(["ab", "c"], ["<|audio_pad|>"])])


def test_the_items_of_a_set_are_held_up_to_the_checked_clip_with_every_clip_prepared(tmp_path, thinker):
    folder = stored(tmp_path / "facts", "facts", [item("a", ["七個です", "何個", "後"], 1)])
    items = native.read(folder, 0)["items"]
    heard = []

    def reply(talks):
        heard.append([clips for clips, _ in talks])
        return ["七個"] * len(talks)

    found = native.held(folder, "facts", items, reply, None, 8, lambda clip: f"<{clip}>")
    assert found["right"] == 1 and heard == [
        [["<七個です>"]],
        [["<七個です>", "<何個>"]],
    ]  # not the clip behind the check
    cer = stored(tmp_path / "cer", "cer", [item("b", ["七つ"], 0)])
    found = native.held(cer, "cer", native.read(cer, 0)["items"], None, lambda clips: clips, 8)
    assert found["rows"][0]["heard"] == "七つ" and found["cer"] == 0


def test_a_reply_is_right_when_it_has_one_spelling_of_the_fact_in_any_width():
    assert sets.right("りんごは７個です。", ["七個", "7個"])
    assert sets.right("ﾐﾙｸですね。", ["ミルク"]) and sets.right("はい、三時半です。", ["3時半", "三時半"])
    assert not sets.right("りんごは八個です。", ["七個", "7個"]) and not sets.right("", ["七個"])


def test_a_sealed_set_is_read_at_gate_4_alone(tmp_path, used):
    sealed = stored(tmp_path / "sealed", "facts", [item("a", ["x"], 0)], "sealed")
    for gate in (0, 1, 2, 3):
        with pytest.raises(PermissionError, match=r"sealed.*gate 4 alone"):
            native.read(sealed, gate)
    assert native.read(sealed, 4, "M7-A7/run")["split"] == "sealed"
    assert [json.loads(line)["gate"] for line in used.read_text(encoding="utf-8").splitlines()] == [4]  # on record
    assert native.read(stored(tmp_path / "dev", "cer", [item("a", ["x"], 0) | {"checks": []}]), 0)["kind"] == "cer"
    with pytest.raises(ValueError, match="kind e11"):
        native.read(stored(tmp_path / "other", "e11", [item("a", list("12345"), 0) | {"checks": []}]), 0)


def test_run_scores_the_reply_to_the_checked_clip_and_keeps_a_row_per_item(thinker, tmp_path):
    items = [
        item("f-1", ["りんごを七個買いました。", "何個ですか。", "ほかには。"], 1),  # the third clip is not heard
        item("f-2", ["りんごは７個です。"], 0, distance="same"),
        item("f-3", ["会議です。", "何時ですか。"], 1, "time", ["三時"]),
    ]
    facts = stored(tmp_path / "facts", "facts", items)
    lines = [item(f"c-{k}", [text], 0) | {"checks": []} for k, text in enumerate(["七個です。", "はい、どうぞ。"])]
    out = tmp_path / "run"
    out.mkdir()
    commits = []
    args = (out, lambda: commits.append(thinker["load"]), time.time() + 60, "lock")
    result = native.run(*args, [facts, stored(tmp_path / "cer", "cer", lines)], 0, "役", 2)

    assert thinker["load"] == 1 and thinker["weights"] is False
    assert commits == [0, 1, 1]  # the lines of the sets that it reads before the model loads, then every set
    assert json.loads((out / "result.json").read_text(encoding="utf-8")) == result
    first, second = result["sets"]
    head = {"name": "facts", "kind": "facts", "group": "open-jtalk", "split": "dev", "variant": "plain"}
    assert {key: first[key] for key in head} == head and first["folder"] == facts and first["items"] == 3
    assert first["rows"] == [
        # f-1 is wrong: the fact is in the reply to its first clip, and the reply to the clip of the check is scored
        {"id": "f-1", "type": "number", "distance": "next", "right": False, "reply": "2:何個ですか。"}
        | {"said": ["1:りんごを七個買いました。", "2:何個ですか。"]},
        {"id": "f-2", "type": "number", "distance": "same", "right": True, "reply": "1:りんごは７個です。"}
        | {"said": ["1:りんごは７個です。"]},
        {"id": "f-3", "type": "time", "distance": "next", "right": False, "reply": "2:何時ですか。"}
        | {"said": ["1:会議です。", "2:何時ですか。"]},
    ]
    assert (first["right"], first["type"], first["distance"]) == (
        1,
        {"number": [1, 2], "time": [0, 1]},
        {"next": [0, 2], "same": [1, 1]},
    )
    # The second turn of f-1 reads its first reply; f-3 is the second batch of two conversations.
    assert thinker["prompts"][1] == [native.prompt("役", [12, 6], ["1:りんごを七個買いました。"])]
    assert [len(batch) for batch in thinker["prompts"]] == [2, 1, 1, 1]
    assert second["rows"] == [
        {"id": "c-0", "reference_chars": 4, "errors": 1, "heard": "7個です。"},
        {"id": "c-1", "reference_chars": 5, "errors": 0, "heard": "はい、どうぞ。"},
    ]
    assert (second["cer"], second["distance"], second["reference_chars"]) == (1 / 9, 1, 9)
    assert thinker["heard"] == [["七個です。", "はい、どうぞ。"]] and result["gate"] == 0 and result["run"] == "run"

    sealed = stored(tmp_path / "sealed", "facts", items, "sealed")
    with pytest.raises(PermissionError):  # before the thinker is loaded
        native.run(*args, [facts, sealed], 0, "役", 2)
    assert thinker["load"] == 1
    assert native.run(*args, [sealed], 4, "役", 2)["sets"][0]["split"] == "sealed" and thinker["load"] == 2
    with pytest.raises(TimeoutError):
        native.run(out, lambda: None, time.time() - 1, "lock", [facts], 0, "役", 2)


def test_store_writes_the_clips_as_mono_16_bit_files_and_the_index(tmp_path):
    index = {"name": "pilot", "kind": "facts", "group": "open-jtalk", "split": "dev", "variant": "plain"}
    index["items"] = [item("a", ["一", "二"], 1)]
    for _ in range(2):  # a second attempt of the job writes the same files again
        native.store(tmp_path / "pilot", index, lambda text: b"\x01\x00" * (10 * len(text)))
    assert json.loads((tmp_path / "pilot" / "index.json").read_text(encoding="utf-8")) == index
    with wave.open(str(tmp_path / "pilot" / "clips" / "a-1.wav")) as clip:
        assert clip.getparams()[:4] == (1, 2, 24000, 10) and clip.readframes(10) == b"\x01\x00" * 10
    assert sorted(path.name for path in (tmp_path / "pilot" / "clips").iterdir()) == ["a-0.wav", "a-1.wav"]


def test_the_pilot_sets_are_stored_sets_with_two_items_of_every_type_and_distance():
    facts, heard = json.loads((ROOT / "configs" / "eval" / "native_pilot.json").read_text(encoding="utf-8"))
    assert (facts["kind"], heard["kind"]) == ("facts", "cer") and {facts["split"], heard["split"]} == {"dev"}
    cells = Counter((one["checks"][0]["type"], one["checks"][0]["distance"]) for one in facts["items"])
    assert cells == {(kind, far): 2 for kind in ("number", "time", "name") for far in ("same", "next")}
    for one in facts["items"]:
        (check,) = one["checks"]
        assert check["turn"] == len(one["clips"]) - 1 == (check["distance"] == "next")
        assert [clip["file"] for clip in one["clips"]] == [
            f"clips/{one['id']}-{k}.wav" for k in range(len(one["clips"]))
        ]
        # The fact is said in the first clip in its first spelling, so a reply that repeats it is right.
        assert sets.right(one["clips"][0]["text"], check["answer"][:1])
    assert all(len(one["clips"]) == 1 and not one["checks"] for one in heard["items"])
