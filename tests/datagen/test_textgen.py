"""Tests of the text generation without a model: typed texts stand for what the two models write, and two small
tokenizers for theirs. The job itself (`run`) is run with stand-ins for torch, the loaders and `generate`; with small
models it is checked by `scripts/generate_text.py::check`."""

import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from saplex.cloud import japanese
from saplex.datagen import prompts, textgen
from saplex.datagen.schema import KINDS, Utterance
from saplex.datagen.textgen import Script

ROOT = Path(__file__).resolve().parents[2]
PERSONA = "あなたはサプです。"
CHAT = {"<|im_start|>": 151_644, "<|im_end|>": japanese.END}
SHIFT = 1000  # the small tokenizer of Gemma writes a character as its code point plus this
# The vocabulary of the small thinker: one token per character, and あ once more in two tokens.
TOKENS = {point: chr(point).encode() for point in (*range(0x20, 0xD800), *range(0xE000, 0x10000))}
TOKENS |= {1: b"\xe3\x81", 2: b"\x82"}
READINGS = {
    "富士山": "フジサン",
    "三千七百七十六メートル": "サンゼンナナヒャクナナジュウロクメートル",  # a long vowel written out
    "三日": "ミッカ",
}


class Thinker:
    """One id per character, and one for each of the two chat tokens."""

    def __call__(self, text):
        parts = re.split(r"(<\|im_start\|>|<\|im_end\|>)", text)
        return {"input_ids": [i for part in parts for i in ([CHAT[part]] if part in CHAT else map(ord, part))]}

    def decode(self, ids, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return b"".join(TOKENS[i] for i in ids).decode()


class Gemma:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return "<bos>" + "".join(f"{message['role']}\n{message['content']}\n" for message in messages)

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens and text.startswith("<bos>")
        return {"input_ids": [textgen.BOS, *(ord(c) + SHIFT for c in text.removeprefix("<bos>"))]}

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return "".join(chr(i - SHIFT) for i in ids if i >= SHIFT)


def written(text, end=True) -> list[int]:
    """The row that the small Gemma writes for `text`."""
    return [ord(c) + SHIFT for c in text] + [textgen.TURN_END] * end


def reply(text) -> list[int]:
    """The row that the small thinker writes for `text`: it ends, and is filled as a batch fills it."""
    return [*map(ord, text), japanese.END, japanese.PAD, japanese.PAD]


class Models:
    """`write` of `dialogues`: the typed rows of each step in their order, and the readings of READINGS."""

    def __init__(self, user, agent):
        self.rows, self.asked = {"user": list(user), "agent": list(agent)}, []

    def __call__(self, step, prompts_):
        assert prompts_  # a model is not called for nothing
        self.asked.append((step, prompts_))
        if step != "reading":
            return [self.rows[step].pop(0) for _ in prompts_]
        asks = [Gemma().decode(row, skip_special_tokens=True).partition("言葉：\n")[2] for row in prompts_]
        return [written("".join(f"{word}：{READINGS[word]}\n" for word in ask.splitlines())) for ask in asks]


def script(family, *kinds) -> Script:
    return Script(family, prompts.PERSONAS[0], prompts.topics()[0], prompts.STYLES[0], list(kinds))


def test_draw_gives_every_script_its_role_its_topic_and_its_kinds():
    scripts = textgen.draw("run", 7, 200)
    assert [s.family for s in scripts[:2]] == ["run-0000", "run-0001"] and len({s.family for s in scripts}) == 200
    assert scripts == textgen.draw("run", 7, 200) and scripts[:50] == textgen.draw("run", 7, 50)
    assert [s.kinds for s in scripts] != [s.kinds for s in textgen.draw("run", 8, 200)]
    assert {len(s.kinds) for s in scripts} == {4, 5, 6, 7, 8}
    assert all(s.kinds[0] != "short" and not s.turns for s in scripts)
    assert all(
        s.persona in prompts.PERSONAS and s.topic in prompts.topics() and s.style in prompts.STYLES for s in scripts
    )
    single = textgen.draw("run", 7, 200, single=True)  # one question each, of the same people about the same things
    assert {tuple(s.kinds) for s in single} == {("question",)}
    long = textgen.draw("run", 7, 200, monologue=True)  # an exchange, then the monologue
    assert {(len(s.kinds), s.kinds[1]) for s in long} == {(2, "monologue")} and "short" not in {
        s.kinds[0] for s in long
    }
    assert [(s.family, s.persona, s.topic, s.style) for s in single] == [
        (s.family, s.persona, s.topic, s.style) for s in scripts
    ]
    kinds = Counter(kind for s in scripts for kind in s.kinds[1:])
    assert set(kinds) == set(prompts.KINDS)
    assert all(abs(100 * kinds[k] / sum(kinds.values()) - share) < 3 for k, (share, _) in prompts.KINDS.items())


def test_the_thinker_writes_the_user_of_about_a_third_of_the_scripts():
    scripts = textgen.draw("run", 7, 2000)
    assert abs(sum(s.second for s in scripts) / 2000 - textgen.SECOND) < 0.03
    assert [s.second for s in scripts] == [s.second for s in textgen.draw("run", 7, 2000)]
    assert [s.second for s in scripts] != [s.second for s in textgen.draw("run", 8, 2000)]


def test_the_fillers_shown_for_a_pause_are_drawn_per_script_and_spread():
    drawn = [textgen.fillers(f"run-{n:04d}") for n in range(700)]
    assert drawn[:3] == [textgen.fillers(f"run-{n:04d}") for n in range(3)]
    assert all(len(set(two)) == 2 and set(two) <= set(prompts.FILLERS) for two in drawn)
    counts = Counter(filler for two in drawn for filler in two)
    assert set(counts) == set(prompts.FILLERS) and max(counts.values()) < 0.36 * len(drawn)  # 2 of 7 is 0.29


def test_the_endings_shown_for_a_trailing_turn_are_drawn_per_script_and_spread():
    drawn = [textgen.endings(f"run-{n:04d}") for n in range(900)]
    assert drawn[:3] == [textgen.endings(f"run-{n:04d}") for n in range(3)]
    assert all(len(set(two)) == 2 and set(two) <= set(prompts.ENDINGS) for two in drawn)
    counts = Counter(ending for two in drawn for ending in two)
    assert set(counts) == set(prompts.ENDINGS) and max(counts.values()) < 0.3 * len(drawn)  # 2 of 9 is 0.22
    assert [textgen.fillers(f"run-{n:04d}") for n in range(3)] != drawn[:3]  # a key of its own


def test_a_pause_is_asked_for_a_quarter_of_the_utterances_that_can_have_one():
    asked = [textgen.pause(f"run-{n:04d}", exchange, "question") for n in range(1000) for exchange in range(4)]
    assert abs(sum(asked) / len(asked) - prompts.THINK / 100) < 0.03
    assert asked[:8] == [textgen.pause(f"run-{n:04d}", exchange, "question") for n in range(2) for exchange in range(4)]
    assert asked == [textgen.pause(f"run-{n:04d}", e, "trailing") for n in range(1000) for e in range(4)]
    for kind in ("short", "stop_phrase", "monologue"):  # a word or two, or long enough to pause by itself
        assert not any(textgen.pause(f"run-{n:04d}", 1, kind) for n in range(200))
    assert not any(textgen.pause(f"run-{n:04d}", 1, "question", over=True) for n in range(200))


def test_utterance_is_the_text_before_the_end_of_the_turn():
    assert textgen.utterance(Gemma(), written(" こんにちは。\n")) == "こんにちは。"
    assert textgen.utterance(Gemma(), [*written("こんにちは。"), textgen.PAD, textgen.PAD]) == "こんにちは。"
    # A thought block ends with its own token and is dropped, whatever stands in it.
    thought = [*written("考え", end=False), textgen.CHANNEL_END, *written("はい。")]
    assert textgen.utterance(Gemma(), thought) == "はい。"
    assert textgen.utterance(Gemma(), written("")) == ""
    assert textgen.utterance(Gemma(), written("こんにちは", end=False)) is None  # the limit cut it


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("えーと、三日前に引っ越したんですけど…", ""),
        (None, "cut"),
        ("", "empty"),
        ("ABCを教えて", "characters"),
        ("三つあります。\n一つ目は", "characters"),
        ("5時に起きます。", "characters"),
        ("(笑)そうですね。", "characters"),
    ],
)
def test_user_utterance_is_kept_or_names_its_reason(text, reason):
    assert textgen.user_reason(text) == reason
    assert reason in ("", *textgen.USER_REASONS)


def test_a_monologue_has_its_length_and_its_sentences():
    one = "昨日は朝から雨が降っていて、駅まで歩くのも大変でした。"
    assert textgen.user_reason(one, "monologue") == "length" and textgen.user_reason(one, "statement") == ""
    assert textgen.user_reason(one * 5, "monologue") == ""  # 135 characters in five sentences
    assert textgen.user_reason(one * 9, "monologue") == "length"
    assert textgen.user_reason("、".join([one[:-1]] * 5) + "。", "monologue") == "length"  # one sentence
    assert "length" in textgen.USER_REASONS


def test_prompt_of_the_simulator_has_one_start():
    ids = textgen.simulator_ids(
        Gemma(), prompts.simulator(prompts.PERSONAS[0], prompts.topics()[0], prompts.STYLES[0], "question", [])
    )
    assert ids[0] == textgen.BOS and "最初の発話を書いてください。" in Gemma().decode(ids, skip_special_tokens=True)

    class Twice(Gemma):
        def __call__(self, text, add_special_tokens):
            return {"input_ids": [textgen.BOS, *super().__call__(text, add_special_tokens)["input_ids"]]}

    with pytest.raises(RuntimeError, match="2 <bos>"):
        textgen.simulator_ids(Twice(), prompts.reading("三日後です。", ["三日後"]))


def test_prompt_of_the_thinker_holds_the_ids_that_it_wrote():
    tok = Thinker()
    hello = Utterance("user", "こんにちは。", "コンニチワ", None, "statement", "")
    assert textgen.prompt_ids(tok, PERSONA, [hello]) == tok(japanese.chat_prompt(PERSONA, "こんにちは。"))["input_ids"]
    # あ in two tokens: tokenized again it would be one.
    said = Utterance("agent", "あ、はい。", "アハイ", [1, 2, *map(ord, "、はい。")], "statement", "")
    again = Utterance("user", "元気ですか？", "ゲンキデスカ", None, "question", "")
    assert textgen.prompt_ids(tok, PERSONA, [hello, said, again]) == [
        *tok(japanese.chat_prompt(PERSONA, "こんにちは。"))["input_ids"],
        *said.token_ids,
        *tok("<|im_end|>\n<|im_start|>user\n元気ですか？<|im_end|>\n<|im_start|>assistant\n")["input_ids"],
    ]


def test_read_asks_only_about_utterances_with_a_span():
    asked = []

    def ask(conversations):
        asked.extend(conversations)
        return ["富士山：ふじさん", "三日:ミッカ\nおまけ：オマケ", "三日：三日"]

    displays = ["富士山は高いですね。", "ありがとうございます。", "三日前です。", "三日前でした。", "…", "WiFiです。"]
    assert textgen.read(displays, ask) == [
        ("フジサンワタカイデスネ", [("富士山", "フジサン", "フジヤマ")]),
        ("アリガトーゴザイマス", []),
        None,  # a line too many
        None,  # no kana
        None,  # nothing to say
        None,  # a word that the dictionary cannot read
    ]
    assert asked == [prompts.reading(displays[n], [word]) for n, word in ((0, "富士山"), (2, "三日"), (3, "三日"))]
    assert textgen.read(["ありがとうございます。"], None) == [("アリガトーゴザイマス", [])]  # nobody is asked


def test_converse_writes_an_utterance_again_and_gives_a_script_up():
    scripts = [script("a", "question", "short"), script("b", "question"), script("c", "question", "short")]
    counts, calls = {"user": Counter(), "agent": Counter()}, []

    def user(pending):
        calls.append(("user", [s.family for s in pending]))
        return ["cut" if s.family == "c" else Utterance("user", "はい。", "ハイ", None, "short", "") for s in pending]

    def agent(pending):
        calls.append(("agent", [s.family for s in pending]))
        first = len(calls) == textgen.TRIES + 1  # the first call of the agent: the reply of b is written again
        return [
            "tokens" if first and s.family == "b" else Utterance("agent", "はい。", "ハイ", [1], "statement", "")
            for s in pending
        ]

    textgen.converse(scripts, {"user": user, "agent": agent}, counts)
    assert calls == [
        ("user", ["a", "b", "c"]),
        *[("user", ["c"])] * (textgen.TRIES - 1),  # c gets no utterance and ends there
        ("agent", ["a", "b"]),
        ("agent", ["b"]),
        ("user", ["a"]),  # b has one exchange
        ("agent", ["a"]),
    ]
    assert [len(s.turns) for s in scripts] == [4, 2, 0]
    assert [textgen.finished(s) for s in scripts] == [True, True, False]
    assert counts == {"user": {"kept": 3, "cut": textgen.TRIES}, "agent": {"kept": 3, "tokens": 1}}


def test_dialogues_keep_the_ids_of_the_thinker_and_the_readings_of_the_generator():
    scripts = [script("run-0000", "question", "trailing"), script("run-0001", "statement"), script("run-0002", "short")]
    scripts[1].persona, scripts[1].topic, scripts[1].style = prompts.PERSONAS[1], prompts.topics()[1], prompts.STYLES[1]
    models = Models(
        user=[
            written("富士山の高さって、どのくらいでしたっけ？"),
            written("ABCを教えて"),
            written("どうも。"),
            written("最近、よく眠れないんです。"),  # the second script again
            written("あの、三日前に引っ越したばかりなんですけど…"),
        ],
        agent=[
            [1, 2, *reply("、富士山は三千七百七十六メートルです。")],
            reply("それは大変ですね。"),
            reply("それは大変ですね。"),  # the same text twice in one batch: the first of the two is kept
            reply("一つ目は、(かっこ)です。"),  # the third script again, and once more
            reply("はい、どうも。"),
            reply("お引っ越し、おつかれさまでした。何か困っていますか？"),
        ],
    )
    counts, rejects, rows = textgen.dialogues(scripts, PERSONA, TOKENS, Thinker(), Gemma(), models)

    first, second, third = scripts
    assert [(turn.role, turn.display, turn.kind) for turn in first.turns] == [
        ("user", "富士山の高さって、どのくらいでしたっけ？", "question"),
        ("agent", "あ、富士山は三千七百七十六メートルです。", "statement"),
        ("user", "あの、三日前に引っ越したばかりなんですけど…", "trailing"),
        ("agent", "お引っ越し、おつかれさまでした。何か困っていますか？", "question"),
    ]
    assert [(turn.display, turn.kind) for turn in second.turns] == [
        ("最近、よく眠れないんです。", "statement"),
        ("それは大変ですね。", "statement"),
    ]
    assert [(turn.display, turn.kind) for turn in third.turns] == [
        ("どうも。", "short"),
        ("はい、どうも。", "statement"),
    ]
    turns = first.turns + second.turns + third.turns
    assert all(turn.voice == "" and turn.kind in KINDS for turn in turns)
    assert all(turn.token_ids is None for turn in turns if turn.role == "user")
    # The saved ids are the ones that were written, without the end of the turn, and they spell the text.
    assert first.turns[1].token_ids == [1, 2, *map(ord, "、富士山は三千七百七十六メートルです。")]
    for turn in turns:
        if turn.role == "agent":
            assert b"".join(TOKENS[i] for i in turn.token_ids).decode() == turn.display
            assert japanese.END not in turn.token_ids and japanese.PAD not in turn.token_ids
    # The readings of the spans are the generator's (the dictionary reads 富士山 as フジヤマ).
    assert first.turns[0].reading == "フジサンノタカサッテドノクライデシタッケ"
    assert first.turns[1].reading == "アフジサンワサンゼンナナヒャクナナジュウロクメートルデス"
    assert first.turns[2].reading == "アノミッカマエニヒッコシタバカリナンデスケド"
    assert second.turns[1].reading == "ソレワタイヘンデスネ"
    assert rows == [
        {"family": "run-0000", "turn": 0, "display": first.turns[0].display, "span": "富士山"}
        | {"reading": "フジサン", "dictionary": "フジヤマ", "agree": False},
        {"family": "run-0000", "turn": 1, "display": first.turns[1].display, "span": "富士山"}
        | {"reading": "フジサン", "dictionary": "フジヤマ", "agree": False},
        {"family": "run-0000", "turn": 1, "display": first.turns[1].display, "span": "三千七百七十六メートル"}
        | {
            "reading": READINGS["三千七百七十六メートル"],
            "dictionary": "サンゼンナナヒャクナナジューロクメートル",  # ジュウ and ジュー are one reading
            "agree": True,
        },
        {"family": "run-0000", "turn": 2, "display": first.turns[2].display, "span": "三日"}
        | {"reading": "ミッカ", "dictionary": "ミッカ", "agree": True},
    ]
    assert counts == {"user": {"kept": 4, "characters": 1}, "agent": {"kept": 4, "duplicate": 1, "list_or_bracket": 1}}
    assert rejects == [
        {"role": "user", "reason": "characters", "text": "ABCを教えて", "second": False},
        {"role": "agent", "reason": "duplicate", "text": "それは大変ですね。", "second": False},
        {"role": "agent", "reason": "list_or_bracket", "text": "一つ目は、(かっこ)です。", "second": False},
    ]
    # The second prompt of the thinker for the first script holds its first reply as it was written.
    step, last = [asked for asked in models.asked if asked[0] == "agent"][-1]
    assert step == "agent" and last == [textgen.prompt_ids(Thinker(), PERSONA, first.turns[:3])]
    assert str(first.turns[1].token_ids)[1:-1] in str(last[0])
    # The simulator is asked with the role, the topic, the style and the kind of each script, and shown the dialogue.
    users = [rows for step, rows in models.asked if step == "user"]
    opening = [
        prompts.simulator(s.persona, s.topic, s.style, s.kinds[0], [], endings=textgen.endings(s.family))
        for s in scripts
    ]
    assert users[0] == [textgen.simulator_ids(Gemma(), asks) for asks in opening]
    history = [(first.turns[0].display, first.turns[1].display)]
    assert textgen.pause("run-0000", 1, "trailing") and not textgen.pause("run-0000", 0, "question")
    shown = textgen.fillers("run-0000")
    ends = textgen.endings("run-0000")
    asks = prompts.simulator(first.persona, first.topic, first.style, "trailing", history, False, shown, ends)
    assert users[-1] == [textgen.simulator_ids(Gemma(), asks)] and prompts.PAUSE.format(*shown) in asks[1]["content"]
    assert "「{}」や「{}」のような言葉".format(*ends) in asks[1]["content"]


def test_dialogues_stop_at_ids_that_do_not_decode_to_the_saved_text():
    class Other(Thinker):
        def decode(self, ids, skip_special_tokens, clean_up_tokenization_spaces):
            return super().decode(ids, skip_special_tokens, clean_up_tokenization_spaces).replace("、", ",")

    models = Models(user=[written("こんにちは。")], agent=[reply("はい、こんにちは。")])
    with pytest.raises(RuntimeError, match="decode to 'はい,こんにちは。', saved as 'はい、こんにちは。'"):
        textgen.dialogues([script("run-0000", "statement")], PERSONA, TOKENS, Other(), Gemma(), models)


def test_dialogues_leave_a_script_unfinished_and_its_readings_out():
    models = Models(user=[written("富士山が好きです。")], agent=[reply("(笑)") for _ in range(textgen.TRIES)])
    scripts = [script("run-0000", "statement")]
    counts, rejects, rows = textgen.dialogues(scripts, PERSONA, TOKENS, Thinker(), Gemma(), models)
    assert [turn.role for turn in scripts[0].turns] == ["user"] and not textgen.finished(scripts[0])
    assert counts == {"user": {"kept": 1}, "agent": {"list_or_bracket": textgen.TRIES}}
    assert len(rejects) == textgen.TRIES and rows == []


def test_run_seeds_every_call_and_samples_the_thinker_as_the_plan_says(tmp_path, monkeypatch):
    seeded, generated, verified, commits, number = [], [], [], [], iter(range(1000))
    torch = SimpleNamespace(
        manual_seed=seeded.append,
        cuda=SimpleNamespace(is_available=lambda: False),
        version=SimpleNamespace(cuda=None),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(textgen, "version", lambda name: "0")
    monkeypatch.setattr(japanese, "verify", lambda lock, weights, repo: verified.append((lock, repo, weights)))
    monkeypatch.setattr(japanese, "vocabulary", lambda: TOKENS)
    monkeypatch.setattr(japanese, "load", lambda stand_in: ("thinker", Thinker(), None))
    monkeypatch.setattr(textgen, "load_simulator", lambda stand_in: ("gemma", Gemma()))
    monkeypatch.setattr(japanese, "content_mask", lambda tokens: "the mask")

    def generate(model, tok, rows, **settings):
        asked = Gemma().decode(rows[0], skip_special_tokens=True) if model == "gemma" else ""
        step = "reading" if "言葉：" in asked else "user"
        if model == "thinker":  # the thinker answers, or writes the user of a script of SECOND, with a longer limit
            step = "agent" if settings["max_new_tokens"] == textgen.THINKER["max_new_tokens"] else "second"
        generated.append((step, settings, seeded[-1]))
        if step == "agent":  # every reply is another text: はい、あですね。 はい、いですね。 ...
            return [
                reply("はい、" + "".join("あいうえおかきけこさ"[int(d)] for d in str(next(number))) + "ですね。")
                for _ in rows
            ]
        said = written if model == "gemma" else reply
        if settings["max_new_tokens"] == textgen.LONG:
            return [said("きのうはあさからあめがふっていました。" * 6) for _ in rows]
        return [said("富士山：フジサン" if step == "reading" else "富士山が好きです。") for _ in rows]

    monkeypatch.setattr(japanese, "generate", generate)
    out = tmp_path / "run1"
    out.mkdir()
    result = textgen.run(out, lambda: commits.append(1), time.time() + 60, "lock", PERSONA, "abc1234", 3, 5, False)
    assert verified == [("lock", japanese.REPO, False), ("lock", textgen.GEMMA, False)] and commits == [1]
    # Every call of `generate` has its own seed, set right before it and recorded.
    record = json.loads((out / "record.json").read_text(encoding="utf-8"))
    assert [call["seed"] for call in record["calls"]] == seeded == [5_000_000 + n for n in range(len(seeded))]
    assert [seed for _, _, seed in generated] == seeded and len(seeded) == result["calls"] > 0
    assert [call["step"] for call in record["calls"]] == [step for step, _, _ in generated]
    # The sampling of each step; the thinker's is the plan's, with no top-k and under the content mask.
    thinker = {"max_new_tokens": 61, "do_sample": True, "temperature": 0.7, "top_p": 0.9, "top_k": 0}
    used = {"user": textgen.SIMULATOR, "reading": textgen.READING, "agent": thinker | {"banned": "the mask"}}
    used["second"] = thinker | {"max_new_tokens": 96, "banned": "the mask"}  # as the user, with Gemma's limit
    assert all(settings == used[step] for step, settings, _ in generated)
    assert {step for step, _, _ in generated} == set(used) and not textgen.READING["do_sample"]
    # The first script of seed 5 is one of SECOND: the thinker writes its user, Gemma the users of the others.
    assert [drawn["second"] for drawn in record["scripts"]] == [True, False, False]
    assert result["sampling"]["second"] == thinker | {"max_new_tokens": 96}
    assert json.loads((out / "result.json").read_text(encoding="utf-8"))["counts"] == result["counts"]
    kept = sum(len(drawn["kinds"]) for drawn in record["scripts"])
    assert result["counts"] == {"user": {"kept": kept}, "agent": {"kept": kept}}
    assert result["dialogues"] == {"started": 3, "finished": 3, "exchanges": kept}
    assert result["readings"] == {"spans": kept, "agree": 0}  # the dictionary reads 富士山 as フジヤマ
    # A run of monologues: the simulator may write more, and the numbers have the agent's short backchannels.
    generated.clear()
    (tmp_path / "run2").mkdir()
    run = (tmp_path / "run2", lambda: None, time.time() + 60, "lock", PERSONA, "abc1234", 2, 5, False)
    result = textgen.run(*run, monologue=True)
    assert {settings["max_new_tokens"] for step, settings, _ in generated if step == "user"} == {textgen.LONG}
    assert result["dialogues"] == {"started": 2, "finished": 2, "exchanges": 4}
    assert result["backchannels"] == {
        item: [*map(ord, item)] for item in ("はい", "ええ", "うん", "へえ", "ああ", "おお")
    }
    third = (tmp_path / "run2" / "scripts" / "run2-0000.jsonl").read_text(encoding="utf-8").splitlines()[2]
    assert json.loads(third)["kind"] == "monologue"
    # A run for recorded clips: the user's sentences are given, and the simulator writes none.
    generated.clear()
    (tmp_path / "run3").mkdir()
    run = (tmp_path / "run3", lambda: None, time.time() + 60, "lock", PERSONA, "abc1234", 0, 5, False)
    result = textgen.run(*run, said=["きのうは雨でした。", "あしたは晴れますか？"])
    assert {step for step, _, _ in generated} == {"agent"}
    assert result["counts"] == {"user": {}, "agent": {"kept": 2}} and result["dialogues"]["finished"] == 2
    first, second = (
        [json.loads(line) for line in (tmp_path / "run3" / "scripts" / f"run3-000{n}.jsonl").read_text().splitlines()]
        for n in (0, 1)
    )
    assert [(turn["role"], turn["kind"], turn["reading"]) for turn in first] == [
        ("user", "statement", ""),
        ("agent", "statement", first[1]["reading"]),
    ]
    assert first[0]["display"] == "きのうは雨でした。" and first[1]["token_ids"] and second[0]["kind"] == "question"


def test_save_writes_the_finished_scripts_one_utterance_a_line(tmp_path):
    done, open_ = script("run-0000", "statement"), script("run-0001", "statement")
    done.turns = [
        Utterance("user", "こんにちは。", "コンニチワ", None, "statement", ""),
        Utterance("agent", "はい。", "ハイ", [12399, 12356, 12290], "statement", ""),
    ]
    open_.turns = done.turns[:1]
    rows = [{"family": "run-0000", "span": "富士山"}]
    textgen.save(tmp_path, [done, open_], rows, {"run": "run"}, {"calls": []})
    assert sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*")) == [
        "readings.jsonl",
        "record.json",
        "result.json",
        "scripts",
        "scripts/run-0000.jsonl",
    ]
    lines = (tmp_path / "scripts" / "run-0000.jsonl").read_text(encoding="utf-8").splitlines()
    assert [Utterance.from_json(line) for line in lines] == done.turns
    assert (tmp_path / "readings.jsonl").read_text(encoding="utf-8") == '{"family": "run-0000", "span": "富士山"}\n'
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8")) == {"run": "run"}
    assert json.loads((tmp_path / "record.json").read_text(encoding="utf-8")) == {"calls": []}


def step(seconds, rows) -> dict:
    return {"rows": rows, "seconds": seconds, "batch": 8, "peak": 130 * 2**30, "tokens": 40 * rows, "cut": 1}


RESULT = {
    "run": "20261204T010203Z",
    "gpu": "NVIDIA H200",
    "versions": {"torch": "2.8.0", "fugashi": "1.5.2"},
    "gen": {"thinker": "26291f7", "simulator": "842da37", "code_rev": "abc1234"},
    "seed": 0,
    "memory": {"total": 140 * 2**30, "thinker": 59 * 2**30, "simulator": 58 * 2**30}
    | {"host_thinker": 120 * 2**30, "host": 125 * 2**30},
    "seconds": {"verify": 2.0, "thinker": 35.0, "simulator": 43.0, "job": 200.0},
    "steps": {"user": step(50.0, 30), "agent": step(40.0, 25), "reading": step(10.0, 20)},
    "counts": {"user": {"kept": 24, "cut": 2, "reading": 4}, "agent": {"kept": 20, "tokens": 3, "duplicate": 2}},
    "dialogues": {"started": 4, "finished": 3, "exchanges": 17},
    "readings": {"spans": 21, "agree": 15},
    "calls": 61,
}


def test_estimate_scales_the_steps_and_keeps_the_rest():
    assert textgen.estimate(RESULT, 4) == 200.0
    assert textgen.estimate(RESULT, 50) == 100.0 + 100.0 * 50 / 4


def test_render_writes_the_tables_of_the_report():
    section = textgen.render(RESULT, 0.002, 50)
    assert "Run `20261204T010203Z` on NVIDIA H200, seed 0, code `abc1234`: torch 2.8.0, fugashi 1.5.2." in section
    assert "The job took 200 s, which is $0.40" in section
    assert "GPU memory: 140.0 GiB, of which the thinker holds 59.0 GiB and the simulator 58.0 GiB." in section
    assert "120.0 GiB up to the load of the thinker, 125.0 GiB over the job" in section
    assert "| User utterances (Gemma) | 50.0 | 30 | 8 | 1200 | 24 | 1 | 130.0 |\n" in section
    assert "| Agent replies (thinker) | 40.0 | 25 | 8 | 1000 | 25 | 1 | 130.0 |\n" in section
    assert "| Kept (the acceptance rate) | 24 (80.0%) | 20 (80.0%) |\n" in section
    assert "| Not kept: `cut` | 2 (6.7%) |  |\n" in section
    assert "| Not kept: `duplicate` |  | 2 (8.0%) |\n" in section
    assert "| Not kept: `reading` | 4 (13.3%) | 0 (0.0%) |\n" in section
    assert "| Dialogues finished | 3 |\n" in section and "| Of these, read like the dictionary | 15 |\n" in section
    assert section.endswith("the full run (50 dialogues) takes about 1350 s, which is $2.70.\n")
    assert "the full run" not in textgen.render(RESULT, 0.002) and "spoken over" not in section
    over = RESULT | {"steps": RESULT["steps"] | {"judge": step(2.0, 9)}}  # a run of stage 4a
    section = textgen.render(over | {"counts": RESULT["counts"] | {"barge": {"kept": 3, "again": 6}}}, 0.002)
    assert "| What follows a barge-in, judged (Gemma) | 2.0 | 9 |" in section
    assert "| Answers spoken over, what follows: `kept` | 3 |\n" in section and "`again` | 6 |\n" in section
    # A run with stand-ins writes nothing that is kept, and no step of the agent.
    empty = RESULT | {"gpu": None, "steps": {"user": step(1.0, 4), "agent": {}, "reading": {}}}
    empty |= {"counts": {"user": {"cut": 4}, "agent": {}}}
    section = textgen.render(empty, 0.0)
    assert "on a CPU, with stand-ins for both models" in section and "Agent replies" not in section
    assert "| Kept (the acceptance rate) | 0 (0.0%) | 0 (0.0%) |\n" in section


@pytest.mark.parametrize("heading", ["## Smoke run", "## Results"])
def test_the_report_has_the_sections_that_the_job_fills(heading):
    report = (ROOT / "docs" / "reports" / "M1-02-textgen.md").read_text(encoding="utf-8")
    assert report.count(heading + "\n") == 1
    assert japanese.fill(report, heading, "New.\n").count("New.\n") == 1


def test_generate_job_takes_its_attempt_before_anything_is_loaded(tmp_path, monkeypatch):
    script_ = pytest.importorskip("generate_text")  # needs the extra `cloud`, which make setup does not install
    calls = []
    monkeypatch.setattr(script_.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(script_, "runs", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(script_.textgen, "run", lambda *args: calls.append(args) or {"run": "run2"})
    with pytest.raises(TimeoutError):
        script_.generate_job.local("run1", time.time() - 1, PERSONA, "abc1234", 8, 0)
    assert calls == [] and (tmp_path / "M1-02" / "run1" / "attempt").exists()
    deadline = time.time() + 60
    assert script_.generate_job.local("run2", deadline, PERSONA, "abc1234", 8, 3) == {"run": "run2"}
    (out, _, *rest), lock = calls[0], "/root/locks/models.json"
    assert out == tmp_path / "M1-02" / "run2"
    assert rest == [deadline, lock, PERSONA, "abc1234", 8, 3, False, False, "", False]
    with pytest.raises(RuntimeError, match="attempted before"):
        script_.generate_job.local("run2", deadline, PERSONA, "abc1234", 8, 3)
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("full", "count", "heading", "other"),
    [(False, 8, "## Smoke run", "## Results"), (True, 50, "## Results", "## Smoke run")],
)
def test_generate_bounds_the_job_and_fills_its_section(full, count, heading, other, tmp_path, monkeypatch, capsys):
    script_ = pytest.importorskip("generate_text")  # needs the extra `cloud`, which make setup does not install
    asked = []

    class Job:
        object_id = "fc-1"

        def with_options(self, timeout):
            asked.append(timeout)
            return self

        def spawn(self, *arguments):
            asked.append(arguments)
            return self

        def get(self):
            return RESULT

    before = (ROOT / "docs" / "reports" / "M1-02-textgen.md").read_text(encoding="utf-8")
    report = tmp_path / "report.md"
    report.write_text(before, encoding="utf-8")
    monkeypatch.setattr(script_, "REPORT", report)
    monkeypatch.setattr(script_, "generate_job", Job())
    monkeypatch.setattr(script_, "inputs", lambda: (PERSONA, "abc1234"))
    began = time.time()
    script_.generate.info.raw_f(minutes=30, full=full, seed=3)
    timeout, (run_id, deadline, persona, code, dialogues, seed, single, source, monologue) = asked
    # The timeout of the function is the deadline of the job: the bound of what the run can cost.
    assert timeout == 1800 and began + 1800 <= deadline <= time.time() + 1800
    assert (persona, code, dialogues, seed, single, source) == (PERSONA, "abc1234", count, 3, False, "")
    assert monologue is False
    assert re.fullmatch(r"\d{8}T\d{6}Z", run_id)
    assert f"run {run_id}, function call fc-1, at most $3.20\n" in capsys.readouterr().out  # 30 minutes of the H200

    def section(text, name):
        return text.partition(name + "\n")[2].partition("\n## ")[0]

    after = report.read_text(encoding="utf-8")
    assert "Run `20261204T010203Z` on NVIDIA H200" in section(after, heading)
    assert section(after, other) == section(before, other)
    assert ("the full run (50 dialogues)" in section(after, heading)) != full  # a smoke run ends with its estimate
    # Another task asks for single questions: its run is not the one of the report.
    monkeypatch.setattr(script_, "TASK", "M1-10")
    script_.generate.info.raw_f(minutes=30, single=4400)
    assert asked[-1][4:] == (4400, 0, True, "", False) and report.read_text(encoding="utf-8") == after
    script_.generate.info.raw_f(minutes=75, count=870, seed=2)  # and for whole dialogues
    assert asked[-1][4:] == (870, 2, False, "", False) and report.read_text(encoding="utf-8") == after
    script_.generate.info.raw_f(minutes=60, count=400, source="M2-04/run")  # and for those of stage 4a
    assert asked[-1][4:] == (400, 0, False, "M2-04/run", False)
    script_.generate.info.raw_f(minutes=60, monologues=1500)  # and for the monologues of stage 4b
    assert asked[-1][4:] == (1500, 0, False, "", True)


def test_the_image_of_the_script_installs_the_extras_thinker_and_textgen():
    script_ = (ROOT / "scripts" / "generate_text.py").read_text(encoding="utf-8")
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    declared = [
        re.findall(r'"([^"]+)"', project.partition(f"{extra} = [")[2].partition("]")[0])
        for extra in ("thinker", "textgen")
    ]
    pins = re.findall(r'"([A-Za-z_-]+==[0-9.]+)"', script_)
    assert pins and pins == declared[0] + declared[1]


def spoken(family, kinds, *texts) -> Script:
    """A script that has its turns, the user first; a reply has one token for every character."""
    turns = [
        Utterance("agent", text, "", list(map(ord, text)), "statement", "")
        if at % 2
        else Utterance("user", text, "", None, kinds[at // 2], "")
        for at, text in enumerate(texts)
    ]
    return Script(family, prompts.PERSONAS[0], prompts.topics()[0], prompts.STYLES[0], list(kinds), turns)


LONG = "はい、それはとてもいい考えだと思います。まずは近くの公園を歩いてみるのはどうでしょうか。"
AGAIN = "はい、どうぞ。何か気になることがありましたら、どんなことでもくわしく聞かせてくださいね。"


def test_dialogues_of_stage_4a_keep_what_fits_the_dialogue_as_heard_and_write_the_rest_again(monkeypatch, tmp_path):
    monkeypatch.setattr(textgen, "BARGE", 1.0)  # the user speaks over every answer that has one behind it
    monkeypatch.setattr(textgen, "SHORT", 0.0)  # with no stop phrase: the judge reads what follows every one
    texts = ["運動を始めたいんです。", LONG, "公園は遠いんです。", LONG.replace("公園", "川"), "なるほど。", "はい。"]
    scripts = [spoken("run-0000", ["statement"] * 3, *texts), spoken("run-0001", ["statement"] * 3, *texts)]
    known = {(one.family, turn): [] for one in scripts for turn in range(6)} | {
        ("run-0001", 2): [("公園", "コウエン", "")]
    }
    models = Models(
        user=[written("ちょっと待って。"), written("あ、待ってください。")],
        agent=[reply(AGAIN), reply("はい、なんでしょうか。")],
    )
    # The judge: what follows the first answer of the first script does not fit; the second script is kept.
    models.rows["judge"] = [written("いいえ"), written("はい"), written("はい")]
    counts, rejects, rows = textgen.dialogues(scripts, PERSONA, TOKENS, Thinker(), Gemma(), models, known, 0)

    first, second = scripts
    assert counts["barge"] == {"again": 1, "kept": 2, "new": 1} and rejects == []
    assert [turn.display for turn in second.turns] == texts and second.kinds == ["statement"] * 3
    assert [(turn.display, turn.kind) for turn in first.turns] == [
        (texts[0], "statement"),
        (LONG, "statement"),  # the reply is saved whole: the audio is cut, not the text
        ("ちょっと待って。", "statement"),
        (AGAIN, "statement"),
        ("あ、待ってください。", "statement"),
        ("はい、なんでしょうか。", "statement"),
    ]
    low, high = (round(len(LONG) * share) + textgen.OVER for share in textgen.STARTS)
    assert first.heard.keys() == second.heard.keys() == {1, 3}  # never the last answer
    assert low <= first.heard[1] <= high <= len(LONG) - textgen.LEFT and first.heard[3] < len(AGAIN)
    heard = LONG[: first.heard[1]]
    judge, user, agent = ([asks for step, asks in models.asked if step == name] for name in ("judge", "user", "agent"))
    asked = Gemma().decode(judge[0][0], skip_special_tokens=True)
    assert f"人：{texts[0]}\nサプ：{heard}…\n" in asked and f"続きます。\n人：{texts[2]}\nサプ：{texts[3]}\n" in asked
    asked = Gemma().decode(user[0][0], skip_special_tokens=True)  # the simulator speaks over what it heard
    assert f"サプ：{heard}…\n{prompts.OVER}{prompts.KINDS['statement'][1]}\n" in asked and LONG not in asked
    ids = agent[0][0]  # and the thinker answers the dialogue as heard
    cut = [*map(ord, heard), japanese.END]
    assert any(ids[at : at + len(cut)] == cut for at in range(len(ids)))
    assert LONG not in "".join(chr(one) for one in ids if one < 0x10000)
    assert [row["span"] for row in rows] == ["公園"]  # the spans of the turns that are kept stay

    names = ("family", "persona", "topic", "style", "kinds")
    record = {"scripts": [{name: getattr(one, name) for name in names} | {"finished": True} for one in scripts]}
    textgen.save(tmp_path, scripts, rows, {}, record)
    saved = json.loads((tmp_path / "heard.json").read_text(encoding="utf-8"))
    assert saved == {one.family: {str(turn): count for turn, count in one.heard.items()} for one in scripts}
    again, spans = textgen.variants(tmp_path)
    assert [(one.family, one.kinds, one.turns, one.heard) for one in again] == [
        (one.family, one.kinds, one.turns, {}) for one in scripts
    ]
    assert spans == {(one.family, turn): [] for one in scripts for turn in range(6)} | {
        ("run-0001", 2): [("公園", "コウエン", rows[0]["dictionary"])]
    }


def test_a_stop_phrase_of_stage_4a_is_written_unjudged_whatever_follows(monkeypatch):
    monkeypatch.setattr(textgen, "BARGE", 1.0)
    monkeypatch.setattr(textgen, "SHORT", 1.0)  # every utterance that speaks over an answer is a stop phrase
    script = spoken("run-0000", ["statement"] * 2, "運動を始めたいんです。", LONG, "公園は遠いんです。", "はい。")
    models = Models(user=[written("ちょっと待って。")], agent=[reply("はい、なんでしょうか。")])
    known = {("run-0000", turn): [] for turn in range(4)}
    counts, rejects, _ = textgen.dialogues([script], PERSONA, TOKENS, Thinker(), Gemma(), models, known, 0)

    assert counts["barge"] == {"stop": 1} and rejects == [] and script.heard.keys() == {1}
    assert [(turn.display, turn.kind) for turn in script.turns[2:]] == [
        ("ちょっと待って。", "stop_phrase"),
        ("はい、なんでしょうか。", "statement"),
    ]
    asked = [Gemma().decode(asks[0], skip_special_tokens=True) for step, asks in models.asked if step == "user"]
    assert [step for step, _ in models.asked].count("judge") == 0
    assert f"…\n{prompts.OVER}{prompts.STOP_PHRASE}\n" in asked[0]


def test_heard_tokens_end_on_a_character_and_before_the_end_of_the_reply():
    class Always:
        def random(self):
            return 0.0

        def uniform(self, low, high):
            return low

    ids = [*map(ord, "あいうえおかきくけ"), 1, 2, *map(ord, "こさし")]  # round(14 * 0.35) + 5 tokens end inside あ
    assert textgen.heard_tokens(ids, TOKENS, Always()) == 11 == len(ids) - textgen.LEFT
    assert textgen.heard_tokens(ids[:-1], TOKENS, Always()) is None  # only two tokens would stay unsaid
    assert textgen.heard_tokens(list(map(ord, "はい、そうです。")), TOKENS, Always()) is None  # too short


def test_the_thinker_writes_the_user_of_a_script_of_second_from_the_same_request(tmp_path):
    scripts = [script("run-0000", "statement"), script("run-0001", "statement")]
    scripts[1].second = True
    models = Models(user=[written("富士山が好きです。")], agent=[reply("いいですね。"), reply("そうなんですね。")])
    models.rows["second"] = [reply("最近、山に登りました。")]  # what the thinker writes as the user
    counts, rejects, _ = textgen.dialogues(scripts, PERSONA, TOKENS, Thinker(), Gemma(), models)

    asked = dict(models.asked[:2])  # the users of the first exchange, then their readings and the replies
    asks = [prompts.simulator(s.persona, s.topic, s.style, "statement", []) for s in scripts]
    assert asked["user"] == [textgen.simulator_ids(Gemma(), asks[0])]  # Gemma only for the script of Gemma
    assert asked["second"] == [
        Thinker()(japanese.chat_prompt(asks[1][0]["content"], asks[1][1]["content"]))["input_ids"]
    ]
    assert [turn.display for turn in scripts[1].turns] == ["最近、山に登りました。", "そうなんですね。"]
    assert scripts[1].turns[0].token_ids is None and counts["user"] == {"kept": 2} and rejects == []
    # A row of the thinker that did not end within the limit is cut, as one of Gemma.
    assert textgen.written(TOKENS, [*map(ord, "最近")]) is None
    assert textgen.written(TOKENS, reply("はい。")) == "はい。"

    names = ("family", "persona", "topic", "style", "kinds", "second")
    record = {"scripts": [{name: getattr(one, name) for name in names} | {"finished": True} for one in scripts]}
    textgen.save(tmp_path, scripts, [], {}, record)
    again, _ = textgen.variants(tmp_path)  # a dialogue of stage 4a keeps the writer of its user
    assert [(one.family, one.second) for one in again] == [("run-0000", False), ("run-0001", True)]
    del record["scripts"][1]["second"]  # a run from before the second writer
    (tmp_path / "record.json").write_text(json.dumps(record), encoding="utf-8")
    assert [one.second for one in textgen.variants(tmp_path)[0]] == [False, False]


def test_topics_keep_the_lines_that_fit_once():
    asked = []

    def write(rows):
        asked.extend(rows)
        lines = ["週末の過ごし方", " 朝ごはんの用意 ", "", "ABCの話", "雨", "雨の日の過ごし方。", "週末の過ごし方"]
        return [written("\n".join(lines))] + [written("朝ごはんの用意\n夏休みの宿題")] * (len(rows) - 1)

    found = textgen.topics(write, Gemma())
    first, second = prompts.CATEGORIES[0], prompts.DOMAINS[0]
    assert len(asked) == len(prompts.CATEGORIES) * len(prompts.DOMAINS) == 120
    shown = prompts.TOPIC_ASK.format(category=first, domain=second)
    assert asked[0] == textgen.simulator_ids(Gemma(), [{"role": "user", "content": shown}])
    assert found == [
        {"category": first, "domain": second, "topic": "週末の過ごし方"},
        {"category": first, "domain": second, "topic": "朝ごはんの用意"},
        {"category": first, "domain": prompts.DOMAINS[1], "topic": "夏休みの宿題"},
    ]


def test_topics_job_writes_the_candidates_of_its_run(tmp_path, monkeypatch):
    script_ = pytest.importorskip("generate_text")  # needs the extra `cloud`, which make setup does not install
    seeded = []
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(manual_seed=seeded.append))
    monkeypatch.setattr(script_.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(script_, "runs", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(script_.textgen, "load_simulator", lambda stand_in: ("gemma", Gemma()))
    monkeypatch.setattr(script_.japanese, "batched", lambda rows, write, *rest: (write(rows), {}))
    settings = []

    def generate(model, tok, rows, **asked):
        settings.append(asked)
        return [written("朝ごはんの用意")] * len(rows)

    monkeypatch.setattr(script_.japanese, "generate", generate)
    assert script_.topics_job.local("run1", time.time() + 60, 3) == 1
    assert seeded == [3] and settings == [textgen.SIMULATOR | {"max_new_tokens": 256}]
    found = json.loads((tmp_path / "M1-02" / "run1" / "candidates.json").read_text(encoding="utf-8"))
    assert found == [{"category": prompts.CATEGORIES[0], "domain": prompts.DOMAINS[0], "topic": "朝ごはんの用意"}]
    with pytest.raises(RuntimeError, match="attempted before"):
        script_.topics_job.local("run1", time.time() + 60, 3)


def test_fitting_judges_what_follows_every_reply_as_heard_at_the_earliest_drawn_place():
    texts = ["運動を始めたいんです。", LONG, "公園は遠いんです。", "川はどうですか。", "いいですね。", "はい。"]
    two = spoken("run-0001", ["statement"] * 2, "公園は遠いんです。", "x", "そうですか。", "はい。")
    ids = [*map(ord, "あいうえお"), 1, 2, *map(ord, "かきくけこさしす")]  # 15 tokens: the first 6 end inside あ
    two.turns[1] = Utterance("agent", "あいうえおあかきくけこさしす", "", ids, "statement", "")
    scripts = [spoken("run-0000", ["statement"] * 3, *texts), two, spoken("run-0002", ["statement"], *texts[:2])]
    asked = []

    def write(rows):
        asked.extend(rows)
        return [written("はい"), written("いいえ"), written("はい")]

    assert textgen.fitting(scripts, TOKENS, Gemma(), write) == {
        "run-0000": {"1": True, "3": False},
        "run-0001": {"1": True},
    }  # never the last reply: nothing follows it
    first, _, third = (Gemma().decode(row, skip_special_tokens=True) for row in asked)
    heard = LONG[: math.ceil(len(LONG) * 0.35)]  # the composer's earliest place: 35% of its tokens have sounded
    assert f"人：{texts[0]}\nサプ：{heard}…\n" in first and LONG not in first
    assert f"人：{texts[2]}\nサプ：{texts[3]}\n人：{texts[4]}\nサプ：{texts[5]}\n" in first
    assert "サプ：あいうえお…\n" in third and "人：そうですか。\nサプ：はい。\n" in third


def test_fits_job_writes_the_verdicts_into_the_folder_of_the_scripts(tmp_path, monkeypatch):
    script_ = pytest.importorskip("generate_text")  # needs the extra `cloud`, which make setup does not install
    monkeypatch.setattr(script_.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(script_, "runs", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(script_.textgen, "load_simulator", lambda stand_in: ("gemma", Gemma()))
    monkeypatch.setattr(script_.japanese, "vocabulary", lambda: TOKENS)
    monkeypatch.setattr(script_.japanese, "batched", lambda rows, write, *rest: (write(rows), {}))
    settings = []

    def generate(model, tok, rows, **asked):
        settings.append(asked)
        return [written("はい")] * len(rows)

    monkeypatch.setattr(script_.japanese, "generate", generate)
    one = spoken("run-0000", ["statement"] * 2, "運動を始めたいんです。", LONG, "公園は遠いんです。", "はい。")
    names = ("family", "persona", "topic", "style", "kinds")
    (tmp_path / "M7-C8" / "run1").mkdir(parents=True)
    record = {"scripts": [{name: getattr(one, name) for name in names} | {"finished": True}]}
    textgen.save(tmp_path / "M7-C8" / "run1", [one], [], {}, record)
    assert script_.fits_job.local(time.time() + 60, "M7-C8/run1") == [1, 1] and settings == [textgen.JUDGE]
    assert json.loads((tmp_path / "M7-C8" / "run1" / "fits.json").read_text(encoding="utf-8")) == {
        "run-0000": {"1": True}
    }
