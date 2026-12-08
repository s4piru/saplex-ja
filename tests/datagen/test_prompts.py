"""Tests of the texts that the text generation shows to the user simulator."""

from saplex.datagen import prompts
from saplex.datagen.schema import KINDS
from saplex.text.charset import disallowed_chars

HISTORY = [("こんにちは。", "こんにちは、サプです。"), ("今日は寒いですね。", "そうですね。")]


def test_the_mix_of_user_utterances_is_the_one_of_the_plan():
    assert {kind: share for kind, (share, _) in prompts.KINDS.items()} == {
        "question": 45,
        "statement": 25,
        "trailing": 15,
        "short": 15,
    }
    assert set(prompts.KINDS) <= set(KINDS)  # every one is a kind of an `Utterance`


def test_topics_personas_and_styles_are_distinct():
    for texts, count in ((prompts.TOPICS, 30), (prompts.PERSONAS, 10), (prompts.STYLES, 3)):
        assert len(texts) == len(set(texts)) == count


def test_no_text_shows_a_character_that_an_utterance_may_not_have():
    # A model copies the spelling it is shown: only line breaks and the colon of a label are outside the set.
    shown = [prompts.reading("三日後に行きます。", ["三日後"])]
    for kind in prompts.KINDS:
        for history in ([], HISTORY):
            shown += [
                prompts.simulator(persona, topic, style, kind, history)
                for persona in prompts.PERSONAS
                for topic in prompts.TOPICS
                for style in prompts.STYLES
            ]
    assert {c for messages in shown for message in messages for c in disallowed_chars(message["content"])} == {
        "\n",
        "：",
    }


def test_simulator_is_asked_for_the_first_utterance_and_then_shown_the_dialogue():
    persona, topic, style = prompts.PERSONAS[0], prompts.TOPICS[10], prompts.STYLES[1]
    system, ask = prompts.simulator(persona, topic, style, "question", [])
    assert (system["role"], ask["role"]) == ("system", "user")
    assert f"あなたの役は、{persona}\n今日の話題は、{topic}です。\n{style}\n" in system["content"]
    assert ask["content"] == (
        f"会話はまだ始まっていません。あなたから話しかけます。\n{prompts.KINDS['question'][1]}\n最初の発話を書いてください。"
    )
    again, ask = prompts.simulator(persona, topic, style, "short", HISTORY)
    assert again == system  # the role does not change during a dialogue
    assert ask["content"] == (
        "ここまでの会話です。\n"
        "あなた：こんにちは。\nサプ：こんにちは、サプです。\nあなた：今日は寒いですね。\nサプ：そうですね。\n"
        f"{prompts.KINDS['short'][1]}\nあなたの次の発話を書いてください。"
    )


def test_readings_are_asked_for_the_words_in_their_order():
    (ask,) = prompts.reading("富士山は三千七百七十六メートルです。", ["富士山", "三千七百七十六メートル"])
    assert ask["role"] == "user"
    assert ask["content"].endswith("文：富士山は三千七百七十六メートルです。\n言葉：\n富士山\n三千七百七十六メートル")


def test_simulator_speaks_over_the_last_reply_and_the_judge_reads_what_follows():
    cut = [("こんにちは。", "こんにちは、サプです。"), ("今日は寒いですね。", "そうですね。今日は…")]
    _, ask = prompts.simulator(prompts.PERSONAS[0], prompts.TOPICS[0], prompts.STYLES[0], "stop_phrase", cut, True)
    assert ask["content"].endswith(
        f"サプ：そうですね。今日は…\n{prompts.OVER}{prompts.STOP_PHRASE}\nあなたの次の発話を書いてください。"
    )
    _, ask = prompts.simulator(prompts.PERSONAS[0], prompts.TOPICS[0], prompts.STYLES[0], "question", cut, True)
    assert f"{prompts.OVER}{prompts.KINDS['question'][1]}\n" in ask["content"]
    heard = [("user", "今日は寒いですね。"), ("agent", "そうですね。今日は…")]
    (ask,) = prompts.judge(heard, [("user", "雪は降りますか？"), ("agent", "いいえ、降りません。")])
    assert (
        ask["role"] == "user"
        and "人：今日は寒いですね。\nサプ：そうですね。今日は…\nサプの最後の返事は" in ask["content"]
    )
    assert "続きます。\n人：雪は降りますか？\nサプ：いいえ、降りません。\nこの続きは" in ask["content"]
    _, ask = prompts.simulator(prompts.PERSONAS[0], prompts.TOPICS[0], prompts.STYLES[0], "monologue", [])
    assert f"あなたから話しかけます。\n{prompts.MONOLOGUE}\n" in ask["content"]
    shown = prompts.OVER + prompts.STOP_PHRASE + prompts.MONOLOGUE + prompts.JUDGE.format(lines="", rest="")
    assert set(disallowed_chars(shown)) == {"\n"}  # a model copies the spelling it sees
