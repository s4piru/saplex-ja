"""Tests of the texts that the text generation shows to the user simulator."""

import re

from saplex.datagen import prompts
from saplex.datagen.schema import KINDS
from saplex.text.charset import disallowed_chars, is_allowed_text
from saplex.text.segment import analyse

HISTORY = [("こんにちは。", "こんにちは、サプです。"), ("今日は寒いですね。", "そうですね。")]
FIRST = (prompts.PERSONAS[0], "週末の過ごし方", prompts.STYLES[0])


def test_the_mix_of_user_utterances_aims_at_what_recorded_speech_lacks():
    assert {kind: share for kind, (share, _) in prompts.KINDS.items()} == {
        "question": 40,
        "statement": 10,
        "trailing": 35,
        "short": 15,
    }
    assert set(prompts.KINDS) <= set(KINDS)  # every one is a kind of an `Utterance`
    assert prompts.THINK == 25


def test_topics_personas_and_styles_are_distinct():
    for texts, count in ((prompts.topics(), 467), (prompts.PERSONAS, 10), (prompts.STYLES, 3)):
        assert len(texts) == len(set(texts)) == count
    assert prompts.topics()[:2] == ("このごろの天気や季節のこと", "好きな食べ物のこと")  # the typed ones first


def test_topics_name_no_one_and_fit_the_sentence_that_shows_them():
    for topic in prompts.topics():
        assert is_allowed_text(topic) and 4 <= len(topic) <= 24 and "。" not in topic
        # The dictionary finds a proper noun only for a place (富士山, 日本), never a person, a brand or a work.
        assert all("地名" in morph.pos for morph in analyse(topic) if "固有名詞" in morph.pos), topic


def test_no_text_shows_a_character_that_an_utterance_may_not_have():
    # A model copies the spelling it is shown: only line breaks and the colon of a label are outside the set. Each
    # list is shown once with the first of the others.
    first = (prompts.PERSONAS[0], prompts.topics()[0], prompts.STYLES[0])
    shown = [prompts.reading("三日後に行きます。", ["三日後"])]
    shown += [prompts.simulator(persona, *first[1:], "question", []) for persona in prompts.PERSONAS]
    shown += [prompts.simulator(first[0], topic, first[2], "question", []) for topic in prompts.topics()]
    shown += [prompts.simulator(*first[:2], style, "question", []) for style in prompts.STYLES]
    for kind in [*prompts.KINDS, *prompts.OTHER]:
        for history in ([], HISTORY):
            for pause in ((), ("まあ", "その")):
                shown += [prompts.simulator(*first, kind, history, over, pause, ("けど", "とか")) for over in (0, 1)]
    asks = [prompts.TOPIC_ASK.format(category=one, domain=two) for one in prompts.CATEGORIES for two in prompts.DOMAINS]
    shown += [[{"content": text}] for text in asks]
    assert {c for messages in shown for message in messages for c in disallowed_chars(message["content"])} == {
        "\n",
        "：",
    }
    shown_lists = prompts.FILLERS + prompts.ENDINGS + prompts.CATEGORIES + prompts.DOMAINS
    assert set(disallowed_chars("".join(shown_lists))) == set()
    assert len(asks) == len(set(asks)) == 120


def test_an_utterance_asked_for_a_pause_is_told_where_it_stops_to_find_words():
    _, plain = prompts.simulator(*FIRST, "statement", HISTORY)
    _, asked = prompts.simulator(*FIRST, "statement", HISTORY, pause=("うーん", "まあ"))
    shown = prompts.PAUSE.format("うーん", "まあ")
    assert asked["content"] == plain["content"].replace(
        prompts.KINDS["statement"][1], prompts.KINDS["statement"][1] + shown
    )
    # One filler of the two (か, not や: the pilots stacked both), and no other "…" (half of the asked turns of the
    # pilots of M7-C8 had several, some behind a complete question).
    assert "「…」を一つ" in shown and "「うーん…」か「まあ…」" in shown
    assert "途中の「…」はそこだけにして、ほかの言いよどみの後や、「。」や「？」のすぐ後には書きません。" in shown
    # The thinker copies an example literally (the pilots of M7-C8): a "…" in front of a form came back as a fragment,
    # a content word (駅で) as a topic, a fixed ending as the end of most trailing turns. The examples are the fillers
    # and the endings shown, and no "…" stands in front of a form.
    examples = re.findall(r"「([^」]*)」", shown + prompts.KINDS["trailing"][1].format("けど", "とか"))
    assert sorted(examples) == sorted(["…", "…", "…", "。", "？", "うーん…", "まあ…", "けど", "とか"])
    assert len(set(prompts.FILLERS)) == 7 and len(set(prompts.ENDINGS)) == 9


def test_a_trailing_utterance_is_shown_the_endings_drawn_for_its_script():
    _, asked = prompts.simulator(*FIRST, "trailing", HISTORY, endings=("ので", "かなって"))
    assert "「ので」や「かなって」のような言葉で止めて、終わりに「…」と書きます。" in asked["content"]
    assert "んですけど" not in asked["content"] and "{" not in asked["content"]


def test_simulator_is_asked_for_the_first_utterance_and_then_shown_the_dialogue():
    persona, topic, style = prompts.PERSONAS[0], prompts.topics()[10], prompts.STYLES[1]
    system, ask = prompts.simulator(persona, topic, style, "question", [])
    assert (system["role"], ask["role"]) == ("system", "user")
    assert f"あなたの役は、{persona}\n今日の話題は、{topic}です。\n{style}\n" in system["content"]
    assert "あなたはサプではなく" in system["content"]  # the thinker as the user wrote サプ's lines in the pilot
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
    _, ask = prompts.simulator(prompts.PERSONAS[0], prompts.topics()[0], prompts.STYLES[0], "stop_phrase", cut, True)
    assert ask["content"].endswith(
        f"サプ：そうですね。今日は…\n{prompts.OVER}{prompts.STOP_PHRASE}\nあなたの次の発話を書いてください。"
    )
    _, ask = prompts.simulator(prompts.PERSONAS[0], prompts.topics()[0], prompts.STYLES[0], "question", cut, True)
    assert f"{prompts.OVER}{prompts.KINDS['question'][1]}\n" in ask["content"]
    heard = [("user", "今日は寒いですね。"), ("agent", "そうですね。今日は…")]
    (ask,) = prompts.judge(heard, [("user", "雪は降りますか？"), ("agent", "いいえ、降りません。")])
    assert (
        ask["role"] == "user"
        and "人：今日は寒いですね。\nサプ：そうですね。今日は…\nサプの最後の返事は" in ask["content"]
    )
    assert "続きます。\n人：雪は降りますか？\nサプ：いいえ、降りません。\nこの続きは" in ask["content"]
    _, ask = prompts.simulator(prompts.PERSONAS[0], prompts.topics()[0], prompts.STYLES[0], "monologue", [])
    assert f"あなたから話しかけます。\n{prompts.MONOLOGUE}\n" in ask["content"]
    shown = prompts.OVER + prompts.STOP_PHRASE + prompts.MONOLOGUE + prompts.JUDGE.format(lines="", rest="")
    assert set(disallowed_chars(shown)) == {"\n"}  # a model copies the spelling it sees
