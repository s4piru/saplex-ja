"""Tests of the reply filter on 30 fixed replies, with a made-up vocabulary in the place of the thinker's."""

from collections import Counter

import pytest

from saplex.datagen.filters import MAX_TOKENS, OPENING, OPENING_CAP, REASONS, ReplySpec, accept_reply, keep_reply

END = 151_645  # <|im_end|> of the thinker: a chat special token, so the vocabulary below does not have it
A_HEAD, A_TAIL = 1, 2  # the two tokens that write あ between them, as 22% of the level-1 kanji are written
KEPT = ("今日はいい天気ですね。", "それはいい考えだと思います。まずは小さく始めてみましょう。")
SHARED = "それはとても良い質問ですね。"  # 14 tokens: an opening of 12 and two more; two kept replies start with it
CAPPED = "なるほど、それは面白い話ですね。"  # 16 tokens; three kept replies start with it
LONG = "あ" * (MAX_TOKENS - 1) + "。"

# (text, IDs if they are not the stand-in tokenization of the text, the rule that the reply breaks)
REPLIES = [
    ("はい、そうですね。", None, ""),
    ("京都は春と秋がおすすめです。桜や紅葉がきれいですよ。", None, ""),
    ("それは大変でしたね！", None, ""),
    ("火事のときは一一九番、事件のときは一一〇番です。", None, ""),  # the zero of decision 0015
    ("名前は「サプ」です。", None, ""),  # quotation marks are no brackets
    ("えっと…少し考えさせてください。", None, ""),
    ("人々の暮らしは少しずつ変わっていきます", None, ""),  # one sentence without its stop
    (LONG, None, ""),  # exactly 60 tokens
    ("あ、はい。", [A_HEAD, A_TAIL, *map(ord, "、はい。")], ""),  # a character written with two tokens
    (SHARED + "たとえば、", None, ""),  # the third reply with its opening, which the cap allows
    ("はい。", [*map(ord, "はい。"), END], "special_token"),  # the end of the turn was not stripped
    ("はいそうです。", [*map(ord, "はい"), END, *map(ord, "そうです。")], "special_token"),
    ("はい。", [*map(ord, "はい。"), 151_676], "special_token"),  # a row of the LM head that is no token
    ("あ" + LONG, None, "tokens"),  # 61 tokens
    ("はい。", list(map(ord, "いいえ。")), "token_ids"),  # the IDs spell another text
    ("はい。", [*map(ord, "はい。"), A_HEAD], "token_ids"),  # the last ID leaves a character open
    ("がんばります。", list(map(ord, "がんばります。")), "token_ids"),  # the text was normalized, the IDs not
    ("・りんご・みかん", None, "list_or_bracket"),
    ("- はい、そうです。", None, "list_or_bracket"),
    ("手順です。\n1. 水を入れます。", None, "list_or_bracket"),
    ("そうですね（笑）。", None, "list_or_bracket"),
    ("【結論】行けます。", None, "list_or_bracket"),
    ("エーアイはAIと書きます。", None, "characters"),
    ("会議は15時からです。", None, "characters"),
    ("はい。 そうです。", None, "characters"),  # a blank
    ("我是人工智能助手。", None, "characters"),  # every character is allowed, and none is kana
    ("はい。そうです。行きましょう。", None, "sentences"),
    ("。", None, "sentences"),  # no sentence at all
    ("今日は、いい天気ですね！", None, "duplicate"),  # a kept reply but for its punctuation
    (CAPPED + "では、", None, "opening"),  # the fourth reply with its opening
]
ENDINGS = ("まず、", "じつは、", "つまり、")  # what the kept replies say after a shared opening
LETTERS = "".join(text for text, _, _ in REPLIES) + "".join(KEPT + ENDINGS) + "\u3099"
TOKENS = {ord(c): c.encode() for c in LETTERS} | {A_HEAD: b"\xe3\x81", A_TAIL: b"\x82"}


def ids(text):
    """The stand-in tokenization: one token per character, its ID the code point."""
    return list(map(ord, text))


def spec():
    """The vocabulary with seven replies kept: the two of KEPT, two that start with SHARED, three with CAPPED."""
    kept = ReplySpec(TOKENS)
    for text in (*KEPT, *(SHARED + ending for ending in ENDINGS[:2]), *(CAPPED + ending for ending in ENDINGS)):
        keep_reply(text, ids(text), kept)
    return kept


def test_the_fixed_replies_cover_acceptance_and_every_rule():
    assert len(REPLIES) == len({(text, tuple(given or ())) for text, given, _ in REPLIES}) == 30
    assert {reason for _, _, reason in REPLIES} == {"", *REASONS}


@pytest.mark.parametrize(("text", "given", "reason"), REPLIES)
def test_reply_is_kept_or_names_the_first_rule_it_breaks(text, given, reason):
    assert accept_reply(text, given or ids(text), spec()) == (not reason, reason)


@pytest.mark.parametrize(("text", "given"), [(text, given) for text, given, reason in REPLIES if not reason])
def test_token_ids_of_a_kept_reply_decode_back_to_its_text(text, given):
    assert b"".join(TOKENS[token] for token in given or ids(text)).decode() == text


def test_accept_reply_counts_nothing_and_keep_reply_counts_the_text_and_the_opening():
    kept = spec()
    before = (set(kept.texts), Counter(kept.openings))
    for text, given, _ in REPLIES:
        accept_reply(text, given or ids(text), kept)
    assert (kept.texts, kept.openings) == before
    text = SHARED + "たとえば、"
    assert accept_reply(text, ids(text), kept) == (True, "")
    keep_reply(text, ids(text), kept)
    assert kept.openings[tuple(ids(SHARED)[:OPENING])] == OPENING_CAP
    assert accept_reply(text, ids(text), kept) == (False, "duplicate")
    assert accept_reply(SHARED + "つまり、", ids(SHARED + "つまり、"), kept) == (False, "opening")


def test_a_reply_shorter_than_an_opening_is_capped_by_its_text_alone():
    kept = ReplySpec(TOKENS)
    for _ in range(OPENING_CAP + 1):
        keep_reply("はい。", ids("はい。"), kept)
    assert accept_reply("はい、そうですね。", ids("はい、そうですね。"), kept) == (True, "")
