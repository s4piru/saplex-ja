"""Tests of the content mask on a small made-up vocabulary. Deterministic, CPU only."""

import random

from saplex.text import mask
from saplex.text.charset import ALLOWED, is_allowed_text

END = 99  # the id that ends a reply; it has no bytes
KEY = {byte: c for c, byte in mask.BYTE_OF.items()}
# The tokens by id. 痩 is 0xE7 0x97 0xA9, a kanji of JIS X 0208 that the real tokenizer writes with two tokens.
TOKENS = [
    "あ".encode(),  # 0xE3 0x81 0x82
    "い。".encode(),
    "…".encode(),  # 0xE2 0x80 0xA6
    "！".encode(),  # 0xEF 0xBC 0x81
    b"\xe3",  # 4: opens a kana
    b"\xe3\x81",  # 5
    b"\xe7\x97",  # 6: opens 痩
    b"\x81",  # 7
    b"\x82",  # 8
    b"\xa9",  # 9
    b"\x81\x82\xe3",  # 10: ends a character and opens the next
    "あ".encode() + b"\xe7",  # 11: a whole character, then an open one
    b"\xe2\x80",  # 12: would open …, whose lead byte may not open a character
    b"\xef\xbc",  # 13: would open ！
    b"\xe4\xbd",  # 14: opens 何 (0xE4 0xBD 0x95), and 你 (0xE4 0xBD 0xA0) too
    b"\xa0",  # 15
    b"A",
    " あ".encode(),
    "ａ".encode(),
    "你".encode(),
    "ゔ".encode(),  # 20: allowed by the count of the plan only
    "仝".encode(),  # 21: the same
    "�".encode(),  # 22: the replacement character as a complete token
]
VOCAB = {"".join(KEY[byte] for byte in data): token for token, data in enumerate(TOKENS)}
BYTES = dict(enumerate(TOKENS))


def test_keys_of_the_vocabulary_become_bytes():
    assert len(mask.BYTE_OF) == 256 and sorted(mask.BYTE_OF.values()) == list(range(256))
    # Keys as vocab.json has them: あ, a blank before a word, a line break.
    assert mask.token_bytes({"ãģĤ": 0, "Ġthe": 1, "Ċ": 2}) == {0: "あ".encode(), 1: b" the", 2: b"\n"}
    assert mask.token_bytes(VOCAB) == BYTES


def test_split_gives_the_text_and_the_open_bytes():
    assert mask.split("あい".encode()) == ("あい", b"")
    assert mask.split("あい".encode()[:5]) == ("あ", b"\xe3\x81")
    assert mask.split(b"\x82" + "あ".encode()) == ("", b"\x82" + "あ".encode())
    assert mask.split(b"") == ("", b"")


def test_a_character_is_opened_by_the_lead_bytes_of_kana_and_kanji_only():
    assert {tail[0] for tail in mask.OPEN if tail} == set(range(0xE3, 0xEA))
    assert b"" in mask.OPEN and {len(tail) for tail in mask.OPEN} == {0, 1, 2}
    assert all(any(c.encode().startswith(tail) for c in ALLOWED) for tail in mask.OPEN)


def test_allowed_ids_between_two_characters():
    # Whole allowed characters, tokens that leave an allowed character open, and the end of the reply.
    assert mask.allowed_ids(BYTES, b"", END) == [0, 1, 2, 3, 4, 5, 6, 11, 14, END]


def test_allowed_ids_inside_a_character():
    # After 0xE3: 0x81 and 0x82 lead on to a kana, token 10 ends あ and opens the next character.
    assert mask.allowed_ids(BYTES, b"\xe3", END) == [7, 8, 10]
    # After 0xE3 0x81: ぁ, あ, ど and だ. Token 10 would leave 0x82 0xE3 behind ぁ.
    assert mask.allowed_ids(BYTES, b"\xe3\x81", END) == [7, 8, 9, 15]
    assert mask.allowed_ids(BYTES, b"\xe7\x97", END) == [8, 9]  # 痂 and 痩
    # After 0xE4 0xBD: 佩 (0xA9) is in JIS X 0208; 佁 (0x81), 佂 (0x82) and 你 (0xA0) are not.
    assert mask.allowed_ids(BYTES, b"\xe4\xbd", END) == [9]
    assert not mask.fits(b"\xe4\xbd", "你".encode()[2:])


def test_the_zero_is_closed_after_the_bytes_that_also_open_punctuation():
    # The thinker has no token for 〇 (0xE3 0x80 0x87): it writes 0xE3 0x80, which opens 、 and 々 too, then 0x87.
    assert mask.fits(b"", b"\xe3\x80") and mask.fits(b"\xe3\x80", b"\x87")
    assert mask.fits(b"\xe3\x80", b"\x87" + "番".encode())
    assert not mask.fits(b"\xe3\x80", b"\x88")  # 〈 is not allowed


def test_allowed_ids_are_never_empty():
    # 0xE7 0x81 opens 灯 and other kanji, and no token of this vocabulary closes one of them.
    assert b"\xe7\x81" in mask.OPEN
    assert mask.allowed_ids(BYTES, b"\xe7\x81", END) == [END]
    assert mask.allowed_ids({}, b"", END) == [END]


def test_the_end_is_not_allowed_while_a_token_can_close_the_character():
    for tail in (b"\xe3", b"\xe3\x81", b"\xe7\x97", b"\xe4\xbd"):
        assert END not in mask.allowed_ids(BYTES, tail, END)


def test_every_reply_built_from_allowed_ids_is_allowed_text():
    rng = random.Random(0)
    closed = 0
    for _ in range(200):
        ids = []
        while END not in ids and len(ids) < 30:
            tail = mask.split(mask.reply_bytes(BYTES, ids, END))[1]
            ids.append(rng.choice(mask.allowed_ids(BYTES, tail, END)))
        data = mask.reply_bytes(BYTES, ids, END)
        text, tail = mask.split(data)
        assert is_allowed_text(text) and tail in mask.OPEN
        assert mask.invalid_sequences(data) == (1 if tail else 0)
        # A reply ends inside a character only when it was cut at 30 tokens or when no token could close it.
        assert not tail or END not in ids or mask.allowed_ids(BYTES, tail, END) == [END]
        closed += not tail
    assert closed > 100


def test_reply_bytes_stop_at_the_end_and_skip_special_tokens():
    assert mask.reply_bytes(BYTES, [0, 5, 8, END, 0, 0], END) == "ああ".encode()
    assert mask.reply_bytes(BYTES, [0, 98, 1], END) == "あい。".encode()  # 98 is a token without bytes
    assert mask.reply_bytes(BYTES, [], END) == b""


def test_invalid_sequences_are_counted_on_the_bytes():
    assert mask.invalid_sequences("あい。".encode()) == 0
    assert mask.invalid_sequences("あ".encode()[:2]) == 1  # a character that was not finished
    assert mask.invalid_sequences("あ".encode()[:2] + "あ".encode()) == 1
    assert mask.invalid_sequences(b"\x82" + "あ".encode() + b"\xe3") == 2
    assert mask.invalid_sequences(b"\x81\x82") == 2  # two continuation bytes without a lead byte
    assert mask.invalid_sequences("�".encode()) == 0  # the character itself is valid UTF-8


def test_census_counts_whole_and_partial_tokens():
    assert mask.census(BYTES) == {"allowed": 4, "allowed_plan": 6, "partial": 12, "replacement": 13}
    assert set(mask.CENSUS) == set(mask.census(BYTES))
