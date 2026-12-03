"""The Japanese content mask over the tokens of the thinker (design-plan 4.4), worked out on their bytes.

A token is a byte string and need not end where a character ends: 22% of the JIS level-1 kanji are written with two
tokens. The mask therefore keeps one UTF-8 state, the bytes of the character that the reply has left open.
"""

from saplex.text.charset import ALLOWED

# A key of `vocab.json` writes each byte of its token as one character (the table of byte-level BPE): the 188
# printable characters of Latin-1 stand for their own byte, the 68 other bytes are written as U+0100 and up.
_PRINTABLE = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
_OTHER = [byte for byte in range(256) if byte not in _PRINTABLE]
BYTE_OF = {chr(code): byte for code, byte in zip([*_PRINTABLE, *range(256, 324)], [*_PRINTABLE, *_OTHER], strict=True)}

# How a reply may end so far: between two characters, or after the first one or two bytes of an allowed character.
# Only the lead bytes 0xE3 to 0xE9 may open a character, so … (0xE2) and ！？ (0xEF) come in whole tokens only.
OPEN = frozenset(c.encode()[:n] for c in ALLOWED for n in range(3) if 0xE3 <= c.encode()[0] <= 0xE9)

# The seven characters that the count of plan v1.2 (14,467 tokens) allowed and `charset.ALLOWED` does not.
PLAN_EXTRA = frozenset("ゝゞヽヾゔゕ仝")
# `census` of the 151,643 ordinary tokens of Qwen3-Omni-30B-A3B-Instruct. The plan counted 1,457 partial tokens by
# the U+FFFD in their decoded text, which nine complete tokens contain as a character.
CENSUS = {"allowed": 14_460, "allowed_plan": 14_467, "partial": 1_448, "replacement": 1_457}


def token_bytes(vocab) -> dict[int, bytes]:
    """The bytes of every token of a vocabulary in the form of `vocab.json` (key -> id), by id."""
    return {token: bytes(BYTE_OF[c] for c in key) for key, token in vocab.items()}


def split(data) -> tuple[str, bytes]:
    """`data` as its longest prefix that is UTF-8, decoded, and the bytes after it."""
    try:
        return data.decode(), b""
    except UnicodeDecodeError as error:
        return data[: error.start].decode(), data[error.start :]


def fits(tail, token) -> bool:
    """True if the bytes `token` may follow a reply that ends with the open character `tail`."""
    text, rest = split(tail + token)
    return ALLOWED.issuperset(text) and rest in OPEN


def allowed_ids(tokens, tail, end) -> list[int]:
    """The ids that may come next in a reply that ends with the open character `tail` (empty between characters).

    `end` is the id that ends the reply. It is allowed between characters, and when no token fits: the list is
    never empty.
    """
    ids = [token for token, data in tokens.items() if fits(tail, data)]
    return ids if tail and ids else [*ids, end]


def reply_bytes(tokens, ids, end) -> bytes:
    """The bytes of the generated `ids` before the first `end`. An id without bytes (a special token) adds none."""
    return b"".join(tokens.get(token, b"") for token in (ids[: ids.index(end)] if end in ids else ids))


def invalid_sequences(data) -> int:
    """How often `data` leaves UTF-8: the U+FFFD that decoding puts in, not one that the bytes spell out."""
    return len(data.decode(errors="replace")) - len(data.decode(errors="ignore"))


def census(tokens) -> dict[str, int]:
    """Counts over the tokens: made of allowed characters only (with `charset.ALLOWED`, and with the seven
    characters of the plan added), not UTF-8 on their own, and with a U+FFFD in their decoded text."""
    parts = [split(data) for data in tokens.values()]
    whole = [text for text, tail in parts if not tail]
    plan = ALLOWED | PLAN_EXTRA
    return {
        "allowed": sum(ALLOWED.issuperset(text) for text in whole),
        "allowed_plan": sum(plan.issuperset(text) for text in whole),
        "partial": len(parts) - len(whole),
        "replacement": sum("\ufffd" in data.decode(errors="replace") for data in tokens.values()),
    }
