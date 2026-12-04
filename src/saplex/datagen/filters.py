"""The reply filter of the text generation (docs/spec/03-data-pipeline.md, "Text generation").

A reply is a text and the token IDs that the frozen thinker wrote for it. The IDs are what is saved, so the filter
keeps a reply only if its IDs spell its text.
"""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from saplex.text import charset
from saplex.text.cer import normalize

MAX_TOKENS = 60
MAX_SENTENCES = 2
OPENING = 12  # the first IDs of a reply are its opening
OPENING_CAP = 3  # the kept replies that may share an opening
# The rules in the order in which a reply is compared with them; `accept_reply` names the first one it breaks.
REASONS = ("special_token", "tokens", "token_ids", "list_or_bracket", "characters", "sentences", "duplicate", "opening")
BULLET = re.compile(r"^\s*(?:[-*+•・●○■□◆◇]|[0-9０-９]+[.)．）])", re.MULTILINE)  # a list marker at the start of a line


@dataclass
class ReplySpec:
    """What a reply is compared with: the vocabulary of the thinker, and the replies kept so far."""

    tokens: dict[int, bytes]  # the ordinary tokens by ID (`saplex.text.mask.token_bytes`); no chat special token
    texts: set[str] = field(default_factory=set)  # the kept replies, normalized
    openings: Counter = field(default_factory=Counter)  # opening -> the kept replies that start with it


def sentences(text) -> int:
    """The sentences of `text`: its parts between 。！？ that say something (a part of punctuation alone is no
    sentence). A last part without such a stop counts."""
    return sum(1 for part in re.split("[。！？]+", text) if normalize(part))


def accept_reply(text, token_ids, spec) -> tuple[bool, str]:
    """Whether the reply `text` with the saved IDs `token_ids` may be kept, and the rule of REASONS that it breaks
    ("" if it breaks none). Nothing is counted: `keep_reply` does that for a reply that is kept."""
    if not all(token in spec.tokens for token in token_ids):
        reason = "special_token"  # also an ID that is no token at all
    elif len(token_ids) > MAX_TOKENS:
        reason = "tokens"
    elif b"".join(spec.tokens[token] for token in token_ids) != text.encode():
        reason = "token_ids"  # another text, or a character that the last ID leaves open
    elif BULLET.search(text) or any(unicodedata.category(c) in ("Ps", "Pe") for c in charset.disallowed_chars(text)):
        reason = "list_or_bracket"  # 「」 are quotation marks of the allowed set, not brackets
    elif charset.reply_classes(text):
        reason = "characters"  # a disallowed character, or kanji without any kana (Chinese text)
    elif not 1 <= sentences(text) <= MAX_SENTENCES:
        reason = "sentences"
    elif normalize(text) in spec.texts:
        reason = "duplicate"
    elif spec.openings[tuple(token_ids[:OPENING])] >= OPENING_CAP:
        reason = "opening"
    else:
        reason = ""
    return not reason, reason


def keep_reply(text, token_ids, spec):
    """Count a reply that is kept, for the two rules on duplicates."""
    spec.texts.add(normalize(text))
    spec.openings[tuple(token_ids[:OPENING])] += 1
