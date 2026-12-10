"""The script of the head for the mouth: when it is written, when it counts, how it is fed
(docs/spec/07-serving.md, "The head"; docs/decisions/0101-the-script-as-text-between-two-frames.md).

The mouth delegates an answer with the token DELEGATE. The head (`saplex.serve.engines.head`) writes its answer
to the user's turn, the script, and the mouth is fed it between two of its frames as positions of text: SCRIPT,
the tokens of the script, then CONFIRMED. Nothing is fed before the turn has ended, so every token that the
mouth is fed is of a script written from the whole turn: the mouth reads from the first tokens and never says
what it was not fed yet (issue #172), and CONFIRMED, behind the last token, says that the script is whole.

The turn is followed on the level of the user's channel alone (`saplex.serve.relay.MIC_PEAK`), a frame at a time.
The functions here are pure: `saplex.serve.engines.head.Beside` holds the turn of a conversation.
"""

import re
from typing import NamedTuple

DELEGATE, SCRIPT, CONFIRMED = 151_657, 151_665, 151_666  # <tool_call>, <tool_response>, </tool_response>
LIKELY = 3  # quiet frames behind speech after which the turn has likely ended: the head starts to write
END = 8  # quiet frames after which the turn has ended, as for the nudge (`paper_ja.Ear.AFTER`)
LATE = 100  # frames that a delegated turn which has ended waits for CONFIRMED (8 s): the longest script at a
# position every other frame, the slowest pace measured. After them its script is given up
CAP = 400  # frames of a turn that the head hears, four windows of its ear (32 s): a longer turn gets no script.
# They include the quiet frames before the script is written: 1 of a delegated turn, LIKELY of any other
# What the safety net takes for a number, a time or a name in a script, without a dictionary (the engine's Python
# has none): a digit, two numerals or more, a numeral before a counter; two katakana or more, or a title behind
# two characters or more. Loan words in katakana are taken too: the net delegates too often, never too seldom.
FACT = re.compile(
    "[0-9０-９]|[〇一二三四五六七八九十百千万]{2}|[〇一二三四五六七八九十百千万][人個枚本冊台匹回階歳才円年月日時分秒番号]"
    "|[ァ-ヴー]{2}|[一-鿿ァ-ヴー]{2}(?:さん|くん|ちゃん|先生|様|氏)"
)


class Turn(NamedTuple):
    """Where the user's turn and its script are."""

    frames: int = 0  # of the turn so far, from its first loud frame until it has ended; 0: nobody has spoken
    quiet: int = 0  # frames behind the last loud one
    asked: bool = False  # the mouth has delegated and has no answer yet
    script: bool = False  # the head writes, or has written, a script from all of the turn so far
    waited: int = 0  # frames for which the turn has ended and is delegated; past LATE, its script is given up
    sent: int = 0  # positions of the script that the mouth was fed: SCRIPT, then its tokens


def advance(turn, loud, asked, done):
    """The turn a frame later, and what the head does at that frame: None, or

    - "open": the user speaks after a turn that has ended and whose script is whole (or that has none: over CAP).
      A script that is not confirmed yet never will be; a delegation without an answer goes over to the new turn.
    - "drop": the user goes on before the turn has ended, or before its script is whole: the turn goes on (one
      that had ended keeps END - 1 of its quiet frames), the script was written from a part of it and is thrown
      away, and the mouth is fed the next one from SCRIPT (docs/decisions/0125-a-stopped-script-is-not-history.md).
    - "write": the head starts a script from the turn so far: at the first quiet frame of a turn that is delegated,
      at the LIKELY-th of any other. A turn of more than CAP frames gets none.

    `loud` says whether the user's frame is speech, `asked` whether the mouth has delegated since the last frame,
    `done` whether the script that the head wrote last is whole.
    """
    asked = turn.asked or asked
    if loud:
        if not turn.frames or turn.quiet >= END and (done or not turn.script):
            return Turn(frames=1, asked=asked), "open"
        return Turn(frames=turn.frames + 1, asked=asked), "drop" if turn.script else None
    if not turn.frames:
        return turn, None  # a delegation before anybody has spoken has no turn to answer: it is dropped
    quiet = turn.quiet + 1
    waited = turn.waited + (asked and quiet >= END)
    turn = turn._replace(frames=turn.frames + (quiet < END), quiet=quiet, asked=asked and waited <= LATE, waited=waited)
    if not turn.script and turn.frames <= CAP and quiet >= (1 if turn.asked else LIKELY):
        return turn._replace(script=True), "write"
    return turn, None


def feed(turn, written, done):
    """The next position that the mouth is fed, and the turn once it is fed; None while there is none.

    `written` are the tokens of the script so far and `done` says whether it is whole. Nothing is fed unless the
    mouth has delegated, the turn has ended and the script is of all of it; then SCRIPT, the tokens as they are
    written, and CONFIRMED behind the last one of a whole script, which ends the delegation."""
    if not (turn.asked and turn.script and turn.quiet >= END):
        return turn, None
    if not turn.sent:
        return turn._replace(sent=1), SCRIPT
    if turn.sent <= len(written):
        return turn._replace(sent=turn.sent + 1), written[turn.sent - 1]
    if done:
        return turn._replace(asked=False, waited=LATE + 1), CONFIRMED
    return turn, None


def delegated(turn) -> bool:
    """Whether the mouth has delegated the turn: it waits for the answer, or the script was fed or given up."""
    return bool(turn.asked or turn.sent or turn.waited > LATE)


def must(turn, text) -> bool:
    """The safety net: whether the mouth may not answer the turn by itself. `text` is what the head has written
    of its script so far, which it writes for every turn: True while the script is of all of the turn so far, has
    a number, a time or a name (FACT), and the turn is not delegated, nor was (`delegated`)."""
    return turn.script and not delegated(turn) and bool(FACT.search(text))
