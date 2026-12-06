"""The examples of the thinker for the stages with two channels (docs/spec/04-thinker-training.md, "Stages" and
"Loss (stage 3 onward)"): a position for every frame, which reads the user's audio and the token that was fed
before it, and the mapping of the word pieces to those of the reference model.
"""

import numpy as np

from saplex.datagen.streams import classes
from saplex.stream import IGNORE
from saplex.train import thinker_data

WORD = 2  # the class of a word piece in `cls` (`saplex.datagen.streams.classes`)


def two_channel(record, head, spec) -> dict:
    """The example of the stages from 3a on for a record (`saplex.datagen.shards`): the tokens `head`, the persona
    as the engine primes it, then a position for every frame. It reads the user's audio of the frame and the token
    fed in the frame before, SS before the first one, and its target is the label of the frame. `cls` is the
    class of every target, 0 where there is none.
    """
    fed, label = (np.asarray(record[name]).tolist() for name in ("fed", "label"))
    ids = np.array([*head, spec.ss, *fed[:-1]], np.int64)
    audio = np.arange(len(ids)) >= len(head)
    codes = np.zeros((len(ids), 8), np.int64)
    codes[audio] = record["user_codes"]
    targets = np.array([IGNORE] * len(head) + label, np.int64)
    return {"ids": ids, "codes": codes, "audio": audio, "targets": targets, "cls": classified(targets, spec)}


def cropped(example, length) -> dict:
    """The first `length` positions of an example of `two_channel`: stage 3b cuts a dialogue behind 2,048 frames."""
    return {name: value[:length] for name, value in example.items()}


def quiet_outside(record) -> np.ndarray:
    """The user's codes [T, 8] of a record with one turn of each side, with digital silence outside the question,
    as the plan has stage 3a: the frames before the user's turn and from its end on get the codes of the agent's
    channel before its SE, which is digital silence there, as often as they are needed. The codes at the join
    are not those of one pass of the codec, which has a state.
    """
    (user,), (agent,) = (
        [e for e in record["meta"].events if e["type"] == kind] for kind in ("user_turn", "agent_turn")
    )
    codes, silent = np.array(record["user_codes"]), np.asarray(record["agent_codes"])[: agent["se_f"]]
    codes[: user["start_f"]] = silent[: user["start_f"]]
    codes[user["end_f"] :] = np.resize(silent, (len(codes) - user["end_f"], 8))
    return codes


def one_stream(record, head, tail, spec, end) -> dict:
    """The example of stage 2 for the same record (`thinker_data.single_turn`) with `cls`: what the reference
    model of stage 3a reads. The token `end`, which stands in the place of SS, is no word piece: class 0."""
    example = thinker_data.single_turn(record, head, tail, spec, end)
    cls = classified(example["targets"], spec)
    cls[-1] = 0
    return example | {"cls": cls}


def classified(targets, spec):
    return np.array(classes(targets.tolist(), spec), np.int64)


def word_index(batch, reference) -> tuple[np.ndarray, np.ndarray]:
    """Where the word pieces are in `batch` and in `reference`, the batch that the reference model reads of the
    same dialogues in the same order: two arrays [N, 2] of (row, position), matched by the dialogue, its turns in
    their order and the running index of the word piece. ValueError unless the matched targets are the same
    tokens: the two layouts differ, so no mask over the time is shared.
    """
    ours, theirs = (np.argwhere(np.asarray(one["cls"]) == WORD) for one in (batch, reference))
    if len(ours) == len(theirs) and (ours[:, 0] == theirs[:, 0]).all():
        mine, wanted = (one["targets"][at[:, 0], at[:, 1]] for one, at in ((batch, ours), (reference, theirs)))
        if (mine == wanted).all():
            return ours, theirs
    raise ValueError("the word pieces of the reference are not those of the batch, dialogue by dialogue")
