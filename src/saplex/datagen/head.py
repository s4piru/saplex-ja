"""Head records: a record with the scripts that the mouth is fed (docs/spec/03-data-pipeline.md, "Head records";
docs/spec/02-stream-format.md, "Delegation and the script").

The mouth delegates an answer with DELEGATE in its own stream, and the head's script reaches it as positions of
text between two frames (`saplex.serve.engines.script`). A head record holds them beside its streams, in `script`.
"""

import dataclasses

import numpy as np

from saplex.cloud.japanese import PAD
from saplex.serve.engines.head import MOST
from saplex.serve.engines.script import CONFIRMED, DELEGATE, SCRIPT

CLASS = 6  # of DELEGATE in `cls` (`saplex.datagen.streams.classes`)


def with_scripts(record, scripts) -> dict:
    """The head record of `record` and of the scripts that the mouth is fed in it.

    `record` is a record of `saplex.datagen.shards` (`meta`, the five arrays, `audio`) whose streams have DELEGATE
    where the mouth delegates. `scripts` has, for every script in its order, `(frames, tokens)`: the word pieces
    `tokens` of the script and the frames before which its positions are read, SCRIPT first, then every token,
    then CONFIRMED if `frames` has one more: a script that the user's next turn overtakes, or that is given up,
    has none.

    Returns the record with `script`, int32 [P, 2]: a row `(frame, token)` for every position in the order read,
    and with an event `script` behind the events of its meta for each script: `start_f` and `end_f` (the frames
    of its first and last row), `tokens` and `confirmed`.

    ValueError unless every frame is one of the record but the first and later than the one before (at most one
    position stands between two frames), a script has at most MOST word pieces, the mouth has delegated two
    frames or more before the frame of its SCRIPT (the head learns of it a frame later; since the CONFIRMED
    before, if the script before has one), and DELEGATE is fed as it is sampled, in the class CLASS.
    """
    meta, rows, events = record["meta"], [], []
    fed, label, cls = (np.asarray(record[name]) for name in ("fed", "label", "cls"))
    asked = np.flatnonzero(fed == DELEGATE)
    if not np.array_equal(label == DELEGATE, fed == DELEGATE) or not (cls[asked] == CLASS).all():
        raise ValueError(f"{meta.id}: DELEGATE is a word piece of the class {CLASS}, in the label and fed")
    since = 0  # the frame from which a delegation counts for the next script
    for frames, tokens in scripts:
        frames, tokens = [int(frame) for frame in frames], [int(token) for token in tokens]
        confirmed = len(frames) == len(tokens) + 2
        if len(frames) != len(tokens) + 1 + confirmed or len(tokens) > MOST:
            raise ValueError(f"{meta.id}: {len(frames)} frames for a script of {len(tokens)} tokens (at most {MOST})")
        if not all(0 <= token < PAD for token in tokens):
            raise ValueError(f"{meta.id}: a script holds word pieces alone, got {tokens}")
        if not ((asked >= since) & (asked < frames[0] - 1)).any():
            raise ValueError(f"{meta.id}: the script before frame {frames[0]} is not delegated")
        rows += zip(frames, [SCRIPT, *tokens, *[CONFIRMED] * confirmed], strict=True)
        events.append({"type": "script", "start_f": frames[0], "end_f": frames[-1]})
        events[-1] |= {"tokens": len(tokens), "confirmed": confirmed}
        since = frames[-1] if confirmed else since
    before = [frame for frame, _ in rows]
    if before != sorted(set(before)) or (before and not 1 <= before[0] <= before[-1] < meta.frames):
        raise ValueError(f"{meta.id}: positions before the frames {before}, expected rising frames from 1 to T - 1")
    meta = dataclasses.replace(meta, events=[*meta.events, *events])
    return record | {"meta": meta, "script": np.array(rows, np.int32).reshape(-1, 2)}
