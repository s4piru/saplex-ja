"""Training examples of the thinker for the stages with one stream: 1a, 1b and 2 (docs/spec/04-thinker-training.md,
"Layouts of one stream").

Plain numpy. An example is one sequence of positions, each a token or a frame of the user's audio: `ids` [L], the
token that is read (0 at a frame of audio); `codes` [L, 8], the codes of a frame of audio (0 at a token); `audio`
[L], True at a frame of audio; `targets` [L], the token to predict at a position, or IGNORE. A position predicts
from what stands before it and from itself, as a language model does. An example for the streaming ear also has
`wave`, the user's audio itself: mono, 16 kHz, float32, STEP samples for each frame of audio.
"""

import numpy as np

from saplex.stream import IGNORE

# The text before and behind the user's audio in the single stream of the stages 1b and 2: the system turn, with the
# persona in the place of `{}`, and the start of the user's turn; then its end and the start of the assistant's.
PERSONA = "<|im_start|>system\n{}<|im_end|>\n"  # the system turn: all that stands before the frames of two channels
HEAD = PERSONA + "<|im_start|>user\n<|audio_start|>"
TAIL = "<|audio_end|><|im_end|>\n<|im_start|>assistant\n"
NEXT = "<|im_end|>\n<|im_start|>user\n<|audio_start|>"  # behind an answer, before the audio of the user's next turn
STEP = 1280  # samples at 16 kHz of one frame of the user's audio (`saplex.model.ear.STEP`, which needs torch)


def spoken(head, codes, tail, written) -> dict:
    """The example of the stages 1a and 1b: the tokens `head`, the frames of the audio with the codes `codes`
    [T, 8], the tokens `tail`, then `written`, the transcript or the answer with the token that ends it. Every
    token of `written` is a target, the first one at the last token of `tail`.

    With no frame and the placeholders of the audio at the end of `head`, this is the sequence of the teacher of
    stage 1b, who hears through the original ear: its targets stand at the same tokens in the same order.
    """
    if not len(tail) or not len(written):
        raise ValueError("an example needs a token before what is written, and something written")
    ids = [*head, *[0] * len(codes), *tail, *written[:-1]]
    audio = np.zeros(len(ids), bool)
    audio[len(head) : len(head) + len(codes)] = True
    held = np.zeros((len(ids), 8), np.int64)
    held[audio] = codes
    targets = [IGNORE] * (len(ids) - len(written)) + [int(token) for token in written]
    return {"ids": np.array(ids, np.int64), "codes": held, "audio": audio, "targets": np.array(targets, np.int64)}


def heard(head, wave, tail, written) -> dict:
    """The example of `spoken` for the streaming ear: `wave`, the user's audio (mono, 16 kHz), in the place of
    the codes, filled up with silence to whole frames and never cut; the codes of its frames are zero."""
    wave = np.pad(np.asarray(wave, np.float32), (0, -len(wave) % STEP))
    return spoken(head, np.zeros((len(wave) // STEP, 8), np.int64), tail, written) | {"wave": wave}


def single_turn(record, head, tail, spec, end) -> dict:
    """The example of stage 2 for a record with one turn of the agent (`saplex.datagen.shards`): the tokens
    `head`, the user's audio of every frame before the SE of the turn, the tokens `tail`, then the turn: the fed
    stream as what is read and the label stream as the targets, from the frame after the SE on. SE and SS are no
    targets, their rows are not trained yet: the token `end` stands in the place of the SS. A record with `wave`
    (`duplex_data.user_wave`) gives the example the samples of the frames before the SE.
    """
    fed, label = (np.asarray(record[name]).tolist() for name in ("fed", "label"))
    if fed.count(spec.se) != 1 or spec.ss not in label[fed.index(spec.se) :]:
        raise ValueError(f"{record['meta'].id}: expected one turn of the agent, from its SE to its SS")
    start = fed.index(spec.se)
    stop = label.index(spec.ss, start)
    # The layout of `spoken`, but a position reads the fed token where it predicts the label.
    made = spoken(head, record["user_codes"][:start], tail, [*label[start + 1 : stop], end]) | {
        "ids": np.array([*head, *[0] * start, *tail, *fed[start + 1 : stop]], np.int64)
    }
    return made | ({"wave": record["wave"][: STEP * start]} if "wave" in record else {})


def batch(examples, pad) -> dict:
    """The examples as arrays of one length: `ids` [B, L] filled up with the token `pad`, `codes` [B, L, 8] with
    0, `audio` [B, L] with False, `targets` [B, L] with IGNORE and, if the examples have them, `cls` [B, L] with 0,
    `kl` [B, L] with False and `scale` [B, L] with 1. A causal model needs no mask for what is filled in at the end.
    Whatever else the examples have comes as a list, one entry an example."""
    length, fill = max(len(one["ids"]) for one in examples), {"ids": pad, "codes": 0, "audio": False, "targets": IGNORE}
    fill |= {name: value for name, value in (("cls", 0), ("kl", False), ("scale", 1.0)) if name in examples[0]}
    arrays = {
        name: np.stack(
            [
                np.pad(
                    one[name], [(0, length - len(one["ids"]))] + [(0, 0)] * (one[name].ndim - 1), constant_values=value
                )
                for one in examples
            ]
        )
        for name, value in fill.items()
    }
    return arrays | {name: [one[name] for one in examples] for name in examples[0] if name not in fill}


def split(made) -> list[dict]:
    """The batch `made` of `batch` as batches of one example each, in their order: what a window of half the
    memory is made of (`scripts/train_thinker.py::spared`). An example keeps the length of the batch."""
    return [{name: value[k : k + 1] for name, value in made.items()} for k in range(len(made["ids"]))]
