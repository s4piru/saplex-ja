"""Training examples of the talker (docs/spec/05-talker.md, "Training data"): the fed stream of a record with
the codes of the agent's audio in the same frames, behind the voice prompt of the agent's voice.

Plain numpy. A record is one of `saplex.datagen.shards.read_shard`. A prefix is the voice prompt with the silence
after it, PROMPT + SPACER frames, as `{"fed": [72], "codes": [72, 8]}`: the reference clip of the voice with the
stream of its transcript, encoded with the silence in one stream of the codec.
"""

import numpy as np

PROMPT, SPACER = 60, 12  # frames of the voice prompt and of the silence after it
CROP = 1200  # frames of a record in one example: 96 s
SAMPLES = 1920  # of one frame at 24 kHz


def prompt(fed, clip, pcm, spec) -> tuple[list[int], np.ndarray]:
    """The fed tokens of a prefix and the samples that the codec encodes for it. `pcm` is the reference clip of
    the voice at 24 kHz and `fed` the stream of its transcript (`saplex.datagen.streams.build_stream`: frame 0 is
    its SE), in which the clip starts at frame `clip`, before the SE if below 0. The first PROMPT frames of the
    two, the shorter one filled up with PAD and with silence, and SPACER frames of PAD and silence."""
    tokens = ([spec.pad] * max(0, -clip) + list(fed) + [spec.pad] * PROMPT)[:PROMPT] + [spec.pad] * SPACER
    samples, start = np.zeros((PROMPT + SPACER) * SAMPLES, np.float32), max(0, clip) * SAMPLES
    sound = pcm[: PROMPT * SAMPLES - start]
    samples[start : start + len(sound)] = sound
    return tokens, samples


def starts(fed, spec) -> list[int]:
    """The frames at which a crop of a record may start: its first frame and the SE of every turn of the agent,
    where the agent is silent and every word of the turn is still to come."""
    return [0] + [frame for frame, token in enumerate(fed) if token == spec.se and frame]


def example(record, prefix, start, spec) -> dict:
    """The example of `record` from frame `start` on, behind `prefix`: `fed` [T], `codes` [8, T] with `fed[t]` and
    `codes[:, t]` of one frame (no shift), and `keep` [T], False where the loss does not count: in the prefix and
    before the first word piece of the crop."""
    if len(prefix["fed"]) != PROMPT + SPACER or np.shape(prefix["codes"]) != (PROMPT + SPACER, 8):
        raise ValueError(f"a prefix has {PROMPT + SPACER} frames of fed tokens and of 8 codes")
    fed = [int(token) for token in record["fed"][start : start + CROP]]
    control = {spec.pad, spec.epad, spec.ss, spec.se, *spec.pause}
    words = [frame for frame, token in enumerate(fed) if token not in control]
    keep = np.zeros(len(prefix["fed"]) + len(fed), bool)
    if words:
        keep[len(prefix["fed"]) + words[0] :] = True
    codes = np.concatenate([prefix["codes"], record["agent_codes"][start : start + CROP]])
    return {"fed": np.array([*prefix["fed"], *fed], np.int64), "codes": codes.T.astype(np.int64), "keep": keep}


def batch(records, prefixes, size, seed, step, spec) -> dict:
    """Batch `step` of a run with the seed `seed`: `size` examples, each of a record and a start drawn with the
    two numbers alone, so a run that resumes at a step makes the batch it would have made. `prefixes` maps the id
    of an agent's voice to its prefix. `fed` [B, T], `codes` [B, 8, T], `keep` [B, T]: a shorter example is filled
    up with PAD, with codes of -1 (nothing to predict) and with False."""
    rng = np.random.default_rng([seed, step])
    made = []
    for index in rng.integers(len(records), size=size):
        record = records[index]
        where = starts(record["fed"], spec)
        made.append(example(record, prefixes[record["meta"].agent_voice], where[rng.integers(len(where))], spec))
    frames = max(len(one["fed"]) for one in made)
    fill = {"fed": spec.pad, "codes": -1, "keep": False}
    return {
        name: np.stack(
            [
                np.pad(
                    one[name], [(0, 0)] * (one[name].ndim - 1) + [(0, frames - len(one["fed"]))], constant_values=value
                )
                for one in made
            ]
        )
        for name, value in fill.items()
    }
