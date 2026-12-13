"""The examples of the thinker for the stages with two channels (docs/spec/04-thinker-training.md, "Stages" and
"Loss (stage 3 onward)"): a position for every frame, which reads the user's audio and the token that was fed
before it, and the mapping of the word pieces to those of the reference model. For the head LoRA ("The head
LoRA"), also the positions of text of a head record and the positions of its KL.
"""

import io

import numpy as np

from saplex.datagen import encode
from saplex.datagen.streams import FRAME, classes
from saplex.datagen.user_side import SOUNDS
from saplex.stream import IGNORE
from saplex.train import thinker_data

WORD = 2  # the class of a word piece in `cls` (`saplex.datagen.streams.classes`)
DELEGATE = 6  # the class of the token with which the mouth asks its head (`saplex.datagen.head.CLASS`)
HELD = 8  # the class of a PAD target inside a pause of the user's turn, weighed apart (`held`)


def two_channel(record, head, spec) -> dict:
    """The example of the stages from 3a on for a record (`saplex.datagen.shards`): the tokens `head`, the persona
    as the engine primes it, then a position for every frame. It reads the user's audio of the frame and the token
    fed in the frame before, SS before the first one, and its target is the label of the frame. `cls` is the
    class of every target, 0 where there is none; with `held` in the record (`held`), HELD at a PAD target inside
    a pause of the user's turn. `scale` (float32) multiplies the class weight of every target: with `scale` in the
    record (`word_scale`), a word piece has the weight of its frame there; every other position has 1.
    """
    fed, label = (np.asarray(record[name]).tolist() for name in ("fed", "label"))
    ids = np.array([*head, spec.ss, *fed[:-1]], np.int64)
    audio = np.arange(len(ids)) >= len(head)
    codes = np.zeros((len(ids), 8), np.int64)
    codes[audio] = record["user_codes"]
    targets = np.array([IGNORE] * len(head) + label, np.int64)
    cls = classified(targets, spec)
    if "held" in record:  # the frames inside a pause of the user's turn (`held`)
        cls[len(head) :][np.asarray(record["held"]) & (cls[len(head) :] == 1)] = HELD
    scale = np.ones(len(ids), np.float32)
    if "scale" in record:  # the word pieces of a turn of the agent weighted down (`word_scale`)
        words = cls[len(head) :] == WORD
        scale[len(head) :][words] = np.asarray(record["scale"])[words]
    made = {"ids": ids, "codes": codes, "audio": audio, "targets": targets, "cls": cls, "scale": scale}
    return made | ({"wave": record["wave"]} if "wave" in record else {})


def word_scale(record) -> np.ndarray:
    """The word-loss weight of each frame of `record` (float32): the `weight` of an event of the agent (a turn or a
    backchannel of the real conversations, spec 03) on its frames from its SE to its SS, 1 elsewhere and in a
    record without one. `two_channel` gives it to the word pieces there alone: SE, SS, PAD and the pauses keep
    their class weights."""
    scale = np.ones(record["meta"].frames, np.float32)
    for event in record["meta"].events:
        if "weight" in event:
            scale[event["se_f"] : event["ss_f"] + 1] = event["weight"]
    return scale


def rated(weights, held) -> list[float]:
    """The class weights `weights` of a stage with the weight `held` of the class HELD."""
    return [*weights, *[0.0] * (HELD - len(weights)), held]


def held(record) -> np.ndarray:
    """Whether each frame of `record` lies inside a pause of a turn of the user: the frames [first, last) of
    `pause` of its `user_turn` events (`saplex.datagen.timeline.compose`), thinking pauses and recorded ones.
    `two_channel` gives the PAD targets there the class HELD."""
    inside = np.zeros(record["meta"].frames, bool)
    for event in record["meta"].events:
        for first, last in event.get("pause", []) if event["type"] == "user_turn" else []:
            inside[first:last] = True
    return inside


def scripted(example, script, head) -> dict:
    """The example of `two_channel` with the positions of text of a head record (`saplex.datagen.head`): `script`
    are its rows (frame, token), and `head` is the number of positions before the first frame. The token of a
    row stands before the position of its frame: it is read as its own row alone, with no audio of the user and
    no target, and the frame behind it reads the token fed in the frame before, as ever. The `wave` stays: it has
    the samples of the frames of audio. ValueError unless the frames rise from 1 and are of the example."""
    frames = [int(frame) for frame, _ in script]
    if frames != sorted(set(frames)) or (frames and not 1 <= frames[0] <= frames[-1] < len(example["ids"]) - head):
        raise ValueError(f"positions of text before the frames {frames}: not rising frames of the example from 1")
    at = [head + frame for frame in frames]
    tokens = [int(token) for _, token in script]
    fill = {"ids": tokens, "codes": 0, "audio": False, "targets": IGNORE, "cls": 0, "scale": 1.0}
    return example | {name: np.insert(example[name], at, value, axis=0) for name, value in fill.items()}


def calm(example) -> np.ndarray:
    """`kl` of an example of the head LoRA: True at the positions with a target before the first one at which the
    mouth delegates. Up to there the pack that the LoRA starts from has read nothing that is new to it, and the
    mouth is to behave as that pack does; a record in which the mouth never delegates has them all."""
    cls = np.asarray(example["cls"])
    return (cls > 0) & (np.cumsum(cls == DELEGATE) == 0)


def cropped(example, length) -> dict:
    """The first `length` positions of an example of `two_channel`: stage 3b cuts a dialogue behind 2,048 frames.
    Its `wave`, if it has one, keeps the samples of the frames kept."""
    cut = {name: value[:length] for name, value in example.items()}
    if "wave" in example:
        cut["wave"] = example["wave"][: thinker_data.STEP * int(cut["audio"].sum())]
    return cut


def quiet_outside(record) -> dict:
    """The user's side of a record with one turn of each side, with digital silence outside the question, as the
    plan has stage 3a: `user_codes` [T, 8] and, if the record has it, `wave`. The frames before the user's turn
    and from its end on get the codes of the agent's channel before its SE, which is digital silence there, as
    often as they are needed, and the samples of the wave there are zero. The codes at the join are not those of
    one pass of the codec, which has a state.
    """
    (user,), (agent,) = (
        [e for e in record["meta"].events if e["type"] == kind] for kind in ("user_turn", "agent_turn")
    )
    codes, silent = np.array(record["user_codes"]), np.asarray(record["agent_codes"])[: agent["se_f"]]
    codes[: user["start_f"]] = silent[: user["start_f"]]
    codes[user["end_f"] :] = np.resize(silent, (len(codes) - user["end_f"], 8))
    if "wave" not in record:
        return {"user_codes": codes}
    wave = np.array(record["wave"])
    wave[: thinker_data.STEP * user["start_f"]] = 0
    wave[thinker_data.STEP * user["end_f"] :] = 0
    return {"user_codes": codes, "wave": wave}


QUIET = 13  # frames behind the end of a sound of the user that may still hold its tail: not repeated in a long gap


def long_gaps(record, spec, share, seconds, rng) -> dict:
    """The streams of a record in which the user leaves the agent waiting (plan v2, stage 3b): `fed`, `label`,
    `user_codes` and, if the record has them, `wave`, `held` (no pause in the frames put in) and `scale` (1 there,
    `word_scale`), with frames put
    into some of the gaps between the SS of a turn of the agent and the user's next turn. A gap is made longer
    with the probability `share`, to a length drawn from `seconds` (lowest, highest; a gap that is as long
    stays), in its middle: the agent is fed and gives PAD there, and the user's channel is what it was in the
    frames before, codes and samples of the same frames (STEP samples a frame), from QUIET frames behind the
    user's last sound on and as often as needed. A turn that the user speaks over has no gap, nor has one that
    another turn of the agent follows before the user's next turn (the user began before its SE). The codes at
    the joins are not those of one pass of the codec; `meta` keeps the frames of the record as it was."""
    events = record["meta"].events
    made = {name: np.asarray(record[name]) for name in ("fed", "label", "user_codes")}
    made |= {name: np.asarray(record[name]) for name in ("held", "scale") if name in record}
    if "wave" in record:
        made["wave"] = np.asarray(record["wave"]).reshape(-1, thinker_data.STEP)
    heard = [event for event in events if event["type"] in SOUNDS]
    starts = [event["start_f"] for event in heard if event["type"] == "user_turn"]
    turns = sorted((event for event in events if event["type"] == "agent_turn"), key=lambda e: -e["ss_f"])
    put = {"held": False, "scale": 1.0}  # in a gap: no pause of the user, and no word piece
    for agent in turns:
        chosen, length = rng.random() < share, round(rng.uniform(*seconds) / FRAME)
        after = min((start for start in starts if start > agent["se_f"]), default=0)  # the user's next turn
        more = length - (after - agent["ss_f"] - 1)
        quiet = max((event["end_f"] + QUIET for event in heard if event["start_f"] < after), default=0)
        at = (max(quiet, agent["ss_f"] + 1) + after + 1) // 2
        between = any(agent["se_f"] < other["se_f"] < after for other in turns)  # the agent speaks again first
        if not chosen or after <= agent["ss_f"] + 1 or more <= 0 or quiet >= at or between:
            continue
        again = np.resize(np.arange(max(quiet, at - more), at), more)  # the frames that the user's channel repeats
        for name, value in made.items():
            block = value[again] if name in ("user_codes", "wave") else np.full(more, spec.pad, value.dtype)
            block = np.full(more, put[name], value.dtype) if name in put else block
            made[name] = np.concatenate([value[:at], block, value[at:]])
    if "wave" in made:
        made["wave"] = made["wave"].reshape(-1)
    return made


def audio_checked(record) -> None:
    """ValueError, with the id of the record, unless the record has audio at 24 kHz for every frame of its
    `user_codes`: never silence in the place of the user. Only the header of the audio is read. Needs soundfile.
    """
    import soundfile

    frames, name = len(record["user_codes"]), record["meta"].id
    if record.get("audio") is None:
        raise ValueError(f"{name}: the record has no audio for the streaming ear")
    found = soundfile.info(io.BytesIO(record["audio"]))
    if found.samplerate != encode.RATE:
        raise ValueError(f"{name}: audio at {found.samplerate} Hz, not at 24 kHz")
    if found.frames < encode.SAMPLES * frames:
        raise ValueError(f"{name}: {found.frames} samples at 24 kHz for {frames} frames")


def user_wave(record) -> np.ndarray:
    """The user's audio of a record as the streaming ear hears it: channel 0 of its `audio.flac` (24 kHz) through
    `saplex.model.ear.down`, as the engine's stream does: mono, 16 kHz, `thinker_data.STEP` samples for each frame
    of `user_codes`. ValueError of `audio_checked` for a record without that audio. Needs torch and soundfile.
    """
    import soundfile
    import torch

    from saplex.model import ear

    audio_checked(record)
    both, _ = soundfile.read(io.BytesIO(record["audio"]), dtype="float32", always_2d=True)
    samples = torch.from_numpy(np.ascontiguousarray(both[: encode.SAMPLES * len(record["user_codes"]), 0]))[None]
    return ear.down(samples, samples.new_zeros(1, ear.KEEP))[0].numpy()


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
