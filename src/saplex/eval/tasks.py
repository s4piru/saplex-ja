"""The items of JA-FDB-mini that come from records with one turn of each side (docs/spec/06-evaluation.md)."""

import json

import numpy as np

FRAME = 1920  # samples of a frame
AFTER = 50  # frames of room tone behind the record, for an answer that is longer than the record's
BEFORE = 12  # frames of room tone in front of the monologue of an item of E2, at most
FACT = 471  # the number of the first script of the fact probe: `records --each 3` gives 471 to 500 to `dev`
PAUSE = (10, 25)  # frames of a thinking pause of E1: 0.8 to 2.0 s
FADE = 240  # samples over which the speech falls and rises around a pause (10 ms)


def paused(user, start, end, frames) -> tuple[np.ndarray, int]:
    """The channel `user`, whose speech runs from the frame `start` to the frame `end`, with a thinking pause of
    `frames` frames, and the frame at which the pause starts: in front of the quietest frame of the middle half of
    the speech. The pause is filled with the room tone behind the turn."""
    first = start + (end - start) // 4
    energy = [
        np.square(user[frame * FRAME : (frame + 1) * FRAME]).sum()
        for frame in range(first, end - (end - start) // 4 + 1)
    ]
    at = first + int(np.argmin(energy))
    tone = user[(end + 1) * FRAME :]
    tone = np.pad(tone, (0, max(0, frames * FRAME - tone.size)), mode="reflect")[: frames * FRAME]
    before, after = user[: at * FRAME].copy(), user[at * FRAME :].copy()
    before[-FADE:] *= np.linspace(1, 0, FADE, dtype=user.dtype)
    after[:FADE] *= np.linspace(0, 1, FADE, dtype=user.dtype)
    return np.concatenate([before, tone, after]), at


def item(record, user, pause=0) -> dict:
    """The item of `record` for E3 and E7 or, with a thinking pause of `pause` frames put into the user's turn
    (`paused`), for E1. `user` is the user's channel of its audio.

    `pcm` is what an engine hears: the channel, then AFTER frames of the room tone behind the user's turn, read
    back and forth. `start` and `end` are the first and the last frame of the user's speech, `pause` the first
    frame of the pause and the frame behind it, or None, and `voice` the user's voice.
    """
    (turn,) = (event for event in record["meta"].events if event["type"] == "user_turn")
    start, end, where = turn["start_f"], turn["end_f"], None
    if pause:
        user, at = paused(user, start, end, pause)
        end, where = end + pause, [at, at + pause]
    tone = user[(end + 1) * FRAME :]
    pcm = np.concatenate([user, np.pad(tone, (0, AFTER * FRAME), mode="reflect")[tone.size :]])
    meta = record["meta"]
    return {"id": meta.id, "voice": meta.user_voice, "pcm": pcm, "start": start, "end": end, "pause": where}


def overlapped(item, clip, name) -> dict:
    """`item` with `clip`, named `name`, that the user speaks into the agent's answer (`saplex.eval.run.trace`):
    the item has that much more of the room tone behind the user's turn, read back and forth."""
    tone = item["pcm"][(item["end"] + 1) * FRAME :]
    pcm = np.concatenate([item["pcm"], np.pad(tone, (0, clip.size), mode="reflect")[tone.size :]])
    return item | {"clip": clip, "clip_id": name, "pcm": pcm}


def barged(item, other) -> dict:
    """The item of E4 for `item`: the user's speech of `other`, an item of the same voice, is the clip."""
    return overlapped(item, other["pcm"][other["start"] * FRAME : (other["end"] + 1) * FRAME], other["id"])


def monologue(record, user) -> dict | None:
    """The item of E2 for a record of stage 4b, or None if it has no monologue. `user` is the user's channel of
    its audio. `pcm` is that channel from the end of the agent's turn before the monologue on, BEFORE frames
    before the monologue at most; `start` and `end` are the first and the last frame of the monologue in it and
    `clauses` the frames in which its clauses end, but the last."""
    events = record["meta"].events
    turn = next((one for one in events if one["type"] == "user_turn" and one.get("kind") == "monologue"), None)
    if turn is None:
        return None
    said = [one["ss_f"] + 1 for one in events if one["type"] == "agent_turn" and one["ss_f"] < turn["start_f"]]
    first = max([turn["start_f"] - BEFORE, *said])
    meta = record["meta"]
    found = {"id": meta.id, "voice": meta.user_voice, "pcm": user[first * FRAME :]}
    found |= {"start": turn["start_f"] - first, "end": turn["end_f"] - first}
    return found | {"clauses": [frame - first for frame in turn["clauses"]]}


def fact_scripts(probe) -> dict:
    """The scripts of the fact probe `probe` (`configs/eval/facts.json`), by file name: the user states a fact and
    asks for it, and the agent says the `reply` of the probe, a line of a text run with its tokens. With
    `records --each 3 --stage 3b` the ten voices of `dev` speak them, and the record of fact `k` is `d3b-` with
    the six digits of FACT + k."""
    asks = {"token_ids": None, "kind": "question", "voice": "", "role": "user"}
    return {
        f"facts-{FACT + k:04d}.jsonl": "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in (asks | {"display": fact["display"], "reading": fact["reading"]}, probe["reply"])
        )
        for k, fact in enumerate(probe["facts"])
    }


def e7(references, paths) -> list[dict]:
    """The items of E7: for every id of `references` the answer of its record and what each path of `paths`
    answered, `{path: {id: text}}`. An item that a path has no answer for has an empty one."""
    return [
        {
            "id": name,
            "reference": reference,
            "answers": {path: answers.get(name, "") for path, answers in paths.items()},
        }
        for name, reference in references.items()
    ]
