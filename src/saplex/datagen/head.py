"""Head records: a record with the scripts that the mouth is fed (docs/spec/03-data-pipeline.md, "Head records";
docs/spec/02-stream-format.md, "Delegation and the script").

The mouth delegates an answer with DELEGATE in its own stream, and the head's script reaches it as positions of
text between two frames (`saplex.serve.engines.script`). A head record holds them beside its streams, in `script`.
`compose` lays such a record out of the user's turns of a source record: the positions stand where the rule of
the runtime feeds them (`feeds`), and the mouth reads a token of the script only once it is fed (`needs`).
"""

import dataclasses
import re
from bisect import bisect_left
from difflib import SequenceMatcher

import numpy as np

from saplex.cloud.japanese import PAD
from saplex.datagen import barge_in
from saplex.datagen.backchannel import sound
from saplex.datagen.streams import FRAME, LEAD, Rejection, classes
from saplex.datagen.timeline import RATE, SAMPLES
from saplex.serve.engines import script
from saplex.serve.engines.head import MOST, WINDOW
from saplex.serve.engines.script import CONFIRMED, DELEGATE, SCRIPT
from saplex.serve.relay import MIC_PEAK
from saplex.stream import IGNORE, build_agent_turn
from saplex.text.kana import numerals

CLASS = 6  # of DELEGATE in `cls` (`saplex.datagen.streams.classes`)
KINDS = ("self", "read", "cut", "none", "early")  # of an agent's turn in a head record: `head` of its event
AHEAD = 1  # tokens of the script that the mouth has beyond the one it reads
PACE = (1.5, 1.75)  # frames from a token of a script to the next: 0.12 to 0.14 s (docs/reports/M7-D1-head.md)
SLOW = (0.25, 6)  # the share of the records whose first token is late, and by how many frames at most (1.19 s)
WAIT = (3, 8)  # frames behind the place of SCRIPT after which a mouth without a script gives its holding answer
OVERLAP = (4, 10)  # frames for which the user and the mouth both speak before the mouth yields (as M7-A4)
GAP = (4, 19)  # frames from the end of the agent's sound to the user's next turn (0.3 to 1.5 s)
LEAD_IN, TAIL = (6, 25), 6  # frames before the first turn of the user, and behind the last sound
HEARD = 6  # frames of a reading that sound before the user speaks over it
FIRST = 5  # frames from the start of writing to the head's first token at the served pace, then two a frame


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


def loud(wave) -> np.ndarray:
    """Whether each frame of the user's channel `wave` (24 kHz) is speech to the runtime's rule."""
    return np.abs(np.asarray(wave).reshape(-1, SAMPLES)).max(1) > MIC_PEAK


def turns(said) -> list[tuple[int, int]]:
    """The turns of the user in the frames `said` (`loud`), as `script.advance` opens them: the first and the
    last loud frame of each."""
    found, quiet = [], script.END
    for frame, one in enumerate(said):
        if one and quiet >= script.END:
            found.append((frame, frame))
        found[-1:] = [(found[-1][0], frame)] if one else found[-1:]
        quiet = 0 if one else quiet + 1
    return found


def feeds(said, asked, scripts, pace=PACE[0], late=0, dead=None) -> list[dict]:
    """The positions that the runtime feeds the mouth over the frames `said` of the user (`loud`), by its own
    rule (`script.advance`, `script.feed`): for each script that is begun, `turn` (the number of the user's turn),
    `frames` (the frames before which SCRIPT, its tokens and CONFIRMED are read) and `tokens`.

    `asked` are the frames in which the mouth samples DELEGATE, `scripts` the tokens that the head writes for
    each turn of the user (None: it fails there and is off from then on, as is a head from the turn `dead` on).
    The head's pace is imitated: the first token stands 1 + `late` frames behind SCRIPT at the earliest, token
    `i` `i * pace` frames behind the first, and at most one position stands between two frames.
    """
    turn, number, flag, written, begun, found = script.Turn(), -1, False, None, None, []
    for frame in range(len(said) - 1):
        turn, act = script.advance(turn, bool(said[frame]), flag)
        flag = frame in asked
        number += act == "open"
        if act in ("open", "drop", "write"):
            written, begun = (scripts[number] if act == "write" else None), None
            dead = number if act == "write" and written is None and dead is None else dead
        if written is None or (dead is not None and number >= dead):
            continue
        ready = 0 if begun is None else sum(begun + 1 + late + round(i * pace) <= frame for i in range(len(written)))
        turn, token = script.feed(turn, written[:ready], ready == len(written))
        if token == SCRIPT:
            begun = frame
            found.append({"turn": number, "frames": [], "tokens": []})
        if token is not None:
            found[-1]["frames"].append(frame + 1)
            found[-1]["tokens"] += [] if token in (SCRIPT, CONFIRMED) else [token]
    return found


def needs(written, ends, reading, stops) -> list[int]:
    """How many tokens of a script the mouth must have been fed before each token of its reading: the token of
    the script that the reading token copies, or the next one that the reading copies if it copies none (the
    whole script behind the last), and AHEAD more.

    `written` is the text of the script and `ends[i]` the characters of it that its first `i + 1` tokens spell;
    `reading` and `stops` are the same of the reading. The two texts are matched character by character, the
    digits of the script as the reading writes a number (`numerals`); a match of one character is no copy.
    """
    plain, source = "", []
    for part in re.finditer(r"\d[\d,]*|\D+", written):
        text = numerals(part.group()) if part.group()[0].isdigit() else part.group()
        plain += text
        source += [part.end()] * len(text) if part.group()[0].isdigit() else range(part.start() + 1, part.end() + 1)
    copied = [0] * len(reading)  # the characters of the script that a character of the reading copies; 0: none
    for block in SequenceMatcher(None, plain, reading, autojunk=False).get_matching_blocks():
        if block.size > 1:
            copied[block.b : block.b + block.size] = source[block.a : block.a + block.size]
    found = []
    for first, stop in zip([0, *stops], stops, strict=False):
        behind = max(copied[:stop], default=0)
        ahead = next((one for one in copied[first:] if one), len(written))
        found.append(min(len(ends), bisect_left(ends, max(behind, ahead)) + 1 + AHEAD))
    return found


def delegated(se, filler, said, wanted, spec, start=0, asks=True):
    """The turn in which the mouth delegates, fills and says `said`: its rows `(frame, label, fed)` from the SE
    in the frame `se` on, the sample at which the clip of `said` starts, and the seconds of every token of the
    turn in that clip; or a Rejection.

    `filler` is `(ids, sample, second)`: the tokens of the filler, the sample of the timeline at which its sound
    ends and, if a second filler follows the first, the token with which it starts and the sample at which it
    sounds (else None). `said` has `ids`, `onsets` (the seconds of its tokens in its clip), `cand` and `pauses`
    (as `TokenTiming` has the starts and the pauses). `wanted[j]` is the frame before which the token `j` of
    `said` may not stand (the script is not fed so far), `start` one for the first. The turn is SE, EPAD,
    DELEGATE (none without `asks`: the delegation of a cut script went over to the turn), the filler, gaps,
    `said`, SS; a token stands LEAD frames before its sound, or earlier in its group, and so does the second
    filler, behind a pause.
    """
    ids, quiet, second = filler
    lead, real = asks + len(ids), []
    fill = list(range(3, 3 + lead))  # the frames of DELEGATE and the filler; frames count from the SE at 1
    cand = {int(asks): 1, lead: 1} | {lead + int(k): tier for k, tier in said["cand"].items()}
    if second:
        at, again = asks + second[0], round(second[1] / SAMPLES) - LEAD - se + 1
        fill[at:], cand[at] = range(again, again + lead - at), 1
    for k, onset in enumerate(said["onsets"]):
        real.append(real[-1] + 1 if k and onset == said["onsets"][k - 1] else round(onset / FRAME) - LEAD)
    low = max(fill[-1] + 2, -(-quiet // SAMPLES) + 1 - LEAD - se + 1, start - se + 1)
    first = max([low, *(frame - se + 1 - (one - real[0]) for frame, one in zip(wanted, real, strict=False))])
    pauses = [False] * lead + [k in said["pauses"] for k in range(len(real))]
    special = {IGNORE, spec.pad, spec.epad, spec.ss, spec.se, *spec.pause}
    for _ in range(8):
        wants = [*fill, *(first + one - real[0] for one in real)]
        rows, why = build_agent_turn([*[DELEGATE] * asks, *ids, *said["ids"]], wants, cand, pauses, spec)
        if rows is None:
            return Rejection(why)
        frames = [se - 1 + frame for frame, y, _ in rows if y not in special][lead:]
        early = max((frame - mine for frame, mine in zip(wanted, frames, strict=False)), default=0)
        if early <= 0:
            rows = [(se - 1 + frame, y, x) for frame, y, x in rows]
            return rows, (se - 1 + first - real[0]) * SAMPLES, [0.0] * lead + list(said["onsets"])
        first += early
    return Rejection("the reading runs ahead of the script")


def compose(parts, quiet, plan, scripts, rng, spec):
    """The timeline of a head record: `user` and `agent` (24 kHz), `label`, `fed`, `cls`, `events`, `heard` (as
    `saplex.datagen.timeline.Timeline`) and `scripts` (what `with_scripts` takes); or a Rejection.

    `parts[k]` is the user's turn of the exchange `k`, cut from a source record at its frames: `user` (its
    frames [n, SAMPLES], the first and the last one loud), `tail` (the quiet frames behind it that the head
    hears with it), `kind`, `offset` (the frames from its last loud frame to the mouth's SE, as drawn) and, for a
    turn that the mouth answers itself, `rows` (the `(frame from the SE, label, fed)` of the source's turn) and
    `pcm` (the agent's channel from the frame of that SE on).
    `quiet(count)` gives frames of the source in which nobody speaks, for everything between the turns.
    `plan[k]` has the `kind` of the agent's turn (KINDS) and, unless it is `self`, `filler` (`(ids, clip, second)`:
    for a second filler in the clip the token with which it starts and the sample at which it sounds, else None) and
    `said`: the reading of the script, or the holding answer of `none`, with `pcm`, `end` (the seconds at which its
    speech ends), `need` (`needs`) and what `delegated` reads. A turn `cut` has `fed`: the tokens of the script that
    are fed before the user's next turn starts (None: the user speaks behind CONFIRMED; else the delegation goes
    over to the next turn, in which the mouth does not delegate again), and the mouth yields where a group of the
    reading starts, OVERLAP frames later or more; a turn `early` has `early`, the frames from its SE
    to the user's last loud frame (`pause`: the user goes on behind a pause). `scripts` are the tokens that the head
    wrote for every turn of the rule (`turns` over the user's frames; None for a turn over 32 s), and the head is
    off from a turn `none` on.

    The mouth takes the floor `offset` frames behind the user's last loud frame (1 at least; before it in a turn
    `early`), SCRIPT and the tokens stand where `feeds` puts them at a pace drawn with `rng`, and the user's next
    turn starts GAP behind the agent's sound; behind a turn `self` not before the served head has written its
    script whole (LIKELY quiet frames, FIRST, two tokens a frame, a frame more behind a turn of over a WINDOW).
    """
    pace, late = rng.uniform(*PACE), int(rng.integers(1, SLOW[1] + 1)) if rng.random() < SLOW[0] else 0
    at, floor, count, dead = int(rng.integers(*LEAD_IN)), 1, 0, None
    said, rows, clips, events, heard, asked, read = np.zeros(0, bool), [], [], [], {}, set(), []
    asks = True  # whether the mouth delegates in a turn that it does not answer itself
    placed = []  # the frames of the user's turns, by their first frame
    for k, (part, step) in enumerate(zip(parts, plan, strict=True)):
        said = np.concatenate([said, np.zeros(at - len(said), bool), loud(part["user"])])
        placed.append((at, np.concatenate([part["user"], part["tail"]])))
        last, count = len(said) - 1, count + len(turns(loud(part["user"])))
        events.append({"type": "user_turn", "start_f": at, "end_f": last, "kind": part["kind"], "pause": []})
        early = step["kind"] == "early"
        se = last - step["early"] if early else max(floor, last + max(1, part["offset"]))
        if se < floor:
            return Rejection("no room for an early turn")
        if step["kind"] == "self":
            turn, pcm, counts = [(se + frame, y, x) for frame, y, x in part["rows"]], part["pcm"], None
            start, over = se * SAMPLES, None
        else:
            if asks:
                asked.add(se + 2)
            dead = count - 1 if step["kind"] == "none" and dead is None else dead
            ahead = np.concatenate([said, np.zeros(4 * script.LATE, bool)])
            fed = [one for one in feeds(ahead, asked, scripts, pace, late, dead) if one["turn"] == count - 1]
            if (step["kind"] != "none") != bool(fed and len(fed[0]["frames"]) == len(fed[0]["tokens"]) + 2):
                return Rejection("the script of a turn is not fed whole, or one is fed in a turn without")
            ids, clip, second = step["filler"]
            begin, stop = sound(clip)
            first = (se + 2 + asks + LEAD) * SAMPLES - begin  # of the filler's clip: it sounds LEAD behind its token
            second = second and (second[0], first + second[1])
            clips.append((first, clip))
            frames = fed[0]["frames"] if fed else []
            wanted = [frames[need] for need in step["said"]["need"]] if fed else []
            hold = 0 if fed else max(last + script.END + 1, se + 4) + int(rng.integers(*WAIT))
            made = delegated(se, (ids, first + stop, second), step["said"], wanted, spec, hold, asks)
            if isinstance(made, Rejection):
                return made
            turn, start, onsets = made
            pcm, over = step["said"]["pcm"], None
            if step["kind"] == "cut" and k + 1 < len(parts):
                sounds = start + round(step["said"]["onsets"][0] * RATE)
                words = [n for n, (_, y, _) in enumerate(turn) if 0 <= y < PAD][len(ids) :]
                starts = [turn[n][0] for n in words[1:] if not 0 <= turn[n - 1][1] < PAD]  # of its groups
                if step["fed"] is None:  # the user speaks behind CONFIRMED
                    starts = [frame for frame in starts if frame - OVERLAP[1] > frames[-1]]
                    stop = starts[int(rng.integers(len(starts)))] if starts else 0
                    user = stop - int(rng.integers(*OVERLAP))
                else:
                    user = frames[step["fed"]]
                    stop = next((frame for frame in starts if frame >= user + OVERLAP[0]), 0)
                if not user < stop <= user + 2 * OVERLAP[1] or sounds > (user - HEARD) * SAMPLES:
                    return Rejection("the user cannot speak over the reading there")
                over = (user, stop)
            made = barge_in.cut(turn, pcm, start, onsets, step["said"]["end"], spec, over)
            if isinstance(made, Rejection):
                return made
            turn, pcm, counts = made
            if fed:
                mine = [frame for frame, y, _ in turn if 0 <= y < PAD][len(ids) :]
                read.append((count - 1, mine, step["said"]["need"]))
        rows += turn
        clips.append((start, pcm))
        words = sum(0 <= y < PAD for _, y, _ in turn)
        events.append({"type": "agent_turn", "se_f": se, "first_tok_f": se + 2, "ss_f": turn[-1][0]})
        events[-1] |= {"yielded": over is not None, "tokens": words, "late": 0, "head": step["kind"]}
        events[-1]["filler"] = 0 if step["kind"] == "self" else len(step["filler"][0])
        if over is None:
            at = max(-(-(start + len(pcm)) // SAMPLES), turn[-1][0] + 1) + int(rng.integers(*GAP))
            at = max(at, last + script.END + 2)  # the user's next turn is a turn of its own
            if step["kind"] == "self":  # behind it the served head has written the turn's script whole
                written, ear = len(scripts[count - 1] or []), last + script.LIKELY - placed[-1][0]
                at = max(at, last + script.LIKELY + FIRST + -(-written // 2) + (ear > WINDOW))
        else:
            heard[str(len(events) - 1)] = counts
            events.append({"type": "barge_in", "user_f": over[0], "cut_f": turn[-1][0]})
            at, floor = over[0], turn[-1][0] + 2
        asks = over is None or step["fed"] is None  # a cut script leaves its delegation to the next turn
    total = max([len(said), *(-(-(start + len(pcm)) // SAMPLES) for start, pcm in clips)]) + TAIL
    user, agent = quiet(total), np.zeros(total * SAMPLES, np.float32)
    for frame, frames in placed:
        user[frame : frame + len(frames)] = frames
    for start, pcm in clips:
        agent[max(0, start) : start + len(pcm)] += pcm[max(0, -start) :]
    fed = feeds(loud(user), asked, scripts, pace, late, dead)
    for number, frames, need in read:  # no token of a reading before the token of the script that it needs
        given = next((one["frames"] for one in fed if one["turn"] == number), [])
        short = len(given) <= max(need[: len(frames)], default=0)
        if short or any(mine < given[n] for mine, n in zip(frames, need, strict=False)):
            return Rejection("the reading runs ahead of the script")
    label, fed_tokens = [spec.pad] * total, [spec.pad] * total
    label[0], fed_tokens[0] = IGNORE, spec.ss
    for frame, y, x in rows:
        label[frame], fed_tokens[frame] = y, x
    made = {"user": user.reshape(-1), "agent": agent, "label": label, "fed": fed_tokens, "events": events}
    made |= {"cls": classes(label, spec), "heard": heard}
    return made | {"scripts": [(one["frames"], one["tokens"]) for one in fed]}


def pause(said, rng) -> int | None:
    """`early` of a turn in which the mouth takes the floor in a pause of the user, who then goes on: the frames
    from the first quiet frame of a pause of the turn `said` (`loud`) to its last loud frame. The pause has
    `script.LIKELY` quiet frames or more, and fewer than `script.END`: the turn goes on. None without one."""
    found = [
        frame + 1
        for frame in range(len(said) - script.END)
        if said[frame]
        and not said[frame + 1 : frame + 1 + script.LIKELY].any()
        and said[frame + 1 :][: script.END].any()
    ]
    return len(said) - 1 - int(rng.choice(found)) if found else None


def plan(kinds, frames, rng, shares, most=4) -> list[dict]:
    """The agent's turns of a head record over the first exchanges of a source dialogue, whose user turns have
    the kinds `kinds` and last `frames`: for each `kind` (KINDS) and `glue`, the exchanges of the source whose
    user turns are one turn here (1, but in a turn over 32 s).

    At most `most` exchanges. The mouth answers a short reaction itself; every other turn is delegated and its
    kind drawn at the `shares` of `read`, `cut`, `early` and `none`. A turn `cut` needs a turn behind it that is
    delegated (the delegation goes over to it) and is not `early`; a turn `none` ends the record: the head has
    failed, or the user's turns from there on are glued into one of more than `script.CAP` frames if they last
    so long. A turn `early` has `early`, the frames from its SE to the user's last loud frame (2 to 4).
    """
    steps, names = [], sorted(shares)
    count = min(len(kinds), int(rng.integers(1, most + 1)))
    for k in range(count):
        after = steps and steps[-1]["kind"] == "cut"
        kind = names[int(rng.choice(len(names), p=[shares[name] for name in names]))]
        if kinds[k] == "short" and not after:
            kind = "self"
        elif kind == "cut" and (k + 1 == count or kinds[k + 1] == "short") or (after and kind != "none"):
            kind = "read"
        steps.append({"kind": kind, "glue": 1} | ({"early": int(rng.integers(2, 5))} if kind == "early" else {}))
        if kind == "none":
            long = sum(frames[k:]) + 4 * (len(frames) - k - 1) > script.CAP + script.END
            steps[-1]["glue"] = len(frames) - k if long else 1
            break
    return steps
