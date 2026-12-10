"""Records from real two-track conversations (task M7-A9; docs/spec/03-data-pipeline.md, "Real conversations").

A conversation has one track and the speech segments of each speaker. Where only two speakers talk, one of them
is the agent and the other the user; the agent's turns become turns of the stream (backchannels are turns of one or
two tokens), the user's track is the user's channel. These records teach timing: the word loss of a long agent
turn is weighted down (`weight`), and the recordings never train the voice model (`saplex.datagen.rights`).

Everything here is a pure function of seconds, samples and token times; the models run in `saplex.cloud.basis`.
Speakers are small integers of the conversation, never a name of the dataset.
"""

import bisect
import hashlib
import math

import numpy as np

from saplex.datagen.barge_in import cut
from saplex.datagen.streams import FRAME, LEAD, Rejection, classes
from saplex.datagen.timeline import RATE, SAMPLES
from saplex.stream import IGNORE

RIGHTS = "basis-conversations-1500-ja"  # the row of configs/rights.jsonl
HELD = 6  # folders held out for the evaluation (`index`)
MERGE = 0.6  # s: segments of one speaker closer than this are one turn
GUARD = 0.3  # s kept clear around the turn of a third speaker
BACK_S = 1.2  # s: a turn up to this long is a backchannel candidate and never cuts the other's turn
OVERLAP_MAX = 1.5  # s of two long turns at once: a stretch does not contain more (it is cut there)
IDLE = 3.0  # s without speech of either: a stretch is cut there
MARGIN = 1.0  # s of silence before the first and behind the last turn of a stretch
MIN_S, MAX_S = 10.0, 60.0  # of a stretch
PAD = 0.2  # s of the track that a clip of an agent's turn keeps before its start and behind its end
BACK_TOKENS = 2  # at most this many tokens: a backchannel
SHORT = 8  # tokens: a turn up to this long has weight 1
FLOOR = 0.1  # lowest weight of a long turn
REACT = 3  # frames from the first decision frame after the user's start to the earliest SS of a barge-in
EDGE = 0.5  # s at the start and at the end of an agent's turn in which the user's start is no barge-in
TALK_OVER = 0.8  # s: a long agent turn that starts this long before the end of a long user turn talks over the user
ECHO_S = 0.3  # s: a word that another track has this close in time is the other voice heard on this track
ECHO = 0.05  # share of echoed rows above which two speakers are never agent and user of one record


def rank(items) -> dict:
    """The position of each of `items` after sorting them by sha256: an order that says nothing of the names."""
    return {
        item: k
        for k, item in enumerate(sorted(set(items), key=lambda i: hashlib.sha256(f"basis:{i}".encode()).hexdigest()))
    }


def index(names) -> dict:
    """The conversations of the files `names` (`ja/audio/<folder>/<stem>.spk_<key>.flac`): the files of a folder that
    share a stem are one piece, one timeline with one file per person. Each piece has the opaque number of its rank,
    each person (`key`) one number in every piece, and the pieces of the HELD folders that share a person with the
    fewest other folders (ties by the rank of the folder) are held out. Errors never name a file."""
    pieces = {}
    for name in names:
        folder, file = name.split("/")[2:4]
        stem, mark, key = file.partition(".spk_")
        key = key.removesuffix(".flac")
        if not mark or not key:
            raise ValueError("a file of the dataset has no speaker key")
        tracks = pieces.setdefault((folder, stem), {})
        if key in tracks:
            raise ValueError("a speaker has two files in one piece")
        tracks[key] = name
    speaker, number = rank(k for tracks in pieces.values() for k in tracks), rank(f"{f}/{s}" for f, s in pieces)
    persons = {}
    for (folder, _), tracks in pieces.items():
        persons.setdefault(folder, set()).update(tracks)
    shared = {f: sum(bool(keys & persons[g]) for g in persons if g != f) for f, keys in persons.items()}
    place = rank(persons)
    held = set(sorted(persons, key=lambda f: (shared[f], place[f]))[:HELD])
    found = {
        number[f"{folder}/{stem}"]: {
            "folder": folder,
            "held": folder in held,
            "tracks": {str(speaker[k]): name for k, name in sorted(tracks.items(), key=lambda kv: speaker[kv[0]])},
        }
        for (folder, stem), tracks in pieces.items()
    }
    return {"conversations": {str(n): found[n] for n in sorted(found)}}


def held_speakers(found) -> list[int]:
    """The speaker numbers of the held-out conversations of the index `found`: never an agent or a user of training."""
    return sorted({int(who) for one in found["conversations"].values() if one["held"] for who in one["tracks"]})


def refuse(entry):
    """Raise ValueError if the conversation `entry` of the index is held out: the training builder calls it for every
    conversation."""
    if entry["held"]:
        raise ValueError("the conversation is held out of training")


def letters(text) -> str:
    """The letters and digits of `text`: a word without any is no word for `echo`."""
    return "".join(ch for ch in text if ch.isalnum())


def echo(rows, other) -> list[bool]:
    """For each of `rows`, the transcript rows of one speaker (each a list of `(word, start_s)`), whether at least
    half of its words are a word of `other`, the rows of another speaker, said within ECHO_S s: the other voice heard
    on this speaker's track."""
    theirs = {}
    for words in other:
        for word, start in words:
            theirs.setdefault(letters(word), []).append(start)
    times = {word: sorted(found) for word, found in theirs.items()}
    hits = []
    for words in rows:
        kept = [(letters(word), start) for word, start in words if letters(word)]
        same = 0
        for word, start in kept:
            found = times.get(word, [])
            at = bisect.bisect_left(found, start - ECHO_S)
            same += at < len(found) and found[at] <= start + ECHO_S
        hits.append(bool(kept) and 2 * same >= len(kept))
    return hits


def read(segments, found) -> dict[int, dict]:
    """The turns file of every piece of the index `found` from the rows of `ja/segments.jsonl` (`segments`): by the
    piece's number `{"segments": [[speaker, start_s, end_s], ...], "echo": [[speaker, other, share], ...], "cuts":
    [[start_s, end_s], ...]}`, the speakers as their numbers in the index, the times those of the rows (one clock for
    every track of a piece), `echo` the share of a speaker's rows that are echo of the other (`echo`) for every
    ordered pair of speakers with rows, and `cuts` the times of every row that is echo of some other speaker: no
    stretch holds one (`saplex.cloud.basis`). The text and the dataset's speaker fields are read here and never
    returned. ValueError, naming nothing of the dataset, if a segment is not one piece with all its tracks."""
    by_path = {
        name: (int(number), int(who))
        for number, one in found["conversations"].items()
        for who, name in one["tracks"].items()
    }
    out = {}
    for segment in segments:
        tracks = {key: by_path.get(path) for key, path in segment["tracks"].items()}
        numbers = {one[0] for one in tracks.values() if one}
        if None in tracks.values() or len(numbers) != 1:
            raise ValueError("a segment's tracks are not those of one piece")
        number = numbers.pop()
        if number in out or sorted(segment["tracks"].values()) != sorted(
            found["conversations"][str(number)]["tracks"].values()
        ):
            raise ValueError("a piece is not one segment with all its tracks")
        rows = {}
        for row in segment["transcript"]:
            if row["speaker"] not in tracks:
                raise ValueError("a row's speaker has no track")
            if row["end"] > row["start"]:
                rows.setdefault(tracks[row["speaker"]][1], []).append(row)
        said = {who: [[(w["word"], w["start"]) for w in row["words"]] for row in mine] for who, mine in rows.items()}
        hits = {(a, b): echo(said[a], said[b]) for a in sorted(said) for b in sorted(said) if a != b}
        cuts = {
            (row["start"], row["end"])
            for (a, _), flags in hits.items()
            for row, hit in zip(rows[a], flags, strict=True)
            if hit
        }
        out[number] = {
            "segments": sorted([who, row["start"], row["end"]] for who, mine in rows.items() for row in mine),
            "echo": [[a, b, round(sum(flags) / len(flags), 4)] for (a, b), flags in hits.items()],
            "cuts": [list(cut) for cut in sorted(cuts)],
        }
    if len(out) != len(found["conversations"]):
        raise ValueError("a piece has no segment")
    return out


def echoed(pairs) -> set[frozenset]:
    """The speakers `{a, b}` of the `echo` rows `pairs` of a turns file (`read`) of whom one hears the other on more
    than ECHO of its rows: they are never agent and user of one record."""
    return {frozenset((a, b)) for a, b, share in pairs if share > ECHO}


def weight(tokens) -> float:
    """The weight of the word loss of an agent turn of `tokens` tokens, kept in the event of the turn: 1 up to SHORT
    tokens (backchannels and brief reactions), then SHORT / tokens, and at least FLOOR."""
    return round(max(FLOOR, min(1.0, SHORT / tokens)), 3) if tokens else 1.0


def turns(segments, gap=MERGE) -> list[tuple[float, float]]:
    """The turns `(start_s, end_s)` of one speaker from the `segments` of its speech: those closer than `gap`
    become one."""
    out = []
    for start, end in sorted(segments):
        if out and start - out[-1][1] < gap:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def meets(one, other) -> float:
    """The seconds for which the turns `one` and `other` overlap."""
    return max(0.0, min(one[1], other[1]) - max(one[0], other[0]))


def windows(by_speaker, agent, user, total, cuts=()) -> tuple[list[tuple[int, int]], dict]:
    """The two-party stretches of a conversation of `total` seconds, `(first frame, end frame)`, with the agent
    `agent` and the user `user` (keys of `by_speaker`, the turns of each speaker), and the seconds that were not used by
    reason. A stretch holds turns of the two only: a turn that meets a turn of a third speaker (GUARD around it),
    a long overlap of two long turns, or one of `cuts` (intervals in s) is left out and ends the stretch.
    A stretch also ends at IDLE seconds without speech or when it would pass MAX_S, and has both speakers,
    MARGIN s of room on both sides (as far as nothing forbidden lies there: no frame of it holds a forbidden time) and
    at least MIN_S."""
    mine = sorted([(s, e, who) for who in (agent, user) for s, e in by_speaker[who]])
    forbidden = [
        (s - GUARD, e + GUARD) for who, rows in by_speaker.items() if who not in (agent, user) for s, e in rows
    ]
    forbidden += [tuple(c) for c in cuts]
    for a in by_speaker[agent]:
        for u in by_speaker[user]:
            if min(a[1] - a[0], u[1] - u[0]) > BACK_S and meets(a, u) > OVERLAP_MAX:
                forbidden.append((max(a[0], u[0]), min(a[1], u[1])))
    used = {"three speakers or an overlap": 0.0, "too short or one-sided": 0.0, "used": 0.0}
    bad = [(s, e) for s, e, _ in mine if any(meets((s, e), f) > 0 for f in forbidden)]
    used["three speakers or an overlap"] = sum(e - s for s, e in bad)
    forbidden += bad
    good = [row for row in mine if (row[0], row[1]) not in bad]
    runs, run = [], []
    for row in good:
        gap = (max((r[1] for r in run), default=0), row[0])
        if run and (
            any(meets(gap, f) > 0 for f in forbidden)
            or row[0] - gap[0] > IDLE
            or row[1] - run[0][0] + 2 * MARGIN > MAX_S
        ):
            runs.append(run)
            run = []
        run.append(row)
    runs += [run] * bool(run)
    out = []
    for run in runs:  # whole frames: out at the MARGIN, in at a forbidden time (1e-6: 73.04 / 0.08 > 913)
        first, last = run[0][0], max(r[1] for r in run)
        begin = max(
            [0, math.floor((first - MARGIN) / FRAME)]
            + [math.ceil(f[1] / FRAME - 1e-6) for f in forbidden if f[1] <= first]
        )
        stop = min(
            [int(total / FRAME), math.ceil((last + MARGIN) / FRAME)]
            + [math.floor(f[0] / FRAME + 1e-6) for f in forbidden if f[0] >= last]
        )
        if {who for *_, who in run} == {agent, user} and (stop - begin) * FRAME >= MIN_S:
            out.append((begin, stop))
            used["used"] += (stop - begin) * FRAME
        else:
            used["too short or one-sided"] += sum(e - s for s, e, _ in run)
    return out, {name: round(seconds, 1) for name, seconds in used.items()}


def clip_range(turn) -> tuple[int, int]:
    """The samples (24 kHz) of the clip of an agent's turn `(start_s, end_s)` of a track: PAD s around it, and a
    start on a frame, so that the clip lies on frames of the stretch."""
    first = max(0, math.floor((turn[0] - PAD) / FRAME)) * SAMPLES
    return first, max(first + SAMPLES, math.ceil((turn[1] + PAD) * RATE))


def lay(frames, user, spoken, user_turns, spec) -> dict:
    """The agent's side of one stretch of `frames` frames. `user` is the user's channel (float32, frames x SAMPLES
    samples). `spoken` are the agent's turns in order, each `{frame, pcm, stream, onsets, end}`: the frame of
    the stretch at which its clip starts (a frame of `pcm`; below 0 when its PAD starts before the stretch, whose
    samples there are left out), the clip, what `build_stream` returned, the seconds of its tokens in the clip and the
    second at which its speech ends. `user_turns` are `(start_s, end_s)` in the stretch.

    Returns `user`, `agent`, `label`, `fed`, `cls`, `events` (as `DialogueMeta.events`: the word-loss `weight` is in
    the event of every agent turn), `heard` (`DialogueMeta.heard_tokens`) and `dropped`, the turns that did not
    fit: one that begins before the previous one has ended (two frames of room), or too early. The channels and
    streams end one frame behind the last user turn when no agent event reaches past it (`kept`).

    A long turn of the user that starts in the middle of a long turn of the agent cuts it: the agent yields at the
    next group of its tokens that sounds at least 2 + REACT frames after the user's start and at most OVERLAP_MAX
    s (`saplex.datagen.barge_in.cut`, as in the synthetic records), and its clip ends there.
    A short turn of the user over the agent's speech is an aizuchi and changes nothing."""
    agent = np.zeros(frames * SAMPLES, np.float32)
    label, fed, cls = [spec.pad] * frames, [spec.pad] * frames, [1] * frames
    label[0], fed[0], cls[0] = IGNORE, spec.ss, 0
    events, heard, dropped, floor = [], {}, [], 1
    for turn in spoken:
        label_s, fed_s, stream_cls, stats = turn["stream"]
        se, clip = turn["frame"] - stats["clip"], turn["frame"] * SAMPLES
        rows = [(se + k, y, x) for k, (y, x) in enumerate(zip(label_s, fed_s, strict=True))]
        if se < floor or rows[-1][0] >= frames:
            dropped.append(turn["frame"])
            continue
        first, last, onsets = turn["onsets"][0], turn["end"], turn["onsets"]
        pieces = [k for k, kind in enumerate(stream_cls) if kind == 2]
        starts = [k for k in stats["starts"] if k and label_s[pieces[k] - 2] != spec.se]  # no group behind an SS .. SE
        over = None
        for start, end in user_turns:
            rel = start - clip / RATE
            if first + EDGE < rel < last - EDGE and end - start > BACK_S and last - first > BACK_S:
                at = next((k for k in starts if rel + (2 + REACT) * FRAME <= onsets[k] <= rel + OVERLAP_MAX), None)
                if at is not None:
                    over = (int(start / FRAME), round((clip + round(onsets[at] * RATE)) / SAMPLES) - LEAD)
                    break
        made = over and cut(rows, turn["pcm"], clip, onsets, last, spec, over)
        if not made or isinstance(made, Rejection):
            made, over = cut(rows, turn["pcm"], clip, onsets, last, spec), None
        if isinstance(made, Rejection):
            dropped.append(turn["frame"])
            continue
        placed, pcm, counts = made
        lo = max(0, -clip)  # a clip that starts before the stretch loses that part of its PAD
        part = pcm[lo : len(agent) - clip]
        agent[clip + lo : clip + lo + len(part)] += part
        for row, kind in zip(placed, classes([y for _, y, _ in placed], spec), strict=True):
            label[row[0]], fed[row[0]], cls[row[0]] = *row[1:], kind
        back = counts[0] <= BACK_TOKENS and over is None and (last - first) <= BACK_S
        event = {"se_f": se, "ss_f": placed[-1][0], "weight": weight(counts[0])}
        if back:
            events.append({"type": "agent_backchannel", "item": "real"} | event)
        else:
            events.append({"type": "agent_turn", "first_tok_f": se + 2, "yielded": over is not None} | event)
            events[-1] |= {"tokens": counts[0], "late": sum(o > 1 for o in stats["offset"][: counts[0]])}
        if over is not None:
            events[-1]["counts"] = counts
            events.append({"type": "barge_in", "user_f": over[0], "cut_f": placed[-1][0]})
        floor = placed[-1][0] + 2
    for start, end in user_turns:
        short = end - start <= BACK_S
        under = short and any(e["se_f"] <= start / FRAME <= e["ss_f"] for e in events if e["type"] == "agent_turn")
        span = {"start_f": int(start / FRAME), "end_f": min(frames, math.ceil(end / FRAME))}
        events.append(
            {"type": "user_aizuchi", "item": "real"} | span
            if under
            else {"type": "user_turn", "kind": "short" if short else "statement", "pause": []} | span
        )
    events.sort(key=lambda e: e.get("se_f", e.get("start_f", e.get("user_f"))))
    for at, event in enumerate(events):
        if "counts" in event:
            heard[str(at)] = event.pop("counts")
    keep = kept(frames, (), events)
    streams = {"label": label[:keep], "fed": fed[:keep], "cls": cls[:keep]}
    return (
        {"user": user[: keep * SAMPLES], "agent": agent[: keep * SAMPLES], "events": events}
        | streams
        | {
            "heard": heard,
            "dropped": dropped,
        }
    )


def kept(frames, behind, events=()) -> int:
    """Where a record of a stretch of `frames` frames ends, the one rule for it: before the earliest SE of an agent
    turn behind the stretch whose clip starts at one of the frames `behind` (LEAD + 2 frames before; decision 0142),
    whose frame would be PAD in the record; and, given the `events` that `lay` laid, one frame behind the end of the
    last user turn when no agent event reaches past it, as nothing after it shows what the agent did then (its
    answer, if it came, lies behind the stretch). `convert` takes the first before `lay`, `lay` the second."""
    stop = min([frames, *(first - LEAD - 2 for first in behind)])
    last = max((e["end_f"] for e in events if e["type"] in ("user_turn", "user_aizuchi")), default=stop)
    return min(stop, last + 1) if all(e["ss_f"] <= last for e in events if "ss_f" in e) else stop
