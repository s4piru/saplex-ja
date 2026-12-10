"""The two channels and the agent stream of one dialogue (docs/spec/03-data-pipeline.md, "Timeline rules").

`compose` lays the clips of the turns on a timeline at 24 kHz, the user's on one channel and the agent's on the
other, and the stream of every agent turn (`saplex.datagen.streams.build_stream`) on the frames. A turn of the
agent is moved as a whole: its SE goes `se_offset` frames behind the end of the user's speech (or, in a share
`late_share` of the turns, `late` frames), and its clip starts where its stream says. In the dialogue of stage 3
nobody speaks while the other one does. A turn of the agent with
`heard` is a barge-in of stage 4a: the user's next utterance starts while the agent speaks, and the agent yields
(`saplex.datagen.barge_in`). With a bank of backchannels (stage 4b) the agent says some in a monologue of the user,
and the user some over an answer (`saplex.datagen.backchannel`).
"""

import math
from dataclasses import dataclass

import numpy as np

from saplex.datagen import backchannel, barge_in
from saplex.datagen.streams import Rejection, classes
from saplex.stream import IGNORE

RATE = 24000  # Hz
SAMPLES = 1920  # of one frame
TRAILING = {"trailing"}  # the kinds of a user utterance whose end is not clear; SE waits longer behind them
HUM = (50.0, 60.0, 100.0, 120.0)  # Hz of the mains hum in three of ten room tones
ROOM = 0.2  # s of a clip outside its speech at least, to fill a thinking pause with (`room`)
AWAY = 0.16  # s of a clip kept away from its speech by `room`: two steps of the aligner's grid (quality.MARGIN)


@dataclass
class Turn:
    role: str  # "user" | "agent"
    kind: str  # of the utterance (`Utterance.kind`)
    pcm: np.ndarray  # the clip, mono at 24 kHz
    speech: tuple[float, float]  # s in the clip: the start of the first word and the end of the last
    stream: tuple | None = None  # agent: what `build_stream` returned for the clip
    cut: list | None = None  # user: the silences (s in the clip) that a thinking pause may lengthen, longest first
    natural: tuple[float, float] | None = None  # user: a pause of the recording itself (s in the clip), as it is
    onsets: list | None = None  # agent: the seconds of its tokens in the clip
    heard: int | None = None  # agent: the tokens that the user hears before the next utterance barges in
    ends: list | None = None  # user: the seconds in the clip at which the clauses of a monologue end, but the last
    row: str = ""  # the id of its utterance in the script
    chosen: int | None = None  # user: the place of `cut` behind which its writer put a "…" (asked for a pause)
    loud: tuple = ()  # user: the places of `cut` where `room` would loop the clip's own sound (`records.quiet_fill`)
    fits: bool = False  # agent: what its script says behind it fits the dialogue as heard at any drawn cut


@dataclass
class Timeline:
    user: np.ndarray  # float32, `frames` x SAMPLES samples
    agent: np.ndarray
    label: list[int]
    fed: list[int]
    cls: list[int]
    events: list[dict]  # as `DialogueMeta.events`
    noise_dbfs: float
    heard: dict  # as `DialogueMeta.heard_tokens`

    @property
    def frames(self) -> int:
        return len(self.label)


def room_tone(samples, rng, low, high) -> tuple[np.ndarray, float]:
    """`samples` samples of a room tone and its level in dBFS, drawn between `low` and `high`: noise with a
    spectrum of 1/f^beta (beta from 0, white, to 2.5), in three of ten cases with a mains hum."""
    level, beta = rng.uniform(low, high), rng.uniform(0.0, 2.5)
    length = min(samples, 4 * RATE)  # a texture of four seconds, repeated
    spectrum = np.fft.rfft(rng.standard_normal(length))
    freqs = np.fft.rfftfreq(length, 1.0 / RATE)
    freqs[0] = freqs[1]
    tone = np.resize(np.fft.irfft(spectrum / freqs ** (beta / 2.0), length), samples)
    tone /= np.sqrt(np.mean(tone**2))
    if rng.random() < 0.3:
        tone += rng.uniform(0.15, 0.6) * np.sin(2 * np.pi * rng.choice(HUM) * np.arange(samples) / RATE)
        tone /= np.sqrt(np.mean(tone**2))
    return (tone * 10.0 ** (level / 20.0)).astype(np.float32), float(level)


def played(pcm, speech, silence) -> tuple[np.ndarray, tuple[int, int] | None]:
    """The room of the clip `pcm` that `room` plays into a pause in its `silence` (first and last sample): what
    it holds before and behind its speech (`speech`, the first and the last sample by the aligner), AWAY s from
    it, or with less than ROOM s of that the middle half of `silence`, whose first and last sample follow (else
    None)."""
    away = round(AWAY * RATE)
    quiet = np.concatenate([pcm[: max(0, speech[0] - away)], pcm[speech[1] + away :]])
    if len(quiet) >= ROOM * RATE:
        return quiet, None
    first, last = silence
    place = (3 * first + last) // 4, (first + 3 * last) // 4
    return pcm[place[0] : place[1]], place


def room(pcm, speech, silence, samples) -> np.ndarray:
    """`samples` samples of the room of the clip `pcm` (`played`), played forth and back as often as needed (no
    jump where it turns)."""
    quiet = played(pcm, speech, silence)[0]
    return np.resize(np.concatenate([quiet, quiet[::-1]]), samples)


def opens(after, pair, stops, rules, rng) -> tuple:
    """What the user says first where it speaks over an answer in a place drawn in the audio, `(item, clip)` or
    None, and the seconds from its sound to the words that the agent yields to (`lead` of `barge_in.place`): the
    opening of `pair`, with the next turn `after` behind it; else in `barge_in.stop` of the cases a stop phrase of
    `stops`, from whose start the overlap counts; else nothing."""
    if pair is not None:
        item, clip = pair[1:]
        return (item, clip), (len(clip) - backchannel.sound(clip)[0]) / RATE + after.speech[0]
    if stops and rng.random() < rules["stop"]:
        return tuple(stops[rng.integers(len(stops))]), 0.0
    return None, 0.0


def se_offset(kind, rng, cfg) -> int:
    """The frames from the end of a user's utterance of the kind `kind` to the SE of the answer: drawn with the
    numpy Generator `rng` from `se_offset` of the table `cfg` (`configs/data/timeline.toml`), its row `trailing`
    behind an utterance whose end is not clear (TRAILING), else `clear`; in `late_share` of the turns a late start
    from `late` in its place (none: no draw for it). The head data draws its SE by this too."""
    low, middle, high = cfg["se_offset"]["trailing" if kind in TRAILING else "clear"]
    share = cfg["se_offset"]["late_share"]
    late = share > 0 and rng.random() < share
    return round(rng.uniform(*cfg["se_offset"]["late"]) if late else rng.triangular(low, middle, high))


def compose(dialogue, rng, cfg, spec, tone="stage3b", bank=None, barge=False, pair=None) -> Timeline:
    """The timeline of `dialogue`, turns of the user and of the agent in turn, the user first.

    `rng` is a numpy Generator and `cfg` the table of `configs/data/timeline.toml`. The room tone, of the level
    `tone` of the table, lies on the user's channel. A user turn with `cut` (its silences where a pause may go, the
    longest first) holds a thinking pause with the probability `thinking_pause.prob`: a silence of `cut` is made
    `thinking_pause.dur_s` long in all, in its middle, with the room of the clip (`room`), never digital silence. It
    is the longest; with `thinking_pause.drawn` it is drawn among them, and a turn whose writer chose one of them
    (`chosen`) always pauses, there; but not in a place of `loud`, whose numbers are drawn all the same. A user
    turn with `natural` (a recorded one, without `cut` or `ends`) holds that pause as it is, cut to its speech and,
    behind an answer it speaks over, to the frames from two behind its SS on (the agent silent again), and draws no
    number for it. The events are `user_turn` (`start_f`, `end_f`, `kind`,
    `pause`: the frames [first, last) of a thinking or a natural pause) and `agent_turn` (`se_f`, `first_tok_f`,
    `ss_f`, `yielded`, `tokens`, and `late`: its tokens fed more than one frame behind their sound). The user speaks
    over an agent turn with `heard`, `barge_in.overlap_s` of `cfg` before the agent yields (`barge_in.place`): the
    event `barge_in` behind the turn has `user_f` and `cut_f`. Where that cannot be done the turn is said to its end
    and the dialogue ends with it: what follows was written for the turn as heard.

    With `barge` (stage 4a, a dialogue whose text planned no barge-in) the user also speaks over answers that the
    text left alone, drawn in the audio: `barge_in.prob` of the answers with an utterance behind them, only on
    an answer that `fits` and never before a `short` one (the others have a higher chance for it), starting
    when `barge_in.start` of the answer's tokens have sounded (`start` of the `barge_in` event); one that cannot
    be placed, or whose cut leaves fewer than LEFT tokens unsaid, is said whole and the dialogue goes on.
    `barge_in.stop` of them open with a stop phrase of the user's bank (`stop`), from whose start the overlap
    counts, and the next turn follows right behind it. `pair` = (half, item, clip) makes the first drawn one
    that can be placed half of a minimal pair with the opening `clip` (`item`) of the user's bank, in the same
    place: "yield" lays the opening where the user starts and the next turn right behind it, and the agent
    yields `overlap` after the next turn starts; "keep" lays the opening alone, as a `user_aizuchi`, and the
    answer goes on. Both halves draw the room tone from a generator of its own, so that they are the same up to
    that place. The `barge_in` and `user_turn` events of an opening have `opening`, those of a pair `pair`;
    the `barge_in` event has `words_f`, the frame in which the words of the next turn start.
    A turn that speaks over an answer has no thinking pause.

    `bank` has the clips of the backchannels: under `a` `(item, token ids, clip)` of the agent, under `u`
    `(item, clip)` of the user's voice (under `stop` its stop phrases). A user turn with `ends` is a monologue: a
    silence follows each of its clauses (`clauses` of the event: the frames in which they end), and the agent
    says backchannels behind some (`backchannel.lay`; events `agent_backchannel` with `se_f`, `ss_f`, `item`).
    The user says one over an answer that nobody speaks over (`backchannel.over`; event `user_aizuchi` with
    `start_f`, `end_f`, `item`).
    """
    bank = bank or {"a": [], "u": []}
    own = np.random.default_rng(rng.integers(2**63)) if pair else rng  # the room tone of both halves of a pair
    pausing, rules, drawing = cfg["thinking_pause"], cfg["barge_in"], cfg["thinking_pause"].get("drawn", False)
    behind = [k for k, turn in enumerate(dialogue[:-1]) if turn.role == "agent"]  # answers with a turn behind
    able = {k for k in behind if dialogue[k + 1].kind != "short" and dialogue[k].fits}
    chance = min(1.0, rules.get("prob", 0.0) * len(behind) / len(able)) if barge and able else 0.0
    clips, rows, events, heard_tokens, floor = {"user": [], "agent": []}, [], [], {}, 0
    opened, spoken = None, False  # the opening of the next user turn: its first sample and its marks; drawn over
    at = round(rng.uniform(*cfg["lead_in_s"]) * RATE)  # the sample at which the user speaks next
    for number, turn in enumerate(dialogue):
        start, end = (round(second * RATE) for second in turn.speech)
        if turn.role == "user":
            at, pcm, pause = max(0, at - start), turn.pcm, []  # from here on: the sample at which the clip starts
            chosen = drawing and turn.chosen is not None
            if turn.cut and not spoken and (rng.random() < pausing["prob"] or chosen):
                k = turn.chosen if chosen else rng.integers(len(turn.cut)) if drawing and len(turn.cut) > 1 else 0
                first, last = (round(second * RATE) for second in turn.cut[k])
                gap = max(0, round(rng.uniform(*pausing["dur_s"]) * RATE) - (last - first))
                if k not in turn.loud:  # else no pause, but the same numbers drawn
                    middle, filled = (first + last) // 2, room(pcm, (start, end), (first, last), gap)
                    pcm = np.concatenate([pcm[:middle], filled, pcm[middle:]])
                    pause, end = [[(at + first) // SAMPLES, (at + last + gap) // SAMPLES]], end + gap
            if turn.natural is not None:
                first, last = (min(max(round(second * RATE), start), end) for second in turn.natural)
                first = max(first, floor * SAMPLES - at)  # not while an answer that the turn speaks over sounds
                pause += [[(at + first) // SAMPLES, (at + last) // SAMPLES]] if first < last else []
            marks = []
            if turn.ends:
                pcm, marks = backchannel.spread(pcm, turn.ends, rng, cfg["backchannel"]["gap_s"])
                end += len(pcm) - len(turn.pcm)
            clips["user"].append((at, pcm))
            heard = (at + end) // SAMPLES  # the frame in which the user's speech ends
            begins = (at + start) // SAMPLES if opened is None else opened[0] // SAMPLES
            events.append({"type": "user_turn", "start_f": begins, "end_f": heard} | {"kind": turn.kind})
            events[-1]["pause"] = pause
            if opened is not None:
                events[-1] |= opened[1]
            opened, spoken = None, False
            if turn.ends:
                events[-1]["clauses"] = [(at + mark) // SAMPLES for mark in marks]
            said, backs = [at + mark for mark in marks], cfg["backchannel"]
            for placed, clip, back, item in backchannel.lay(said, bank["a"], rng, backs, spec, floor, heard):
                rows += placed
                clips["agent"].append((clip, back))
                events.append({"type": "agent_backchannel", "se_f": placed[0][0], "ss_f": placed[-1][0], "item": item})
                floor = placed[-1][0] + 2
            se = max(floor, heard + se_offset(turn.kind, rng, cfg))
        else:
            label, fed, cls, stats = turn.stream
            placed = [(se + k, y, x) for k, (y, x) in enumerate(zip(label, fed, strict=True))]
            clip, over, made, opening, half = (se + stats["clip"]) * SAMPLES, None, None, None, None
            drawn = number in able and chance > 0 and turn.heard is None and rng.random() < chance
            if (turn.heard is not None and number + 1 < len(dialogue)) or drawn:
                overlap = rng.uniform(*rules["overlap_s"])
                pieces = [k for k, kind in enumerate(cls) if kind == 2]
                # A group behind an SS ... SE silence is no place to yield: the agent would resume and say nothing.
                starts = [start for start in stats["starts"] if label[pieces[start] - 2] != spec.se]
                if drawn:
                    opening, lead = opens(dialogue[number + 1], pair, bank.get("stop", []), rules, rng)
                    over = barge_in.place(turn.onsets, starts, None, clip, overlap, rng, rules["start"], lead)
                else:
                    over = barge_in.place(turn.onsets, starts, turn.heard, clip, overlap)
                if over is not None:
                    made = barge_in.cut(placed, turn.pcm, clip, turn.onsets, turn.speech[1], spec, over[1])
                    # A drawn one keeps LEFT tokens unsaid: its SS, two frames behind the user's start at the
                    # earliest, may come behind the place and feed one more.
                    if isinstance(made, Rejection) or (drawn and len(turn.onsets) - made[2][0] < barge_in.LEFT):
                        made = None
                if drawn and made is not None:
                    half, pair = pair and pair[0], None  # the first one drawn that can be placed is the pair's
            kept = over if half == "keep" else None  # the place where the other half of the pair barges in
            if made is None or kept is not None:
                made, over = barge_in.cut(placed, turn.pcm, clip, turn.onsets, turn.speech[1], spec), None
            placed, pcm, counts = made
            rows += [(*row, kind) for row, kind in zip(placed, classes([y for _, y, _ in placed], spec), strict=True)]
            clips["agent"].append((clip, pcm))
            events.append({"type": "agent_turn", "se_f": se, "first_tok_f": se + 2, "ss_f": placed[-1][0]})
            events[-1] |= {"yielded": over is not None, "tokens": counts[0]}
            events[-1]["late"] = sum(offset > 1 for offset in stats["offset"][: counts[0]])  # over a frame late
            if turn.heard is not None and over is None:
                break
            if kept is not None:  # the opening alone, and the answer goes on
                laid = kept[0] - backchannel.sound(opening[1])[0]
                clips["user"].append((laid, opening[1]))
                events.append({"type": "user_aizuchi", "start_f": laid // SAMPLES})
                events[-1] |= {"end_f": (laid + len(opening[1])) // SAMPLES, "item": opening[0], "pair": True}
            aside = (
                turn.heard is None
                and over is None
                and kept is None
                and backchannel.over(turn.onsets, stats["starts"], turn.speech, bank["u"], rng, cfg["backchannel"])
            )
            if aside:
                begins, stop = clip + round(aside[0] * RATE), clip + round(aside[0] * RATE) + len(aside[1])
                clips["user"].append((begins, aside[1]))
                events.append({"type": "user_aizuchi", "start_f": begins // SAMPLES, "end_f": stop // SAMPLES})
                events[-1]["item"] = aside[2]
            if over is None:
                gaps = cfg["user_gap_s"]
                gap = rng.uniform(*gaps["long" if rng.random() < gaps["long_prob"] else "usual"])
                at = max(clip + end, (se + len(label)) * SAMPLES) + round(gap * RATE)
            else:
                heard_tokens[str(len(events) - 1)] = counts
                events.append({"type": "barge_in", "user_f": over[1][0], "cut_f": placed[-1][0]})
                at, floor, spoken = over[0], placed[-1][0] + 2, drawn  # a planned one has no `cut` (records.turns)
                if drawn:  # the share of the answer's tokens that sounded when the user started
                    events[-1]["start"] = round(
                        sum(o * RATE < over[0] - clip for o in turn.onsets) / len(turn.onsets), 3
                    )
                if opening is not None:  # the opening, and the next turn right behind it
                    laid = over[0] - backchannel.sound(opening[1])[0]
                    clips["user"].append((laid, opening[1]))
                    at = laid + len(opening[1]) + round(dialogue[number + 1].speech[0] * RATE)
                    marks = {"opening": opening[0]} | ({"pair": True} if half else {})
                    events[-1] |= marks | {"words_f": at // SAMPLES}
                    opened = (over[0], marks)
    ends = [start + len(pcm) for channel in clips.values() for start, pcm in channel]
    frames = math.ceil((max(ends) + cfg["tail_s"] * RATE) / SAMPLES)
    user, agent = (np.zeros(frames * SAMPLES, np.float32) for _ in range(2))
    for channel, placed in ((user, clips["user"]), (agent, clips["agent"])):
        for start, pcm in placed:
            channel[start : start + len(pcm)] += pcm
    tone, level = room_tone(len(user), own, *cfg["room_tone_dbfs"][tone])
    label, fed, cls = [spec.pad] * frames, [spec.pad] * frames, [1] * frames
    label[0], fed[0], cls[0] = IGNORE, spec.ss, 0
    for frame, y, x, c in rows:
        label[frame], fed[frame], cls[frame] = y, x, c
    return Timeline(user + tone, agent, label, fed, cls, events, level, heard_tokens)
