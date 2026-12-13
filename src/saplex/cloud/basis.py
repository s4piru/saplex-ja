"""The records of real conversations (task M7-A9; docs/spec/03-data-pipeline.md, "Real conversations").

The work of one conversation goes in steps that run in different images (the thinker and the aligner need other
versions of transformers), and each leaves its result on the private data volume:

1. `asked`: the agent turns of the two-party stretches of every ordered pair (agent, user) of the speakers, and
   their clips (`saplex.datagen.basis.clip_range` of the track);
2. the thinker hears each clip (`saplex.cloud.japanese.transcribe`): its ids are the agent's text, tokenized by the
   thinker's tokenizer;
3. `place`: the aligner times the text; `token_onsets` and `build_stream` make the turn of the stream, or give the
   reason why not (`unended`, `silent`, `characters`, `coverage`, `alignment`);
4. `convert`: the stretches again, now without the turns that were lost, laid out (`saplex.datagen.basis.lay`),
   encoded and checked by the grammar checker.

A long turn that cannot be placed ends the stretch around it, and so does a short one that answers a long turn of
the user (`answers`); another short one (a backchannel) is dropped alone. A row that is echo of another speaker ends
the stretch too (`saplex.datagen.basis.read`, `cuts`). A record in which a long turn would not sound in full is
refused, and a record starts behind the SS of an agent turn over its start and ends before the SE of an agent turn
behind it (`bounds`). Speakers get labels that say nothing about the dataset.
"""

from collections import Counter

import numpy as np

from saplex.align.mapping import char_spans, token_onsets
from saplex.datagen import basis
from saplex.datagen.quality import check_record, dbfs
from saplex.datagen.readings import reading
from saplex.datagen.schema import DialogueMeta, Utterance
from saplex.datagen.streams import FRAME, LEAD, Rejection, build_stream
from saplex.datagen.timeline import RATE, SAMPLES
from saplex.text import charset

SPEECH = 30.0  # s of speech that a speaker needs to be taken as an agent or a user
STAGE = ("4a",)  # the stage whose data these records are (plan v2, A9)
COVER = 1.0  # s of a turn's clip, before its first or behind its last timed word, beyond which it is not placed
QUIET = -50.0  # dBFS: a clip whose loudest 10 ms is below this holds no sound (decision 0146)
ANSWER = 2.0  # s after the end of a user turn in which a held agent turn that starts answers it (decision 0147)


def label(speaker) -> str:
    """The label of the speaker number `speaker` (the same in every conversation): nothing of the dataset."""
    return f"bs-{speaker:02d}"


def seconds(tracks) -> float:
    """The length in s of the shortest of `tracks`; ValueError if they differ by more than a frame: then they are
    not one timeline."""
    lengths = [len(track) for track in tracks.values()]
    if max(lengths) - min(lengths) > SAMPLES:
        raise ValueError("the tracks of a conversation differ in length")
    return min(lengths) / RATE


def speakers(by_speaker, banned) -> list[int]:
    """The speakers with at least SPEECH seconds of turns that are not in `banned` (held out), in the order of their
    keys. A banned speaker stays in `by_speaker`: its turns still end a stretch as those of a third speaker."""
    return [
        who for who, rows in sorted(by_speaker.items()) if who not in banned and sum(e - s for s, e in rows) >= SPEECH
    ]


def pairs(by_speaker, banned, apart) -> list[tuple[int, int]]:
    """The ordered pairs (agent, user) of `speakers`, without the two speakers of a pair of `apart`
    (`saplex.datagen.basis.echoed`: one track holds the other voice)."""
    found = speakers(by_speaker, banned)
    return [(a, u) for a in found for u in found if a != u and frozenset((a, u)) not in apart]


def asked(by_speaker, total, banned, apart, cuts) -> list[tuple[int, tuple[float, float]]]:
    """`(speaker, turn)` of every agent turn inside a stretch of some ordered pair, the times `cuts` (echo rows,
    `saplex.datagen.basis.read`) left out: the clips of steps 2 and 3."""
    found = set()
    for agent, user in pairs(by_speaker, banned, apart):
        for f0, f1 in basis.windows(by_speaker, agent, user, total, cuts=cuts)[0]:
            found |= {(agent, turn) for turn in by_speaker[agent] if f0 * FRAME <= turn[0] and turn[1] <= f1 * FRAME}
    return sorted(found)


def place(spell, words, tok_ids, clips, turns, spec, tokens) -> list[dict | str]:
    """For each of `clips` (24 kHz, `saplex.datagen.basis.clip_range` of the agent's turn of `turns`, `(start_s,
    end_s)` on the track) and the ids `tok_ids` that the thinker wrote for it (None: the transcript did not end,
    `unended`): `{ids, display, onsets, built, end}` of the agent's turn, or why it cannot be placed. `spell(ids)` is
    the text of ids, `words(clips, texts)` the `(word, start_s, end_s)` of the aligner for each clip and its text,
    `tokens` the bytes of the thinker's tokens by id. A clip whose timed words leave more than COVER s of its turn
    before the first or behind the last is `coverage`: the transcript misses speech, which would sound with no
    tokens. One whose words the aligner timed past its end (by more than half a frame, the slack of
    `saplex.datagen.barge_in.cut`) is `alignment`: the clip does not hold them, so `lay` would feed tokens with no
    sound, or drop the turn (more than two such tokens) and leave its time in a record with no tokens. A clip with
    text whose loudest 10 ms (`loudest`) is below QUIET is `alignment` too, and not `silent`: its track lost the
    turn that the person said, and a record must not leave the user's turn before it unanswered (decision 0146); so
    is one whose clip has sound but none under its tokens (`under`)."""
    out, texts = [None] * len(clips), []
    for at, ids in enumerate(tok_ids):
        display = spell(ids) if ids else ""
        if ids is None:
            out[at] = "unended"
        elif not display.strip():
            out[at] = "silent"
        elif "\ufffd" in display or not charset.is_allowed_text(display) or any(i not in tokens for i in ids):
            out[at] = "characters"
        elif loudest(clips[at]) < QUIET:
            out[at] = "alignment"
        else:
            texts.append(at)
    found = words([clips[at] for at in texts], [spell(tok_ids[at]) for at in texts])
    for at, timed in zip(texts, found, strict=True):
        first = basis.clip_range(turns[at])[0] / RATE  # the turn's times in its clip: turn - first
        if not timed or max(timed[0][1] + first - turns[at][0], turns[at][1] - first - timed[-1][2]) > COVER:
            out[at] = "coverage"
            continue
        if max(end for *_, end in timed) * RATE > len(clips[at]) + SAMPLES // 2:
            out[at] = "alignment"
            continue
        ids = tok_ids[at]
        display, read = spell(ids), reading(spell(ids), {})
        timing = token_onsets(display, read, char_spans([spell(ids[: k + 1]) for k in range(len(ids))]), timed)
        made = build_stream(Utterance("agent", display, read, ids, "statement", "bs"), timing, spec, {})
        if isinstance(made, Rejection) or loudest(under(clips[at], made)) < QUIET:
            out[at] = "alignment"
            continue
        out[at] = {"ids": ids, "display": display, "built": made, "onsets": timing.onset_s, "end": timed[-1][2]}
    return out


def loudest(pcm) -> float:
    """The level in dBFS (RMS) of the loudest 10 ms of `pcm` (24 kHz), on a grid from its start; -120 (the floor of
    `dbfs`) when it is shorter than 10 ms, too short to hold a sound."""
    hop = RATE // 100
    windows = np.asarray(pcm[: len(pcm) // hop * hop], np.float64).reshape(-1, hop)
    return dbfs(windows[np.square(windows).mean(axis=1).argmax()]) if len(windows) else -120.0


def under(clip, built) -> np.ndarray:
    """The samples of `clip` where the tokens of its stream `built` (what `build_stream` returned) sound: from its
    SE to its SS, LEAD frames later (the clip starts `stats["clip"]` frames behind the SE)."""
    label, _, _, stats = built
    return clip[max(0, LEAD - stats["clip"]) * SAMPLES : max(0, len(label) + LEAD - stats["clip"]) * SAMPLES]


def unanswerable(user, said, starts) -> str:
    """Why a record gives its agent no audible cause to speak, or "": its user channel `user` (samples from the
    record's first frame) is silent throughout (`loudest` below QUIET), or the first held agent turn that starts
    (`starts`, s from the record's start) after the start of a user turn of `said` (as `lay` takes them) whose part
    of `user` is silent starts at most ANSWER s after that turn's end: the record would teach the agent to answer
    silence (decision 0147)."""
    if loudest(user) < QUIET:
        return "silent user channel"
    for s, e in said:
        later = [a for a in starts if a > s][:1]
        if later and later[0] <= e + ANSWER and loudest(user[round(s * RATE) : round(e * RATE)]) < QUIET:
            return "an answer to a silent user turn"
    return ""


def answers(turn, user_turns, agent_turns) -> bool:
    """Whether the agent's `turn` answers a long turn of the user: the user's last long turn (over `BACK_S`) that
    starts before it (of `user_turns`, in order) ends at most `TALK_OVER` after the turn's start, and none of the
    agent's `agent_turns` starts between that end and the turn (short user turns between change nothing)."""
    last = [u for u in user_turns if u[0] < turn[0] and u[1] - u[0] > basis.BACK_S][-1:]
    return (
        bool(last)
        and turn[0] >= last[0][1] - basis.TALK_OVER
        and not any(last[0][1] <= a[0] < turn[0] for a in agent_turns)
    )


def bounds(f0, f1, turns, heard) -> tuple[int, int]:
    """Where the record of the stretch from frame `f0` to frame `f1` of the tracks starts and ends, the one rule for
    both, given the agent's `turns` and what `place` gave for each (`heard`, by turn). It starts behind the SS of a
    placed turn whose stream crosses its start (its SE before the record's second frame, its SS in the record:
    `lay` cannot lay it, and the SS would be PAD) and that is short or ends before the record's second frame, and
    ends where `saplex.datagen.basis.kept` ends it: before the earliest SE of an agent turn, placed or not, that
    starts in its last frame or behind it or is short and crosses its end, or is short and placed and its stream
    crosses the end; again at the new start and end, until nothing changes (decision 0142). A long turn over either
    edge refuses the record (`convert`)."""
    streams = []  # (SE, SS, turn) of the placed turns, in frames of the tracks
    for t in turns:
        if isinstance(heard.get(t), dict):
            se = basis.clip_range(t)[0] // SAMPLES - heard[t]["built"][3]["clip"]
            streams.append((se, se + len(heard[t]["built"][0]) - 1, t))
    while True:
        start = max(
            [f0]
            + [
                ss + 1
                for se, ss, t in streams
                if se <= f0 <= ss and (t[1] - t[0] <= basis.BACK_S or t[1] - FRAME <= f0 * FRAME)
            ]
        )
        behind = [t for t in turns if t[0] > (f1 - 1) * FRAME or t[1] > f1 * FRAME and t[1] - t[0] <= basis.BACK_S]
        behind += [t for se, ss, t in streams if se < f1 <= ss and t[1] - t[0] <= basis.BACK_S]
        end = start + basis.kept(f1 - start, [basis.clip_range(t)[0] // SAMPLES - start for t in behind])
        if (start, end) == (f0, f1):
            return f0, f1
        f0, f1 = start, end


def convert(
    number, tracks, by_speaker, heard, codes, pack, spec, tokens, gen, banned, apart, cuts, seed=0
) -> tuple[list[dict], dict]:
    """The records of the conversation `number` and what became of its time and its turns. `tracks` maps a speaker
    to its track (float32, 24 kHz, as long as the conversation), `by_speaker` to its turns (`basis.turns`),
    `heard` a `(speaker, turn)` of `asked` to what `place` returned, `codes(user, agent)` gives the Mimi codes of
    two channels, `pack(user, agent)` the bytes of the record's `audio.flac` (the user's audio is always kept),
    `tokens` are as for `place`, and `gen` goes to the meta of every record. The speakers `banned` (held out) are
    never the agent or the user, the pairs `apart` (`pairs`) never the two of one record, and no stretch holds a
    time of `cuts` (as for `asked`). An agent turn that was not placed (or not heard) ends the stretch around it when
    it is long (over `BACK_S`) or, unless `silent`, answers a long user turn (`answers`): its SE would be PAD. A record
    in which a long agent turn would not sound in full, as `lay` dropped it or it crosses the stretch's edge (past the
    first frame, whose label is IGNORE), is refused: it would teach the agent to leave a turn unanswered; so is one in
    which a long agent turn starts more than `TALK_OVER` before the end of a long user turn: it would teach the agent
    to talk over the user; so is one that gives the agent no audible cause to speak (`unanswerable`). Where a record
    starts and ends is `bounds`'s: behind the SS of a placed agent turn whose stream crosses its start, before the
    earliest SE of an agent turn behind it or short over its end, and (`lay`) one frame behind its last user turn when
    no agent event reaches past it; one of fewer than 2 frames is refused.
    `short turns lost in records` counts the agent's short turns inside a kept record that were not placed for
    another reason than `silent` and meet no turn of the user; `turns not heard in stretches` the agent turns that
    `heard` lacks inside the stretches that the turns lost while heard leave."""
    total, stats = seconds(tracks), Counter()
    stats["speakers held out"] = len(banned.intersection(tracks))
    stats["agent turns heard"] = len(heard)
    for one in heard.values():
        stats["turns placed" if isinstance(one, dict) else f"turns lost: {one}"] += 1
    records = []
    for agent, user in pairs(by_speaker, banned, apart):
        lost = [
            t
            for t in by_speaker[agent]
            if not isinstance(heard.get((agent, t)), dict)
            and (
                t[1] - t[0] > basis.BACK_S
                or heard.get((agent, t)) != "silent"
                and answers(t, by_speaker[user], by_speaker[agent])
            )
        ]
        frames, used = basis.windows(by_speaker, agent, user, total, cuts=[*lost, *cuts])
        stats.update({f"seconds: {why}": seconds for why, seconds in used.items()})
        missed = [t for t in by_speaker[agent] if (agent, t) not in heard]
        known = basis.windows(by_speaker, agent, user, total, cuts=[*(t for t in lost if t not in missed), *cuts])[0]
        stats["turns not heard in stretches"] += sum(
            any(f0 * FRAME <= t[0] and t[1] <= f1 * FRAME for f0, f1 in known) for t in missed
        )
        for at, stretch in enumerate(frames):
            f0, f1 = bounds(*stretch, by_speaker[agent], {t: heard.get((agent, t)) for t in by_speaker[agent]})
            if f1 - f0 < 2:  # the trims of `bounds` left no record
                stats["records refused: empty"] += 1
                continue
            spoken, longs, starts, begins, edge = [], set(), [], {}, False
            for turn in by_speaker[agent]:
                one, long = heard.get((agent, turn)), turn[1] - turn[0] > basis.BACK_S
                if isinstance(one, dict) and f0 * FRAME <= turn[0] and turn[1] <= f1 * FRAME:
                    first, last = basis.clip_range(turn)
                    pcm = tracks[agent][first:last]
                    frame = first // SAMPLES - f0
                    spoken.append(
                        {"frame": frame, "pcm": pcm, "stream": one["built"]} | {k: one[k] for k in ("onsets", "end")}
                    )
                    longs |= {frame} if long else set()
                    starts += [turn[0]] * long
                    begins[frame] = turn[0] - f0 * FRAME  # s from the record's start
                else:
                    edge |= long and basis.meets((turn[0], turn[1] - FRAME), (f0 * FRAME, f1 * FRAME)) > 0
            said = [
                (max(s, f0 * FRAME) - f0 * FRAME, min(e, f1 * FRAME) - f0 * FRAME)
                for s, e in by_speaker[user]
                if s < f1 * FRAME and e > f0 * FRAME
            ]
            over = any(  # the agent's turn is longer than TALK_OVER: the user goes on that long under it
                u[0] < start < u[1] - basis.TALK_OVER
                for start in starts
                for u in by_speaker[user]
                if u[1] - u[0] > basis.BACK_S
            )
            lay = basis.lay(f1 - f0, tracks[user][f0 * SAMPLES : f1 * SAMPLES], spoken, said, spec)
            stats["turns dropped: too close"] += len(lay["dropped"])
            dropped = longs.intersection(lay["dropped"])
            if why := "at an edge" if edge else "over the user" if over else "dropped" if dropped else "":
                stats[f"records refused: long turn {why}"] += 1
                continue
            held = sorted(start for frame, start in begins.items() if frame not in lay["dropped"])
            if why := unanswerable(lay["user"], said, held):
                stats[f"records refused: {why}"] += 1
                continue
            user_codes, agent_codes = codes(lay["user"], lay["agent"])
            meta = DialogueMeta(
                id=f"bs-{number:03d}-{agent:02d}-{user:02d}-{at:03d}",
                split="train",
                stage=list(STAGE),
                seed=seed,
                frames=len(lay["label"]),
                persona="persona_ja",
                agent_voice=label(agent),
                user_voice=label(user),
                noise_dbfs=0.0,
                events=lay["events"],
                heard_tokens=lay["heard"],
                gen=gen,
                rights_id=basis.RIGHTS,
            )
            one = {"meta": meta, "user_codes": user_codes, "agent_codes": agent_codes}
            one |= {"audio": pack(lay["user"], lay["agent"])}
            one |= {k: lay[k] for k in ("fed", "label", "cls")}
            if problems := check_record(one, spec, tokens):
                stats["records refused: " + problems[0][:20]] += 1
                continue
            records.append(one)
            stats.update(f"events: {event['type']}" for event in lay["events"])
            end = f0 + len(lay["label"])  # the frame where `kept` ended the record
            stats["seconds in records"] += (end - f0) * FRAME
            stats["short turns lost in records"] += sum(
                not isinstance(heard.get((agent, t)), dict)
                and heard.get((agent, t)) != "silent"
                and not any(basis.meets(t, u) > 0 for u in by_speaker[user])
                for t in by_speaker[agent]
                if t[1] - t[0] <= basis.BACK_S and f0 * FRAME <= t[0] and t[1] <= end * FRAME
            )
    return records, dict(stats)
