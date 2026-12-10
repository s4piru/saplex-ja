"""Real records (task M1-08): dialogues of a text generation run, spoken by the voices of the registry, timed,
composed, encoded with Mimi and packed into a shard.

`plan` gives the dialogues to the synthesis of `saplex.cloud.tts_bakeoff`; `build` reads what its jobs and the
second hearing (`saplex.cloud.onsets`) left and makes the records. A dialogue ends before the first exchange with
a clip that does not pass its gates (`saplex.datagen.quality`) after its tries, or with a reply that the planner
rejects. A script without a user (the coverage sentences of M1-10) gives a record in which nobody speaks before a
sentence, and only loses the sentences that cannot be used. The sentences of a monologue (stage 4b), rows of the
user one after the other, are one turn of the user; a record of stage 4b has backchannels from the bank
(`saplex.datagen.backchannel`) and is composed `variants` times.
"""

import json
import random

import numpy as np

from saplex.align.mapping import token_onsets
from saplex.cloud.japanese import share, table
from saplex.cloud.voice_bank import cell, voice
from saplex.datagen import augment, heldout
from saplex.datagen.encode import encode, tone
from saplex.datagen.manifest import Entry
from saplex.datagen.quality import check_record, check_set, late
from saplex.datagen.schema import DialogueMeta, Utterance
from saplex.datagen.streams import Rejection, build_stream
from saplex.datagen.timeline import RATE, SAMPLES, Turn, compose, played
from saplex.datagen.user_side import boundaries, dotted, loudness
from saplex.datagen.voices import split

RIGHTS = "synthetic-ja-v0"  # the row of configs/rights.jsonl for speech and text that the confirmed models made
SILENT = 0.5  # s of a user's turn in which nobody speaks, before a sentence of a script without a user
ROOM = 0.05  # s of a sentence's clip that a monologue keeps before its first and behind its last word
OPENINGS = ("うん", "はい", "ええ")  # the items of a user's bank that open the yielding half of a minimal pair
MAIN_OVERLAP = [0.8, 1.3]  # s of `barge_in.overlap_s` in the table before M7-C8: records of 4a without `gen.overlap_s`
OFFSET = 10_000_000  # more on the seed of a record for each `draw`: another composition of a dialogue draws afresh


def plan(spoken, registry, count, first=0, each=1) -> tuple[list, list, dict]:
    """The voices and the cells of `count` dialogues of `spoken` (the rows of `voice_bank.lines` for a whole run)
    from the dialogue `first` on, and the dialogues: `{number: (user voice, rows)}`. The agent of the registry
    says every reply. The user voices of the registry take `each` dialogues after one another, in their order
    and by the number of the dialogue, and begin again after the last voice."""
    scripts = {}
    for row in sorted(spoken, key=lambda row: row["id"]):
        scripts.setdefault(row["id"][:4], []).append(row)
    agent, *users = (voice(who.id[0], who.seed, who.description) for who in registry.values())
    dialogues = {
        number: (users[int(number) // each % len(users)]["id"], scripts[number])
        for number in sorted(scripts)[first : first + count]
    }
    asked = {}  # the user voices that speak, in the order of their first dialogue
    for user, rows in dialogues.values():
        asked.setdefault(user, []).extend(row for row in rows if row["role"] == "user")
    speakers = [who for name in asked if asked[name] for who in users if who["id"] == name]
    replies = [row for _, rows in dialogues.values() for row in rows if row["role"] == "agent"]
    cells = [cell("line", agent, 1, replies), *(cell("line", who, 1, asked[who["id"]]) for who in speakers)]
    return [agent, *speakers], cells, dialogues


def again(made, cells, failed, seed) -> tuple[list, list]:
    """The voices and the cells of `made` and `cells` that make the rows with the ids `failed` once more, with
    the seed `seed`."""
    cells = [cell | {"seed": seed, "rows": [row for row in cell["rows"] if row["id"] in failed]} for cell in cells]
    cells = [cell for cell in cells if cell["rows"]]
    return [who for who in made if who["id"] in {cell["voice"] for cell in cells}], cells


def monologue(said) -> Turn:
    """One turn of the user for the turns `said`, the sentences of a monologue: their speech one after the other,
    with `ends`, the seconds at which each but the last ends (the composer puts a silence there)."""
    pieces = []
    for one in said:
        start, end = max(0, round((one.speech[0] - ROOM) * RATE)), round((one.speech[1] + ROOM) * RATE)
        pieces.append(one.pcm[start:end])
    ends = (np.cumsum([len(piece) for piece in pieces]) / RATE).tolist()
    speech = (min(ROOM, said[0].speech[0]), ends[-1] - ROOM)
    return Turn("user", said[0].kind, np.concatenate(pieces), speech, ends=ends[:-1], row=said[0].row)


def agent_gap(cfg, draw) -> int:
    """`agent_gap_f` of the table `cfg` for the composition `draw` of a dialogue: 0 (no cut) for a first one, so
    that a first composition stays as it was built."""
    return cfg.get("agent_gap_f", 0) if draw else 0


def overlong(words, onsets, cls, gap) -> dict:
    """By the index of a word of a reply's `words` (the aligner's, (word, start, end) in s), the seconds to cut
    out of the silence before it, so that neither that silence nor the gap G of the reply's stream (`cls`, its
    tokens at `onsets`) before a group that starts in it (docs/spec/02-stream-format.md, "One turn") is longer
    than `gap` frames; never more than the silence."""
    frames = [t for t, one in enumerate(cls) if one == 2]  # the frame of every token
    longest, cuts = gap * SAMPLES / RATE, {}
    for k in range(1, len(words)):
        before, start = words[k - 1][2], words[k][1]
        inside = zip(frames[:-1], frames[1:], onsets[1:], strict=True)
        G = max((b - a - 1 for a, b, at in inside if before - 1e-3 <= at <= start + 1e-3), default=0)
        cut = min(start - before, max(start - before - longest, (G - gap) * SAMPLES / RATE))
        if round(cut * RATE) > 0:
            cuts[k] = cut
    return cuts


def tighten(pcm, words, cuts) -> tuple[np.ndarray, list]:
    """The clip `pcm` with `cuts[k]` s cut out of the middle of the silence before the word k of its `words` (the
    aligner's, (word, start, end) in s), and the words at their times in that clip."""
    pieces, moved, at, shift = [], [], 0, 0
    for k, (word, start, end) in enumerate(words):
        if k in cuts:
            middle, cut = (words[k - 1][2] + start) / 2 * RATE, cuts[k] * RATE
            pieces.append(pcm[at : round(middle - cut / 2)])
            at = round(middle - cut / 2) + round(cut)
            shift += round(cut)
        moved.append([word, start - shift / RATE, end - shift / RATE])
    return np.concatenate([*pieces, pcm[at:]]), moved


def quiet_fill(pcm, words, at) -> bool:
    """Whether a thinking pause behind the word `at` of `words` (the aligner's, (word, start, end) in s) of the
    clip `pcm` is filled with quiet: every step of 20 ms (`loudness`) of what `room` plays there (`played`) is a
    tenth (20 dB) of the clip's loud steps (90th percentile) or less; else it would loop the clip's own sound."""
    speech, silence = (words[0][1], words[-1][2]), (words[at][2], words[at + 1][1])
    fill = played(pcm, *((round(a * RATE), round(b * RATE)) for a, b in (speech, silence)))[0]
    steps = loudness(np.concatenate([fill, fill[::-1]]), RATE)  # forth and back: every sample in a whole step
    return bool(len(steps)) and float(steps.max()) <= float(np.percentile(loudness(pcm, RATE), 90)) / 10


def turns(rows, found, heard, seen, read, spec, gap=0) -> list[Turn]:
    """The turns of the dialogue `rows` (user and agent in turn) up to the first exchange that cannot be used. If
    the agent alone speaks in `rows`, a user's turn of SILENT s without a sound stands before every sentence, and
    a sentence that cannot be used is left out. Rows of the user one after the other are one turn (`monologue`).

    `found` maps the id of a row to the numbers of its clip (`tts_bakeoff.tabulate`), `heard` a file to the words
    of the aligner for its text, `seen` a file to the characters of its tokens; `read(file)` gives a clip. A reply
    whose row has `heard`, that many tokens, is one that the user speaks over (`saplex.datagen.barge_in`); a reply
    `fits` as its row says (`voice_bank.lines`). A user's
    turn that does not speak over a reply has as `cut` the silences behind the words where a thinking pause may go
    (`saplex.datagen.user_side.boundaries`, by the words and the punctuation of its `display`), the longest first,
    if it has any, and as `loud` those of them where a pause would loop the clip's own sound (`quiet_fill`);
    `chosen` is the place of `cut` behind the first word that a "…" of its `display` follows
    (`saplex.datagen.user_side.dotted`: where its writer asked for a pause), None if no such word has one. With
    `gap` (`agent_gap_f` of the table, `agent_gap`), a reply has no silence between two words and no gap G in its
    stream above `gap` frames where its clip has the silence to cut (`overlong`, `tighten`, then timed again).
    """

    def turn(row, over=False):
        clip = found.get(row["id"])
        if clip is None or not clip["passes"]:
            return None
        words, pcm = heard[clip["file"]], read(clip["file"])
        if row["role"] == "agent":
            spans = [tuple(span) for span in seen[clip["file"]]]
            said = Utterance("agent", row["display"], row["reading"], row["ids"], row["kind"], clip["voice"])
            timing = token_onsets(row["display"], row["reading"], spans, words)
            stream = build_stream(said, timing, spec, {})
            while (
                gap and not isinstance(stream, Rejection) and (cuts := overlong(words, timing.onset_s, stream[2], gap))
            ):
                pcm, words = tighten(pcm, words, cuts)  # every pass cuts at least a sample: it ends
                timing = token_onsets(row["display"], row["reading"], spans, words)
                stream = build_stream(said, timing, spec, {})
        one = Turn(row["role"], row["kind"], pcm, (words[0][1], words[-1][2]), row=row["id"])
        if row["role"] == "user":
            places = [] if over else boundaries(words, row["display"])
            one.cut = [(words[at][2], words[at + 1][1]) for at in places] or None  # behind a filler or a particle
            one.chosen = next((places.index(at) for at in dotted(words, row["display"]) if at in places), None)
            one.loud = tuple(k for k, at in enumerate(places) if not quiet_fill(pcm, words, at))
        if row["role"] == "agent":
            one.stream, one.onsets, one.heard = stream, timing.onset_s, row.get("heard")
            one.fits = row.get("fits", False)
        return None if isinstance(one.stream, Rejection) else one

    kept, asked, over = [], [], False
    for row in rows:
        if row["role"] == "user":
            asked.append(turn(row, over))
            continue
        over = row.get("heard") is not None  # the user's next turn speaks over this reply: no pause in it
        quiet = Turn("user", "silent", np.zeros(round(SILENT * RATE), np.float32), (0.0, SILENT))
        pair, alone, asked = [*asked, turn(row)], not asked, []
        if None in pair:
            if alone:
                continue
            break
        kept += [quiet if alone else pair[0] if len(pair) == 2 else monologue(pair[:-1]), pair[-1]]
    return kept


def overlapping(cfg, gen, overlap, stage=("3b",)) -> tuple[dict, dict]:
    """`cfg` and `gen` of a build whose barge-ins overlap for `overlap`, `[lowest, highest]` s, in the place of
    `barge_in.overlap_s` of the table; `gen` says so under `overlap_s`. Without one, both as they are, but a build
    of the stages `stage` with 4a says the table's range in `gen` where it is not M4-01's (MAIN_OVERLAP)."""
    if not overlap:
        table = cfg["barge_in"]["overlap_s"]
        said = "4a" in stage and table != MAIN_OVERLAP
        return cfg, gen | {"overlap_s": ",".join(map(str, table))} if said else gen
    low, high = overlap
    return cfg | {"barge_in": cfg["barge_in"] | {"overlap_s": [low, high]}}, gen | {"overlap_s": f"{low},{high}"}


def record(
    name,
    said,
    seed,
    voices,
    cfg,
    spec,
    step,
    pack,
    gen,
    stage=("3b",),
    bank=None,
    recorded=None,
    line=None,
    draw=0,
    pair=None,
) -> dict:
    """The record `name` of a dialogue with the turns `said`, as `saplex.datagen.shards` takes it. `voices` are
    the ids of the agent's and of the user's voice, whose number gives the split; `step` is a new stream of the
    codec, `pack(user, agent)` the bytes of `audio.flac`, `gen` the revisions for `DialogueMeta.gen`, `stage` the
    stages that train on the record: a record of stage 4a or 4b has the room tone of that stage. `draw` numbers
    the compositions of a dialogue: the record is composed with the seed `seed` + `draw` x OFFSET, and `gen` has
    `draw` if it is not 0, and `agent_gap_f` if its replies were cut (`agent_gap`). `bank` are the backchannels
    that `compose` may lay. A record of stage 4a whose text planned no barge-in has those that `compose` draws
    (`barge`), and `pair` is as for `compose`. In `echo.share` of the table of its room tone a designed user's
    channel has the agent's echo (`augment.echo`, before the chain of `line`; `gen.echo` has what was drawn; never
    a recorded speaker's channel: decision 0134). A record of the split `train` in a held-out voice raises
    (`saplex.datagen.heldout`).

    A user who is a recorded speaker has a label and no designed voice: `recorded` is then the split of the
    record and the row of the rights register for the recording. `line(wave, events)` gives the user's channel
    as the codec and `audio.flac` get it, and what was done to it, which `gen` keeps under `user_side`
    (`saplex.datagen.augment`)."""
    part = recorded[0] if recorded else split(voices[1])
    if part == "train" and not recorded:
        heldout.check([voices[1]])
    tone = f"stage{stage[0]}" if f"stage{stage[0]}" in cfg["room_tone_dbfs"] else "stage3b"
    seed, gen = seed + OFFSET * draw, gen | {"draw": str(draw)} if draw else gen
    if gap := agent_gap(cfg, draw):
        gen = gen | {"agent_gap_f": str(gap)}
    barge, rng = stage[0] == "4a" and all(turn.heard is None for turn in said), np.random.default_rng(seed)
    line, change = compose(said, rng, cfg, spec, tone, bank, barge, pair), line
    share = cfg.get("echo", {}).get("share", {}).get(tone, 0.0)
    if share > 0 and not recorded and rng.random() < share:  # the agent's voice in a designed user's microphone
        leak, drawn = augment.echo(line.agent, rng, cfg["echo"])
        line.user, gen = line.user + leak, gen | {"echo": json.dumps(drawn)}
    if change:
        line.user, chain = change(line.user, line.events)
        gen = gen | {"user_side": json.dumps(chain)}
    user, agent = encode(step, line.user, line.agent)
    meta = DialogueMeta(
        id=name,
        split=part,
        stage=list(stage),
        seed=seed,
        frames=line.frames,
        persona="persona_ja",
        agent_voice=voices[0],
        user_voice=voices[1],
        noise_dbfs=round(line.noise_dbfs, 2),
        events=line.events,
        heard_tokens=line.heard,
        gen=gen,
        rights_id=recorded[1] if recorded else RIGHTS,
    )
    arrays = {"user_codes": user, "agent_codes": agent, "fed": line.fed, "label": line.label, "cls": line.cls}
    return {"meta": meta, "audio": pack(line.user, line.agent)} | arrays


def build(
    dialogues,
    agent,
    found,
    heard,
    seen,
    read,
    cfg,
    spec,
    stream,
    pack,
    gen,
    tokens,
    stage=("3b",),
    bank=None,
    variants=1,
    draw=0,
) -> tuple:
    """The records of `dialogues` (see `plan`), the codes of the tone test, one row for every dialogue,
    `[number, exchanges kept, exchanges of the script]`, what `saplex.datagen.quality.check_record` finds
    in the records that it drops, by their id (`tokens`: the bytes of the thinker's tokens), and the ids of the
    replies in the records. `stream()` opens a new stream of the codec, as a context; a dialogue without a usable
    exchange gives no record. A record is named after the first of `stage`, the stages that train on it.

    With `bank`, the clips of the backchannels (`a`: `(item, token ids, clip)` of the agent, `u`: such
    `(item, clip)` by the user voice, `stop`: its stop phrases), a dialogue is composed with them, `variants`
    times: the first record is the parent and has the name of the dialogue, the others have `-v1`, `-v2` behind
    it (a name has no dot: a shard takes what is before the first one for the key of a sample) and another seed.
    `draw` as for `record`. In stage 4a a dialogue whose user voice has an opening (OPENINGS) in the bank is a
    minimal pair with the probability `barge_in.pair` (drawn by its number): its parent barges in with an
    opening of the voice first (`compose`, "yield"), and if it did, `-v<variants>` has the same seed and the
    opening alone ("keep")."""
    with stream() as step:
        test = encode(step, *tone())
    records, rows, dropped, kept = [], [], {}, []

    def made(name, said, seed, user, mine, pair=None):
        with stream() as step:
            one = record(name, said, seed, (agent, user), cfg, spec, step, pack, gen, stage, mine, draw=draw, pair=pair)
        if problems := check_record(one, spec, tokens):
            dropped[name] = problems
            return None
        records.append(one)
        return one

    for number, (user, script) in dialogues.items():
        said = turns(script, found, heard, seen, read, spec, agent_gap(cfg, draw))
        rows.append([number, len(said) // 2, sum(row["role"] == "agent" for row in script)])
        mine = bank and {"a": bank["a"], "u": bank["u"].get(user, []), "stop": bank.get("stop", {}).get(user, [])}
        drawn = random.Random(f"pair:{number}")
        openings = [one for one in mine["u"] if one[0] in OPENINGS] if mine and stage[0] == "4a" else []
        pair = (
            openings and drawn.random() < cfg["barge_in"].get("pair", 0.0) and openings[drawn.randrange(len(openings))]
        )
        for variant in range(variants if said else 0):
            name = f"d{stage[0]}-{int(number):06d}" + f"-v{variant}" * (variant > 0)
            seed = int(number) + 1_000_000 * variant
            one = made(name, said, seed, user, mine, ("yield", *pair) if pair and not variant else None)
            kept += [turn.row for turn in said if turn.role == "agent"] * (variant == 0 and one is not None)
            if one is not None and pair and not variant and any(event.get("pair") for event in one["meta"].events):
                made(f"{name}-v{variants}", said, seed, user, mine, ("keep", *pair))
    return records, test, rows, dropped, kept


def judged(records, items) -> dict:
    """What the gates of a set find for `records` and for `items`, `[id, kind, voice, findings of every try]` of
    every utterance: `late` (`saplex.datagen.quality.late`) and `set` (`check_set`). An utterance is rejected if
    its last try has a finding; every dialogue is its own script family, and the parent of its variants."""
    metas = [(one["meta"], one["meta"].id.partition("-v")[0]) for one in records]
    manifest = [
        Entry(meta.id, meta.split, meta.user_voice, first, None if first == meta.id else first) for meta, first in metas
    ]
    metas = [meta for meta, _ in metas]
    lost = [(kind, voice, bool(tries[-1])) for _, kind, voice, tries in items]
    counted = late(metas)
    return {"late": list(counted), "set": check_set(counted, manifest, lost)}


def render(result) -> str:
    """The table of the report for what the fourth job returned: `rows` of `build`, the frames of every record,
    the bytes of the shard and of the audio in it, and how many records came back from the shard as written."""
    kept, planned = (sum(row[k] for row in result["rows"]) for k in (1, 2))
    minutes = 0.08 * sum(result["frames"]) / 60
    numbers = [
        [
            "Dialogues, and records (a dialogue with a usable exchange)",
            f"{len(result['rows'])}, {len(result['frames'])}",
        ],
        ["Exchanges in the records, of those of the scripts", share(kept, planned)],
        ["Frames, minutes", f"{sum(result['frames'])}, {minutes:.1f}"],
        ["Records read back from the shard as written", f"{result['same']} of {len(result['frames'])}"],
        ["Shard, MB a minute of dialogue: with the audio, codes and streams alone"]
        + [f"{result['bytes'] / 1e6 / minutes:.2f}, {(result['bytes'] - result['audio']) / 1e6 / minutes:.3f}"],
        [
            "Fourth job on `" + result["device"] + "`, s a minute of dialogue",
            f"{result['seconds']['job'] / minutes:.1f}",
        ],
    ]
    return table(["Of the records", ""], numbers)
