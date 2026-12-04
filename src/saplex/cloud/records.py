"""Real records (task M1-08): dialogues of a text generation run, spoken by the voices of the registry, timed,
composed, encoded with Mimi and packed into a shard.

`plan` gives the dialogues to the synthesis of `saplex.cloud.tts_bakeoff`; `build` reads what its jobs and the
second hearing (`saplex.cloud.onsets`) left and makes the records. A dialogue ends before the first exchange with
a clip that does not pass its gate or with a reply that the planner rejects.
"""

import numpy as np

from saplex.align.mapping import token_onsets
from saplex.cloud.japanese import share, table
from saplex.cloud.voice_bank import cell, voice
from saplex.datagen.encode import encode, tone
from saplex.datagen.schema import DialogueMeta, Utterance
from saplex.datagen.streams import Rejection, build_stream
from saplex.datagen.timeline import Turn, compose

RIGHTS = "synthetic-ja-v0"  # the row of configs/rights.jsonl for speech and text that the confirmed models made


def plan(spoken, registry, count) -> tuple[list, list, dict]:
    """The voices and the cells of the first `count` dialogues of `spoken` (the rows of `voice_bank.lines` for a
    whole run), and the dialogues: `{number: (user voice, rows)}`. The agent of the registry says every reply,
    and the user voices of the registry take one dialogue each, in their order."""
    numbers = sorted({row["id"][:4] for row in spoken})[:count]
    agent, *users = (voice(who.id[0], who.seed, who.description) for who in registry.values())
    dialogues = {
        number: (who["id"], sorted((row for row in spoken if row["id"][:4] == number), key=lambda row: row["id"]))
        for number, who in zip(numbers, users, strict=False)
    }
    replies = [row for _, rows in dialogues.values() for row in rows if row["role"] == "agent"]
    cells = [cell("line", agent, 1, replies)]
    for who, (_, rows) in zip(users, dialogues.values(), strict=False):
        cells.append(cell("line", who, 1, [row for row in rows if row["role"] == "user"]))
    return [agent, *users[: len(dialogues)]], cells, dialogues


def turns(rows, found, heard, seen, read, spec) -> list[Turn]:
    """The turns of the dialogue `rows` (user and agent in turn) up to the first exchange that cannot be used.

    `found` maps the id of a row to the numbers of its clip (`tts_bakeoff.tabulate`), `heard` a file to the words
    of the aligner for its text, `seen` a file to the characters of its tokens; `read(file)` gives a clip.
    """
    kept = []
    for ask, reply in zip(rows[::2], rows[1::2], strict=False):
        pair = []
        for row in (ask, reply):
            clip = found.get(row["id"])
            if clip is None or not clip["passes"]:
                return kept
            words = heard[clip["file"]]
            one = Turn(row["role"], row["kind"], read(clip["file"]), (words[0][1], words[-1][2]))
            if row["role"] == "agent":
                spans = [tuple(span) for span in seen[clip["file"]]]
                timing = token_onsets(row["display"], row["reading"], spans, words)
                said = Utterance("agent", row["display"], row["reading"], row["ids"], row["kind"], clip["voice"])
                one.stream = build_stream(said, timing, spec, {})
                if isinstance(one.stream, Rejection):
                    return kept
            pair.append(one)
        kept += pair
    return kept


def record(name, said, seed, voices, cfg, spec, step, pack, gen) -> dict:
    """The record `name` of a dialogue with the turns `said`, as `saplex.datagen.shards` takes it. `voices` are
    the ids of the agent's and of the user's voice, `step` a new stream of the codec, `pack(user, agent)` the
    bytes of `audio.flac`, `gen` the revisions for `DialogueMeta.gen`."""
    line = compose(said, np.random.default_rng(seed), cfg, spec)
    user, agent = encode(step, line.user, line.agent)
    meta = DialogueMeta(
        id=name,
        split="train",
        stage=["3b"],
        seed=seed,
        frames=line.frames,
        persona="persona_ja",
        agent_voice=voices[0],
        user_voice=voices[1],
        noise_dbfs=round(line.noise_dbfs, 2),
        events=line.events,
        heard_tokens={},
        gen=gen,
        rights_id=RIGHTS,
    )
    arrays = {"user_codes": user, "agent_codes": agent, "fed": line.fed, "label": line.label, "cls": line.cls}
    return {"meta": meta, "audio": pack(line.user, line.agent)} | arrays


def build(dialogues, agent, found, heard, seen, read, cfg, spec, stream, pack, gen) -> tuple[list, tuple, list]:
    """The records of `dialogues` (see `plan`), the codes of the tone test, and one row for every dialogue:
    `[number, exchanges kept, exchanges of the script]`. `stream()` opens a new stream of the codec, as a context;
    a dialogue without a usable exchange gives no record."""
    with stream() as step:
        test = encode(step, *tone())
    records, rows = [], []
    for number, (user, script) in dialogues.items():
        said = turns(script, found, heard, seen, read, spec)
        rows.append([number, len(said) // 2, len(script) // 2])
        if said:
            with stream() as step:
                name = f"d3b-{int(number):06d}"
                records.append(record(name, said, int(number), (agent, user), cfg, spec, step, pack, gen))
    return records, test, rows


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
