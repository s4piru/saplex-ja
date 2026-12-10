"""The run that makes the voices and the backchannel bank (task M1-04).

`lines` takes utterances from a text generation run, `plan` turns them, the candidates for the agent's voice, the
user voices and the backchannels into what `saplex.cloud.tts_bakeoff.synthesize` makes, and `select` reads the
numbers of the clips (`tts_bakeoff.tabulate`): which candidate is the agent, which user voices are registered and
which backchannel clips are in the bank. Nobody listens: a clip is kept if the recognizer hears its text.
"""

import json
import re
from pathlib import Path

from saplex.cloud.japanese import share, spread, table
from saplex.cloud.tts_bakeoff import BAND, said
from saplex.datagen import voices
from saplex.datagen.schema import Utterance
from saplex.text.kana import count_morae, to_kana

USERS = 200  # the user voices of the registry (design-plan 5.3)
STOPS = ("ちょっと待って", "待って")  # the stop phrases of a user voice, the bank key `stop` (M7-C8)
TAIL = 0.5  # s without a word at the end of a reply: a candidate with a longer one is taken last (decision 0029)


def lines(folder, count) -> list[dict]:
    """`count` replies and `count` user utterances of the text generation run whose `scripts` and `readings.jsonl`
    are in `folder`, spread over the run: `id`, `role`, `kind`, `display`, `reading`, `ids` (the tokens of a
    reply), `text`, what the engine is given, and `heard`: the tokens of a reply that the user hears before
    speaking over it (`heard.json` of a run of stage 4a), None for every other row; `fits`: whether what the
    script says behind the row fits the dialogue as heard if the user speaks over it (`fits.json` of the judge,
    `saplex.datagen.textgen.fitting`; false for a row it did not judge), true for the last row of a script, behind
    which it says nothing. A monologue of the user
    (stage 4b) gives a row for each of its sentences, which is said as a clip of its own: `.00`, `.01` behind the
    id, and no reading but the one that the dictionary gives its text."""
    fixed, over, judged = {}, Path(folder, "heard.json"), Path(folder, "fits.json")
    heard = json.loads(over.read_text(encoding="utf-8")) if over.exists() else {}
    fits = json.loads(judged.read_text(encoding="utf-8")) if judged.exists() else {}
    for line in Path(folder, "readings.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        fixed.setdefault((row["family"], row["turn"]), []).append((row["span"], row["reading"]))
    rows = []
    for path in sorted(Path(folder, "scripts").glob("*.jsonl")):
        texts = path.read_text(encoding="utf-8").splitlines()
        for turn, line in enumerate(texts):
            one = Utterance.from_json(line)
            text = voices.spoken(one.display, fixed.get((path.stem, turn), []))
            row = {"id": f"{path.stem[-4:]}-{turn:02d}", "role": one.role, "kind": one.kind, "display": one.display}
            row |= {"reading": one.reading, "ids": one.token_ids, "text": text}
            row |= {"heard": heard.get(path.stem, {}).get(str(turn))}
            row["fits"] = turn == len(texts) - 1 or fits.get(path.stem, {}).get(str(turn), False)
            parts = re.findall("[^。！？]*[。！？]+|[^。！？]+$", text) if one.kind == "monologue" else []
            said = [{"id": f"{row['id']}.{k:02d}", "display": part, "text": part} for k, part in enumerate(parts)]
            rows += [row | {"reading": ""} | part for part in said] or [row]
    return [row for role in ("agent", "user") for row in spread([row for row in rows if row["role"] == role], count)]


def bank(folder, clips) -> dict:
    """The backchannels that the records of stage 4a and 4b can have, of the bank `clips`
    (`configs/backchannels.json`): under `a` `[item, token ids, file]` for every clip of an item that the thinker
    writes in one or two tokens (`backchannels` in `result.json` of the text run in `folder`; a run of dialogues
    has none), under `u` `[item, file]` by the user voice, and so under `stop` its stop phrases."""
    ids = json.loads(Path(folder, "result.json").read_text(encoding="utf-8")).get("backchannels", {})
    made = {"a": [[item, ids[item], file] for item, files in clips["a"].items() if item in ids for file in files]}
    for key in ("u", "stop"):
        made[key] = {}
        for item, files in clips.get(key, {}).items():
            for file in files:
                made[key].setdefault(file.split("/")[-2], []).append([item, file])
    return made


def items(role) -> list[dict]:
    """The rows of the backchannels of `role` (`voices.BACKCHANNELS`; `s`: the stop phrases STOPS), with the ids
    `<role>b<number>` by their place."""
    said = STOPS if role == "s" else voices.BACKCHANNELS[role]
    return [
        {
            "id": f"{role}b{number:02d}",
            "kind": "backchannel",
            "display": item + "。",
            "reading": "",
            "text": item + "。",
        }
        for number, item in enumerate(said)
    ]


def lacking(registry, clips, key="u") -> list[str]:
    """The user voices of `registry` of the split `train` that have no clip under `key` in the bank `clips`: no
    backchannel, or (`stop`) no stop phrase."""
    have = {file.split("/")[-2] for files in clips.get(key, {}).values() for file in files}
    return [name for name in registry if name[0] == "u" and voices.split(name) == "train" and name not in have]


def add(bank, found, run) -> dict:
    """The bank `bank` (`configs/backchannels.json`) with the clips of `found` (`tts_bakeoff.tabulate` of a run
    below `run` on the volume of the runs) that pass, of voices whose reference passes, behind the clips it has:
    the user's backchannels (cell `bc`) under `u`, the stop phrases (cell `stop`) under `stop`."""
    heard = {row["voice"] for row in found if row["cell"] == "reference" and row["passes"]}
    made = {key: {item: list(files) for item, files in rows.items()} for key, rows in bank.items()}
    for row in found:
        if row["passes"] and row["voice"] in heard and row["cell"] in ("bc", "stop"):
            key, said = ("u", voices.BACKCHANNELS["u"]) if row["cell"] == "bc" else ("stop", STOPS)
            made.setdefault(key, {}).setdefault(said[int(row["row"][2:])], []).append(f"{run}/{row['file']}")
    return made


def voice(role, number, description) -> dict:
    """The voice number `number` of a role as `tts_bakeoff.synthesize` takes it: its seed is its number."""
    text = voices.REFERENCE[role]
    made = {"id": f"{role}{number:03d}", "seed": number, "description": description}
    return made | {"text": text, "morae": count_morae(to_kana(text))}


def cell(name, who, seed, rows) -> dict:
    """The cell `name` of the voice `who` with the utterances `rows`, the shortest first. A user voice continues
    its reference, the agent is cloned from its speaker embedding alone."""
    rows = [{"id": row["id"], "text": row["text"], "morae": count_morae(said(row))} for row in rows]
    rows.sort(key=lambda row: row["morae"])
    return {"name": name, "voice": who["id"], "icl": who["id"][0] == "u", "seed": seed, "rows": rows}


def plan(spoken, seeds, users, speakers, variants) -> tuple[list, list, list]:
    """The voices and the cells of a run, as `tts_bakeoff.synthesize` takes them, and the sentences that
    `tts_bakeoff.tabulate` compares the clips with.

    The voices: one candidate for the agent for each seed of `seeds` (`a000` for seed 0), all from one
    description, and `users` user voices (`u000` and so on; the seed is the number). The cells: a candidate says
    the replies of `spoken` (`line`) and the agent's backchannels `variants` times with other seeds (`bc0`, ...),
    from its speaker embedding alone. The first `speakers` user voices share out the user utterances of `spoken`
    (`line`) and say the user's backchannels (`bc`), each continuing its reference.
    """

    backs = {role: items(role) for role in voices.BACKCHANNELS}
    agents = [voice("a", seed, voices.AGENT) for seed in seeds]
    people = [voice("u", number, description) for number, description in enumerate(voices.descriptions(users))]
    replies, asks = ([row for row in spoken if row["role"] == role] for role in ("agent", "user"))
    cells = []
    for who in agents:
        cells.append(cell("line", who, 1, replies))
        cells += [cell(f"bc{number}", who, number + 1, backs["a"]) for number in range(variants)]
    for number, who in enumerate(people[:speakers]):
        cells += [cell("line", who, 1, asks[number::speakers]), cell("bc", who, 1, backs["u"])]
    rows = [row | {"target": "", "yomi": ""} for row in (*spoken, *backs["a"], *backs["u"])]
    return agents + people, [one for one in cells if one["rows"]], rows


def select(found, made, run) -> tuple[list, dict, str]:
    """What a run leaves: the voices of the registry, the bank, and the tables of the report.

    `found` is what `tts_bakeoff.tabulate` returned for the clips, `made` the voices of `plan`, `run` the folder of
    the run on the volume of the runs. The agent is the candidate whose replies are nearest to the band of the
    agent's rate, among those without a tail above TAIL if there is one. A user voice is registered if its
    reference clip passes and speaks inside the band of the users; the first USERS are taken. The bank has the
    backchannel clips that pass, of the agent and of the registered voices: `{role: {item: [clip, ...]}}`.
    """

    def clips(who, cell):
        return [row for row in found if row["voice"] == who["id"] and row["cell"].startswith(cell)]

    def pace(rows):
        timed = [row for row in rows if row["rate"]]
        return sum(row["morae"] for row in timed) / sum(row["speech"] for row in timed) if timed else 0.0

    def off(rate, role):
        low, high = BAND[role]
        return max(low - rate, rate - high, 0.0)

    def tail(rows):
        return max((row["tail"] for row in rows if row["tail"] is not None), default=0.0)

    def passing(rows):
        return share(sum(row["passes"] for row in rows), len(rows)) if rows else "-"

    agents, people = ([who for who in made if who["id"][0] == role] for role in "au")
    agent = min(agents, key=lambda who: (tail(clips(who, "line")) > TAIL, off(pace(clips(who, "line")), "a")))
    heard = [who for who in people if clips(who, "reference")[0]["passes"]]
    users = [who for who in heard if not off(clips(who, "reference")[0]["rate"] or 0.0, "u")][:USERS]
    kept = [agent, *users]
    registry = [
        voices.Voice(
            who["id"], who["description"], who["seed"], who["text"], f"{run}/reference/{who['id']}/reference.wav"
        )
        for who in kept
    ]
    bank = {role: {item: [] for item in items} for role, items in voices.BACKCHANNELS.items()}
    for row in (row for who in kept for row in clips(who, "bc") if row["passes"]):
        role = row["voice"][0]
        bank[role][voices.BACKCHANNELS[role][int(row["row"][2:])]].append(f"{run}/{row['file']}")
    head = [
        "Agent candidate",
        "Seed",
        "Replies that pass",
        "Morae a second",
        "Longest tail s",
        "Backchannels that pass",
    ]
    text = table(
        head,
        [
            [who["id"], who["seed"], passing(clips(who, "line")), f"{pace(clips(who, 'line')):.2f}"]
            + [f"{tail(clips(who, 'line')):.2f}", passing(clips(who, "bc"))]
            for who in agents
        ],
    )
    asked, backs = ([row for who in users for row in clips(who, cell)] for cell in ("line", "bc"))
    numbers = [
        ["The agent", f"`{agent['id']}`"],
        ["User voices designed", len(people)],
        ["Reference heard as written", len(heard)],
        [
            "Of these inside 6.5 to 9.5 morae a second",
            sum(not off(clips(w, "reference")[0]["rate"] or 0.0, "u") for w in heard),
        ],
        ["User voices registered", len(users)],
        ["User utterances that pass, registered voices", passing(asked)],
        ["User backchannels that pass, registered voices", passing(backs)],
        ["Clips of a backchannel in the bank, fewest and most: agent", spread_of(bank["a"])],
        ["Clips of a backchannel in the bank, fewest and most: user", spread_of(bank["u"])],
    ]
    return registry, bank, text + "\n" + table(["What the run leaves", ""], numbers)


def spread_of(items) -> str:
    counts = [len(found) for found in items.values()]
    return f"{min(counts)} and {max(counts)}"
