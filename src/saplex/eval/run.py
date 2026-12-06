"""Run an engine offline over the items of JA-FDB-mini and keep what the scoring needs (docs/spec/06-evaluation.md).

`main` runs in a cloud job that has the engine's packages, the model volume and the volume of the runs."""

import io
import json
import random
from pathlib import Path

import numpy as np

from saplex.eval import scoring, tasks
from saplex.serve.relay import SPEECH_PEAK

SEED = 0  # of every conversation


def trace(engine, item) -> dict:
    """One conversation of the open `engine` over the whole frames of the item's `pcm`: the item without its audio,
    with `loud`, whether the agent's frame was audible (1 or 0), and `text`, what its tokens write."""
    n, text = engine.frame_samples, getattr(engine, "token_text", str)
    engine.start(SEED)
    loud, said = [], []
    for first in range(0, item["pcm"].size - n + 1, n):
        out = engine.step(item["pcm"][first : first + n])
        loud.append(int(np.abs(out.pcm).max() > SPEECH_PEAK))
        said += [] if out.token is None else [text(out.token)]
    return {key: value for key, value in item.items() if key != "pcm"} | {"loud": loud, "text": "".join(said)}


def dev_items(folders, count, paused) -> list[dict]:
    """`count` items for E3 and E7 and then `paused` items for E1, each kind spread over the records with one
    turn of each side in the split `dev` of the shards of `folders` on the volume of the runs. Every item has
    `reference`, the answer of its record; the pause of an item of E1 has a length of E1, drawn with SEED."""
    import soundfile

    from saplex.cloud import japanese, volume
    from saplex.datagen.shards import read_shard
    from saplex.stream import Spec

    spec, tokens = Spec.from_first_id(), japanese.vocabulary()
    shards = [shard for folder in folders for shard in sorted(Path(volume.RUNS_MOUNT, folder, "shards").glob("*.tar"))]
    records = (one for shard in shards for one in read_shard(shard))
    single = [one for one in records if one["meta"].split == "dev" and one["fed"].tolist().count(spec.se) == 1]
    chance, out = random.Random(SEED), []
    plain, more = (japanese.spread(single, wanted) if wanted else [] for wanted in (count, paused))
    for record, pause in [(one, 0) for one in plain] + [(one, chance.randint(*tasks.PAUSE)) for one in more]:
        both, rate = soundfile.read(io.BytesIO(record["audio"]), dtype="float32", always_2d=True)
        if rate != 24000:
            raise ValueError(f"{record['meta'].id}: the audio has {rate} Hz, expected 24000")
        reference = japanese.text(tokens, [token for token in record["fed"].tolist() if token < spec.pad])
        out.append(tasks.item(record, both[:, 0], pause) | {"reference": reference})
    return out


def judged(traces, own, ask) -> dict:
    """E7 for `traces`: path A are the answers `own` of the frozen thinker through its own ear, by id, path B the
    text of the traces. `ask` gives the judge's reply to every question of `scoring.blind`, which hides the path.
    Returns the scores as `E7` and, as `rows`, the id, the path and the verdict of every question."""
    references = {trace["id"]: trace["reference"] for trace in traces}
    items = tasks.e7(references, {"A": own, "B": {trace["id"]: trace["text"] for trace in traces}})
    asked, key = scoring.blind(items, SEED)
    verdicts = [reply.strip().lower().startswith("yes") for reply in ask(asked)]
    rows = [[name, path, verdict] for (name, path), verdict in zip(key, verdicts, strict=True)]
    return {"E7": scoring.e7(items, key, verdicts), "rows": rows}


def main(engine, folders, count, paused, out) -> dict:
    """The traces of `engine` over `dev_items`, written to `out` as `traces.json`, and their scores on E1 and E3,
    returned and written as `result.json`."""
    items, out = dev_items(folders, count, paused), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    engine.open()
    traces = [trace(engine, item) for item in items]
    engine.close()
    result = {"engine": engine.name, "E1": scoring.e1(traces), "E3": scoring.e3(traces)}
    (out / "traces.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result
