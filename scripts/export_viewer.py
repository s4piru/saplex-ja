"""Listening viewer (task M1-15): the records of a shard as the files that `web/viewer/index.html` shows.

    python scripts/export_viewer.py <shard.tar> <vocab.json> [<count>]
    python -m http.server --directory web/viewer --bind 127.0.0.1 8000      then open http://127.0.0.1:8000

It writes `web/viewer/data/index.json` and, for the first `<count>` (20) records of the shard that have their
audio, `<id>.json` and `<id>.flac`; git ignores the folder. `<vocab.json>` is the vocabulary of the thinker. On
the model volume its snapshot holds a link, so the file is fetched by its blob:
`modal volume get saplex-models <blobs>/4783fe10ac3adce15ac8f358ef5462739852c569 vocab.json`, with
`huggingface/hub/models--Qwen--Qwen3-Omni-30B-A3B-Instruct/blobs` as `<blobs>`.
The page shows the user's channel on the left, the agent's on the right, and under them the label and fed
streams of every frame, colored by class; it loads nothing from the network.
"""

import json
import sys
from pathlib import Path

from saplex.datagen.shards import read_shard
from saplex.datagen.streams import classes
from saplex.stream import IGNORE, Spec
from saplex.text.mask import CENSUS, census, split, token_bytes

OUT = Path(__file__).resolve().parents[1] / "web" / "viewer" / "data"


def strip(stream, tokens, spec) -> list[list]:
    """`[text, class]` for every frame of a stream of a record: the class of `cls` (spec 03), and as text the
    characters that a word piece completes (none while a character is open), the name of a control token, and
    nothing for PAD and for a frame without a label."""
    names = {IGNORE: "", spec.pad: "", spec.epad: "EPAD", spec.ss: "SS", spec.se: "SE"}
    names |= {token: f"P{m}" for m, token in enumerate(spec.pause)}
    shown, rest = [], b""
    for token, kind in zip(stream, classes(stream, spec), strict=True):
        if token in names:
            shown.append([names[token], 1 if token == spec.epad else kind])
        else:
            text, rest = split(rest + tokens.get(token, b""))
            shown.append([text, kind])
    return shown


def export(record, tokens, spec) -> dict:
    """What the viewer reads of a record: its id, voices and events, the seconds of a frame, and `strip` of its
    two streams."""
    meta = record["meta"]
    streams = {name: strip([int(token) for token in record[name]], tokens, spec) for name in ("label", "fed")}
    voices = {"user": meta.user_voice, "agent": meta.agent_voice}
    return {"id": meta.id, "frames": meta.frames, "frame_s": 0.08, "voices": voices, "events": meta.events} | streams


def write(shard, tokens, out, count) -> list[str]:
    """Write the files of the first `count` records of `shard` that have their audio into `out`; their ids."""
    out.mkdir(parents=True, exist_ok=True)
    ids = []
    for record in read_shard(shard):
        if record["audio"] and len(ids) < count:
            one = export(record, tokens, Spec.from_first_id())
            (out / f"{one['id']}.json").write_text(json.dumps(one, ensure_ascii=False), encoding="utf-8")
            (out / f"{one['id']}.flac").write_bytes(record["audio"])
            ids.append(one["id"])
    (out / "index.json").write_text(json.dumps(ids), encoding="utf-8")
    return ids


if __name__ == "__main__":
    vocabulary = token_bytes(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
    if census(vocabulary) != CENSUS:
        sys.exit(f"{sys.argv[2]} is not the vocabulary of the thinker")
    print(f"{len(write(sys.argv[1], vocabulary, OUT, int(sys.argv[3]) if len(sys.argv) > 3 else 20))} records in {OUT}")
