"""The native-mode thinker on stored sets (docs/spec/06-evaluation.md, "Native mode"): what the job of
scripts/native_facts.py runs.

Native mode is the frozen Qwen3-Omni with its own audio encoder and no LoRA, turn by turn. A set of kind `facts` is
held as conversations: the persona is the system message, every clip is a user turn of audio, and what the model
writes after a clip is the assistant turn before the next one. A set of kind `cer` is transcribed.

Nothing here imports the provider's client; what needs torch is imported by `saplex.cloud.japanese` in a container.
"""

import json
import shutil
import time
from pathlib import Path

import numpy as np

from saplex.cloud import japanese, volume
from saplex.eval import sets
from saplex.text.cer import cer, edit_distance, normalize

KINDS = ("facts", "cer")
BATCH = 16  # the clips of one batch of transcripts


def read(folder, gate, run="") -> dict:
    """The index of the stored set in `folder` (`sets.read`: a sealed set is refused unless `gate` is one of
    `sets.GATES`, and its use is recorded for `run`)."""
    index = sets.read(folder, gate, run)
    if index["kind"] not in KINDS:
        raise ValueError(f"{folder} is a set of kind {index['kind']}, not one of {KINDS}")
    return index


def prompt(persona, counts, said) -> str:
    """A conversation as the chat template of the model writes it: the persona as the system message, a user turn
    of audio for each of `counts` (the placeholders of its clip), the replies `said` so far as the assistant turns
    behind them, and the assistant turn that is written next."""
    text = f"<|im_start|>system\n{persona}<|im_end|>\n"
    for turn, count in enumerate(counts):
        audio = "<|audio_start|>" + "<|audio_pad|>" * count + "<|audio_end|>"
        text += f"<|im_start|>user\n{audio}<|im_end|>\n<|im_start|>assistant\n"
        text += f"{said[turn]}<|im_end|>\n" if turn < len(said) else ""
    return text


def write(thinker, tok, extractor, tokens, persona, talks) -> list[str]:
    """What the thinker says next in each of `talks`, one batch: the clips of a conversation so far (mono, 16 kHz)
    and its replies so far, one fewer."""
    counts, audio = japanese.features(thinker, extractor, [clip for clips, _ in talks for clip in clips])
    prompts, first = [], 0
    for clips, said in talks:
        prompts.append(prompt(persona, counts[first : first + len(clips)], said))
        first += len(clips)
    # The audio vectors are written over the placeholders in their order: a reply that spells one would shift them.
    if sum(tok(one)["input_ids"].count(japanese.AUDIO) for one in prompts) != sum(counts):
        raise RuntimeError(f"the prompts do not have the placeholders {counts}")
    return [japanese.text(tokens, ids) for ids in japanese.generate(thinker, tok, prompts, audio)]


def converse(reply, talks, size) -> list[list[str]]:
    """The replies to every clip of `talks`, the clips of each conversation, held turn by turn in batches of `size`
    conversations. `reply` writes one batch: see `write`."""
    said = [[] for _ in talks]
    for start in range(0, len(talks), size):
        part = range(start, min(start + size, len(talks)))
        for turn in range(max(len(talks[at]) for at in part)):
            going = [at for at in part if turn < len(talks[at])]
            for at, text in zip(going, reply([(talks[at][: turn + 1], list(said[at])) for at in going]), strict=True):
                said[at].append(text)
    return said


def facts(reply, items, clips, size) -> dict:
    """The facts of `items`: one row per item, by its id, and the right ones of all by type and by distance.
    `clips` are the clips of each item up to the one its check names; the reply to that clip is scored."""
    rows = []
    for item, said in zip(items, converse(reply, clips, size), strict=True):
        check = item["checks"][0]
        row = {"id": item["id"], "type": check["type"], "distance": check["distance"]}
        rows.append(row | {"right": sets.right(said[-1], check["answer"]), "reply": said[-1], "said": said})
    found = {"right": sum(row["right"] for row in rows), "type": {}, "distance": {}}
    for row in rows:
        for key in ("type", "distance"):
            cell = found[key].setdefault(row[key], [0, 0])
            cell[0], cell[1] = cell[0] + row["right"], cell[1] + 1
    return found | {"rows": rows}


def heard(hear, items, clips) -> dict:
    """The character error rate of the transcripts of `items`, whose only clip has the reference as its text, and
    one row per item. `hear` transcribes one batch of clips."""
    texts = [text for at in range(0, len(clips), BATCH) for text in hear([one for (one,) in clips[at : at + BATCH]])]
    pairs = [(item["clips"][0]["text"], text) for item, text in zip(items, texts, strict=True)]
    rows = [
        {
            "id": item["id"],
            "reference_chars": len(normalize(reference)),
            "errors": edit_distance(normalize(reference), normalize(text)),
            "heard": text,
        }
        for item, (reference, text) in zip(items, pairs, strict=True)
    ]
    return cer(pairs) | {"rows": rows}


def held(folder, kind, items, reply, hear, size, prepare=lambda wave: wave) -> dict:
    """The numbers and the rows of the `items` of the stored set in `folder`, of the kind `kind`: `facts` with
    `reply`, or `heard` with `hear`. `prepare` is applied to every clip (mono, 16 kHz) before it is heard."""
    last = [item["checks"][0]["turn"] if kind == "facts" else 0 for item in items]
    clips = [
        [prepare(japanese.decode(Path(folder, clip["file"]).read_bytes())[0]) for clip in item["clips"][: turn + 1]]
        for item, turn in zip(items, last, strict=True)
    ]
    return facts(reply, items, clips, size) if kind == "facts" else heard(hear, items, clips)


def run(out, commit, deadline, lock, folders, gate, persona, size) -> dict:
    """Every stored set of `folders` through the thinker, which is loaded once: the numbers and the rows of each
    set, kept in `out`/result.json after each set (`commit` makes them durable). The weights are not hashed here:
    `scripts/fetch_models.py::verify` does that on a CPU (decision 0009)."""
    started = time.time()
    asked = [
        (folder, read(folder, gate, f"{Path(out).parent.name}/{Path(out).name}")) for folder in folders
    ]  # first: a set that may not be read ends the job
    commit()  # the lines of the sealed sets in sets.USED, at once: a job beside this one keeps its own
    japanese.verify(lock, weights=False)
    tokens = japanese.vocabulary()
    thinker, tok, extractor = japanese.load(False)
    result = {"run": Path(out).name, "gate": gate, "seconds": {"load": time.time() - started}, "sets": []}

    def reply(talks):
        volume.check_deadline(deadline)
        return write(thinker, tok, extractor, tokens, persona, talks)

    def hear(clips):
        volume.check_deadline(deadline)
        return [japanese.text(tokens, ids) for ids in japanese.transcribe(thinker, tok, extractor, clips)]

    for folder, index in asked:
        began = time.time()
        found = held(folder, index["kind"], index["items"], reply, hear, size)
        head = {key: index[key] for key in ("name", "kind", "group", "split", "variant")}
        items = len(index["items"])
        result["sets"].append(head | {"folder": folder, "items": items, "seconds": time.time() - began} | found)
        result["seconds"]["job"] = time.time() - started
        Path(out, "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        commit()
    return result


def store(folder, index, speak):
    """Write the stored set `index` to `folder` (`sets.write`): every clip as what `speak` gives for its text (mono
    16-bit samples at `sets.RATE`, as bytes), then the index. A set that is there is written again."""
    clips = {
        clip["file"]: np.frombuffer(speak(clip["text"]), "<i2") / 32768
        for item in index["items"]
        for clip in item["clips"]
    }
    shutil.rmtree(folder, ignore_errors=True)
    sets.write(folder, index, clips)
