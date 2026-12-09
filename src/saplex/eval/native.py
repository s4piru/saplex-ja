"""The native-mode thinker on stored sets (docs/spec/06-evaluation.md, "Native mode"): what the job of
scripts/native_facts.py runs.

Native mode is the frozen Qwen3-Omni with its own audio encoder and no LoRA, turn by turn. A set of kind `facts` is
held as conversations: the persona is the system message, every clip is a user turn of audio, and what the model
writes after a clip is the assistant turn before the next one. A set of kind `cer` is transcribed.

Nothing here imports the provider's client; what needs torch is imported by `saplex.cloud.japanese` in a container.
"""

import json
import time
import wave
from pathlib import Path

from saplex.cloud import japanese, volume
from saplex.text import canon
from saplex.text.cer import cer, edit_distance, normalize

KINDS = ("facts", "cer")
GATES = (3, 4)  # the gates that may read a sealed set (plan v2, section 8)
BATCH = 16  # the clips of one batch of transcripts
RATE = 24000  # of the clips of a stored set


def read(folder, gate) -> dict:
    """The index of the stored set in `folder`. A sealed set is refused unless `gate` is one of GATES."""
    index = json.loads(Path(folder, "index.json").read_text(encoding="utf-8"))
    if index["kind"] not in KINDS:
        raise ValueError(f"{folder} is a set of kind {index['kind']}, not one of {KINDS}")
    if index["split"] == "sealed" and gate not in GATES:
        raise PermissionError(f"{folder} is sealed: it is read at the gates {GATES} alone, not at gate {gate}")
    return index


def right(reply, answers) -> bool:
    """Whether `reply` has the fact in one of the ways `answers` it is written, both as `canon.fold` spells them."""
    text = canon.fold(reply)
    return any(canon.fold(way) in text for way in answers)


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
        rows.append(row | {"right": right(said[-1], check["answer"]), "reply": said[-1], "said": said})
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


def run(out, commit, deadline, lock, folders, gate, persona, size) -> dict:
    """Every stored set of `folders` through the thinker, which is loaded once: the numbers and the rows of each
    set, kept in `out`/result.json after each set (`commit` makes them durable). The weights are not hashed here:
    `scripts/fetch_models.py::verify` does that on a CPU (decision 0009)."""
    started = time.time()
    sets = [(folder, read(folder, gate)) for folder in folders]  # first: a set that may not be read ends the job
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

    for folder, index in sets:
        began, items = time.time(), index["items"]
        last = [item["checks"][0]["turn"] if index["kind"] == "facts" else 0 for item in items]
        clips = [
            [japanese.decode(Path(folder, clip["file"]).read_bytes())[0] for clip in item["clips"][: turn + 1]]
            for item, turn in zip(items, last, strict=True)
        ]
        found = facts(reply, items, clips, size) if index["kind"] == "facts" else heard(hear, items, clips)
        head = {key: index[key] for key in ("name", "kind", "group", "split", "variant")}
        result["sets"].append(head | {"folder": folder, "items": len(items), "seconds": time.time() - began} | found)
        result["seconds"]["job"] = time.time() - started
        Path(out, "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        commit()
    return result


def store(folder, index, speak):
    """Write the stored set `index` to `folder`: every clip as a mono 16-bit file of what `speak` gives for its
    text (the samples at RATE, as bytes), then the index. A set that is there is written again."""
    Path(folder, "clips").mkdir(parents=True, exist_ok=True)
    for item in index["items"]:
        for clip in item["clips"]:
            with wave.open(str(Path(folder, clip["file"])), "wb") as file:
                file.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                file.writeframes(speak(clip["text"]))
    Path(folder, "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
