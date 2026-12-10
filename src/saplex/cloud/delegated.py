"""A delegated turn end to end, offline (task M7-D1): the mouth and its head on one GPU, measured.

`main` is the child of the job of `scripts/delegate.py`, in the authors' Python (`saplex.cloud.paper.call`). One
engine is opened as it is served, with its head (`saplex.serve.engines.head`), and holds conversations at
real-time pace over the clips of stored dev sets: the head hears each turn of the user, writes its script, and the
mouth is fed it between two frames. The mouth is not trained to delegate, so a turn is delegated for it, ASKED
frames behind its last loud frame. What the mouth says behind a script is not judged.

Nothing of a conversation is kept but numbers, the ids and the text of the scripts.
"""

import json
import time
from pathlib import Path

import numpy as np

from saplex.cloud import colocate, japanese, profile_step
from saplex.eval import sets
from saplex.serve.engines import script
from saplex.serve.relay import MIC_PEAK

RATE, FRAME = profile_step.RATE, profile_step.FRAME
ASKED = 5  # frames behind the last loud frame of a turn at which it is delegated for the mouth: 0.4 s
REST_S = 9.0  # of quiet behind a turn: for the script, and for what the mouth says by itself
LENGTHS = (3.0, 8.0, 15.0)  # seconds of the turns of the rows that are timed, about
TURNS = 4  # turns of such a row
WORST = (31.5, 31.5, 20.0, 31.5)  # seconds of the turns that fill the cache of the head (`worst`)
FACTS = {"next": 8, "later": 4}  # items of the fact set by the distance of their fact
FREE_GB = 4.0  # of the device: with less behind the worst case, nothing else is run


def joined(clips, seconds, gap=0.16):
    """A turn of about `seconds`: whole clips of `clips` after one another, `gap` seconds apart, until they last
    `seconds` minus one or more. The clips that it took are removed from `clips`."""
    parts = []
    while clips and sum(map(len, parts)) < (seconds - 1) * RATE:
        parts += [clips.pop(0), np.zeros(int(gap * RATE), np.float32)]
    return np.concatenate(parts[:-1])


def laid(turns, first=2.0, rest=REST_S):
    """The user's channel of a conversation: the turns `turns` after `first` seconds, with `rest` seconds of
    digital silence behind each. Returns it and the last loud frame of every turn, as the engine judges them."""
    parts, ends = [np.zeros(int(first * RATE), np.float32)], []
    for turn in turns:
        frames = (sum(map(len, parts)) + len(turn) + FRAME - 1) // FRAME
        parts += [turn, np.zeros(int(rest * RATE), np.float32)]
        heard = np.concatenate(parts)[: frames * FRAME].reshape(-1, FRAME)
        ends.append(int(np.flatnonzero(np.abs(heard).max(1) > MIC_PEAK)[-1]))
    return np.concatenate(parts), ends


def held(engine, pcm, seed, asked=(), head=True):
    """One conversation of the open `engine` over `pcm`, every frame given when it is due
    (`profile_step.converse`), with the head unless `head` is False: the time before a frame is due is the
    head's (`PaperJaEngine.rest`). The turn is delegated behind every frame of `asked`. Returns what the
    conversation left, the milliseconds of every step and how late each began (and whether the head was `dead`
    at the last frame), and every position that the mouth was fed: the seconds since the first frame was due,
    and the token."""
    late, fed, first, dead, beside = [], [], [], [], engine.beside
    feed = beside.feed

    def wait(due):
        first.append(due)  # the first is when the first frame is due
        if len(first) - 2 in asked:
            beside.asked = True
        engine.rest(due - time.perf_counter())
        time.sleep(max(0.0, due - time.perf_counter()))
        late.append(1000 * (time.perf_counter() - due))
        dead[:] = [beside.dead]

    beside.feed = lambda token: (feed(token), fed.append((time.perf_counter(), token)))
    try:
        left, times, _ = profile_step.converse(engine, pcm, seed, {}, wait, head=head)
    finally:
        beside.feed = feed
    return left, {"step": times["step"], "late": late, "dead": dead[0]}, [(at - first[0], token) for at, token in fed]


def scripts(fed, ends, tokens) -> list[dict]:
    """The script behind each turn of a conversation: `fed` are the positions of `held`, `ends` the last loud
    frame of every turn. For each turn, the seconds from its end to the first token of its script and to
    CONFIRMED (None: never), the ids of the script and its text by the vocabulary `tokens`."""
    rows = []
    for end, after in zip(ends, [*ends[1:], float("inf")], strict=False):
        at = (end + 1) * FRAME / RATE
        mine = [(when - at, token) for when, token in fed if at <= when < (after + 1) * FRAME / RATE]
        words = [(when, token) for when, token in mine if token not in (script.SCRIPT, script.CONFIRMED)]
        confirmed = [round(when, 3) for when, token in mine if token == script.CONFIRMED]
        ids = [token for _, token in words]
        row = {"first": round(words[0][0], 3) if words else None, "confirmed": confirmed[0] if confirmed else None}
        rows.append(row | {"ids": ids, "text": japanese.text(tokens, ids)})
    return rows


def numbers(times) -> dict:
    """What the steps of the conversations `times` took, as `colocate.held` gives it: `step`, how `late` a step
    began, `done` (from the moment a frame is due to the end of its step) and how many were done a frame late."""
    steps = [ms for one in times for ms in one["step"]]
    late = [ms for one in times for ms in one["late"]]
    done = np.add(steps, late)
    found = {"steps": len(steps), "step": profile_step.spread(steps), "late": profile_step.spread(late)}
    return found | {"done": profile_step.spread(done), "over_80": int((done >= 80).sum())}


def middle(rows, key):
    """The median of `key` over the scripts `rows` that have it, and how many do."""
    found = sorted(row[key] for row in rows if row[key] is not None)
    return {"median": found[len(found) // 2] if found else None, "count": len(found), "of": len(rows)}


def same_position(engine) -> dict:
    """Whether a position of text leaves in the cache of the mouth what a step of the mouth's own graph leaves:
    the smallest cosine, over the layers, between the keys and between the values that the two write for one
    token behind the same cache; `floor` is the same between the mouth's graph and its tree without a graph (how
    far two ways of the same sums are apart in bfloat16). On the thread of the GPU, outside a conversation."""
    import torch

    mouth, found = engine._engine.thinker.eng, []
    ct, at = mouth._ct, int(mouth._ct.cache.get_seq_length())
    with torch.no_grad():
        vector = mouth.model.embed_tokens(torch.tensor([[script.SCRIPT]], device=ct.dev))
    tree = lambda: mouth.model.backbone(  # noqa: E731
        inputs_embeds=vector, attention_mask=ct.full_mask, past_key_values=ct.cache, use_cache=True
    )
    for write in (lambda: engine.beside.feed(script.SCRIPT), lambda: ct.step(vector), tree):
        with torch.no_grad():
            write()
        found.append([torch.stack([layer.keys[:, :, at], layer.values[:, :, at]]).float() for layer in ct.cache.layers])
        for layer in ct.cache.layers:
            layer.cumulative_length.fill_(at)
    fed, graph, eager = found

    def least(one, other):
        cosines = [
            torch.nn.functional.cosine_similarity(a.flatten(1), b.flatten(1)) for a, b in zip(one, other, strict=True)
        ]
        return round(float(torch.stack(cosines).min()), 5)

    return {"cosine": least(fed, graph), "floor": least(eager, graph)}


def main(out, questions, e11, facts, persona, deadline):
    """The engine as it is served, with its head, holds the conversations of every row of the result, and `out`
    gets `result.json` after each. The conversations of task M7-A5 over the audio files of `questions`: `alone`
    (before the head is built: what they left then, `differs_stored`), `off` and `unasked` (without the head and
    with a head that is never asked: what `alone` left, `differs`), and `off/after`, behind `worst`: delegated
    turns that fill the cache of the head, the most memory. Then, for every length of LENGTHS, turns of the dev
    set `e11` with the head hearing the turn while it is spoken (`prefill`) and without (`late`), and `facts/...`
    (the dev set `facts`: a fact of an earlier turn, asked for in a turn that is delegated). A row that fails
    has `error` and the next one runs; one that would pass `deadline` is left out."""
    import replay

    from saplex.eval import run
    from saplex.serve.engines.paper_ja import served

    out, result = Path(out), {"rows": {}}
    save = lambda: (out / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")  # noqa: E731
    talks = [[clip["pcm"] for clip in item["clips"]] for item in sets.load(sets.find(e11))["items"]]
    engine = served(replay.LIVE)  # the mouth alone: its head is built behind the first row, as `open` builds it
    began = time.perf_counter()
    engine.open()
    core, opened = engine._engine, time.perf_counter() - began
    # The conversations of task M7-A5, as `colocate.main` holds them: first the mouth alone.
    items = run.heard_items(questions, 3, profile_step.TURNS)
    heard = [profile_step.timeline(item["clips"], colocate.STORED_S) for item in items]
    alone, numbered = colocate.held(engine, heard)
    stored = Path(colocate.STORED)
    if stored.exists():
        numbered["differs_stored"] = profile_step.differences(json.loads(stored.read_text(encoding="utf-8")), alone)
    result["rows"]["alone"] = numbered
    save()
    began = time.perf_counter()
    engine._persona = persona
    core.run(engine._head)
    beside = engine.beside
    result |= {"open_s": round(opened + time.perf_counter() - began, 1), "memory": core.run(colocate.memory)}
    result |= {"prefix": beside.head.prefix, "graph": beside.head.graph is not None}
    markers = [script.DELEGATE, script.SCRIPT, script.CONFIRMED]
    result["markers"] = japanese.tokenizer().convert_ids_to_tokens(markers)  # as the decision names them
    result["budgets_ms"] = {kind: round(1000 * cost, 2) for kind, cost in beside.costs.items()}
    seen = {kind: [1000 * one for one in seconds] for kind, seconds in beside.seen.items() if seconds}
    result["open_ms"] = {kind: profile_step.spread(ms) | {"count": len(ms)} for kind, ms in seen.items()}
    every = []

    def row(name, pcms, ends=None, head=True, prefill=True, wanted=None):
        """A row of the result: the conversations `pcms`, with every turn that ends at a frame of `ends`
        delegated. Returns what the conversations left and the scripts of each."""
        if time.time() + sum(len(pcm) for pcm in pcms) / RATE + 10 * len(pcms) > deadline:
            result["rows"][name] = {"error": "left out: the deadline"}
            save()
            return None
        try:
            beside.prefill = prefill
            for seconds in beside.seen.values():  # the slices of this row alone
                seconds.clear()
            ends = ends or [[] for _ in pcms]
            found = []
            for k, (pcm, turn) in enumerate(zip(pcms, ends, strict=True)):
                found.append(held(engine, pcm, profile_step.SEED + k, {end + ASKED for end in turn}, head))
            written = [scripts(fed, turn, engine.tokens) for (_, _, fed), turn in zip(found, ends, strict=True)]
            times = [one for _, one, _ in found]
            every.extend(times if any(ends) else [])
            numbered = numbers(times) | {"memory": core.run(colocate.memory), "dead": sum(one["dead"] for one in times)}
            numbered["slice_ms"] = {
                kind: profile_step.spread([1000 * one for one in seconds]) | {"count": len(seconds)}
                for kind, seconds in beside.seen.items()
                if seconds
            }
            if wanted is not None:
                numbered["differs"] = profile_step.differences(wanted, [left for left, _, _ in found])
            flat = [one for rows in written for one in rows]
            if flat:
                numbered |= {
                    "first_s": middle(flat, "first"),
                    "confirmed_s": middle(flat, "confirmed"),
                    "scripts": written,
                }
                numbered["tokens"] = sorted(len(one["ids"]) for one in flat)
            result["rows"][name] = numbered
            save()
            return [left for left, _, _ in found], written
        except Exception as error:  # a row that fails does not end the job
            result["rows"][name] = {"error": f"{type(error).__name__}: {error}"[:600]}
            save()
            return None

    try:
        result["position"] = core.run(same_position, engine)
    except Exception as error:
        result["position"] = {"error": f"{type(error).__name__}: {error}"[:600]}
    row("off", heard, head=False, wanted=alone)
    row("unasked", heard, wanted=alone)
    # The most memory: the longest turns behind a full cache of the head, while the mouth holds its own.
    clips = [clip for talk in talks for clip in talk]
    worst = [joined(clips, seconds + 1)[: int(seconds * RATE)] for seconds in WORST]
    pcm, ends = laid(worst)
    row("worst", [pcm], [ends])
    free = core.run(colocate.memory)["free"]
    if free < FREE_GB:
        result["stopped"] = f"{free} GB are free on the device behind the worst case"
        save()
        return engine.close()
    row("off/after", heard, head=False, wanted=alone)
    kept, pools = {}, iter(talks)
    for seconds in LENGTHS:
        turns = [joined(next(pools) + next(pools), seconds) for _ in range(TURNS)]  # of two conversations each
        result.setdefault("turn_s", {})[f"{seconds:g}"] = [round(len(turn) / RATE, 2) for turn in turns]
        pcm, ends = laid(turns)
        for name, prefill in (("prefill", True), ("late", False)):
            found = row(f"{seconds:g}s/{name}", [pcm], [ends], prefill=prefill)
            kept[name] = found and [one["ids"] for one in found[1][0]]
        if kept["prefill"] and kept["late"]:
            result.setdefault("same_ids", {})[f"{seconds:g}"] = kept["prefill"] == kept["late"]
    # A fact of an earlier turn: every clip of an item is a turn, and the one of its check is delegated.
    index = sets.load(sets.find(facts))
    for distance, count in FACTS.items():
        asked = [item for item in index["items"] if item["checks"][0]["distance"] == distance][:count]
        last = [item["checks"][0]["turn"] for item in asked]
        pairs = [
            laid([clip["pcm"] for clip in item["clips"][: turn + 1]], rest=6.0)
            for item, turn in zip(asked, last, strict=True)
        ]
        found = row(f"facts/{distance}", [pcm for pcm, _ in pairs], [ends[-1:] for _, ends in pairs])
        for item, (one,) in zip(asked, found[1] if found else [], strict=False):
            check = item["checks"][0]
            noted = {"id": item["id"], "type": check["type"], "right": sets.right(one["text"], check["answer"])}
            result["rows"][f"facts/{distance}"].setdefault("items", []).append(noted)
    result["delegated"] = numbers(every) if every else None
    save()
    engine.close()


def inside(pcm, ends) -> int:
    """How often the user pauses for `script.END` frames or more inside a turn of `pcm` (`laid`, with the last loud
    frame of every turn in `ends`): a turn of the rule ends there, and the user goes on."""
    loud = np.flatnonzero(np.abs(pcm[: pcm.size // FRAME * FRAME].reshape(-1, FRAME)).max(1) > MIC_PEAK)
    return sum(int(b - a) > script.END and a not in ends for a, b in zip(loud, loud[1:], strict=False))


def stopped(out, facts, persona, deadline):
    """Decision 0125 on the engine as it is served, with its head: every item of the dev fact sets `facts` is a
    conversation (each clip up to its check a turn, the last one delegated) that is held as the code was
    (`before`: a user who speaks behind a turn that has ended opens a new one, whatever its script) and as it is
    (`after`). `out` gets `result.json` after every item: how often the user pauses inside its turns (`inside`)
    and, each way, the script of the checked turn (`scripts`) and whether it has the fact (`right`). Two items
    with such a pause, then one without, the sets in turn, until `deadline`. An item that fails has `error`."""
    import replay

    from saplex.serve.engines.paper_ja import served

    waiting, items, rule = {True: [], False: []}, [], script.advance
    for name in facts:
        for at, item in enumerate(sets.load(sets.find(name))["items"]):
            check = item["checks"][0]
            pcm, ends = laid([clip["pcm"] for clip in item["clips"][: check["turn"] + 1]], rest=6.0)
            pcm = np.concatenate([pcm, np.zeros(int((REST_S - 6.0) * RATE), np.float32)])  # for the longest script
            row = {"set": name, "id": item["id"], "type": check["type"], "pauses": inside(pcm, ends)}
            waiting[row["pauses"] > 0].append((at, row, pcm, ends[-1], check["answer"]))
    queue = [sorted(rows, key=lambda one: one[0]) for rows in (waiting[True], waiting[False])]
    engine = served(replay.LIVE, head=persona)
    engine.open()
    ways = {"before": lambda turn, loud, asked, done: rule(turn, loud, asked, True), "after": rule}
    try:
        while any(queue):
            for _, row, pcm, end, answer in queue[0][:2] + queue[1][:1]:
                if time.time() + 2 * (len(pcm) / RATE + 10) > deadline:
                    return
                try:
                    for way, script.advance in ways.items():  # the rule of `Beside.hear` for this conversation
                        _, times, fed = held(engine, pcm, profile_step.SEED, {end + ASKED})
                        (one,) = scripts(fed, [end], engine.tokens)
                        row[way] = one | {"right": sets.right(one["text"], answer), "dead": times["dead"]}
                except Exception as error:  # an item that fails does not end the job
                    row["error"] = f"{type(error).__name__}: {error}"[:600]
                items.append(row)
                Path(out, "result.json").write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
            del queue[0][:2], queue[1][:1]
    finally:
        script.advance = rule
        engine.close()
