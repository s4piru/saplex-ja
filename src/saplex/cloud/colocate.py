"""The head on the GPU of the mouth, measured (task M7-A6): what the mouth's step costs while the head writes.

`main` is the child of the job of `scripts/colocate.py`, in the authors' Python (`saplex.cloud.paper.call`). One
engine is opened as it is served and holds the conversations of `saplex.cloud.profile_step` (fixed questions,
fixed seeds, every frame given when it is due after a sleep), first alone, then with a head on its thinker
(`saplex.serve.engines.head`) that is idle, then with one that answers one user turn after another without a
pause, in the ways of WAYS. What the mouth feeds, samples, says and sounds must be the same every time.

The turns of the head are cut from the speech of the same audio files, at 16 kHz. Nothing of a conversation or
of a turn is kept but numbers, the ids and the text of the answers.
"""

import json
import statistics
import subprocess
import threading
import time
from functools import partial
from itertools import cycle
from pathlib import Path

import numpy as np

from saplex.cloud import japanese, paper, profile_step
from saplex.serve.engines import head as heads

STORED, STORED_S = "/runs/M7-A5/20261209T043428Z/outputs.json", 60.0  # what the conversations left in task M7-A5
WARM = 375  # frames of the conversation in which the slices are timed for the budgets
TURNS = ((5.0, 0.0), (15.0, 0.0), (5.0, 7.0), (15.0, 20.0))  # the user turns: seconds, and where the speech is cut
MOST = 40  # tokens of an answer
GROUPS = (4, 8, 12, 16, 24, 48)  # layers in a slice, for the table of costs
# How the head is given its slices while the mouth converses: `one`, a slice a frame; `fit`, what `fill` lets
# start; `eager`, the same without the graph of the token step; `thread`, no slices: the head runs on a thread
# and a CUDA stream of its own, without the graph, as fast as it can.
WAYS = ("one", "fit", "eager", "thread")
GB_PER_TOKEN = 0.0755  # what the library's own generation gathers for a token of a long prompt (the authors')


def speech(folder, seconds):
    """The first `seconds` seconds of the audio files of `folder` after one another, mono at 16 kHz."""
    parts, have = [], 0
    for file in sorted(path for path in Path(folder).iterdir() if path.suffix in (".wav", ".mp3")):
        command = ["ffmpeg", "-v", "error", "-i", str(file), "-f", "f32le", "-ac", "1", "-ar", "16000", "-"]
        parts.append(np.frombuffer(subprocess.run(command, check=True, capture_output=True).stdout, np.float32))
        have += parts[-1].size
        if have >= 16000 * seconds:
            break
    return np.concatenate(parts)[: int(16000 * seconds)]


def memory() -> dict:
    """The memory of the GPU in GB: what the allocator holds now and held at most since the last call, and what
    the device has free; and `graphs`, how many graphs were compiled in this process so far."""
    import torch
    from torch._dynamo.utils import counters

    free, whole = torch.cuda.mem_get_info()
    found = {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved()}
    found |= {"peak_allocated": torch.cuda.max_memory_allocated(), "peak_reserved": torch.cuda.max_memory_reserved()}
    torch.cuda.reset_peak_memory_stats()
    found = {key: round(value / 1e9, 2) for key, value in (found | {"free": free, "device": whole}).items()}
    return found | {"graphs": counters["stats"]["unique_graphs"]}


class Load:
    """The head at work without a pause: it answers the turns `turns` (waves) after one another, for ever.

    `give(due)` is what the mouth's thread calls between two steps. `seen` has the seconds of every slice by its
    kind, `frames` the slices of every call, `answers` a row for every answer that ended: its turn, the seconds
    to its first token and to its end, and its ids.
    """

    def __init__(self, head, turns, costs, one=False):
        self.head, self.costs, self.one = head, costs, one
        self._turns, self._job, self._kind = cycle(enumerate(turns)), None, None
        self.seen, self.frames, self.answers = {kind: [] for kind in heads.KINDS}, [], []

    def _slices(self, turn, wave):
        """`Head.answer` for `wave`, with every slice timed."""
        job, began, first = self.head.answer(wave, MOST), time.perf_counter(), None
        kind = next(job, None)
        while kind is not None:
            yield kind
            start = time.perf_counter()
            after = next(job, None)
            self.seen[kind].append(time.perf_counter() - start)
            if first is None and self.head.written:
                first = time.perf_counter() - began
            kind = after
        row = {"turn": turn, "first": first, "end": time.perf_counter() - began, "ids": list(self.head.written)}
        self.answers.append(row)

    def once(self):
        """One answer to its end, at once."""
        for _ in self._slices(*next(self._turns)):
            pass

    def give(self, due):
        """The slices of `fill` until `due`; with `one`, one slice."""
        done = sum(map(len, self.seen.values()))
        while True:
            if self._kind is None:
                self._job = self._slices(*next(self._turns))
                self._kind = next(self._job)
            # With `one`, the clock of `fill` is read once: no second slice starts.
            clock = partial(next, iter((time.perf_counter(),)), float("inf")) if self.one else time.perf_counter
            self._kind = heads.fill(self._job, self._kind, due, self.costs, clock)
            if self._kind is not None or self.one:
                break
        self.frames.append(sum(map(len, self.seen.values())) - done)

    def numbers(self, seconds, alone=None) -> dict:
        """What the head did: its answers and tokens, the tokens a second while it writes, the seconds from the
        end of a turn to the first token and to the fortieth (worked out from the first and the rate) by the
        length of the turn (`seconds` of each turn), the slices of a call, the milliseconds of the slices by kind
        and how many took longer than `costs` allows, and whether every answer has the ids of `alone`."""
        rows = [row for row in self.answers if len(row["ids"]) > 1]
        rate = [(len(row["ids"]) - 1) / (row["end"] - row["first"]) for row in rows]
        found = {"answers": len(self.answers), "tokens": sum(len(row["ids"]) for row in self.answers)}
        found["tokens_s"] = round(statistics.median(rate), 1) if rate else None
        first, forty = {}, {}
        for row, one in zip(rows, rate, strict=True):
            first.setdefault(f"{seconds[row['turn']]:g}", []).append(row["first"])
            forty.setdefault(f"{seconds[row['turn']]:g}", []).append(row["first"] + 39 / one)
        found["first_s"] = {length: round(statistics.median(values), 2) for length, values in sorted(first.items())}
        found["forty_s"] = {length: round(statistics.median(values), 2) for length, values in sorted(forty.items())}
        if self.frames:
            found["slices"] = {"p50": statistics.median(self.frames), "max": max(self.frames)}
        found["slice_ms"] = {kind: profile_step.spread(1000 * np.asarray(s)) for kind, s in self.seen.items() if s}
        found["over"] = {kind: sum(one > self.costs[kind] for one in s) for kind, s in self.seen.items() if s}
        if alone is not None:
            found["same"] = all(row["ids"] == alone[row["turn"]] for row in self.answers)
        return found


def held(engine, heard, give=None):
    """The conversations `heard` of the open `engine`, every frame given when it is due, after a sleep; before
    the sleep, `give(due)` runs on the thread of the GPU. Returns what the conversations left and the numbers:
    the milliseconds of the steps (`step`), how late a step began (`late`) and how long after its frame was due
    it ended (`done`, and `over_80`, how often that was a frame or more), the mean reading of the GPU's use
    (`busy`) and its memory (`memory`)."""
    core, late = engine._engine, []

    def wait(due):
        if give:
            core.run(give, due)
        time.sleep(max(0.0, due - time.perf_counter()))
        late.append(1000 * (time.perf_counter() - due))

    core.run(memory)
    with profile_step.watching() as busy:
        found = [profile_step.converse(engine, pcm, profile_step.SEED + k, {}, wait) for k, pcm in enumerate(heard)]
    steps = [ms for _, times, _ in found for ms in times["step"]]
    done = np.add(steps, late)
    numbers = {"step": profile_step.spread(steps), "late": profile_step.spread(late)}
    numbers |= {"done": profile_step.spread(done), "over_80": int((done >= 80).sum())}
    numbers |= {"busy": round(float(np.mean(busy)), 1) if busy else None, "memory": core.run(memory)}
    return [left for left, _, _ in found], numbers


def build(engine, persona, graph):
    """The head on the thinker of the open `engine` (on the thread of the GPU), and what it took: the seconds,
    the memory, and the GB of the weights that a head of its own would hold again."""
    from transformers import WhisperFeatureExtractor

    from saplex.cloud import volume

    lm = engine._engine.thinker.eng.model._lm
    extractor = WhisperFeatureExtractor.from_pretrained(japanese.REPO, revision=volume.MODELS[japanese.REPO])
    memory()
    began = time.perf_counter()
    head = heads.Head(lm, japanese.tokenizer(), extractor, persona)
    head.open(graph)
    size = lambda module: round(sum(p.numel() * p.element_size() for p in module.parameters()) / 1e9, 2)  # noqa: E731
    wrapped = [m.base for m in lm.model.modules() if hasattr(m, "base") and hasattr(m, "A")]
    weights = {"thinker": size(lm), "text": size(lm.model), "wrapped": round(sum(map(size, wrapped)), 2)}
    found = {"seconds": round(time.perf_counter() - began, 1), "prefix": head.prefix, "graph": head.graph is not None}
    return head, found | {"memory": memory(), "weights_gb": weights}


def costs(head, turns, seconds) -> dict:
    """What the slices of an answer cost when the head works alone, in milliseconds (median, longest, count):
    for every turn, by the layers of a slice (GROUPS, without the graph), then with the graph."""
    found, graph = {}, head.graph
    for layers in (*GROUPS, None):
        head.layers, head.graph = (layers, None) if layers else (heads.LAYERS, graph)
        for wave, length in zip(turns, seconds, strict=True):
            load = Load(head, [wave], {})
            load.once()
            ms = {kind: [1000 * one for one in s] for kind, s in load.seen.items() if s}
            row = {kind: [round(statistics.median(s), 2), round(max(s), 2), len(s)] for kind, s in ms.items()}
            found[f"{length:g}s/{layers or 'graph'}"] = row
    return found


def library(head, wave, ids) -> dict:
    """The answer to `wave` by the library's own generation on the head's tree, in one go, if the memory that it
    gathers is free: whether its ids are `ids`, those of the head."""
    import torch

    counts, audio = japanese.features(head.lm, head.extractor, [wave])
    sound = "<|audio_start|>" + "<|audio_pad|>" * counts[0] + "<|audio_end|>"
    prompt = head.tok(japanese.chat_prompt(head.persona, sound))["input_ids"]
    need = 1.3 * GB_PER_TOKEN * len(prompt)
    have = (torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 1e9
    if have < need:
        return {"skipped": f"{need:.1f} GB needed, {have:.1f} GB free"}
    written = japanese.generate(head.lm, head.tok, [prompt], audio, max_new_tokens=MOST)[0]
    written = [token for token in written if token not in (japanese.END, japanese.PAD)]
    return {"same": written == ids, "ids": written, "memory": memory()}


def main(out, folder, conversations, seconds, persona, deadline, pack="", ways=WAYS):
    """The engine as it is served holds `conversations` conversations of `seconds` seconds for each row of the
    result, and `out` gets `result.json` after every row: `alone`, `idle` and those of WAYS that `ways` names,
    each with the numbers of `held`, `differs` (where its conversations differ from those of `alone`) and, for a
    way, `head` (`Load.numbers`). A row that fails has `error` and the next one runs; one that would pass
    `deadline` is left out; one that `out` has from a run that ended early is kept and not measured again.
    `head` has what the head took to build, `costs` the table of `costs`, `budgets` what `fill` allowed. With
    `pack`, the folder of a pack, the engine serves the thinker of that pack (`paper.profile`)."""
    import replay

    from saplex.eval import run
    from saplex.serve.engines.paper_ja import served

    out = Path(out)
    kept = {name: out / f"{name}.json" for name in ("result", "outputs")}
    before, wanted = (json.loads(file.read_text(encoding="utf-8")) if file.exists() else None for file in kept.values())
    result = {"frames": int(seconds * profile_step.RATE) // profile_step.FRAME, "rows": {}}
    save = lambda: kept["result"].write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")  # noqa: E731
    items = run.heard_items(folder, conversations, profile_step.TURNS)
    heard = [profile_step.timeline(item["clips"], seconds) for item in items]
    lengths = [length for length, _ in TURNS]
    spoken = speech(folder, max(length + at for length, at in TURNS))
    turns = [spoken[int(16000 * at) : int(16000 * (at + length))] for length, at in TURNS]
    engine = served(paper.profile(pack, out) if pack else replay.LIVE)
    began = time.perf_counter()
    engine.open()
    core = engine._engine
    result |= {"open_s": round(time.perf_counter() - began, 1), "memory": core.run(memory)}

    def row(name, give=None, load=None, alone=None, part=heard):
        """A row of the result: the conversations `part` with `give` between the steps."""
        nonlocal wanted
        if before and "error" not in before["rows"].get(name, {"error": "none"}):
            result["rows"][name] = before["rows"][name]
            return save()
        if time.time() + len(part) * (seconds + 5) > deadline:
            result["rows"][name] = {"error": "left out: the deadline"}
            return save()
        try:
            left, numbers = held(engine, part, give)
            if wanted is None:
                wanted = left
                kept["outputs"].write_text(json.dumps(wanted, ensure_ascii=False), encoding="utf-8")
                if seconds == STORED_S and not pack and Path(STORED).exists():
                    stored = json.loads(Path(STORED).read_text(encoding="utf-8"))
                    numbers["differs_stored"] = profile_step.differences(stored, left)
            numbers["differs"] = profile_step.differences(wanted, left)
            if load:
                numbers["head"] = load.numbers(lengths, alone)
            result["rows"][name] = numbers
        except Exception as error:  # a row that fails does not end the job
            result["rows"][name] = {"error": f"{type(error).__name__}: {error}"[:600]}
        save()

    row("alone")
    head = None
    for graph in (True, False):  # without the graph if it cannot be built
        try:
            head, result["head"] = core.run(build, engine, persona, graph)
            break
        except Exception as error:
            result["head_error"] = f"{type(error).__name__}: {error}"[:600]
    save()
    if head is None:
        return engine.close()
    graph, free = head.graph, dict.fromkeys(heads.KINDS, 0.0)  # `free`: every slice may start
    try:
        # The longest turn first, alone: the most memory that an answer takes, before anything long.
        core.run(Load(head, [turns[1]], free).once)
        result["worst"] = core.run(memory)
        save()
        result["costs"] = core.run(costs, head, turns[:2], lengths[:2])
    except Exception as error:
        result["errors"] = [f"costs: {type(error).__name__}: {error}"[:600]]
    save()
    row("idle")
    alone, budgets = {}, {}
    for name in ("graph", "eager") if graph else ("eager",):
        if name not in {"eager" if way == "eager" else "graph" for way in ways if way != "thread"}:
            continue
        # The answers of the head alone, then what a slice costs between two steps of the mouth.
        head.layers, head.graph = heads.LAYERS, graph if name == "graph" else None
        try:
            first = Load(head, turns, free)
            for _ in turns:
                core.run(first.once)
            alone[name] = {one["turn"]: one["ids"] for one in first.answers}
            warm = Load(head, turns, free)
            held(engine, [heard[0][: WARM * profile_step.FRAME]], warm.give)
            budgets[name] = heads.budgets({kind: s for kind, s in warm.seen.items() if s})
        except Exception as error:
            result.setdefault("errors", []).append(f"{name}: {type(error).__name__}: {error}"[:600])
    for name, one in budgets.items():
        result.setdefault("budgets_ms", {})[name] = {kind: round(1000 * s, 2) for kind, s in one.items()}
    for name, one in alone.items():
        result.setdefault("answers", {})[name] = [japanese.text(engine.tokens, one[turn]) for turn in sorted(one)]
    if len(alone) == 2:
        result["answers_same"] = alone["graph"] == alone["eager"]
    save()
    for way in WAYS[:3]:
        name = "eager" if way == "eager" else "graph"
        if way in ways and name in budgets:
            head.layers, head.graph = heads.LAYERS, graph if name == "graph" else None
            load = Load(head, turns, budgets[name], one=way == "one")
            row(way, load.give, load, alone[name])
    if "eager" in alone:
        try:
            result["library"] = core.run(library, head, turns[0], alone["eager"][0])
        except Exception as error:
            result["library"] = {"error": f"{type(error).__name__}: {error}"[:600]}
        save()
    if "thread" not in ways:
        return engine.close()
    # Last, for a failure here may end the process: the head on a thread and a CUDA stream of its own.
    import torch

    head.layers, head.graph = GROUPS[-1], None
    apart, stop = Load(head, turns, free), threading.Event()

    def work():
        try:
            with torch.cuda.stream(torch.cuda.Stream()):
                while not stop.is_set():
                    apart.give(time.perf_counter() + 0.05)
        except Exception as error:
            stop.set()
            result["thread_error"] = f"{type(error).__name__}: {error}"[:600]

    worker = threading.Thread(target=work)
    worker.start()
    try:
        row("thread", part=heard[:1])
    finally:
        stop.set()
        worker.join()
    if "error" not in result["rows"]["thread"]:
        result["rows"]["thread"]["head"] = apart.numbers(lengths, alone.get("eager"))
    save()
    engine.close()
