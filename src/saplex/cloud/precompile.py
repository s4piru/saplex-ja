"""The compiler's cache of the served engine, built and checked offline (task M7-C7).

`build` runs in the container of the job of `scripts/precompile.py`: two starts of the engine with its head, each a
process of the authors' Python (`main`, through `saplex.cloud.paper.call`). The first compiles its steps and saves
their cache (`saplex.serve.engines.compiled`) in the container, and builds the head in `open`, as before. The second
loads the cache and starts as the worker does: the mouth, a conversation before the head is built (WINDOW), then
the rest of the head. Both hold the check, CHECK: conversations and an answer of the head with fixed questions and
seeds, and WINDOW, which asks for the head in the second start and has the head off in the first. The cache goes to
the volume only if the second start left what the first left.

Nothing of a conversation is kept but its tokens, its codes, a hash of its sound and the times of its steps. The
job keeps the host it ran on beside them (`upstream.host`): the outputs vary between containers.
"""

import json
import math
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from saplex.cloud import paper, upstream

LEAN = 20.0  # on the logit of the token that delegates, in the conversation whose mouth is to delegate every turn
# The conversations of the check: whether with the head, what the token that delegates gains, and whether every
# frame is given when it is due (the times of its steps count) or the head gets all its time before each step
# (what it writes and what the mouth is fed never depend on the clock).
CHECK = {"head": (True, 0.0, False), "delegated": (True, LEAN, False), "mouth": (False, 0.0, True)}
WINDOW = "window"  # the conversation that asks for the head before it is built, paced; the questions after CHECK
SHARES = (10, 20, 40, 100)  # of the turns of noise, for the budgets that fewer of them would have set
SAME = ("outputs", "written")  # what a start with the cache must leave as the one that compiled


@contextmanager
def fed(engine):
    """For `profile_step.converse`: what the mouth was fed and how often it delegated, read behind the last step,
    before the conversation ends."""
    noted = {}
    yield noted
    noted |= {"scripts": [list(pair) for pair in engine.fed], "delegated": engine.delegated}


def written(engine, wave, rate) -> list:
    """The ids of the head's answer to the turn `wave`, on the thread of the GPU: its compiled step, alone."""
    from saplex.serve.engines import head as heads

    head = engine.beside.head

    def answer():
        head.forget()
        for _ in head.answer(wave, heads.MOST, rate):
            pass
        return list(head.written)

    return engine._engine.run(answer)


def noise(beside) -> dict:
    """What the turns of noise of `open` left (`head.Beside.warm`): the budget of every kind of slice in ms, how
    many slices were timed and the seconds they took together, and the budgets that the first SHARES percent of
    the slices of each kind would have set."""
    from saplex.serve.engines import head as heads

    seen = {kind: list(seconds) for kind, seconds in beside.seen.items() if seconds}
    ms = lambda costs: {kind: round(1000 * cost, 2) for kind, cost in costs.items()}  # noqa: E731
    first = {share: {kind: s[: max(1, len(s) * share // 100)] for kind, s in seen.items()} for share in SHARES}
    found = {"costs": ms(beside.costs), "slices": {kind: len(s) for kind, s in seen.items()}}
    found |= {"seconds": round(sum(map(sum, seen.values())), 1)}
    return found | {"budgets": {share: ms(heads.budgets(some)) for share, some in first.items()}}


def paced(due):
    """For `profile_step.converse`: a frame is given when it is due."""
    time.sleep(max(0.0, due - time.perf_counter()))


def check(engine, items, seconds) -> dict:
    """CHECK on the open engine, with the questions `items` (`run.heard_items`, three turns of each conversation of
    `seconds` seconds) and fixed seeds, then the head's answer to the first turn. Returns the `outputs` of the
    conversations (what `profile_step.converse` leaves, the scripts the mouth was fed, its delegations), `steps`
    (the spread of their step times in ms) and `written`."""
    from saplex.cloud import profile_step

    found = {"outputs": {}, "steps": {}}
    for k, (item, (name, (head, lean, clock))) in enumerate(zip(items[: len(CHECK)], CHECK.items(), strict=True)):
        engine.tune(delegate=lean)
        wait = paced if clock else lambda due: engine.rest(math.inf)
        heard = profile_step.timeline(item["clips"], seconds)
        left, times, noted = profile_step.converse(engine, heard, profile_step.SEED + k, {}, wait, fed, head=head)
        found["outputs"][name] = left | noted
        found["steps"][name] = profile_step.spread(times["step"])
    engine.tune()
    turn = items[0]["clips"][0][: 8 * profile_step.RATE]
    return found | {"written": written(engine, turn, profile_step.RATE)}


def main(out, root, save, profile, persona, pack, folder, seconds):
    """One start and the check. `profile` is the served profile, `persona` the head's system message, `pack` the
    head pack or None, `folder` has the audio files of the questions (three for each conversation of `seconds`
    seconds). The cache of the process's key below `root` is loaded if it is there; with `save`, what this
    process compiled is written there behind the check, and the head is built in `open`; without it the
    conversation WINDOW runs before the rest of the head is built. The phases of the start are printed as the
    worker prints them. `out` gets: the `key`, the `outputs` of the conversations (what `profile_step.converse`
    leaves, the scripts the mouth was fed, its delegations), `written`, `steps` (the spread of the step times in
    ms), `pieces` (of the head built behind: how many, their seconds, the longest in ms), `noise`, `graphs` (how
    many graphs torch found in its cache and how many it compiled) and `bytes`, the size of the cache that was
    written."""
    from torch._dynamo.utils import counters

    from saplex.cloud import profile_step
    from saplex.eval import run
    from saplex.serve import paper_worker
    from saplex.serve.engines import compiled
    from saplex.serve.engines.paper_ja import served

    began = time.monotonic()
    engine = served(profile, head=persona)
    engine.head_pack = pack
    items = run.heard_items(folder, len(CHECK) + 1, 3)
    found = {"key": compiled.key(profile), "outputs": {}, "steps": {}, "pieces": None}
    with paper_worker.phases(paper_worker.POINTS, began) as mark:
        mark(compiled.load(profile, root)[1])
        engine.open(later=not save)
        mark("the engine is open")
        # The head is asked for while it is built, and runs off: as in the start that built it, with the head off.
        heard, seed = profile_step.timeline(items[len(CHECK)]["clips"], seconds), profile_step.SEED + len(CHECK)
        left, times, noted = profile_step.converse(engine, heard, seed, {}, paced, fed, head=engine.beside is None)
        found["outputs"][WINDOW], found["steps"][WINDOW] = left | noted, profile_step.spread(times["step"])
        if not save:
            pieces, more = [], True
            while more:
                piece = time.perf_counter()
                more = engine.build()
                pieces.append(time.perf_counter() - piece)
            found["pieces"] = {"count": len(pieces), "seconds": round(sum(pieces), 1)}
            found["pieces"]["longest_ms"] = round(1000 * max(pieces), 1)
            mark("the head is built")
    found["noise"] = noise(engine.beside)
    checked = check(engine, items, seconds)
    found["outputs"] |= checked["outputs"]
    found["steps"] |= checked["steps"]
    found["written"] = checked["written"]
    graphs = counters["inductor"]
    found["graphs"] = {"cached": graphs["fxgraph_cache_hit"], "compiled": graphs["fxgraph_cache_miss"]}
    found["bytes"] = compiled.save(profile, root).stat().st_size if save else None
    Path(out).write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")


def build(out, published, args, deadline, commit) -> dict:
    """The job: `main` with `args` in a process that compiles and saves, then in one that loads what the first
    saved. Returns, and writes to `out`/result.json after each (`commit` makes it durable): for `compiled` and
    `loaded` the `phases` of the start (as `paper.cold` has them) and what `main` found without the outputs,
    which are in `out`/<name>.json; `same`, whether both left the same (SAME); and `published`, the file of the
    cache below the folder `published`, where it is copied only if `same`, whole or not at all; and `host`, the
    host of both starts."""
    out, work = Path(out), Path(tempfile.mkdtemp())
    out.mkdir(parents=True, exist_ok=True)
    found, kept = {"host": upstream.host()}, {}
    for name, save in (("compiled", True), ("loaded", False)):
        one = args | {"out": str(out / f"{name}.json"), "root": str(work), "save": save}
        printed, _ = paper.call("precompile", one, deadline)
        kept[name] = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
        found[name] = {key: part for key, part in kept[name].items() if key not in SAME}
        found[name]["phases"] = [[phase, *map(float, seconds)] for phase, *seconds in paper.PHASE.findall(printed)]
        (out / "result.json").write_text(json.dumps(found), encoding="utf-8")
        commit()
    found["same"] = all(kept["compiled"][part] == kept["loaded"][part] for part in SAME)
    if found["same"]:
        file = Path(published, f"{kept['compiled']['key']}.bin")
        file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / file.name, file.with_suffix(".part"))
        file.with_suffix(".part").replace(file)
        found["published"] = str(file)
    (out / "result.json").write_text(json.dumps(found), encoding="utf-8")
    commit()
    return found
