"""A plan of evaluations in one open engine (docs/spec/06-evaluation.md, "Plans"): stored sets (`saplex.eval.sets`)
and the modes over the records of `dev`, each under its own settings of the engine, one after the other.

`main` runs in the cloud job of `saplex.eval.run.main`, which calls it."""

import json
import time
from pathlib import Path

import numpy as np

from saplex.eval import chain, headed, outcomes, overlap, run, scoring, sets, tasks
from saplex.serve.engines.paper_step import Stuck

TURNS = 5  # questions of a conversation of the mode E11
CHAINS, PLAIN = ("e11", "facts", "E11"), ("E3", "E4", "E5")  # the kinds of conversations; those that share traces
SCORES = {"E1": (scoring.e1, outcomes.single), "E3": (scoring.e3, outcomes.single)}  # of a kind in capitals
SCORES |= {
    "E2": (overlap.e2, outcomes.monologue),
    "E4": (overlap.e4, outcomes.barged),
    "E5": (overlap.e5, outcomes.backed),
}


def heard(clip, before, after) -> tuple[np.ndarray, int]:
    """What the engine hears of a stored clip: `before` frames of digital silence, the clip, filled up to a whole
    frame, and `after` frames of silence. And the last frame of the clip in it."""
    frames = -(-clip.size // tasks.FRAME)
    pcm = np.zeros((before + frames + after) * tasks.FRAME, np.float32)
    pcm[before * tasks.FRAME : before * tasks.FRAME + clip.size] = clip
    return pcm, before + frames - 1


def stored(index, count) -> tuple[list[dict], object]:
    """`count` items of the loaded set `index`, spread over it (None: all), as the engine runs them, and for a set
    of `e4` what makes the interrupted items of their traces. A conversation (`e11`, `facts`) has its `clips` and
    `checks`. An item of `e4` is its question as an item of E3 in silence, with 8 s behind it; the barge-in is
    spoken into its answer as `overlap` does it for a record. An item of `e2` is its monologue as `tasks.monologue`
    gives one, with the frames of its clause ends. An item of `e1` is its clip, a turn with a pause of its own, as an
    item of E1: after LEAD frames of silence, with the room tone behind it as `tasks.item` has it (AFTER frames),
    the frames of its speech and of its pause."""
    from saplex.cloud import japanese

    kind, made = index["kind"], []
    for item in japanese.spread(index["items"], count) if count else index["items"]:
        clips = [clip["pcm"] for clip in item["clips"]]
        if kind in CHAINS:
            made.append({"id": item["id"], "clips": clips, "checks": item["checks"]})
        elif kind == "e4":
            pcm, end = heard(clips[0], chain.LEAD, chain.TAIL)
            barge = heard(clips[1], 0, 0)[0]
            made.append({"id": item["id"], "pcm": pcm, "start": chain.LEAD, "end": end, "pause": None, "barge": barge})
        elif kind == "e1":
            pcm, _ = heard(clips[0], chain.LEAD, tasks.AFTER)
            start, end, first, last = (
                chain.LEAD + int(second / scoring.SECONDS)
                for second in (*item["clips"][0]["speech"], *item["clips"][0]["pause"])
            )
            made.append({"id": item["id"], "pcm": pcm, "start": start, "end": end, "pause": [first, last]})
        elif kind == "e2":
            pcm, end = heard(clips[0], tasks.BEFORE, tasks.AFTER)
            ends = [tasks.BEFORE + int(second / scoring.SECONDS) for second in item["clips"][0]["clauses"]]
            made.append({"id": item["id"], "pcm": pcm, "start": tasks.BEFORE, "end": end, "clauses": ends})
        else:
            raise ValueError(f"set {index['name']!r}: the engine runs no set of the kind {kind}")

    def interrupted(traces):
        return [
            tasks.overlapped(item, item["barge"], item["id"]) | {"until": overlap.answer(trace)[1]}
            for item, trace in zip(made, traces, strict=True)
            if overlap.interruptible(trace)
        ]

    return made, interrupted if kind == "e4" else None


def recorded(mode, folders, count, bank, read) -> tuple[list[dict], object]:
    """`count` items of the mode `mode` from the records of `dev` in `folders`, as `saplex.eval.run` builds them,
    and for E4 and E5 what makes the interrupted items of their traces (`run.barged_items`). `read` keeps the items
    of E3 by their folders, which E3, E4 and E5 spread over."""
    from saplex.cloud import japanese

    if mode == "E1":
        return run.dev_items(folders, 0, count), None
    if mode == "E2":
        return run.monologue_items(folders, count), None
    if mode == "E11":
        chains = run.chain_items(folders, count, TURNS)
        return [{"id": item["ids"][0], "clips": item["clips"], "checks": []} for item in chains], None
    if mode not in PLAIN:
        raise ValueError(f"no mode {mode!r}")
    if tuple(folders) not in read:
        read[tuple(folders)] = run.dev_items(folders, 10**9, 0)
    every, clips = read[tuple(folders)], run.backchannel_clips(bank) if mode == "E5" else None
    interrupted = None if mode == "E3" else lambda traces: run.barged_items(folders, traces, count, clips, every)[0]
    return japanese.spread(every, count), interrupted


def natives(plan) -> None:
    """Before a set is read: FileNotFoundError or ValueError unless every result of native mode that a run of
    `plan` names is there and has a set of that run's name."""
    for entry in plan:
        if "native" in entry:
            found = json.loads(Path(entry["native"]).read_text(encoding="utf-8"))["sets"]
            if Path(entry["set"]).name not in {one["name"] for one in found}:
                raise ValueError(f"{entry['native']} has no set {Path(entry['set']).name!r} of native mode")


def record(plan, gate, run, pack="", head="") -> list[str]:
    """What a job commits before its engine opens, so that jobs side by side lose no line of `sets.USED`: the
    checks of `plan` that need no engine, then a line for every sealed set that it reads at the gate `gate` in the
    run `run`, which `main` then finds and does not write again. The checks: `pack` and `head`, the folders of the
    pack and of the head LoRA that it runs on, if named, hold `checkpoints/thinker/model.pt` and `pack.pt`; a run
    that sets the head has one; `natives`; every set is there. Returns the names of the sealed sets noted."""
    if any("head" in entry.get("how", {}) for entry in plan) and not head:
        raise ValueError("a run of the plan sets the head: no head is named (--head)")
    for file in [Path(pack, "checkpoints", "thinker", "model.pt")] * bool(pack) + [Path(head, "pack.pt")] * bool(head):
        if not file.exists():
            raise FileNotFoundError(f"{file} is not there")
    natives(plan)
    found = [sets.read(folder, gate, run) for folder in [sets.find(entry["set"]) for entry in plan if "set" in entry]]
    return [index["name"] for index in found if index["split"] == "sealed"]


def main(engine, folders, plan, out, bank="", gate=None) -> dict:
    """Every run of `plan` on `engine`, which is opened once. A run is `{"set": ..., "how": {...}, "count": n}`, a
    stored set by its name or folder (`sets.find`; a sealed one needs `gate`), or `{"mode": ...}` with one of E1,
    E2, E3, E4, E5 and E11 over the records of `dev` in `folders` (or in the `data` of the run). `how` is what
    `engine.tune` takes, as `{"nudge": 0}`; a mode runs without the room tone (`"floor": false`) unless its `how`
    says otherwise, as the records of `dev` have it already; the engine is tuned for every run if any run names
    one. E4 and E5 run each item as it is and then with the clip; runs of E3, E4 and E5 with the same `how` run an
    item as it is once. Everything is read before the engine is opened. `out` gets `traces-<k>.json` for the run
    `k` (E4 and E5: the traces without the clip, then those with it) and `result.json`, written again behind every run:
    `runs` has for each its name, kind and `how`, the number of its items, the `seconds` it took and the `audio_s`
    it stepped, its scores, and `rows`, the outcome of every item (`saplex.eval.outcomes`).

    A conversation of an engine with its head (`headed.Paced`; `how` may have `"head"`, which no other engine
    takes: ValueError before a set is read) has in its rows what the head did (`headed.turns`), and its run the
    score `head` (`headed.score`). A run of a set of facts with `"native": <result.json of saplex.eval.native.run>`
    has the score `native`: native mode on the same turns, and the test of the run against it
    (`outcomes.native`); before a set is read, an error if that file or its set is not there (`natives`), and
    ValueError, before the engine is opened, if native mode has no reply for one of its items. A conversation in
    which the engine can sample nothing (`paper_step.Stuck`) is left out of the rows and the traces of that run
    alone: the run has it under `failed`, by its item (`paired` compares two settings on the items that both
    have)."""
    out, read, asked, replies = Path(out), {}, [], {}
    if any("head" in entry.get("how", {}) for entry in plan) and not isinstance(engine, headed.Paced):
        raise ValueError("a run of the plan sets the head: the engine has none (--head)")
    natives(plan)
    plan = [entry if "set" in entry else entry | {"how": {"floor": False} | entry.get("how", {})} for entry in plan]
    folders_of = {entry["set"]: sets.find(entry["set"]) for entry in plan if "set" in entry}  # a set that is not there
    for entry in plan:  # ends the plan before a sealed one is read and recorded
        if "set" in entry:
            index = sets.load(folders_of[entry["set"]], gate, f"{out.parent.name}/{out.name}")
            asked.append((index["name"], index["kind"], *stored(index, entry.get("count"))))
            if "native" in entry:
                found = json.loads(Path(entry["native"]).read_text(encoding="utf-8"))["sets"]
                rows = [row for one in found if one["name"] == index["name"] for row in one["rows"]]
                replies[len(asked) - 1] = {row["id"]: row["reply"] for row in rows}
                if missing := [item["id"] for item in asked[-1][2] if item["id"] not in replies[len(asked) - 1]]:
                    raise ValueError(f"{entry['native']} has no reply of native mode for {missing} of {index['name']}")
        else:
            items = recorded(entry["mode"], entry.get("data", folders), entry["count"], bank, read)
            asked.append((entry["mode"], entry["mode"], *items))
    out.mkdir(parents=True, exist_ok=True)
    tunes, memo, result = any(entry.get("how") for entry in plan), {}, {"engine": engine.name, "runs": []}
    engine.open()
    for number, (entry, (name, kind, items, interrupted)) in enumerate(zip(plan, asked, strict=True)):
        how, began = entry.get("how", {}), time.monotonic()
        if tunes:
            engine.tune(**how)
        if kind in CHAINS:
            traces, failed = [], {}
            for item in items:
                try:
                    traces.append(chain.converse(engine, item["clips"]) | {"id": item["id"]})
                except Stuck as error:  # the engine could sample nothing: the conversation is left out, and noted
                    failed[item["id"]] = str(error)
            ran, items, rows = traces, [item for item in items if item["id"] not in failed], []
            for trace, item in zip(traces, items, strict=True):
                mine = outcomes.turns(trace, len(item["clips"]), item["checks"])
                rows += headed.turns(trace, mine, item["checks"]) if "scripts" in trace else mine
            scores = {"facts": outcomes.facts(rows)} if kind == "facts" else {"E11": chain.e11(traces)}
            scores |= {"head": headed.score(rows, traces)} if traces and "scripts" in traces[0] else {}
            scores |= {"native": outcomes.native(rows, items, replies[number])} if number in replies else {}
            scores |= {"failed": failed} if failed else {}
        else:
            score, row = SCORES[kind.upper()]
            kept = memo.setdefault(json.dumps(how, sort_keys=True), {}) if kind in PLAIN else {}
            ran = [run.trace(engine, item) for item in items if item["id"] not in kept]
            kept |= {trace["id"]: trace for trace in ran}
            traces = [kept[item["id"]] for item in items]
            if interrupted:
                clipped = {trace["id"]: trace for trace in (run.trace(engine, item) for item in interrupted(traces))}
                rows = [row(trace, clipped.get(trace["id"])) for trace in traces]
                scores = {kind.upper(): score(list(clipped.values()), len(items))}
                ran, traces = ran + list(clipped.values()), traces + list(clipped.values())
            else:
                scores, rows = {kind.upper(): score(traces)}, [row(trace) for trace in traces]
        took = {"seconds": time.monotonic() - began, "audio_s": scoring.SECONDS * sum(len(one["loud"]) for one in ran)}
        result["runs"].append(
            {"name": name, "kind": kind, "how": how, "items": len(items)} | took | scores | {"rows": rows}
        )
        (out / f"traces-{number}.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
        (out / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    engine.close()
    return result
