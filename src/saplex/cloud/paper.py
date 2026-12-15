"""Our thinker and talker in the authors' runtime, as a cloud job (`scripts/run_paper.py`).

`pack_models` and `measure` run in the container of the job on the provider's Python. Torch, moshi and the authors'
package are in the authors' environment alone, so both start the authors' Python on this module, and `main` is
that child: `pack` writes the files that a profile names, `answer` lets the engine answer spoken questions,
`evaluate` runs it over the items of JA-FDB-mini (`saplex.eval.run`), `record` notes the sealed sets of a plan
before (`saplex.eval.plan.record`), `fdb` over those of fdb-ja
(`saplex.eval.fdb.adapters`), `talk` answers one spoken question with the released model (`scripts/release.py`).
`live` starts the worker of a deployment on this host, and its child `visit` is the
client of that worker, as the gateway is one (`scripts/measure_live.py`).
`cold` starts that worker several times for the phases of its cold start (`scripts/measure_start.py`). `snapshot`
holds the check of the compiler's cache in an engine that a GPU memory snapshot keeps (`saplex.cloud.snapshot`).
"""

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from saplex.cloud import upstream, volume

SOURCES = "/root"  # where the image of the job has `saplex` and `replay`
MARK = "PACKED "  # before the line of JSON that `pack` prints
SHOWN = 4000  # characters at the end of a failed child's output that the error shows
LONG_S, SHORT_S = 176.0, 24.0  # of the long conversation of `visit` (2,200 frames) and of each of the three others
QUESTIONS = 24  # of the split `dev` that `visit` speaks: with their answers each is 8 s or more
LINES = ("cold start:", "steps:", "conversation:")  # of the worker, that `live` returns
# A phase of the worker's cold start as it says it (`saplex.serve.paper_worker.phases`): the phase, the seconds since
# the process began, and of these the seconds of compilation and of the capture of CUDA graphs so far.
PHASE = re.compile(r"^cold start: (.+) at ([\d.]+) s, ([\d.]+) s of it compiling and ([\d.]+) s capturing", re.M)
BUILT, BUILT_S = "cold start: the head is built", 120.0  # the last phase of a worker with its head; its wait at most


def call(action, args, deadline, sampled=False) -> tuple[str, list]:
    """`main(action, args)` in the authors' Python, to its end. Returns what it printed and, with `sampled`, the
    rows of `upstream.sampling` while it ran. RuntimeError with the end of its output if it fails."""
    work = Path(tempfile.mkdtemp())
    env = upstream.environment(work) | {"PYTHONPATH": SOURCES}
    command = [upstream.BIN / "python", "-m", "saplex.cloud.paper", action, json.dumps(args)]
    rows = []
    with (work / "log").open("w") as log:
        try:
            if sampled:
                with upstream.sampling(work / "inductor") as rows:
                    upstream.run(command, env, log, deadline)
            else:
                upstream.run(command, env, log, deadline)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"{action} failed:\n{(work / 'log').read_text()[-SHOWN:]}") from error
    return (work / "log").read_text(), rows


def pack_models(out, thinker, talker, voices, persona, config, canon, deadline) -> dict:
    """Write the files of a profile below `out` (`saplex.serve.engines.paper_ja.pack`) from runs on the volume of
    the runs: the model of the thinker's run `thinker`, the checkpoints of the talker's run `talker` in the order
    of its phases (a phase of no step has none), and the prefix of the one voice in the folder `voices`.
    `persona`, `config` and `canon` are files of the repository. Returns the MD5 of every file."""
    runs = Path(volume.RUNS_MOUNT)
    phases = json.loads((runs / talker / "result.json").read_text(encoding="utf-8"))["reached"]
    (prefix,) = json.loads((runs / voices / "prefixes.json").read_text(encoding="utf-8")).values()
    args = {
        "folder": str(out),
        "thinker": str(runs / thinker / "model.pt"),
        "talker": [str(runs / talker / phase / "checkpoint.pt") for phase, steps in phases.items() if steps],
        "prefix": prefix,
        "persona": Path(persona).read_text(encoding="utf-8").strip(),
        "config": str(config),
        "canon": str(canon),
    }
    printed, _ = call("pack", args, deadline)
    return json.loads(next(line for line in reversed(printed.splitlines()) if line.startswith(MARK))[len(MARK) :])


def student():
    """The thinker's audio encoder alone, made the ear that a thinker with the streaming ear starts from: what
    `pack` folds the trained parts of such a thinker into."""
    from saplex.cloud import ear
    from saplex.train import ear_train

    encoder = ear.tower()
    ear_train.adopt(encoder, Path(volume.RUNS_MOUNT, ear_train.BASE))
    return encoder


def profile(pack, out) -> Path:
    """The profile that is served with the thinker of the pack in the folder `pack` in the place of its own, as a
    file below `out`: for a measure of a pack that no profile of the repository names."""
    import hashlib

    import replay
    import yaml

    file = Path(pack, "checkpoints", "thinker", "model.pt")
    found = yaml.safe_load(replay.LIVE.read_text(encoding="utf-8"))
    found["thinker"] |= {"ckpt": str(file), "ckpt_md5": hashlib.md5(file.read_bytes()).hexdigest()}
    Path(out, "profile.yaml").write_text(yaml.safe_dump(found, allow_unicode=True), encoding="utf-8")
    return Path(out, "profile.yaml")


def measure(out, folders, count, seconds, deadline) -> dict:
    """`answer` on the GPU for `count` questions of the single turns in `folders`, each a conversation of `seconds`
    seconds at real-time pace. Returns its result with `device_mib`, the largest sample of the memory in use on
    the device, and writes it to `out` as `result.json`."""
    out = Path(out)
    out.mkdir(parents=True)
    args = {"folders": folders, "count": count, "seconds": seconds, "out": str(out)}
    _, rows = call("answer", args, deadline, sampled=True)
    result = json.loads((out / "result.json").read_text(encoding="utf-8")) | {"device_mib": max(row[1] for row in rows)}
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def evaluate(
    out,
    folders,
    count,
    paused,
    deadline,
    barged=0,
    plain="",
    backs=0,
    bank="",
    monologues=0,
    chains=None,
    plan=None,
    gate=None,
    head="",
    pack="",
    persona="",
):
    """`saplex.eval.run.main` for the paper engine on the GPU: `count` items of the single turns in `folders`
    and `paused` items with a thinking pause or, with `barged`, that many items of E4 from the traces in the
    folder `plain`; with `backs`, of E5, with the backchannels of the bank `bank`; with `monologues`, of E2; with
    `chains`, `[conversations, turns, how]`, of E11 (`saplex.eval.run.main`), by the engine that is served, with
    its frame log; with `plan`, the runs of that plan by the engine that is served (`saplex.eval.plan.main`),
    and `gate` names the gate that reads a sealed set. A plan runs on the thinker of the pack in the folder `pack`
    if one is named (`profile`), and with `head`, the run of a head LoRA on the volume of the runs, on the
    engine with its head (the system message in the file `persona`) and the head pack of that LoRA
    (`paper_ja.head_pack`, written into the run), held at real-time pace (`saplex.eval.headed.Paced`). Returns
    its result, the scores; `out` gets it and the traces."""
    args = {"folders": folders, "count": count, "paused": paused, "out": str(out), "barged": barged, "plain": plain}
    args |= {"backs": backs, "bank": bank, "monologues": monologues, "chains": chains}
    args |= {"plan": plan, "gate": gate} if plan else {}
    args |= {"head": head, "pack": pack, "persona": persona} if head or pack else {}
    call("evaluate", args, deadline)
    return json.loads((Path(out) / "result.json").read_text(encoding="utf-8"))


def record(plan, gate, run, pack, head, deadline) -> list[str]:
    """`saplex.eval.plan.record` in the authors' Python: the checks of `plan`, which runs on the pack `pack` and the
    head LoRA `head` (runs on the volume of the runs, or ""), and the lines of the sealed sets it reads at the gate
    `gate` in the run `run`, for the job to commit before the plan runs. Returns the names of those sets."""
    folders = {
        name: str(Path(volume.RUNS_MOUNT, value)) if value else "" for name, value in (("pack", pack), ("head", head))
    }
    printed, _ = call("record", {"plan": plan, "gate": gate, "run": run} | folders, deadline)
    return json.loads(next(line for line in reversed(printed.splitlines()) if line.startswith(MARK))[len(MARK) :])


def fdb(items, folder, out, deadline, head="", pack="", persona=""):
    """The engine as it is served, of the thinker of the pack `pack` if one is named (`profile`), with the head of
    the head LoRA `head` if one is named (the system message in the file `persona`), at real-time pace then, over
    the items of fdb-ja in the file `items` whose inputs are in `folder` (`saplex.eval.fdb.adapters.run_items`; a
    multi_qa item in its closed loop, `adapters.source`): one output a file in `out`, 80 ms frames, the run's seed.
    Only the smoke set until the owner's 'fdb-ja: run ours'."""
    args = {"items": str(items), "folder": str(folder), "out": str(out), "head": head, "pack": pack}
    args["persona"] = persona
    call("fdb", args, deadline)


def engine_of(out, live, head="", other="", persona=""):
    """The paper engine of an evaluation, not yet open: the engine that is served if `live` (else the profile of
    the evaluations), of the thinker of the pack in the folder `other` on the volume of the runs if one is named
    (`profile`, below `out`), and with `head`, the run of a head LoRA, with its head (the system message in the
    file `persona`) and the head pack of that LoRA (`paper_ja.head_pack`), held at real-time pace
    (`saplex.eval.headed.Paced`)."""
    import replay

    from saplex.serve.engines.paper_ja import head_pack, served

    file = replay.LIVE
    if other:
        Path(out).mkdir(parents=True, exist_ok=True)
        file = profile(Path(volume.RUNS_MOUNT, other), out)
    if head:
        from saplex.eval.headed import Paced

        engine = served(file, watch=True, head=Path(persona).read_text(encoding="utf-8").strip())
        engine.head_pack = str(head_pack(file, Path(volume.RUNS_MOUNT, head)))
        return Paced(engine)
    return served(file, watch=True) if live else replay.ENGINES["paper_ja"]()


def compare(rows, heard) -> dict:
    """The answers `rows` of a `result.json` against the texts `heard` that a recognizer heard in their audio: for
    each the kana of both, read by the dictionary with digits as the number they write, as `kana` (edit distance,
    characters of the thinker's text); and the two sums over all of them."""
    from saplex.text.cer import edit_distance, normalize
    from saplex.text.kana import numerals, to_kana  # the dictionary, which the authors' environment has not

    out = []
    for row, text in zip(rows, heard, strict=True):
        want, got = (normalize(to_kana(numerals(one))) for one in (row["text"], text))
        out.append(
            {"record": row["record"], "text": row["text"], "heard": text, "kana": [edit_distance(want, got), len(want)]}
        )
    return {"rows": out, "kana": [sum(row["kana"][k] for row in out) for k in (0, 1)]}


def answer(folders, count, seconds, out):
    """The child of `measure`: `count` questions of the split `dev`, spread over the single turns of `folders`,
    replayed through the paper engine with `scripts/replay.py`. `out` gets the question and the answer of each as
    files, and `result.json`: for each the record, the frame of its SE, the answer of the record and the numbers
    of the replay."""
    import numpy as np
    import replay
    import soundfile

    from saplex.cloud import japanese
    from saplex.datagen.shards import read_shard
    from saplex.stream import Spec

    spec, tokens, out = Spec.from_first_id(), japanese.vocabulary(), Path(out)
    shards = [shard for folder in folders for shard in sorted(Path(volume.RUNS_MOUNT, folder, "shards").glob("*.tar"))]
    records = (one for shard in shards for one in read_shard(shard))
    single = [one for one in records if one["meta"].split == "dev" and one["fed"].tolist().count(spec.se) == 1]
    rows, files = [], []
    for number, record in enumerate(japanese.spread(single, count)):
        both, rate = soundfile.read(io.BytesIO(record["audio"]), dtype="float32", always_2d=True)
        if rate != replay.SAMPLE_RATE:
            raise ValueError(f"{record['meta'].id}: the audio has {rate} Hz, expected {replay.SAMPLE_RATE}")
        pcm = np.zeros(int(seconds * rate), np.float32)
        user = both[: pcm.size, 0]  # the user's channel: the question, then silence
        pcm[: user.size] = user
        fed = record["fed"].tolist()
        wanted = japanese.text(tokens, [token for token in fed if token < spec.pad])
        rows.append({"record": record["meta"].id, "se": fed.index(spec.se), "wanted": wanted})
        files += [str(out / f"question{number}.wav"), str(out / f"answer{number}.wav")]
        replay.write_wav(files[-2], pcm)
    replay.main(["--engine", "paper_ja", "--pace", "--numbers", str(out / "numbers.json"), *files])
    numbers = json.loads((out / "numbers.json").read_text(encoding="utf-8"))
    rows = [row | one for row, one in zip(rows, numbers["conversations"], strict=True)]
    result = {"open_seconds": numbers["open_seconds"], "rows": rows}
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


def talk(engine, question, answer, seconds, pace=True) -> dict:
    """The child of `scripts/release.py::talk`: the paper engine `engine`, not yet open, answers the mono PCM16 file
    `question`, with silence behind it up to `seconds` seconds, as one conversation of `scripts/replay.py`, a frame
    when it is due if `pace` (a `saplex.eval.headed.Paced` engine keeps the pace itself). `answer` gets the agent's
    audio. Returns `open_seconds`, the `text` that the engine wrote and the `step_ms` of `replay.stats`."""
    import numpy as np
    import replay

    pcm = replay.read_wav(question)
    pcm = np.pad(pcm, (0, max(0, round(seconds * replay.SAMPLE_RATE) - pcm.size)))
    began = time.perf_counter()
    engine.open()
    opened = time.perf_counter() - began
    outs, steps = replay.replay(engine, pcm, pace=pace)
    engine.close()
    replay.write_wav(answer, np.array([out.pcm for out in outs], np.float32).ravel())
    said = replay.stats(outs, steps, getattr(engine, "token_text", str))
    return {"open_seconds": opened, "text": said["text"], "step_ms": said["step_ms"]}


def live(start, folders, port, deadline) -> dict:
    """The worker of the paper engine on this host, started as a deployment starts it: `start(log)` returns its
    process once it listens on `port`, with its lines in the file `log`. Then `visit` as its client. Returns what
    `visit` found, `listening_s` (the seconds until the worker listened) and `worker`, its lines about the cold
    start and about each conversation."""
    work, began = Path(tempfile.mkdtemp()), time.monotonic()
    with (work / "worker").open("w") as log:
        child = start(log)
        listening = time.monotonic() - began
        try:
            printed, _ = call("visit", {"folders": folders, "port": port}, deadline)
        finally:
            child.terminate()
            child.wait()
    found = json.loads(next(line for line in reversed(printed.splitlines()) if line.startswith(MARK))[len(MARK) :])
    lines = [line for line in (work / "worker").read_text().splitlines() if line.startswith(LINES)]
    return found | {"listening_s": listening, "worker": lines}


def cold(start, count, out, commit, head=False) -> dict:
    """The worker of the paper engine started `count` times on this host, one start after the other, as a
    deployment starts it (`live`): the first reads its files for the first time on the host, the next ones read
    them again. A start ends when the worker listens, or with `head` when it says that its head is built behind
    that (BUILT), at most BUILT_S later. Returns, and writes to the file `out` after every start (`commit` makes it
    durable, so a job that is cut keeps what it measured): `booted` and `body`, when the container started and
    when the job did, and for each start `listening_s`, its `phases` (PHASE, numbers), `cached_kib`, the pages of
    files that the host held before it, and `peak`, the largest sample of each of `upstream.COLUMNS[1:5]` while it
    ran. The end of the log of a worker that fails is printed."""
    body, work = time.time(), Path(tempfile.mkdtemp())
    found = {"booted": body - float((upstream.PROC / "uptime").read_text().split()[0]), "body": body, "starts": []}
    found["container"] = {name: os.environ.get(f"MODAL_{name}") for name in ("TASK_ID", "REGION", "CLOUD_PROVIDER")}
    for k in range(count):
        cached, began = upstream.sample()[3], time.monotonic()
        with (work / f"worker{k}").open("w") as log, upstream.sampling(work) as rows:
            try:
                child = start(log)
            except RuntimeError:
                print((work / f"worker{k}").read_text()[-SHOWN:])
                raise
            listening = time.monotonic() - began
            while head and child.poll() is None and time.monotonic() - began < listening + BUILT_S:
                if BUILT in (work / f"worker{k}").read_text():
                    break
                time.sleep(0.5)
            child.terminate()
            child.wait()
        phases = [[phase, *map(float, seconds)] for phase, *seconds in PHASE.findall((work / f"worker{k}").read_text())]
        peak = {name: max(row[i] for row in rows) for i, name in enumerate(upstream.COLUMNS[1:5], 1)}
        found["starts"].append({"listening_s": listening, "phases": phases, "cached_kib": cached, "peak": peak})
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(found), encoding="utf-8")
        commit()
    return found


def visit(folders, port):
    """The child of `live`: conversations with the worker on this host at real-time pace, over the loopback
    interface, in the voices of the questions of the split `dev` in `folders`. One of LONG_S seconds; then three
    of SHORT_S seconds, the first and the last with the same seed and the same questions and another between
    them: a worker that resets the engine for every conversation says the same tokens twice (`same`). Prints
    for each conversation its numbers, the text of its tokens and how late the agent's packets came."""
    import numpy as np
    import smoke_deploy

    from saplex.eval import run

    heard = np.concatenate([item["pcm"] for item in run.dev_items(folders, QUESTIONS, 0)])
    heard = np.clip(np.rint(heard * 32768), -32768, 32767).astype(np.int16)
    rate, url = smoke_deploy.SAMPLE_RATE, f"ws://127.0.0.1:{port}"

    def conversation(epoch, start, seconds):
        voice = heard[int(start * rate) : int((start + seconds) * rate)]
        if voice.size < int(seconds * rate):
            raise ValueError(
                f"the questions are {heard.size / rate:.0f} s long, and {start + seconds:.0f} s are needed"
            )
        found, tokens = smoke_deploy.session(url, {}, epoch, seconds, lambda first, n: voice[first : first + n])
        late = sorted(found["late_ms"])
        row = {name: found[name] for name in ("ready_s", "seconds", "tokens", "reason")}
        row |= {"loud_s": 0.08 * found["loud"], "text": "".join(text for _, _, text in tokens)}  # a packet is a frame
        row |= {"late_ms": [late[len(late) // 2], late[int(0.95 * len(late))], late[-1]] if late else None}
        return row, [token[:2] for token in tokens]

    rows = {"long": conversation(1, 0.0, LONG_S)[0]}
    (rows["first"], first), (rows["between"], _), (rows["again"], again) = (
        conversation(epoch, start, SHORT_S) for epoch, start in ((2, SHORT_S), (3, 0.0), (2, SHORT_S))
    )
    print(MARK + json.dumps(rows | {"same": first == again}, ensure_ascii=False), flush=True)


def questions(folders, count, turns, other, out):
    """The child of `scripts/check_live.py`: the questions of conversations of E11 as files below `out`, where a
    Python without the readers of audio finds them. `dev` are `count` conversations of the split `dev` in `folders`
    (`saplex.eval.run.chain_items`); `other` names more sets, each as a folder of audio files and its number of
    conversations (`heard_items`). `<set>-<k>.npz` has the clips of a conversation, `index.json` their ids."""
    import numpy as np

    from saplex.eval import run

    sets = {"dev": run.chain_items(folders, count, turns)}
    sets |= {name: run.heard_items(folder, many, turns) for name, (folder, many) in other.items()}
    for name, items in sets.items():
        for k, item in enumerate(items):
            np.savez(Path(out, f"{name}-{k}.npz"), *item["clips"])
    index = {name: [item["ids"] for item in items] for name, items in sets.items()}
    Path(out, "index.json").write_text(json.dumps(index), encoding="utf-8")


def main(action, args):
    if action == "pack":
        from saplex.serve.engines.paper_ja import pack
        from saplex.train.thinker_data import PERSONA  # numpy, which the Python of the job has not

        args["prompt"] = PERSONA.format(args.pop("persona"))  # the system turn alone: two channels
        print(MARK + json.dumps(pack(**args, ear=student)), flush=True)
    elif action == "evaluate":
        from saplex.eval import run

        # E11 and a plan are measured on the engine that is served, the others on the profile of the evaluations.
        live = args["chains"] or args.get("plan")
        head, other, persona = (args.pop(name, "") for name in ("head", "pack", "persona"))
        run.main(engine_of(args["out"], live, head, other, persona), **args)
    elif action == "record":
        from saplex.eval import plan

        print(MARK + json.dumps(plan.record(**args)), flush=True)
    elif action == "fdb":
        from saplex.eval.fdb import CONFIG, adapters, protocol

        protocol.ready()
        items = json.loads(Path(args["items"]).read_text(encoding="utf-8"))
        engine = engine_of(args["out"], True, args["head"], args["pack"], args["persona"])
        engine.open()
        seed = CONFIG["seeds"]["run"]
        adapters.run_items(
            lambda item: adapters.drive(engine, adapters.source(item), seed), items, args["folder"], args["out"]
        )
        engine.close()
    elif action == "talk":  # the engine as it is served; with `head`, its head as the worker builds it
        head, persona, out = (args.pop(name) for name in ("head", "persona", "out"))
        found = talk(engine_of(out, True, head, persona=persona), **args, pace=not head)
        print(MARK + json.dumps(found, ensure_ascii=False), flush=True)
    elif action == "visit":
        visit(**args)
    elif action == "questions":
        questions(**args)
    elif action == "profile":
        from saplex.cloud import profile_step

        profile_step.main(**args)
    elif action == "colocate":
        from saplex.cloud import colocate

        colocate.main(**args)
    elif action == "delegated":
        from saplex.cloud import delegated

        delegated.main(**args)
    elif action == "precompile":
        from saplex.cloud import precompile

        precompile.main(**args)
    elif action == "snapshot":
        from saplex.cloud import snapshot

        snapshot.main(**args)
    else:
        answer(**args)


if __name__ == "__main__":
    main(sys.argv[1], json.loads(sys.argv[2]))
