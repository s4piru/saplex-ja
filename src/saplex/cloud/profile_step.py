"""The step of the paper engine, timed part by part, and the outputs of its variants compared (task M7-A5).

`main` is the child of the job of `scripts/profile_step.py`, in the authors' Python (`saplex.cloud.paper.call`:
this module needs numpy, which the Python of the job has not). One engine is opened, as it is served, and holds the
same conversations for every variant: the user's channel of a conversation is fixed (questions at fixed times over
digital silence), and so is its seed, so what the engine feeds, samples, says and sounds must be the same from
variant to variant.

A variant is a dictionary: `name`; `mimi`, whether Mimi runs under CUDA graphs (else as the profile says);
`ours`, the parts of the step that are ours (`saplex.serve.engines.paper_ja.PARTS`; else all); `collect`, whether
the garbage collector runs during a conversation (else as the engine leaves it); `modes`, how its conversations
are held (MODES; else PACE[:2]); and `paced`, how many of the conversations the paced modes hold (else all).

An engine with the streaming ear (task M7-B10: `main` with `pack`) is first held against training: what its ear
gives the thinker, frame by frame, beside what `saplex.train.thinker_loss.user` gives for the same audio (`equal`,
`long`). Nothing of that audio is kept but numbers.
"""

import gc
import hashlib
import io
import json
import subprocess
import time
import warnings
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from saplex.cloud import paper, upstream, volume

RATE, FRAME = 24000, 1920
TURNS, FIRST_S, GAP_S = 5, 2.0, 12.0  # the questions of a conversation: the first after 2 s, then one every 12 s
SEED = 1  # of the first conversation; 0 is the dry one
# How the conversations of a variant are held. The first four are timed, step by step: without a wait between two
# steps, or with every frame given when it is due, after a sleep, after a loop of the host that never sleeps, or
# after a loop of small kernels on the GPU. The others are the first conversation alone: `host` and `sync` time
# the parts of a step (PARTS), `sync` with a wait for the GPU around each, and `count` counts the calls that make
# the host wait for the GPU in its first COUNTED frames.
PACE = ("unpaced", "sleep", "spin", "warm")
MODES = (*PACE, "host", "sync", "count")
COUNTED = 250
SWAPPED = 250  # frames of each conversation of `swaps`
TIMES = ("step", "tick", "encode", "thinker", "talker", "decode")  # the times of a step that every mode has
FIELDS = ("fed", "kinds", "sampled", "words", "user_codes", "agent_codes", "pcm")  # what a conversation leaves
LONG_S, MINUTE = 600.0, 750  # of the ear's long row: its seconds, and the frames of its first and last minute
# What the engine's ear may differ by from training's, as a multiple of what training's own bf16 differs by from
# the same vectors in float32 (`within`: the mean and the worst frame of `apart`): both round once more than
# float32, and the folded LoRA rounds the weights once; anything else that the two hear differently is a defect,
# and is larger, in the mean or in a few frames.
ROUNDINGS = 2.0


def timeline(clips, seconds):
    """The user's channel of a conversation of `seconds` seconds: the clips from FIRST_S on, one every GAP_S, over
    digital silence. A clip that does not fit is cut."""
    pcm = np.zeros(int(seconds * RATE), np.float32)
    for k, clip in enumerate(clips):
        first = int((FIRST_S + k * GAP_S) * RATE)
        part = clip[: max(0, pcm.size - first)]
        pcm[first : first + part.size] += part
    return pcm


def spread(ms) -> dict:
    """The median, p90, p99, mean and largest of the times `ms`."""
    ms = np.asarray(ms, float)
    found = dict(zip(("p50", "p90", "p99"), np.percentile(ms, [50, 90, 99]), strict=True))
    return {key: round(float(value), 2) for key, value in (found | {"mean": ms.mean(), "max": ms.max()}).items()}


def differences(wanted, found) -> list:
    """Where the conversations `found` differ from the conversations `wanted`: for each field of FIELDS that
    does, the conversation, the field and the first frame (None: one is longer, or the field has no frames)."""
    out = []
    for number, (one, other) in enumerate(zip(wanted, found, strict=False)):
        for field in FIELDS:
            if one[field] != other[field]:
                pairs = zip(one[field], other[field], strict=False) if isinstance(one[field], list) else ()
                frame = next((k for k, (a, b) in enumerate(pairs) if a != b), None)
                out.append({"conversation": number, "field": field, "frame": frame})
    return out


class Timed:
    """In the place of `call`: the same call, whose seconds are added to `spent[label]`. With `wait`, what the GPU
    still has to do is waited for before and behind the call, so that the seconds are those of the call alone."""

    def __init__(self, call, label, spent, wait=None):
        self._call, self._label, self._spent, self._wait = call, label, spent, wait

    def __call__(self, *args, **more):
        if self._wait:
            self._wait()
        began = time.perf_counter()
        try:
            return self._call(*args, **more)
        finally:
            if self._wait:
                self._wait()
            self._spent[self._label] += time.perf_counter() - began

    def __getattr__(self, name):
        return getattr(self._call, name)


def parts(engine) -> list:
    """The parts of a step of the open conversation of `engine`, each as the object that has it, its name there
    and its label. A label with a dot is a part of the part before the dot."""
    from duplexaudio.inference.thinker import engine as machine

    core, session = engine._engine, engine._session
    thinker = core.thinker.eng
    return [
        (session.floor, "take", "floor"),
        (core.encoder, "encode", "encode"),
        (core.thinker, "step", "thinker"),
        (thinker.model, "codes_to_uemb", "thinker.user"),
        (thinker.model, "fuse", "thinker.fuse"),
        (thinker._ct, "step", "thinker.backbone"),
        (thinker.model, "agent_head", "thinker.head"),
        (machine, "apply_state_machine", "thinker.machine"),
        (core, "feeder", "feeder"),
        (core.talker, "step", "talker"),
        (core.talker, "_check_rng", "talker.rng"),
        (core.talker, "_mark_rng", "talker.rng"),
        (core.talker.gen, "step", "talker.model"),
        (core.decoder, "decode", "decode"),
    ]


@contextmanager
def timed(found, wait=None):
    """While the block runs, the calls `found` (as `parts` returns them) are `Timed`: the block gets the seconds
    of each label so far."""
    spent, placed = Counter(), []
    for owner, name, label in found:
        placed.append((owner, name, name in vars(owner), getattr(owner, name)))
        setattr(owner, name, Timed(placed[-1][3], label, spent, wait))
    try:
        yield spent
    finally:
        for owner, name, own, call in placed:
            setattr(owner, name, call) if own else delattr(owner, name)


@contextmanager
def counted():
    """While the block runs, torch warns at every call that makes the host wait for the GPU: the block gets a
    counter that has, once the block has ended, how often each line of code did."""
    import torch

    sites = Counter()
    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            yield sites
    finally:
        torch.cuda.set_sync_debug_mode("default")
    sites.update(f"{Path(one.filename).name}:{one.lineno}" for one in caught if "synchroniz" in str(one.message))


@contextmanager
def watching():
    """While the block runs, `nvidia-smi` reads every 0.2 s for what share of its last sample period a kernel
    ran on the GPU, in percent: the block gets the list that has the readings once the block has ended."""
    rows = []
    command = [*upstream.SMI, "--query-gpu=utilization.gpu", "--loop-ms=200"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as smi:
        try:
            yield rows
        finally:
            smi.terminate()
            rows += [int(line) for line in smi.stdout.read().split()]


def waits(engine) -> dict:
    """For each paced mode, the call that returns when a frame is due at the time it is given."""
    import torch

    core = engine._engine
    square = torch.ones(1024, 1024, device=core.device)

    def spin(due):
        while time.perf_counter() < due:
            pass

    def burn(due):  # on the thread of the GPU, as the step is
        while time.perf_counter() < due:
            torch.mm(square, square)
            torch.cuda.synchronize()

    return {
        "sleep": lambda due: time.sleep(max(0.0, due - time.perf_counter())),
        "spin": spin,
        "warm": lambda due: core.run(burn, due),
    }


def converse(engine, pcm, seed, variant, wait=None, probe=None, deltas=None, **start):
    """One conversation of the open `engine` over the whole frames of `pcm`. With `wait`, frame k is given when
    it is due, k frame times after the first. `probe` is a block for the steps (`timed`, `counted`) that gets
    the engine. Returns what the conversation left (FIELDS), the milliseconds of every step (TIMES: `step`
    around the engine's step, `tick` inside the authors' session, then its four parts by CUDA events), and what
    the probe noted. `deltas` and `start` are for the engine's `start`."""
    engine.start(seed, **start) if deltas is None else engine.start(seed, deltas, **start)
    if "collect" in variant:
        (gc.enable if variant["collect"] else gc.disable)()
    record, steps, words = engine._session.rec, [], []
    with probe(engine) if probe else nullcontext() as noted:
        origin = time.perf_counter()
        for k in range(pcm.size // FRAME):
            if wait:
                wait(origin + k * FRAME / RATE)
            began = time.perf_counter()
            out = engine.step(pcm[k * FRAME : (k + 1) * FRAME])
            steps.append(1000 * (time.perf_counter() - began))
            words += [] if out.token is None else [engine.token_text(out.token)]
    gc.enable()
    engine.report()  # ends the conversation: the times of its last step are read
    sound = np.concatenate([record.agent_pcm[frame] for frame in sorted(record.agent_pcm)])
    left = {"fed": record.fed, "kinds": record.kinds, "sampled": record.sampled, "words": "".join(words)}
    left |= {
        "user_codes": record.user_codes,
        "agent_codes": [record.agent_codes[k] for k in sorted(record.agent_codes)],
    }
    left |= {"pcm": hashlib.sha256(sound.tobytes()).hexdigest()}
    return left, {"step": steps, "tick": record.tick_ms} | record.comp_ms, noted


def record(pcm) -> tuple[dict, np.ndarray]:
    """A record whose audio has the user's channel `pcm` (24 kHz) in whole frames, as the builds store it (FLAC,
    16 bits, the user on channel 0), and the samples that this audio gives when it is read: what the engine hears."""
    import soundfile

    frames, blob = pcm.size // FRAME, io.BytesIO()
    both = np.stack((pcm[: frames * FRAME], np.zeros(frames * FRAME, np.float32)), 1)
    soundfile.write(blob, both, RATE, format="FLAC", subtype="PCM_16")
    one = {"audio": blob.getvalue(), "user_codes": range(frames), "meta": SimpleNamespace(id="measured")}
    read, _ = soundfile.read(io.BytesIO(one["audio"]), dtype="float32", always_2d=True)
    return one, np.ascontiguousarray(read[:, 0])


def trainer(core, file, exact=False):
    """What `thinker_loss.user` reads of the thinker of the trainer's checkpoint `file`, on the device of the
    engine `core`: its ear as the trainer builds it (`scripts/train_thinker.py::loaded`: a copy of the thinker's
    audio encoder made the ear of `ear_train.BASE`, with the parts `ear.*` of `file`, every LoRA beside its
    layer) and the mel filters. With `exact` the ear computes in float32 under any autocast: what bf16 rounds."""
    import copy

    import torch
    from transformers import WhisperFeatureExtractor

    from saplex.cloud import japanese
    from saplex.model import ear
    from saplex.train import ear_train

    heard = copy.deepcopy(core.thinker.eng.model._lm.audio_tower)
    ear_train.adopt(heard, Path(volume.RUNS_MOUNT, ear_train.BASE))
    named, parts = dict(heard.named_parameters()), torch.load(file, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for name in ear_train.trained(heard):
            named[name].copy_(parts[f"ear.{name}"])
    heard.eval()  # no dropout in the LoRA: a frozen ear, as the record stages have it
    if exact:
        heard.float()

    def hear(mel):
        with torch.autocast("cuda", enabled=not exact, dtype=torch.bfloat16):
            return ear.hear(heard, mel)

    extractor = WhisperFeatureExtractor.from_pretrained(japanese.REPO, revision=volume.MODELS[japanese.REPO])
    filters = torch.from_numpy(extractor.mel_filters).float().to(core.device)
    return SimpleNamespace(pin=filters, ear=heard, filters=filters, hear=hear)  # `pin`: for its device


def taught(model, one):
    """The vectors [frames, hidden] that training gives the thinker `model` for the user's audio of the record
    `one`: `thinker_loss.user` on the wave of the record loader."""
    import torch

    from saplex.train import duplex_data, thinker_loss

    wave = duplex_data.user_wave(one)
    with torch.no_grad():
        return thinker_loss.user(model, {"audio": np.ones((1, len(one["user_codes"])), bool), "wave": [wave]})[0]


def apart(found, wanted) -> dict:
    """How far the vectors `found` [frames, width] are from `wanted`: the mean absolute difference of a frame as
    a share of the mean absolute value of `wanted`, as the mean over the frames and the worst frame (`at`: which
    one it is), and the least cosine of a frame."""
    import torch

    found, wanted = found.float(), wanted.float()
    share = (found - wanted).abs().mean(-1) / wanted.abs().mean()
    cosine = torch.nn.functional.cosine_similarity(found, wanted, dim=-1).min()
    worst, at = share.max(0)
    return {"mean": share.mean().item(), "worst": worst.item(), "at": at.item(), "cosine": cosine.item()}


def within(served, rounding) -> bool:
    """Whether vectors are as near as rounding puts them: the mean and the worst frame of `served` (`apart`) are
    at most ROUNDINGS times those of `rounding`, which is of the same frames. The mean alone does not see a few
    wrong frames."""
    return all(served[key] <= ROUNDINGS * rounding[key] for key in ("mean", "worst"))


def equal(engine, pcm, file) -> dict:
    """A conversation of the engine over the user's channel `pcm`, without room tone, and what its ear gave the
    thinker at every step (`served`: `apart` from the vectors of training for the trainer's checkpoint `file`).
    `rounding` is training's own bf16 from the same in float32, and `passes` says that `served` is `within` it."""
    import torch

    core, heard = engine._engine, engine.hearing
    one, read = record(pcm)
    kept, encode = [], heard.encode
    heard.encode = lambda frame: kept.append(encode(frame).clone()) or kept[-1]
    try:
        engine.tune(floor=False)  # the ear hears the samples of the record and nothing else
        converse(engine, read, SEED, {})
    finally:
        del heard.encode
        engine.tune()

    def compare():
        wanted = taught(trainer(core, file), one)
        served = apart(torch.cat(kept, 1)[0], wanted)
        return served, apart(wanted, taught(trainer(core, file, exact=True), one))

    served, rounding = core.run(compare)
    return {"frames": len(kept), "served": served, "rounding": rounding, "passes": within(served, rounding)}


def long(engine, pcm, file) -> dict:
    """The engine's ear alone over the user's channel `pcm`, step after step without a reset, as no conversation
    of the engine is (it ends at its cap). Returns the time of a step alone in the first and the last MINUTE
    frames, the bytes that the allocator holds before the first step and behind the last, and `apart` from the
    vectors of training for the trainer's checkpoint `file` in the first and the last MINUTE frames (`at` counts
    in them), each with training's own `rounding` there and whether it `passes`, as in `equal`."""
    import torch

    core, heard = engine._engine, engine.hearing
    one, read = record(pcm)

    def run():
        heard.reset()
        torch.cuda.synchronize()
        kept, times, held = [], [], [torch.cuda.memory_allocated()]
        for k in range(read.size // FRAME):
            began = time.perf_counter()
            vector = heard.encode(read[k * FRAME : (k + 1) * FRAME])
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - began))
            kept.append(vector[0].float().cpu())
        held.append(torch.cuda.memory_allocated())
        heard.reset()
        found, wanted = torch.cat(kept), taught(trainer(core, file), one).cpu()
        exact, ends = taught(trainer(core, file, exact=True), one).cpu(), {}
        for name, part in {"first": slice(0, MINUTE), "last": slice(-MINUTE, None)}.items():
            served, rounding = apart(found[part], wanted[part]), apart(wanted[part], exact[part])
            verdict = {"rounding": rounding, "passes": within(served, rounding)}
            ends[name] = served | verdict | {"step": spread(times[part])}
        return ends | {"frames": len(kept), "allocated": held}

    return core.run(run)


def prepare(engine, variant):
    """Make the open `engine` the one of `variant`, and hold a dry conversation: what a variant captures or
    compiles at its first steps is done before it is timed."""
    from saplex.serve.engines import paper_ja

    core = engine._engine
    core.encoder.graphed = core.decoder.graphed = variant.get("mimi", core.prof.frontend.mimi_cuda_graph)
    engine.tune(ours=tuple(variant.get("ours", paper_ja.PARTS)))
    converse(engine, np.zeros(paper_ja.DRY * FRAME, np.float32), 0, variant)


def measure(engine, heard, variant, mode, wait):
    """The conversations `heard` of `variant` in `mode`. Returns what they left and the numbers of the mode: the
    spread of each of TIMES over all steps, `busy` (the mean reading of `watching`), and, by mode, `parts` (the
    mean milliseconds of each part in a step) or `syncs` (the waits for the GPU in a step, by line of code)."""
    import torch

    many = variant.get("paced", len(heard)) if mode in PACE[1:] else len(heard) if mode in PACE else 1
    frames = COUNTED if mode == "count" else heard[0].size // FRAME
    probe = None
    if mode in ("host", "sync"):
        probe = lambda engine: timed(parts(engine), torch.cuda.synchronize if mode == "sync" else None)  # noqa: E731
    elif mode == "count":
        probe = lambda engine: counted()  # noqa: E731
    with watching() as busy:
        held = [
            converse(engine, pcm[: frames * FRAME], SEED + k, variant, wait, probe)
            for k, pcm in enumerate(heard[:many])
        ]
    numbers = {label: spread([ms for _, times, _ in held for ms in times[label]]) for label in TIMES}
    numbers["busy"] = round(float(np.mean(busy)), 1) if busy else None
    noted = held[0][2]
    if mode in ("host", "sync"):
        numbers["parts"] = {label: round(1000 * seconds / frames, 3) for label, seconds in sorted(noted.items())}
    elif mode == "count":
        numbers["syncs"] = {site: round(count / frames, 2) for site, count in noted.most_common()}
    return [left for left, _, _ in held], numbers, {label: [times[label] for _, times, _ in held] for label in TIMES}


def swaps(engine, pcm) -> dict:
    """What a swap of the thinker's trained parts costs and leaves: the first SWAPPED frames of a conversation
    with the parts of the profile twice, then without its LoRA and with it again, twice. Returns the seconds of
    every `start` and of the swap in it, with what it launched on the GPU (the first swap reads the file of the
    profile too), and whether the conversations with the same parts fed the same tokens (`same`) and those
    without the LoRA others (`other`)."""
    import torch

    from saplex.serve.engines import paper_ja

    order = [None, None, paper_ja.BARE, None, paper_ja.BARE, None]
    starts, swapped, fed = [], [], []
    for deltas in order:
        began = time.perf_counter()
        with timed([(engine, "_swap", "swap")], torch.cuda.synchronize) as spent:
            engine.start(SEED, deltas)
        starts.append(round(time.perf_counter() - began, 3))
        swapped.append(round(spent["swap"], 3))
        for k in range(min(SWAPPED, pcm.size // FRAME)):
            engine.step(pcm[k * FRAME : (k + 1) * FRAME])
        fed.append(list(engine._session.rec.fed))
        engine.end()
    with_lora, without = ([fed[k] for k, name in enumerate(order) if name == which] for which in (None, paper_ja.BARE))
    same = all(one == with_lora[0] for one in with_lora) and all(one == without[0] for one in without)
    found = {"order": [name or "profile" for name in order], "start_s": starts, "swap_s": swapped}
    return found | {"same": same, "other": without[0] != with_lora[0]}


def main(out, variants, folder, conversations, seconds, swap, pack="", trained="", spoken=""):
    """The engine as it is served holds `conversations` conversations of `seconds` seconds
    in the voices of the audio files of `folder` for each of `variants`, in each of its modes. `out` gets
    `result.json` after every row: for each variant and mode the numbers of `measure` and `differs`, the
    `differences` from the first conversations of the first variant; `outputs.json`, what those left; and
    `steps.json`, the times of every step. With `swap`, the result has `swaps` too. A row that `out` has from a
    run that ended early is kept and not measured again.

    With `pack`, the folder of a pack, the engine serves the thinker of that pack (`paper.profile`). If it has the
    streaming ear, `trained` is the trainer's checkpoint that the pack was made from and `spoken` a stored dev
    set, whose clips are the user of two rows that come first, the longest first: `equal` over a conversation
    as long as the engine holds one, and `long` over LONG_S seconds."""
    import replay

    from saplex.eval import run, sets
    from saplex.serve.engines.paper_ja import served

    out = Path(out)
    kept = {name: out / f"{name}.json" for name in ("result", "outputs", "steps")}
    result, wanted, steps = (
        json.loads(file.read_text(encoding="utf-8")) if file.exists() else None for file in kept.values()
    )
    save = lambda name, found: kept[name].write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")  # noqa: E731
    heard = [timeline(item["clips"], seconds) for item in run.heard_items(folder, conversations, TURNS)]
    engine = served(paper.profile(pack, out) if pack else replay.LIVE)
    began = time.perf_counter()
    engine.open()
    result = {"variants": []} | (result or {})
    result |= {"open_s": round(time.perf_counter() - began, 1), "frames": heard[0].size // FRAME}
    if engine.hearing is not None:
        clips = [clip["pcm"] for item in sets.load(sets.find(spoken))["items"] for clip in item["clips"]]
        rows = {"equal": (equal, engine._engine.cap_frames() * FRAME / RATE), "long": (long, LONG_S)}
        for name, (row, length) in rows.items():
            if name not in result:
                result[name] = row(engine, timeline(clips, length), trained)
                save("result", result)
    paced, steps = waits(engine), steps or {}
    for variant in variants:
        row = next((row for row in result["variants"] if row["name"] == variant["name"]), None)
        if row is None:
            row = {"name": variant["name"], "modes": {}}
            result["variants"].append(row)
        modes = [mode for mode in variant.get("modes", PACE[:2]) if mode not in row["modes"]]
        if modes:
            prepare(engine, variant)
        for mode in modes:
            left, numbers, steps[f"{variant['name']}/{mode}"] = measure(engine, heard, variant, mode, paced.get(mode))
            if wanted is None:
                wanted = left
                save("outputs", wanted)
            row["modes"][mode] = numbers | {"differs": differences(wanted, left)}
            save("result", result)
            save("steps", steps)
    if swap and "swaps" not in result:
        result["swaps"] = swaps(engine, heard[0])
        save("result", result)
    engine.close()
