"""The step of the paper engine, timed part by part, and the outputs of its variants compared (task M7-A5).

`main` is the child of the job of `scripts/profile_step.py`, in the authors' Python (`saplex.cloud.paper.call`:
this module needs numpy, which the Python of the job has not). One engine is opened, as it is served, and holds the
same conversations for every variant: the user's channel of a conversation is fixed (questions at fixed times over
digital silence), and so is its seed, so what the engine feeds, samples, says and sounds must be the same from
variant to variant.

A variant is a dictionary: `name`; `mimi`, whether Mimi runs under CUDA graphs (else as the profile says);
`ours`, the parts of the step that are ours (`saplex.serve.engines.paper_ja.PARTS`; else all); `collect`, whether
the garbage collector runs during a conversation (else as the engine leaves it); `modes`, how its conversations
are held (MODES; else PACE[:2]); `paced`, how many of the conversations the paced modes hold (else all); and
`ear` (task M7-B5): with "both" the streaming ear (`saplex.model.ear`) hears every frame beside Mimi, with "alone"
it hears in the place of Mimi's encoder, which does not run: the codes are those that the last variant with "both"
got for the same frames, so that variant comes first and holds the same conversations. The vector of the ear is
not read, so the conversations stay those of the engine, and the result has `ear`: the time of the ear's step
alone, and the frames whose codes Mimi made (`mimi`) and those whose codes were `kept`.
"""

import gc
import hashlib
import json
import subprocess
import time
import warnings
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np

from saplex.cloud import upstream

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


def hearing(device):
    """The streaming ear as a part of the engine's step: a function of the samples of a frame (24 kHz, on the
    GPU) that gives the vector that the thinker would read, as one CUDA graph: the frame at 16 kHz, the log-mel of
    its 8 mel frames (`saplex.model.ear.mel`: the floor under the largest value so far), and
    `saplex.model.ear.step` on the ear's state. Linear interpolation stands in for the streaming resampler that a
    served ear needs, and costs as much. The weights are the offline encoder's, all in bf16: the time is that of a
    student with its LoRA folded into the weights and everything in bf16, which serving has to do (not written;
    `ear_train.load` gives float32 parameters and LoRA modules)."""
    import torch
    from moshi.utils.compile import CUDAGraphed
    from transformers import WhisperFeatureExtractor

    from saplex.cloud import ear as cloud
    from saplex.cloud import japanese
    from saplex.model import ear

    extractor = WhisperFeatureExtractor.from_pretrained(str(japanese.snapshot()))
    filters = torch.from_numpy(extractor.mel_filters).to(device, torch.float32)
    encoder = cloud.tower().to(device, torch.bfloat16)
    state = ear.empty(encoder)
    tail = torch.zeros(1, ear.FFT - ear.HOP, device=device)  # the samples before the frame
    peak = torch.full((1,), -torch.inf, device=device)  # the largest log-mel value so far

    def hear(frame):
        wave = torch.nn.functional.interpolate(frame.view(1, 1, -1), size=ear.STEP, mode="linear").view(1, -1)
        samples = torch.cat((tail, wave), 1)
        tail.copy_(samples[:, -tail.shape[1] :])
        return ear.step(encoder, ear.mel(filters, samples, peak).to(torch.bfloat16), state)

    return CUDAGraphed(hear)


def heard(core, alone, known, calls):
    """In the place of `encode` of the Mimi encoder of the engine `core`, for a variant with `ear`: the ear of
    `hearing` hears the frame, and the codes are Mimi's, kept in `known` in the order of the frames; with `alone`
    they are those of `known` (Mimi's depend on the frames before, so the frames must be the same in the same
    order: ValueError else). `calls` counts the frames of each kind. Returns the function, and the times of 500
    steps of the ear alone."""
    import torch

    hear, mimi = hearing(core.device), core.encoder.encode

    def alone_ms():
        frame, times = torch.zeros(FRAME, device=core.device), []
        for _ in range(520):
            torch.cuda.synchronize()
            began = time.perf_counter()
            hear(frame)
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - began))
        return times[20:]  # behind the steps in which the graph is made

    def encode(frame):
        hear(torch.from_numpy(frame).to(core.device))
        at, key = calls["kept"] + calls["mimi"], hash(frame.tobytes())
        if not alone:
            calls["mimi"] += 1
            known[at] = key, mimi(frame).clone()
        elif known.get(at, [None])[0] != key:
            raise ValueError(f"the frame {at} is not the one that Mimi heard")
        else:
            calls["kept"] += 1
        return known[at][1]

    return encode, core.run(alone_ms)


def prepare(engine, variant, known=None, calls=None):
    """Make the open `engine` the one of `variant`, and hold a dry conversation: what a variant captures or
    compiles at its first steps is done before it is timed. For a variant with `ear` (see `heard`: `known` and
    `calls` are its) the times of the ear's step alone are returned."""
    from saplex.serve.engines import paper_ja

    core, alone = engine._engine, None
    vars(core.encoder).pop("encode", None)  # of the variant before
    core.encoder.graphed = core.decoder.graphed = variant.get("mimi", core.prof.frontend.mimi_cuda_graph)
    if variant.get("ear"):
        core.encoder.encode, alone = heard(core, variant["ear"] == "alone", known, calls)
    engine.tune(ours=tuple(variant.get("ours", paper_ja.PARTS)))
    converse(engine, np.zeros(paper_ja.DRY * FRAME, np.float32), 0, variant)
    return alone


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


def main(out, variants, folder, conversations, seconds, swap):
    """The engine as it is served holds `conversations` conversations of `seconds` seconds
    in the voices of the audio files of `folder` for each of `variants`, in each of its modes. `out` gets
    `result.json` after every variant: for each variant and mode the numbers of `measure` and `differs`, the
    `differences` from the first conversations of the first variant; `outputs.json`, what those left; and
    `steps.json`, the times of every step. With `swap`, the result has `swaps` too."""
    import replay

    from saplex.eval import run
    from saplex.serve.engines.paper_ja import served

    out = Path(out)
    heard = [timeline(item["clips"], seconds) for item in run.heard_items(folder, conversations, TURNS)]
    engine = served(replay.LIVE)
    began = time.perf_counter()
    engine.open()
    result = {"open_s": round(time.perf_counter() - began, 1), "frames": heard[0].size // FRAME, "variants": []}
    paced, wanted, steps, known = waits(engine), None, {}, {}
    for variant in variants:
        calls = Counter()
        alone = prepare(engine, variant, known, calls)
        row = {"name": variant["name"], "modes": {}}
        if alone:
            row["ear"] = calls  # filled as the conversations go
            row["ear"]["step"] = spread(alone)
        result["variants"].append(row)
        for mode in variant.get("modes", PACE[:2]):
            left, numbers, steps[f"{variant['name']}/{mode}"] = measure(engine, heard, variant, mode, paced.get(mode))
            if wanted is None:
                wanted = left
                (out / "outputs.json").write_text(json.dumps(wanted, ensure_ascii=False), encoding="utf-8")
            row["modes"][mode] = numbers | {"differs": differences(wanted, left)}
            (out / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            (out / "steps.json").write_text(json.dumps(steps), encoding="utf-8")
    if swap:
        result["swaps"] = swaps(engine, heard[0])
        (out / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    engine.close()
