"""The worker of the paper engine: a process of the authors' Python that opens the engine and serves it
(docs/spec/07-serving.md, "Operating mode").

    python -m saplex.serve.paper_worker <profile> <port> [<ready>]

The container of the worker starts it (`saplex.serve.cloud_app`): torch, moshi and the authors' package are in the
authors' environment alone, and that environment has the server and its WebSocket library too. The engine is
stepped by the thread that opened it. The process ends with its container.

The revision that the worker tells a client is the run of `scripts/run_paper.py::pack` whose files the profile
names, as `<task>/<run id>` on the volume of the runs.

With SAPLEX_HEAD, the file of the thinker with the head LoRA (on the volume of the runs), the engine has its head
with the persona beside the profile (`configs/persona_ja.txt`) and offers the visitor the head: on is that file
and the head, off the thinker of the profile alone (`paper_ja.PaperJaEngine.start`). Without it there is no head.
The worker does not start if the deployment is open and the head LoRA is provisional (`paper_ja.released`).

With SAPLEX_RECORD=1 the engine keeps every conversation below `saplex.serve.recordings.MOUNT`, with its frame
log. The worker does not start if the deployment is open too (`saplex.serve.gateway.recording`).

A cold start says every phase in a line as it ends (`phases`, POINTS), with the seconds since the process began.
The first says whether the compiler's cache of this engine was there (`saplex.serve.engines.compiled`): with it the
steps are not compiled again and the files of the profile are not hashed (the offline job that built it did,
decision 0137); without it they are compiled and hashed as before. With a head the server listens before the
head is built: the engine opens with the head, its positions of text and its pack checked, and the turns of noise
of the head follow behind it, each between two conversations (`worker_app`, `paper_ja.PaperJaEngine.build`); the
last phase is then `the head is built`.

With <ready>, a file descriptor that the container gave it (`saplex.serve.cloud_app._paper`, for its GPU memory
snapshot), the process builds the head before it serves, writes a line on <ready> and closes it, and listens only
once a line comes on its input (`cloud_app._listen`), after the snapshot. A piece of the head that fails ends the
build, logged, as behind the server: the engine is whole without its head.
"""

import contextlib
import functools
import importlib
import os
import re
import sys
import time
from pathlib import Path

from saplex.serve import gateway, recordings
from saplex.serve.engines import compiled, paper_ja
from saplex.serve.protocol import MAX_CONTROL_BYTES
from saplex.serve.worker import log, worker_app

PACK = r"ckpt: /runs/(\S+)/checkpoints/thinker/"  # in a profile: the run whose files it names
THEIRS, OURS = "duplexaudio.serving.realtime.", "saplex.serve.engines."
QWEN, STEP = "transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe", "duplexaudio.inference.thinker.fast_thinker"
# Where the phases of a cold start end, in their order: a module, a function of it or of a class of it, and the
# phases that its first calls end (None: that call ends none). The last three are of a worker with SAPLEX_HEAD.
POINTS = (
    (THEIRS + "engine", "check_md5s", ("the files of the profile are hashed",)),
    (QWEN, "Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained", ("the thinker is on the device",)),
    (THEIRS + "thinker", "ThinkerRunner.load", ("the thinker is loaded",)),
    (OURS + "paper_ja", "PaperJaEngine._talker", ("the talker is on the device",)),
    (THEIRS + "codec", "StreamingDecoder.__init__", ("the ear and the codec are on the device",)),
    (STEP, "BatchedCompiledThinker.prefill", ("the mouth has read its prompt",)),
    (STEP, "BatchedCompiledThinker.warmup", ("the step of the mouth is warm",)),
    (STEP, "BatchedCompiledThinker.reprefill", ("the mouth has read its prompt again",)),
    (THEIRS + "talker", "StreamingTalker.warmup", ("the talker is warm",)),
    (THEIRS + "engine", "RealtimeEngine.load", ("the codec is warm",)),
    (OURS + "paper_ja", "PaperJaEngine.step", ("the first step is done",)),
    (OURS + "paper_ja", "PaperJaEngine._finish", (None, "the first conversation is over")),
    (OURS + "head", "Head.open", ("the head has read its persona and its step is warm",)),
    (OURS + "head", "position", ("the positions of text are warm",)),
    (OURS + "paper_ja", "PaperJaEngine._swap", ("the head pack is in place", "the start pack is in place again")),
)


@contextlib.contextmanager
def phases(points, began, clock=time.monotonic):
    """While the block runs, a call of `points` (as POINTS) that ends a phase of the cold start says so, and so does
    `mark(phase)`, which the block gets: `cold start: <phase> at <seconds since `began`> s`, then how many of
    these seconds `torch.compile` has compiled and how many it has captured CUDA graphs so far (the graphs that
    moshi captures by itself, of the talker and the codec, are not among them). The functions are as they were
    when the block ends; a point that is not there stops the worker."""
    from torch._dynamo.callback import CallbackTrigger, callback_handler

    spent, since, undo = [0.0, 0.0], [], []  # `spent`: the seconds of compilation and of capture

    def mark(phase):
        took = f"{spent[0]:.1f} s of it compiling and {spent[1]:.1f} s capturing CUDA graphs"
        print(f"cold start: {phase} at {clock() - began:.1f} s, {took}", flush=True)

    def ending(call, ends):
        @functools.wraps(call)
        def ended(*args, **more):
            out = call(*args, **more)
            if phase := next(ends, None):
                mark(phase)
            return out

        return ended

    def start(how):
        since.append(clock())

    def end(how):
        spent[how.callback_trigger is CallbackTrigger.CUDAGRAPH_RECORDING] += clock() - since.pop()

    callback_handler.register_start_callback(start)
    callback_handler.register_end_callback(end)
    try:
        for module, path, ends in points:
            *owners, name = path.split(".")
            owner = functools.reduce(getattr, owners, importlib.import_module(module))
            call, own = getattr(owner, name), vars(owner).get(name)  # `own` None: inherited
            setattr(owner, name, ending(call, iter(ends)))
            undo.append((owner, name, own))
        yield mark
    finally:
        for owner, name, own in undo:
            delattr(owner, name) if own is None else setattr(owner, name, own)
        callback_handler.remove_start_callback(start)
        callback_handler.remove_end_callback(end)


def main(profile: str, port: str, ready: str = "") -> None:
    import uvicorn

    began = time.monotonic()
    record = gateway.recording(os.environ)  # Limit: no recording in an open deployment
    revision = re.search(PACK, Path(profile).read_text(encoding="utf-8")).group(1)
    gateway.log_to(sys.stdout)
    head_pack = os.environ.get("SAPLEX_HEAD") or None
    paper_ja.released(head_pack, os.environ)  # Limit: no provisional head LoRA in an open deployment
    persona = head_pack and (Path(profile).parents[1] / "persona_ja.txt").read_text(encoding="utf-8").strip()
    engine = paper_ja.served(profile, watch=record, record=recordings.MOUNT if record else None, head=persona)
    engine.head_pack = head_pack
    said = contextlib.ExitStack()  # the phases are said until the engine is whole
    mark = said.enter_context(phases(POINTS, began))
    cached, line = compiled.load(profile)  # what the offline job compiled for this engine, if it did
    mark(line)
    engine.verify = not cached  # that job's start hashed the files of the profile (decision 0137)
    engine.open(later=True)
    mark("the engine is open")

    def build() -> bool:
        """The next piece of the head behind the open mouth (`worker_app`); behind the last one the phases end."""
        if engine.build():
            return True
        mark("the head is built")
        said.close()
        return False

    behind = build if persona else None
    if not persona:
        said.close()
    if ready:  # the engine whole before the snapshot, and nothing left to build behind the server
        try:
            while behind and behind():
                pass
        except Exception:  # as `worker_app` does: the worker serves with the head off (spec 07)
            log.exception("the rest of the engine's start failed: it serves without it")
        behind = None
        os.write(int(ready), b"\n")
        os.close(int(ready))
        sys.stdin.readline()
    uvicorn.run(
        worker_app(engine, revision, engine.token_text, behind),
        host="0.0.0.0",
        port=int(port),
        access_log=False,
        log_level="warning",
        lifespan="on",  # the head is built behind the start of the server
        ws_max_size=MAX_CONTROL_BYTES,  # Limit: no message of a client is longer than 1024 bytes
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
