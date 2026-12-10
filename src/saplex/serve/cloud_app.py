"""The demo on Modal: the worker with the engine and the gateway in front of it (docs/spec/07-serving.md, section
"Deployment"; docs/reports/M1b-05-deploy.md has the commands and what they cost).

    modal deploy -m saplex.serve.cloud_app                               the fake engine, admission closed
    SAPLEX_ENGINE=llm_jp_moshi modal deploy -m saplex.serve.cloud_app    the baseline on its GPU
    SAPLEX_WORKER_REGION=us modal deploy -m saplex.serve.cloud_app       the worker anywhere in the US, not beside
    SAPLEX_ENGINE=paper_ja SAPLEX_RECORD=1 modal deploy -m saplex.serve.cloud_app
                                                                         closed, and the worker keeps its conversations
    SAPLEX_ENGINE=paper_ja SAPLEX_SNAPSHOT=1 modal deploy -m saplex.serve.cloud_app
                                                                         the worker starts from its memory snapshot
    SAPLEX_APP=saplex-load modal deploy -m saplex.serve.cloud_app       an app of its own, beside that of the demo

Deploying makes the gateway reachable from the internet: it is the owner's step. The workspace and the environment
are those of the Modal profile of the command; the settings are read from its environment and travel into the
containers. This is the only module of the package that imports the client of the provider.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path

import modal

from saplex import locks
from saplex.cloud import upstream, volume
from saplex.serve import gateway, recordings, store
from saplex.serve.admission import SESSION_S, TICKET_S
from saplex.serve.engines.fake import FakeEngine
from saplex.serve.engines.llm_jp_moshi import LlmJpMoshiEngine
from saplex.serve.protocol import MAX_CONTROL_BYTES
from saplex.serve.worker import worker_app

APP = os.environ.get("SAPLEX_APP", "saplex-demo")  # a test deploys under a name of its own
SECRET = "saplex-demo"  # the Modal Secret with the keys `saplex.serve.gateway.SECRETS`
MODEL = "llm-jp/llm-jp-moshi-v1"
LOCKS = "/root/locks"  # where the images hold the directory `locks` of the repository
SOURCES = "/root"  # where the images hold the package
COMMIT = "import json; print(json.load(open('/locks/code.json'))['third_party/awaken']['revision'])"
PORT = 8000
# Engine -> its class, the revision of its weights, and the host of its worker: the GPU, the physical cores, the GiB
# of memory (what the cost model of spec 07 prices) and `cold_s`, the seconds that a lease gives the worker to start.
# Of the paper engine, in the image of its worker: the profile of the evaluations with the room tone of stage 4
# under the user's channel (decision 0071).
PROFILE = "/configs/serve/profile_ja_live.yaml"
# The paper engine has no class here: it runs in the authors' Python, in a process of its own
# (`saplex.serve.paper_worker`, which reads the revision in the profile), on the host that its evaluation ran on.
ENGINES = {
    "fake": (FakeEngine, "none", None, 1, 1, 60),
    "llm_jp_moshi": (LlmJpMoshiEngine, volume.MODELS[MODEL], "A10", 4, 16, 180),
    "paper_ja": (None, None, "H200", 8, 128, 300),
}
ENGINE = os.environ.get("SAPLEX_ENGINE", "fake")
KIND, REVISION, GPU, CORES, GIB, COLD_S = ENGINES[ENGINE]
# "1": the worker of the paper engine starts from a GPU memory snapshot of its container, taken with the engine open
# and its head built (decision 0138); off until a deployed worker has tried it (M7-C5). No other engine has one.
SNAPSHOT = os.environ.get("SAPLEX_SNAPSHOT", "0")
# What the worker reads: the pinned models for an engine on a GPU, and the files of the profile for the paper engine
VOLUMES = ((volume.MOUNT, volume.NAME), (volume.RUNS_MOUNT, volume.RUNS))[: bool(GPU) + (ENGINE == "paper_ja")]
# Region of the containers of a server -> what pinning them there multiplies every price by
# (modal.com/docs/guide/region-selection, read on 2026-12-07: a broad region 1.15, a narrow one 1.75). Empty pins
# nothing. The gateway is by default in `us-west` (Oregon; decision 0120) and the worker beside it: every packet of
# a conversation takes the way between them.
BROAD, NARROW = Fraction("1.15"), Fraction("1.75")
REGIONS = {"": Fraction(1), "us": BROAD, "eu": BROAD, "ap": BROAD} | dict.fromkeys(
    ("us-east", "us-central", "us-south", "us-west", "eu-west", "eu-north", "eu-south")
    + ("ap-northeast", "ap-southeast", "ap-south"),
    NARROW,
)
GATEWAY_REGION = os.environ.get("SAPLEX_GATEWAY_REGION", "us-west")
WORKER_REGION = os.environ.get("SAPLEX_WORKER_REGION", GATEWAY_REGION)
# A region that is not in the table has no known price: the deployment stops here.
GATEWAY_TIMES, WORKER_TIMES = REGIONS[GATEWAY_REGION], REGIONS[WORKER_REGION]
# Two pinned regions of which neither lies within the other keep the worker away from the gateway: it stops here too.
# Empty is no pin, which the code cannot judge.
WIDE, NARROWER = sorted((GATEWAY_REGION, WORKER_REGION), key=len)
if WIDE and not f"{NARROWER}-".startswith(f"{WIDE}-"):
    raise ValueError(f"the worker in {WORKER_REGION} is never beside the gateway in {GATEWAY_REGION}")
# The provider routes the requests of a server through a region that is named apart from that of its containers
# (`routing_region` of Modal 1.7.0, `us-east` unless told). Both servers are routed through the narrow region that
# is pinned: the packets of a conversation pass the proxy of the gateway and that of the worker.
ROUTING_REGION = NARROWER if REGIONS[NARROWER] == NARROW else "us-east"
SETTINGS = {name: os.environ.get(name, unset) for name, unset in gateway.SETTINGS.items()}
SETTINGS |= {"SAPLEX_APP": APP, "SAPLEX_ENGINE": ENGINE, "SAPLEX_SNAPSHOT": SNAPSHOT}
SETTINGS |= {"SAPLEX_GATEWAY_REGION": GATEWAY_REGION, "SAPLEX_WORKER_REGION": WORKER_REGION}
SNAPPED = gateway.snapped(SETTINGS)  # read by the gateway too, for the page's estimate of a start
# Limit: a public visitor is never recorded. A deployment that records and is open stops here.
RECORD = gateway.recording(SETTINGS) and ENGINE == "paper_ja"

# pyproject.toml declares these as the dependencies of the package and its extras `serve` and `moshi`. The package
# `moshi` brings the numpy that it works with.
SERVER = ("uvicorn==0.55.0", "websockets==16.1.1")
NUMPY = "numpy==2.5.5"
slim = modal.Image.debian_slim(python_version="3.12")
worker_image = slim.uv_pip_install(*SERVER, *(("moshi==0.2.13", "torch==2.8.0") if GPU else (NUMPY,)))
gateway_image = slim.uv_pip_install(*SERVER, NUMPY, "psycopg[binary]==3.3.9")
checkout = Path(__file__).resolve().parents[3]  # of the command that deploys; a container reads LOCKS and PROFILE
if ENGINE == "paper_ja":
    # The image of scripts/run_paper.py, layer for layer: the authors' checkout at the commit of the code lock and
    # their environment, which has the server too. Then numpy, which this module imports in the Python of the
    # container, the profile, where `PROFILE` is in a container, and the persona, the head's system message.
    # `worker_built` are the layers that are built: `scripts/check_live.py` puts a browser on them, below the files
    # of the checkout.
    worker_built = (
        slim.apt_install("git", "ffmpeg")
        .pip_install("uv==0.13.12")
        .add_local_file(checkout / "locks" / "code.json", "/locks/code.json", copy=True)
        .run_commands(
            "git clone https://github.com/avera-labs/AwakenFullDuplex-Qwen3Omni /opt/awaken",
            f'git -C /opt/awaken checkout --detach "$(python -c "{COMMIT}")"',
            "cd /opt/awaken && env -u UV_INDEX_URL UV_PYTHON_INSTALL_DIR=/opt/uv-python uv sync --locked",
        )
        .uv_pip_install(NUMPY)
    )
    worker_image = worker_built.add_local_dir(checkout / "configs" / "serve", str(Path(PROFILE).parent))
    worker_image = worker_image.add_local_file(checkout / "configs" / "persona_ja.txt", "/configs/persona_ja.txt")
worker_image, gateway_image = (
    image.add_local_python_source("saplex").add_local_dir(checkout / "locks", LOCKS)
    for image in (worker_image, gateway_image)
)
app = modal.App(APP)
recorded = modal.Volume.from_name(recordings.NAME, create_if_missing=True)


def _where(server: str) -> None:
    """Say in the log where the container runs: nothing else tells whether a server is far from the other or from
    the store."""
    region, cloud = os.environ.get("MODAL_REGION", "unknown"), os.environ.get("MODAL_CLOUD_PROVIDER", "unknown")
    print(f"region: the {server} runs in {region} of {cloud}", flush=True)


def _serve(make, **how) -> None:
    """Serve the ASGI app that `make` returns on PORT, and return once the server listens.

    `make` and the server run in one thread, so an engine is stepped by the thread that opened it. The log of the
    container gets the lines of the package (the end of a conversation is one: uvicorn sets up only its own), and
    first the line that says where the container runs.
    """
    import uvicorn

    gateway.log_to(sys.stdout)
    _where(make.__name__.strip("_"))
    servers, errors = [], []

    def run() -> None:
        try:
            config = uvicorn.Config(make(), host="0.0.0.0", port=PORT, access_log=False, log_level="warning", **how)
            servers.append(uvicorn.Server(config))
            servers[0].run()
        except BaseException as error:  # also the SystemExit of a server that cannot listen
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    while not (servers and servers[0].started):
        if not thread.is_alive():
            raise RuntimeError("the server ended before it listened") from (errors[0] if errors else None)
        time.sleep(0.1)


def _worker():
    """Return the app of the worker around its engine, which is verified and opened here. The lines that are
    printed are the phases of a cold start, in seconds since the container called its class."""
    began = time.monotonic()
    if GPU is None:
        engine, token_text = KIND(), str
    else:
        engine = KIND(volume.snapshot(MODEL))
        token_text = engine.token_text
        with tempfile.TemporaryDirectory() as scratch:
            problems = volume.drift(f"{LOCKS}/models.json", engine.root, Path(scratch, "models.json"))
        if problems:
            raise RuntimeError("\n".join(problems))
        print(f"cold start: the weights are verified at {time.monotonic() - began:.1f} s")
    engine.open()
    print(f"cold start: the engine is open at {time.monotonic() - began:.1f} s")
    return worker_app(engine, REVISION, token_text)


def _paper(log=None, whole=False) -> subprocess.Popen:
    """Start the process of the paper engine in the authors' Python and return it once it listens; or, `whole`,
    once it has opened the engine and built its head, and waits for `_listen` to listen: the memory snapshot is
    taken in between. Its lines, which are those of `_worker` and of the package, go to the log of the container, or
    to the open file `log`."""
    _where("worker")
    env = upstream.environment(Path(tempfile.mkdtemp())) | {"PYTHONPATH": SOURCES, "PYTHONUNBUFFERED": "1"}
    command = [upstream.BIN / "python", "-m", "saplex.serve.paper_worker", PROFILE, str(PORT)]
    how = {"stdout": log, "stderr": subprocess.STDOUT if log else None}
    if not whole:
        return _listening(subprocess.Popen(command, env=env, **how))
    # torch.compile compiles in the process itself: no pool of processes of its own for the snapshot to hold.
    env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    ready, said = os.pipe()  # the process writes a line on it once the engine is whole
    child = subprocess.Popen([*command, str(said)], env=env, stdin=subprocess.PIPE, pass_fds=(said,), **how)
    os.close(said)
    with open(ready, "rb") as line:
        if not line.read(1):
            raise RuntimeError("the engine ended before it was whole")
    return child


def _watch(child: subprocess.Popen) -> None:
    """A container whose engine has ended serves nothing: it ends too, and the next request starts another."""
    threading.Thread(target=lambda: os._exit(child.wait() or 1), daemon=True).start()


def _listen(child: subprocess.Popen) -> None:
    """Tell the process of an engine that `_paper` started whole to listen, and return once it does: after the
    memory snapshot, in the container that took it and in every one restored from it. Nothing that the process
    holds is of a conversation: each gets its seed from its lease, and its clocks then."""
    _where("worker")  # a restored container may run elsewhere than the one that took the snapshot
    child.stdin.write(b"\n")
    child.stdin.close()
    _listening(child)


def _listening(child: subprocess.Popen) -> subprocess.Popen:
    """Return `child`, the process of the paper engine, once it listens."""
    while child.poll() is None:
        try:
            socket.create_connection(("127.0.0.1", PORT), 1).close()
        except OSError:
            time.sleep(0.5)
        else:
            return child
    raise RuntimeError("the server ended before it listened")


def _gateway():
    """Return the app of the gateway: the ledger in the store of the secret, and the worker at its address."""
    worker = modal.Server.from_name(APP, "Worker").get_url()
    if not worker:
        raise RuntimeError("the worker has no address")
    prices = json.loads(Path(LOCKS, "prices.json").read_text(encoding="utf-8"))
    price = WORKER_TIMES * locks.usd_per_second(prices, GPU, CORES, GIB)  # what the worker costs in its region
    db = store.connect(os.environ["SAPLEX_LEDGER_DSN"])
    return gateway.build({**os.environ, **SETTINGS}, db, worker, price, COLD_S)


# Not public: the proxy of the provider refuses a request without a proxy token before it reaches a container, and a
# refused request starts none. Limit: one GPU container at most, and none 180 s after the last request. With
# SNAPPED the provider keeps a GPU memory snapshot of the container (an alpha option of Modal 1.7) and restores it.
@app.server(
    image=worker_image,
    env={**SETTINGS, "HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1"},
    gpu=GPU,
    cpu=CORES,
    memory=1024 * GIB,
    volumes={mount: modal.Volume.from_name(name).with_mount_options(read_only=True) for mount, name in VOLUMES}
    | ({recordings.MOUNT: recorded} if RECORD else {}),
    max_containers=1,
    # No grace period here: whether an idle container waits it out is not known, and no lease reserves those GPU
    # seconds. The gateway asks the worker every 30 s while a conversation runs, which keeps this window open.
    scaledown_window=gateway.IDLE_S,
    routing_region=ROUTING_REGION,
    compute_region=WORKER_REGION or None,
    # A container that does not listen when the lease that asked for it is over is ended: it has then cost the
    # lease, the idle time and the end at most, which is what a lease reserves.
    startup_timeout=COLD_S + TICKET_S + int(SESSION_S),
    port=PORT,
    **({"enable_memory_snapshot": True, "experimental_options": {"enable_gpu_snapshot": True}} if SNAPPED else {}),
)
class Worker:
    # Without SNAPPED `start` alone starts the container. With it `start` runs before the snapshot and `listen` after
    # it, in that container and in every one restored from it.
    @modal.enter(snap=SNAPPED)
    def start(self) -> None:
        if ENGINE != "paper_ja":
            # Limit: the gateway passes on what a client sent, and no message of a client is longer than 1024 bytes.
            _serve(_worker, lifespan="off", ws_max_size=MAX_CONTROL_BYTES)
        elif SNAPPED:
            self.child = _paper(whole=True)
        else:
            _watch(_paper())

    if SNAPPED:

        @modal.enter()
        def listen(self) -> None:
            _listen(self.child)
            _watch(self.child)


# The only public address. It writes no access log: the path of a poll is the lease ID of a visitor.
@app.server(
    image=gateway_image,
    env=SETTINGS,
    secrets=[modal.Secret.from_name(SECRET, required_keys=list(gateway.SECRETS))],
    cpu=1,
    memory=1024,
    max_containers=1,
    # The provider stops a server 60 s after its last HTTP request unless told otherwise, also under an open
    # WebSocket: the last request of a visitor comes before the ticket (60 s) and the session (60 s).
    scaledown_window=gateway.FRONT_IDLE_S,
    exit_grace_period=gateway.FRONT_GRACE_S,
    routing_region=ROUTING_REGION,
    compute_region=GATEWAY_REGION or None,
    startup_timeout=60,
    port=PORT,
    unauthenticated=True,
)
class Gateway:
    @modal.enter()
    def start(self) -> None:
        _serve(_gateway, ws_max_size=MAX_CONTROL_BYTES)  # Limit: no message of a client is longer than 1024 bytes


# Limit: a recording is deleted 14 days after its conversation. Every deployment has this, also one that records
# no more.
@app.function(image=gateway_image, schedule=modal.Period(days=1), volumes={recordings.MOUNT: recorded})
def prune() -> None:
    print(f"recordings: {len(recordings.prune(recordings.MOUNT, time.time()))} deleted")
