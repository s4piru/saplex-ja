"""Tests of the Modal app of the demo, without the client of the provider, without a server and without a network.

`modal` and `uvicorn` are stand-ins that note what the module asks of them: the options of the two servers, the
images, and the ASGI apps that the containers would serve. Those apps are then driven as `test_gateway.py` drives a
gateway. The last test imports the module with the real client where that is installed: the client checks the
options of a server when the class is decorated.
"""

import importlib
import json
import logging
import os
import sqlite3
import sys
import types
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from importlib.metadata import requires
from pathlib import Path

import pytest
import reconcile_billing
from packaging.requirements import Requirement
from test_gateway import ENV, WORKER, Stack
from test_relay import Browser, fake_clock, kinds, mic, told
from test_worker import Talker

from saplex import locks
from saplex.cloud import volume
from saplex.serve import gateway, recordings
from saplex.serve.ledger import Refusal
from saplex.serve.protocol import pack_control

ROOT = Path(__file__).resolve().parents[2]
SECRETS = {name: ENV[name] for name in gateway.SECRETS}


class Image:
    """An image as the list of the steps that built it."""

    def __init__(self, steps=()):
        self.steps = steps

    def __getattr__(self, step):
        return lambda *args, **how: Image((*self.steps, (step, *args, *how.values())))


def stand_in_for_modal():
    modal = types.ModuleType("modal")
    modal.servers, modal.functions, modal.entered = {}, {}, {}

    class App:
        def __init__(self, name):
            modal.app = name

        def server(self, **options):
            def register(cls):
                modal.servers[cls.__name__] = options
                return cls

            return register

        def function(self, **options):
            def register(function):
                modal.functions[function.__name__] = options
                return function

            return register

    modal.App = App
    modal.Image = Image()

    def enter(snap=False):  # `entered`: whether each method of a server runs before the memory snapshot
        def note(method):
            modal.entered[method.__qualname__] = snap
            return method

        return note

    modal.enter = enter
    modal.Secret = types.SimpleNamespace(from_name=lambda name, required_keys: (name, required_keys))
    mounted = types.SimpleNamespace(with_mount_options=lambda read_only: ("read-only", read_only))
    kept = {volume.NAME: mounted, volume.RUNS: mounted, (recordings.NAME, True): "the volume of the recordings"}
    modal.Volume = types.SimpleNamespace(
        from_name=lambda name, create_if_missing=None: kept[(name, create_if_missing) if create_if_missing else name]
    )
    modal.Period = lambda days: ("every", days, "days")
    address = types.SimpleNamespace(get_url=lambda: modal.worker)
    modal.Server = types.SimpleNamespace(from_name=lambda app, name: {(modal.app, "Worker"): address}[app, name])
    modal.worker = WORKER
    return modal


def stand_in_for_uvicorn():
    """A server that listens at once and serves nothing: `served` holds what it was given."""
    uvicorn = types.ModuleType("uvicorn")
    uvicorn.served = []
    uvicorn.Config = lambda app, **how: (app, how)

    class Server:
        def __init__(self, config):
            self.config, self.started = config, False

        def run(self):
            uvicorn.served.append(self.config)
            self.started = True

    uvicorn.Server = Server
    return uvicorn


@pytest.fixture
def deploy(monkeypatch):
    """Import the module as `modal deploy` does in an environment with the settings `env`, and return it."""

    def deploy(**env):
        deployment = ("SAPLEX_APP", "SAPLEX_ENGINE", "SAPLEX_GATEWAY_REGION", "SAPLEX_WORKER_REGION", "SAPLEX_SNAPSHOT")
        for name in (*deployment, *gateway.SETTINGS):
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setitem(sys.modules, "modal", stand_in_for_modal())
        monkeypatch.setitem(sys.modules, "uvicorn", stand_in_for_uvicorn())
        sys.modules.pop("saplex.serve.cloud_app", None)
        return importlib.import_module("saplex.serve.cloud_app")

    yield deploy
    sys.modules.pop("saplex.serve.cloud_app", None)
    logging.getLogger("saplex").handlers.clear()  # a server that started has set up the log of its container
    for name in ("saplex.serve.gateway", "saplex.serve.relay"):
        logging.getLogger(name).setLevel(logging.NOTSET)


def test_the_worker_opens_to_a_proxy_token_only_and_the_gateway_is_the_one_public_address(deploy):
    servers = deploy().modal.servers
    assert list(servers) == ["Worker", "Gateway"]
    assert "unauthenticated" not in servers["Worker"] and servers["Gateway"]["unauthenticated"] is True
    assert "secrets" not in servers["Worker"]  # the worker holds no key
    assert servers["Gateway"]["secrets"] == [("saplex-demo", list(gateway.SECRETS))]


@pytest.mark.parametrize(
    ("engine", "host"),
    [
        ("fake", {"gpu": None, "cpu": 1, "memory": 1024, "volumes": {}, "startup_timeout": 220}),
        (
            "llm_jp_moshi",
            # 340 s: a container that is not ready when its lease is over (180 s, 100 s and 60 s) is ended
            {
                "gpu": "A10",
                "cpu": 4,
                "memory": 16384,
                "volumes": {"/models": ("read-only", True)},
                "startup_timeout": 340,
            },
        ),
        (
            "paper_ja",
            # the host of its evaluation, with the files of the profile beside the models; 300 s, 100 s and 60 s
            {
                "gpu": "H200",
                "cpu": 8,
                "memory": 131072,
                "volumes": {"/models": ("read-only", True), "/runs": ("read-only", True)},
                "startup_timeout": 460,
            },
        ),
    ],
)
def test_the_worker_is_one_container_on_the_host_of_its_engine_that_ends_180_s_after_its_last_request(
    deploy, engine, host
):
    cloud = deploy(SAPLEX_ENGINE=engine)
    worker, front = cloud.modal.servers["Worker"], cloud.modal.servers["Gateway"]
    assert {name: worker[name] for name in host} == host
    assert (worker["max_containers"], worker["scaledown_window"], worker["port"]) == (1, 180, 8000)
    # No floor, no buffer and no grace period: nothing runs that the options above do not name. The region is the
    # one option that changes the price, and the ledger of the gateway is given that price.
    options = {"image", "env", "gpu", "cpu", "memory", "volumes", "max_containers", "scaledown_window"}
    assert set(worker) == options | {"startup_timeout", "port", "compute_region", "routing_region"}
    assert worker["env"]["HF_HOME"] == "/models/huggingface" and worker["env"]["HF_HUB_OFFLINE"] == "1"
    # The gateway is a small CPU host whatever the engine is, and one process: the relay holds one engine.
    assert "gpu" not in front and "volumes" not in front
    assert (front["cpu"], front["memory"], front["max_containers"], front["port"]) == (1, 1024, 1, 8000)
    assert front["startup_timeout"] == 60
    # The provider stops a server by its last HTTP request, also under an open WebSocket: the gateway outlasts the
    # ticket and the session that may follow that request, and has a session long for what is in flight when it stops.
    assert (front["scaledown_window"], front["exit_grace_period"]) == (100 + 60 + 60, 60 + 30)
    options = {"image", "env", "secrets", "cpu", "memory", "max_containers", "startup_timeout", "port"}
    options |= {"unauthenticated", "scaledown_window", "exit_grace_period", "compute_region", "routing_region"}
    assert set(front) == options


@pytest.mark.parametrize(
    ("setting", "regions", "times", "routed"),
    [
        ({}, ("us-west", "us-west"), ("1.75", "1.75"), "us-west"),  # the worker beside the gateway, in Oregon
        ({"SAPLEX_GATEWAY_REGION": "eu-west"}, ("eu-west", "eu-west"), ("1.75", "1.75"), "eu-west"),  # where it goes
        ({"SAPLEX_WORKER_REGION": "us"}, ("us", "us-west"), ("1.15", "1.75"), "us-west"),  # in the broad one around it
        ({"SAPLEX_WORKER_REGION": "", "SAPLEX_GATEWAY_REGION": "eu"}, (None, "eu"), ("1", "1.15"), "us-east"),
        ({"SAPLEX_GATEWAY_REGION": ""}, (None, None), ("1", "1"), "us-east"),  # no narrow pin: the provider's own
        ({"SAPLEX_GATEWAY_REGION": "", "SAPLEX_WORKER_REGION": "us"}, ("us", None), ("1.15", "1"), "us-east"),
        (
            {"SAPLEX_GATEWAY_REGION": "eu", "SAPLEX_WORKER_REGION": "eu-north"},
            ("eu-north", "eu"),
            ("1.75", "1.15"),
            "eu-north",
        ),
    ],
)
def test_each_server_runs_in_the_region_of_its_setting_and_the_price_of_that_is_known(
    deploy, setting, regions, times, routed
):
    cloud = deploy(**setting)
    assert tuple(cloud.modal.servers[name]["compute_region"] for name in ("Worker", "Gateway")) == regions
    assert (cloud.WORKER_TIMES, cloud.GATEWAY_TIMES) == tuple(Fraction(factor) for factor in times)
    # The requests of both servers are routed through the narrow region that is pinned: the packets of a
    # conversation pass the proxy of each.
    assert [cloud.modal.servers[name]["routing_region"] for name in ("Worker", "Gateway")] == [routed, routed]


@pytest.mark.parametrize(
    ("gateway", "worker"),
    [("us-east", "us-west"), ("us-east", "eu"), ("us", "eu-west"), ("eu", "us"), ("ap-south", "ap-southeast")],
)
def test_a_worker_that_is_never_beside_the_gateway_deploys_nothing(deploy, gateway, worker):
    with pytest.raises(ValueError, match=f"the worker in {worker} is never beside the gateway in {gateway}"):
        deploy(SAPLEX_GATEWAY_REGION=gateway, SAPLEX_WORKER_REGION=worker)


@pytest.mark.parametrize("name", ["SAPLEX_WORKER_REGION", "SAPLEX_GATEWAY_REGION"])
def test_a_region_without_a_price_in_the_table_deploys_nothing(deploy, name):
    with pytest.raises(KeyError):
        deploy(**{name: "us-east-1"})


def test_a_deployment_without_settings_runs_the_fake_engine_and_is_closed(deploy):
    servers = deploy().modal.servers
    closed = {
        "SAPLEX_APP": "saplex-demo",
        "SAPLEX_ENGINE": "fake",
        "SAPLEX_SNAPSHOT": "0",  # no memory snapshot, which only the paper engine may have
        "SAPLEX_OPEN": "0",
        "SAPLEX_HOURS": "",
        "SAPLEX_ORIGINS": "",
    }
    regions = {"SAPLEX_GATEWAY_REGION": "us-west", "SAPLEX_WORKER_REGION": "us-west"}
    limits = dict.fromkeys(("SAPLEX_DAY_CENTS", "SAPLEX_MONTH_CENTS", "SAPLEX_VISITOR_SESSIONS"), "")
    limits |= {"SAPLEX_RECORD": "0", "SAPLEX_HEAD": "", "SAPLEX_SESSION_S": "", "SAPLEX_SILENCE_S": ""}
    assert servers["Gateway"]["env"] == {**closed, "SAPLEX_CLIENT_HEADER": "x-forwarded-for", **limits, **regions}
    assert servers["Gateway"]["env"].items() <= servers["Worker"]["env"].items()


def test_the_settings_of_the_command_that_deploys_travel_into_the_containers(deploy):
    env = {
        "SAPLEX_APP": "saplex-load",
        "SAPLEX_ENGINE": "llm_jp_moshi",
        "SAPLEX_SNAPSHOT": "1",
        "SAPLEX_OPEN": "1",
        "SAPLEX_HOURS": "19:00-23:00",
        "SAPLEX_ORIGINS": "https://demo.example",
        "SAPLEX_CLIENT_HEADER": "x-real-ip",
        "SAPLEX_DAY_CENTS": "200",
        "SAPLEX_MONTH_CENTS": "300",
        "SAPLEX_VISITOR_SESSIONS": "20",
        "SAPLEX_RECORD": "0",
        "SAPLEX_HEAD": "/runs/M7-D3/20261210T000000Z/checkpoints/thinker/model.pt",
        "SAPLEX_SESSION_S": "180",
        "SAPLEX_SILENCE_S": "45",
        "SAPLEX_GATEWAY_REGION": "eu-west",
        "SAPLEX_WORKER_REGION": "eu",
    }
    cloud = deploy(**env)
    servers = cloud.modal.servers
    assert servers["Gateway"]["env"] == env and servers["Gateway"]["env"].items() <= servers["Worker"]["env"].items()
    assert cloud.modal.app == "saplex-load" and cloud.APP == "saplex-load"  # the gateway asks for this app's worker
    with pytest.raises(KeyError):
        deploy(SAPLEX_ENGINE="an engine that is not there")


def test_a_closed_deployment_may_keep_the_conversations_of_its_worker_and_an_open_one_never(deploy):
    plain = deploy(SAPLEX_ENGINE="paper_ja").modal
    assert "/recordings" not in plain.servers["Worker"]["volumes"]
    kept = deploy(SAPLEX_ENGINE="paper_ja", SAPLEX_RECORD="1").modal
    assert kept.servers["Worker"]["volumes"]["/recordings"] == "the volume of the recordings"
    assert kept.servers["Worker"]["env"]["SAPLEX_RECORD"] == "1"  # the process of the engine reads it
    assert "volumes" not in kept.servers["Gateway"]
    with pytest.raises(ValueError, match="records nobody"):  # the deployment stops: a visitor is never recorded
        deploy(SAPLEX_ENGINE="paper_ja", SAPLEX_RECORD="1", SAPLEX_OPEN="1")
    assert "/recordings" not in deploy(SAPLEX_RECORD="1").modal.servers["Worker"]["volumes"]  # no other engine records


def test_every_deployment_deletes_the_recordings_of_more_than_14_days_once_a_day(deploy, monkeypatch, capsys):
    module = deploy(SAPLEX_OPEN="1")
    daily = module.modal.functions["prune"]
    assert daily["schedule"] == ("every", 1, "days")
    assert daily["volumes"] == {"/recordings": "the volume of the recordings"}
    monkeypatch.setattr(module.recordings, "prune", lambda root, now: ["a", "b"] if root == "/recordings" else None)
    module.prune()
    assert capsys.readouterr().out == "recordings: 2 deleted\n"


@pytest.mark.parametrize("engine", ["fake", "llm_jp_moshi"])
def test_the_images_hold_the_package_the_locks_and_pinned_versions_that_pyproject_declares(deploy, engine):
    declared = [Requirement(line) for line in requires("saplex-ja")]  # of the package and of every extra
    servers = deploy(SAPLEX_ENGINE=engine).modal.servers
    for name in ("Worker", "Gateway"):
        base, install, package, locks = servers[name]["image"].steps
        assert base == ("debian_slim", "3.12") and package == ("add_local_python_source", "saplex")
        assert locks == ("add_local_dir", ROOT / "locks", "/root/locks")
        for pin in map(Requirement, install[1:]):
            (version,) = (spec.version for spec in pin.specifier if spec.operator == "==")
            assert any(pin.name == one.name and version in one.specifier for one in declared), str(pin)
    packages = {name: {Requirement(pin).name for pin in servers[name]["image"].steps[1][1:]} for name in servers}
    assert packages["Gateway"] == {"numpy", "uvicorn", "websockets", "psycopg"}
    assert packages["Worker"] == {"uvicorn", "websockets"} | ({"numpy"} if engine == "fake" else {"moshi", "torch"})


def test_the_reconciliation_of_the_bill_knows_the_hosts_of_the_engines_on_a_gpu(deploy):
    hosts = {name: host[2:5] for name, host in deploy().ENGINES.items() if host[2]}
    assert hosts == reconcile_billing.HOSTS


def test_the_image_of_the_paper_engine_is_the_authors_environment_with_the_profile_the_package_and_the_locks(deploy):
    servers = deploy(SAPLEX_ENGINE="paper_ja").modal.servers
    base, system, uv, lock, commands, numpy, profile, persona, package, locks_ = servers["Worker"]["image"].steps
    assert (base, system, uv) == (
        ("debian_slim", "3.12"),
        ("apt_install", "git", "ffmpeg"),
        ("pip_install", "uv==0.13.12"),
    )
    assert lock == ("add_local_file", ROOT / "locks" / "code.json", "/locks/code.json", True)
    # Layer for layer the image that the engine was measured in: the provider builds it once for both.
    measured = (ROOT / "scripts" / "run_paper.py").read_text(encoding="utf-8")
    assert commands[0] == "run_commands" and len(commands) == 4
    assert commands[1] in measured and commands[3] in measured and "uv sync --locked" in commands[3]
    assert commands[2].startswith('git -C /opt/awaken checkout --detach "$(python -c "import json;')
    assert "['third_party/awaken']['revision']" in commands[2]
    declared = [Requirement(line) for line in requires("saplex-ja")]
    pin = Requirement(numpy[1])  # for the module of the app, which the container imports in its own Python
    assert numpy[0] == "uv_pip_install" and any(pin.name == one.name == "numpy" for one in declared)
    assert profile == ("add_local_dir", ROOT / "configs" / "serve", "/configs/serve")
    assert (ROOT / "configs" / "serve" / "profile_ja_live.yaml").is_file()
    assert persona == ("add_local_file", ROOT / "configs" / "persona_ja.txt", "/configs/persona_ja.txt")
    assert package == ("add_local_python_source", "saplex") and locks_ == (
        "add_local_dir",
        ROOT / "locks",
        "/root/locks",
    )
    assert len(servers["Gateway"]["image"].steps) == 4  # as for every engine


class Thread:
    start = staticmethod(lambda: None)


def test_the_worker_of_the_paper_engine_is_a_process_of_the_authors_python_that_the_container_waits_for(
    deploy, monkeypatch, capsys
):
    cloud = deploy(SAPLEX_ENGINE="paper_ja")  # without the memory snapshot unless set: the start of before, whole
    assert "enable_memory_snapshot" not in cloud.modal.servers["Worker"]
    # One method starts the container: nothing depends on the order in which the provider calls two of them.
    assert cloud.modal.entered == {"Worker.start": False, "Gateway.start": False}
    assert not hasattr(cloud.Worker, "listen")
    started, asked, ended, left = [], [], [0, 3], []

    class Child:
        def __init__(self, command, env):
            started.append((command, env))

        def poll(self):
            return None  # it runs

        def wait(self):
            return ended.pop(0)

    def connect(address, timeout):
        asked.append(address)
        if len(asked) < 3:
            raise ConnectionRefusedError
        return types.SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(cloud.subprocess, "Popen", lambda command, env, stdout, stderr: Child(command, env))
    monkeypatch.setattr(cloud.socket, "create_connection", connect)
    monkeypatch.setattr(cloud.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(cloud.upstream, "environment", lambda work: {"HF_HUB_OFFLINE": "1"})
    watchers = []
    monkeypatch.setattr(cloud.threading, "Thread", lambda target, daemon: watchers.append((target, daemon)) or Thread)
    monkeypatch.setattr(cloud.os, "_exit", left.append)
    cloud.Worker().start()
    # Beside the engine a thread waits for its end, and ends the container with it: the next request starts another.
    assert [daemon for _, daemon in watchers] == [True] and left == []
    watchers[0][0]()
    watchers[0][0]()
    assert left == [1, 3]  # an engine that ended without an error has ended the container too

    python = cloud.upstream.BIN / "python"
    assert started == [
        (
            [python, "-m", "saplex.serve.paper_worker", "/configs/serve/profile_ja_live.yaml", "8000"],
            {"HF_HUB_OFFLINE": "1", "PYTHONPATH": "/root", "PYTHONUNBUFFERED": "1"},
        )
    ]
    assert asked == [("127.0.0.1", 8000)] * 3 and sys.modules["uvicorn"].served == []  # the container serves nothing
    assert capsys.readouterr().out == "region: the worker runs in unknown of unknown\n"

    # A job that measures the worker gets its process, and its lines in a file.
    piped = []
    monkeypatch.setattr(
        cloud.subprocess, "Popen", lambda command, env, stdout, stderr: piped.append((stdout, stderr)) or Child([], {})
    )
    assert isinstance(cloud._paper("the log"), Child) and isinstance(cloud._paper(), Child)
    assert piped == [("the log", cloud.subprocess.STDOUT), (None, None)]

    monkeypatch.setattr(Child, "poll", lambda self: 1)  # the process has ended: a file of the profile differs, say
    with pytest.raises(RuntimeError, match="the server ended before it listened"):
        cloud.Worker().start()


def test_the_worker_of_the_paper_engine_starts_from_a_gpu_memory_snapshot_taken_with_the_engine_whole(
    deploy, monkeypatch, capsys
):
    for engine in ("fake", "llm_jp_moshi"):  # no other engine has one
        assert "enable_memory_snapshot" not in deploy(SAPLEX_ENGINE=engine, SAPLEX_SNAPSHOT="1").modal.servers["Worker"]
    cloud = deploy(SAPLEX_ENGINE="paper_ja", SAPLEX_SNAPSHOT="1")
    options = cloud.modal.servers["Worker"]
    assert (options["enable_memory_snapshot"], options["experimental_options"]) == (True, {"enable_gpu_snapshot": True})
    assert options["env"]["SAPLEX_SNAPSHOT"] == "1"  # the container decorates its class as the deployment did
    assert cloud.modal.entered == {"Worker.start": True, "Worker.listen": False, "Gateway.start": False}
    started, asked, watchers, whole = [], [], [], [True]

    class Input:
        def __init__(self):
            self.written, self.closed = b"", False

        def write(self, data):
            self.written += data

        def close(self):
            self.closed = True

    class Child:
        def __init__(self, command, env, stdin, pass_fds, stdout, stderr):
            started.append((command, env, stdin, pass_fds, stdout, stderr))
            self.stdin = Input()
            if whole[0]:  # the engine is open and its head built
                os.write(pass_fds[0], b"\n")

        def poll(self):
            return None

    def connect(address, timeout):
        asked.append(address)
        return types.SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(cloud.subprocess, "Popen", Child)
    monkeypatch.setattr(cloud.socket, "create_connection", connect)
    monkeypatch.setattr(cloud.upstream, "environment", lambda work: {"HF_HUB_OFFLINE": "1"})
    monkeypatch.setattr(cloud.threading, "Thread", lambda target, daemon: watchers.append(daemon) or Thread)
    worker = cloud.Worker()
    worker.start()  # before the snapshot: the engine whole, nobody asked, no thread
    ((command, env, stdin, (said,), stdout, stderr),) = started
    python = cloud.upstream.BIN / "python"
    profile = "/configs/serve/profile_ja_live.yaml"
    assert command == [python, "-m", "saplex.serve.paper_worker", profile, "8000", str(said)]
    threads = {"TORCHINDUCTOR_COMPILE_THREADS": "1"}  # the compiler keeps no pool of processes for the snapshot
    assert env == {"HF_HUB_OFFLINE": "1", "PYTHONPATH": "/root", "PYTHONUNBUFFERED": "1"} | threads
    assert (stdin, stdout, stderr) == (cloud.subprocess.PIPE, None, None)
    assert (asked, watchers, worker.child.stdin.written) == ([], [], b"")
    worker.listen()  # after it, in that container and in every one restored from it
    assert (worker.child.stdin.written, worker.child.stdin.closed) == (b"\n", True)
    assert asked == [("127.0.0.1", 8000)] and watchers == [True]
    assert capsys.readouterr().out == "region: the worker runs in unknown of unknown\n" * 2  # restored, maybe elsewhere

    whole[0] = False  # the process ended before the engine was whole: a file of the profile differs, say
    with pytest.raises(RuntimeError, match="the engine ended before it was whole"):
        cloud.Worker().start()


def start(cloud, monkeypatch, store):
    """Start the two containers of `cloud` with the secrets in their environment and the ledger in SQLite.

    Return a `Stack` around the apps that they serve (for its net, its browser side and its witness of the ledger),
    how the server of each was set up, and the connection strings that the gateway opened.
    """
    for name, value in SECRETS.items():
        monkeypatch.setenv(name, value)
    opened = []

    def connect(dsn):  # in the thread of the server; the ledger is then used on the loop of the test
        opened.append(dsn)
        return sqlite3.connect(store, check_same_thread=False)

    monkeypatch.setattr(cloud.store, "connect", connect)
    stack = Stack(monkeypatch, store)
    cloud.Worker().start()
    cloud.Gateway().start()
    (stack.worker.app, worker), (stack.app, front) = sys.modules["uvicorn"].served
    return stack, worker, front, opened


@fake_clock
async def test_a_visit_runs_through_the_apps_that_the_two_containers_serve(deploy, monkeypatch, store):
    cloud = deploy(SAPLEX_OPEN="1", SAPLEX_ORIGINS=ENV["SAPLEX_ORIGINS"])
    monkeypatch.setattr(cloud, "LOCKS", str(ROOT / "locks"))  # the prices of the repository
    stack, worker, front, opened = start(cloud, monkeypatch, store)
    listens = {"host": "0.0.0.0", "port": 8000, "access_log": False, "log_level": "warning"}
    # No message of a client is longer than 1024 bytes, at the gateway and where the gateway passes it on.
    assert worker == {**listens, "lifespan": "off", "ws_max_size": 1024}
    assert front == {**listens, "ws_max_size": 1024}
    assert opened == [SECRETS["SAPLEX_LEDGER_DSN"]]

    stack.net.worker = 200
    status, session = await stack.post()
    assert (status, session["state"]) == (202, "ready")
    browser = Browser(stack.app)
    browser.hello(session["ticket"])
    await browser.speak(mic(True, False))
    browser.text(pack_control("end"))
    events = await browser.closed()

    assert kinds(events) == "aR..Cc"
    ready = {"type": "ready", "engine": "fake", "revision": "none", "frame_samples": 1920, "deadline": 60.0}
    assert told(events)[0] == ready
    assert stack.dialled == [("wss://worker.example", {"Modal-Key": "wk-made-up", "Modal-Secret": "ws-made-up"})]
    # The host of the fake engine is a core and a GiB: 5.53 cents an hour, and 1.75 times that in the region
    # `us-west`. A lease reserves 2 cents of the 10 of a day.
    assert [(lease[0], *lease[2:]) for lease in stack.leases()] == [("settled", 2, 1)]


def test_a_gateway_whose_worker_has_no_address_does_not_start(deploy, monkeypatch):
    cloud = deploy()
    cloud.modal.worker = None
    with pytest.raises(RuntimeError, match="the server ended before it listened") as error:
        cloud.Gateway().start()
    assert str(error.value.__cause__) == "the worker has no address" and sys.modules["uvicorn"].served == []


class Model(Talker):
    """Stands in for the baseline engine: the fake engine under its name, with a token at every second step and a
    text of its own for it. It notes that it was opened."""

    name, opened = "llm-jp-moshi-v1", []

    def __init__(self, root):
        super().__init__()
        self.root = root

    def open(self):
        self.opened.append(self.root)

    def token_text(self, token):
        return f"<{token}>"


@pytest.fixture
def baseline(deploy, monkeypatch, tmp_path):
    """The module for the baseline, with a directory in the place of the model volume and the locks beside it."""
    cloud = deploy(SAPLEX_ENGINE="llm_jp_moshi")
    monkeypatch.setattr(volume, "MOUNT", str(tmp_path))
    monkeypatch.setattr(volume, "HF_HOME", f"{tmp_path}/huggingface")
    monkeypatch.setattr(cloud, "LOCKS", str(tmp_path))
    monkeypatch.setattr(cloud, "KIND", Model)
    monkeypatch.setattr(Model, "opened", [])
    root = volume.snapshot("llm-jp/llm-jp-moshi-v1")
    root.mkdir(parents=True)
    (root / "model.safetensors").write_bytes(b"weights")
    pinned = {"revision": "r", "size": 7, "sha256": locks.sha256(root / "model.safetensors")}
    record = {str(root.relative_to(tmp_path) / "model.safetensors"): pinned}
    (tmp_path / "models.json").write_text(json.dumps(record), encoding="utf-8")
    return cloud, root


def test_the_worker_of_the_baseline_opens_no_weights_that_differ_from_the_lock(baseline):
    cloud, root = baseline
    (root / "model.safetensors").write_bytes(b"other weights")
    with pytest.raises(RuntimeError, match="the server ended before it listened") as error:
        cloud.Worker().start()
    assert Model.opened == [] and sys.modules["uvicorn"].served == []
    assert "model.safetensors: sha256 is" in str(error.value.__cause__)  # the log of the container shows the file


def test_the_worker_of_the_baseline_verifies_its_weights_opens_the_engine_and_then_listens(baseline, capsys):
    cloud, root = baseline
    cloud.Worker().start()
    assert Model.opened == [root] and len(sys.modules["uvicorn"].served) == 1
    lines = capsys.readouterr().out.splitlines()
    assert [line.rsplit(" at ", 1)[0] for line in lines] == [
        "region: the worker runs in unknown of unknown",
        "cold start: the weights are verified",
        "cold start: the engine is open",
    ]


def test_a_container_says_where_it_runs_and_logs_the_lines_of_the_package(deploy, monkeypatch, capsys):
    monkeypatch.setenv("MODAL_REGION", "us-east")
    monkeypatch.setenv("MODAL_CLOUD_PROVIDER", "CLOUD_PROVIDER_GCP")
    cloud = deploy()
    cloud.Worker().start()
    assert capsys.readouterr().out.splitlines()[0] == "region: the worker runs in us-east of CLOUD_PROVIDER_GCP"
    # The end of a conversation is a line at INFO of the relay and of the forwarder, and a ping that fails is a
    # warning: they reach the log of the container. The line of admission that names a lease does not.
    logging.getLogger("saplex.serve.relay").info("conversation: end after 2.0 s")
    logging.getLogger("saplex.serve.gateway").info("forwarded: end after 2.0 s")
    logging.getLogger("saplex.serve.gateway").warning("a ping of the worker failed: 503")
    logging.getLogger("saplex.serve.admission").info("lease a-lease-id ended")
    assert capsys.readouterr().out.splitlines() == [
        "conversation: end after 2.0 s",
        "forwarded: end after 2.0 s",
        "a ping of the worker failed: 503",
    ]
    logging.getLogger("saplex").handlers.clear()
    with pytest.raises(RuntimeError):  # the gateway of this test has no store: it says where it runs all the same
        cloud.Gateway().start()
    assert capsys.readouterr().out.splitlines()[0] == "region: the gateway runs in us-east of CLOUD_PROVIDER_GCP"


@fake_clock
async def test_a_visit_to_the_baseline_runs_at_the_price_and_with_the_revision_of_its_host(
    baseline, monkeypatch, store, tmp_path
):
    cloud, _ = baseline
    monkeypatch.setitem(cloud.SETTINGS, "SAPLEX_OPEN", "1")
    monkeypatch.setitem(cloud.SETTINGS, "SAPLEX_ORIGINS", ENV["SAPLEX_ORIGINS"])
    prices = (ROOT / "locks" / "prices.json").read_text(encoding="utf-8")
    (tmp_path / "prices.json").write_text(prices, encoding="utf-8")
    stack, _, _, _ = start(cloud, monkeypatch, store)

    stack.net.worker = 200
    _, session = await stack.post()
    # An A10, 4 cores and 16 GiB are 1.31 USD an hour, 2.29 in the region `us-west`, and the worker has 180 s to
    # start: 540 s with the idle time are 35 cents (20 at the list price, 23 in `us`).
    assert [lease[2] for lease in stack.leases()] == [35]
    browser = Browser(stack.app)
    browser.hello(session["ticket"])
    await browser.speak(mic(True, True))
    browser.text(pack_control("end"))
    events = await browser.closed()

    assert kinds(events) == "aR..TCc"
    revision = volume.MODELS["llm-jp/llm-jp-moshi-v1"]
    ready = {"type": "ready", "engine": "llm-jp-moshi-v1", "revision": revision, "frame_samples": 1920}
    assert told(events)[0] == {**ready, "deadline": 60.0}
    # The text of a token is the one that the engine of the worker gives.
    assert told(events)[1] == {"type": "token", "frame": 1, "id": 102, "kind": "content", "text": "<102>"}


@pytest.mark.parametrize(
    ("engine", "lease_s", "reserved", "day", "cold_s", "alone", "warm", "worst"),
    # The cold start as it was measured: 210 s at most on the H200, about 120 s on the A10 (spec 07, "Limits").
    [("paper_ja", 460, 206, 1119, 210, 7, 12, 5), ("llm_jp_moshi", 340, 35, 229, 120, 8, 12, 6)],
)
def test_the_release_reserves_this_much_for_a_lease_and_a_day_admits_this_many_sessions(
    deploy, monkeypatch, store, engine, lease_s, reserved, day, cold_s, alone, warm, worst
):
    """The numbers of `docs/reports/M7-C5-release.md`, with the ticket of 100 s of M7-C7: a change of a limit, a
    region or a host shows here."""
    cloud = deploy(SAPLEX_ENGINE=engine)  # the release: both servers in `us-west`, 1.75 times the list price
    prices = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
    price = cloud.WORKER_TIMES * locks.usd_per_second(prices, cloud.GPU, cloud.CORES, cloud.GIB)
    made = []

    class Seen(gateway.Admission):
        def __init__(self, ledger, **how):
            made.append((ledger, how["cost"]))
            super().__init__(ledger, **how)

    monkeypatch.setattr(gateway, "Admission", Seen)
    gateway.build(ENV, sqlite3.connect(store), WORKER, price, cloud.COLD_S)
    ((ledger, cost),) = made
    limits = ledger.limits
    assert (limits.lease_seconds, cost(limits.lease_seconds), limits.day_cents) == (lease_s, reserved, day)
    assert limits.visitor_sessions == 2

    def admitted(number, held):
        """The sessions that the ledger admits on day `number`, two of each visitor, when each has held the slot
        for `held` seconds and is settled before the next one asks."""
        at, count = datetime(2026, 12, 20 + number, tzinfo=timezone.utc), 0
        while True:
            lease = ledger.reserve(f"{number}-{count}", f"visitor {count // 2}", reserved, at)
            if isinstance(lease, Refusal):
                assert lease.reason == "budget" and cost(held) <= reserved  # no session is billed above its lease
                return count
            ledger.activate(lease.id, lease.epoch, at)
            ledger.settle(lease.id, cost(held), at + timedelta(seconds=held))
            count += 1

    # Each visit alone (the cold start, then 60 s), back to back on a warm worker (60 s), and every lease at its
    # worst case. The ledger bills each of them the idle time and the end of the container.
    assert [admitted(number, held) for number, held in enumerate((cold_s + 60, 60, lease_s))] == [alone, warm, worst]
    at = datetime(2026, 12, 23, tzinfo=timezone.utc)
    assert [ledger.reserve(f"key-{n}", "one visitor", reserved, at) for n in range(3)][2] == Refusal("quota")


def test_the_real_client_accepts_the_two_servers_for_every_engine(monkeypatch):
    modal = pytest.importorskip("modal")
    for engine, snapshot in (("fake", "1"), ("llm_jp_moshi", "1"), ("paper_ja", "1"), ("paper_ja", "0")):
        monkeypatch.setenv("SAPLEX_ENGINE", engine)
        monkeypatch.setenv("SAPLEX_SNAPSHOT", snapshot)
        sys.modules.pop("saplex.serve.cloud_app", None)
        cloud = importlib.import_module("saplex.serve.cloud_app")
        assert isinstance(cloud.Worker, modal.Server) and isinstance(cloud.Gateway, modal.Server)
        assert cloud.app.name == "saplex-demo"
    sys.modules.pop("saplex.serve.cloud_app", None)
