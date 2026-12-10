"""Tests of the wrapper around the authors' entry points, against stand-ins: small programs in the place of their
server, their client and their offline run, of `nvidia-smi`, `ldconfig` and `ffmpeg`, and files in the place of
`/proc`. No network beyond the loopback interface, no GPU, no provider.
"""

import json
import os
import socket
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from saplex.cloud import upstream

ROOT = Path(__file__).resolve().parents[2]
PRICES = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
LISTING = (
    "\tlibcudart.so.12 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libcudart.so.12\n"
    "\tlibcuda.so.1 (libc6) => /usr/lib/i386-linux-gnu/libcuda.so.1\n"
    "\tlibcuda.so.1 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libcuda.so.1\n"
)
# What a session folder of the authors holds: the files that are kept, and two recordings of what the engine heard.
# `transcript.txt` is written by their offline run only.
KEPT = ["agent.wav", "codes.npz", "meta.json", "stream.json", "timing.json", "transcript.txt"]
FILES = (*KEPT, "user.wav", "stereo.wav")
# The keys of the authors' `meta.json` and `client.json` that the wrapper reads, with made-up values.
PART = {"n": 150, "p50": 3.1, "p90": 3.4, "p99": 4.0, "max": 9.9}
META = {
    "sid": "demo",
    "reason": "stop",
    "frames": 150,
    "seconds": 12.0,
    "tick_ms_ex_first5": {"n": 145, "p50": 50.1, "p90": 52.6, "p99": 60.0, "max": 71.3},
    "component_ms": {"encode": PART, "thinker": PART | {"p50": 31.5}, "talker": PART | {"p50": 12.2}, "decode": PART},
    "rtf_p90": 0.658,
    "arm": {"prompt_len": 634, "mem_gb": {"free_gb": 30.2, "need_gb": 21.5}},
    "wall_sec": 12.0,
}
SUMMARY = {"ticks": 150, "in_out_ms_p50_p90_p99": [131.2, 140.9, 163.0], "max_queue": 2, "server_meta": {"sid": "demo"}}
TORCH = {"allocated": 100 * 2**30, "reserved": 110 * 2**30}

SERVER = """
import argparse, json, os, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ap = argparse.ArgumentParser()
for name in ("--model", "--port", "--rec-root"):
    ap.add_argument(name, required=True)
a = ap.parse_args()
assert os.environ["HF_HUB_OFFLINE"] == "1" and not {"PYTHONPATH", "MODAL_IDENTITY_TOKEN"} & set(os.environ)
behaviour, started = os.environ.get("STAND_IN_SERVER"), time.time()
if behaviour == "exit":
    raise SystemExit(3)
io = Path(os.environ["STAND_IN_PROC"], str(os.getpid()), "io")
io.parent.mkdir()
io.write_text("rchar: 7158278826\\nwchar: 5198404\\nsyscr: 1030\\n")
print("[server] loading", a.model, flush=True)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        age = time.time() - started
        if age > 0.5:
            Path(os.environ["TORCHINDUCTOR_CACHE_DIR"], "compiled").touch()
        if self.path == "/session":  # the stand-in client has talked: the conversation is recorded
            session = Path(a.rec_root, "demo_s7")
            session.mkdir(parents=True)
            io.write_text("rchar: 7999999999\\n")  # it has read on since it was ready
            for name in set(FILES) - {"transcript.txt"}:
                (session / name).write_text(name)
            (session / "meta.json").write_text(json.dumps(META))
        state = "error" if behaviour == "error" else "ready" if age > 1 else "loading"
        body = json.dumps({"type": "status", "state": state, "msg": "RuntimeError: no CUDA"}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


HTTPServer(("127.0.0.1", int(a.port)), Handler).serve_forever()
"""
CLIENT = """
import argparse, json, os, time, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
for name in ("--url", "--wav", "--out"):
    ap.add_argument(name, required=True)
a = ap.parse_args()
if os.environ.get("STAND_IN_CLIENT") == "exit":
    raise SystemExit(1)
assert Path(a.wav).read_text().endswith("pan=1c|c0=c0\\n-t\\n10.0")  # the first 10 s of the left channel
time.sleep(1)
urllib.request.urlopen(a.url.replace("ws://", "http://").replace("/ws", "/session")).read()
Path(a.out).mkdir()
for name in ("stereo.wav", "agent.wav"):
    Path(a.out, name).write_text(name)
Path(a.out, "client.json").write_text(json.dumps({"summary": SUMMARY, "ticks": []}))
print("[client] done", flush=True)
"""
PYTHON = """
import argparse, json, os, sys, time
from pathlib import Path

assert sys.argv[1] == "-c" and "offline.main(sys.argv[1:])" in sys.argv[2]
if os.environ.get("STAND_IN_OFFLINE") == "exit":
    raise SystemExit("[offline] no CUDA")
ap = argparse.ArgumentParser()
for name in ("--model", "--input", "--out"):
    ap.add_argument(name, required=True)
a = ap.parse_args(sys.argv[3:])
assert "pan=1c|c0=c0" in Path(a.input).read_text()
time.sleep(0.5)
Path(a.out).mkdir()
for name in FILES:
    Path(a.out, name).write_text(name)
Path(a.out, "meta.json").write_text(json.dumps(META))
print("[offline] 150 frames")
print("TORCH " + json.dumps(TORCH))
"""
FFMPEG = """
import sys
from pathlib import Path

Path(sys.argv[-1]).write_text("\\n".join(sys.argv[1:-1]))
"""
SMI = """
import os, sys, time

loop = [arg for arg in sys.argv if arg.startswith("--loop-ms=")]
if not loop:
    assert sys.argv[1:] == ["--format=csv,noheader,nounits", "--query-gpu=name,driver_version,memory.total"]
    print("NVIDIA H200, 570.86.15, 143771")
    raise SystemExit
assert sys.argv[1:3] == ["--format=csv,noheader,nounits", "--query-gpu=memory.used"]
lines = os.environ.get("STAND_IN_SMI", "1000,3000,2000").split(",")
while True:
    line = lines.pop(0) if len(lines) > 1 else lines[0]
    if line == "end":
        raise SystemExit(255)
    print(line, flush=True)
    time.sleep(int(loop[0].split("=")[1]) / 1000)
"""


def program(folder, name, code):
    """Put a stand-in for the program `name` into `folder`: it runs `code` with the Python of the tests."""
    folder.mkdir(parents=True, exist_ok=True)
    shared = f"FILES, META, SUMMARY, TORCH = {FILES!r}, {META!r}, {SUMMARY!r}, {TORCH!r}\n"
    (folder / f"{name}.py").write_text(shared + code, encoding="utf-8")
    (folder / name).write_text(f'#!/bin/sh\nexec "{sys.executable}" "{folder / name}.py" "$@"\n', encoding="utf-8")
    (folder / name).chmod(0o755)


def until(condition):
    """Wait until `condition()` holds, for at most 10 seconds."""
    end = time.time() + 10
    while not condition():
        assert time.time() < end
        time.sleep(0.01)


@pytest.fixture
def proc(tmp_path, monkeypatch):
    """Files in the place of `/proc`, as the sandbox of the provider shows them: 4 CPU seconds used, 600,000 kB."""
    folder = tmp_path / "proc"
    folder.mkdir()
    ticks = os.sysconf("SC_CLK_TCK")
    (folder / "stat").write_text(f"cpu  {3 * ticks} 0 {ticks} 9000 0 0 0 0 0 0\ncpu0 21 0 4 162 0 0 0 0 0 0\n")
    (folder / "uptime").write_text("2.50 0.00\n")
    (folder / "meminfo").write_text(
        "MemTotal:        1000000 kB\nMemFree:          400000 kB\nMemAvailable:     650000 kB\nBuffers:      0 kB\n"
        "Cached:           250000 kB\nAnonPages:        350000 kB\nMapped:           250000 kB\nShmem:        0 kB\n"
    )
    monkeypatch.setattr(upstream, "PROC", folder)
    return folder


@pytest.fixture
def authors(tmp_path, monkeypatch, proc):
    """Stand-ins for everything `measure` starts: the authors' checkout with its environment, and the tools.

    The server loads for one second and then is ready; STAND_IN_SERVER makes it fail (`error`) or end (`exit`), and
    STAND_IN_CLIENT and STAND_IN_OFFLINE make the client and the offline run end with status 1 (`exit`).
    """
    checkout, tools = tmp_path / "awaken", tmp_path / "tools"
    (checkout / "assets" / "demos").mkdir(parents=True)
    for name in ("a.m4a", "a.card.json", "b.m4a", "b.card.json", "c.m4a"):
        (checkout / "assets" / "demos" / name).touch()
    for name, code in (("awaken-server", SERVER), ("awaken-client", CLIENT), ("python", PYTHON)):
        program(checkout / ".venv" / "bin", name, code)
    program(tools, "ffmpeg", FFMPEG)
    program(tools, "nvidia-smi", SMI)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        monkeypatch.setattr(upstream, "PORT", free.getsockname()[1])
    monkeypatch.setattr(upstream, "CHECKOUT", checkout)
    monkeypatch.setattr(upstream, "BIN", checkout / ".venv" / "bin")
    monkeypatch.setattr(upstream, "LDCONFIG", [sys.executable, "-c", f"print({LISTING!r})"])
    monkeypatch.setattr(upstream, "POLL", 0.02)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("STAND_IN_PROC", str(proc))
    monkeypatch.setenv("PYTHONPATH", "/of/another/python")
    monkeypatch.setenv("MODAL_IDENTITY_TOKEN", "a credential")
    return checkout


def test_rate_is_the_hourly_price_of_spec_08():
    assert 3600 * upstream.rate(PRICES, "H200", 8, 64) == pytest.approx(5.88, abs=0.005)
    assert 3600 * upstream.rate(PRICES, "H200", 24, 192) == pytest.approx(4.99 + 24 * 0.0473 + 192 * 0.008)


def test_libcuda_links_the_unversioned_name_to_the_library_of_the_driver(tmp_path):
    assert upstream.libcuda(LISTING, tmp_path / "libcuda") == {"TRITON_LIBCUDA_PATH": str(tmp_path / "libcuda")}
    assert os.readlink(tmp_path / "libcuda" / "libcuda.so") == "/usr/lib/x86_64-linux-gnu/libcuda.so.1"
    # a listing without the library: Triton is left to look for it
    assert upstream.libcuda("\tlibc.so.6 (libc6,x86-64) => /lib/x86_64-linux-gnu/libc.so.6\n", tmp_path / "none") == {}
    assert not (tmp_path / "none").exists()


def test_environment_is_offline_and_holds_nothing_of_the_runtime(authors, tmp_path):
    env = upstream.environment(tmp_path)
    assert env["HF_HOME"] == "/models/huggingface" and env["HF_HUB_OFFLINE"] == "1"
    assert env["TORCHINDUCTOR_CACHE_DIR"] == str(tmp_path / "inductor") and (tmp_path / "inductor").is_dir()
    assert (Path(env["TRITON_LIBCUDA_PATH"]) / "libcuda.so").is_symlink()
    assert env["PATH"] == os.environ["PATH"] and env["STAND_IN_PROC"]
    assert not {"PYTHONPATH", "MODAL_IDENTITY_TOKEN"} & set(env)


@pytest.mark.parametrize(("seconds", "cut"), [(0, []), (10.0, ["-t", "10.0"])])
def test_convert_takes_the_left_channel(authors, tmp_path, seconds, cut):
    upstream.convert(authors / "assets" / "demos" / "a.m4a", tmp_path / "user.wav", seconds)
    arguments = (tmp_path / "user.wav").read_text().split("\n")
    assert arguments[-2 - len(cut) :] == ["-af", "pan=1c|c0=c0", *cut]
    assert arguments[arguments.index("-i") + 1] == str(authors / "assets" / "demos" / "a.m4a")


def test_sample_reads_the_whole_container(proc):
    assert upstream.sample() == [4.0, 600000, 350000, 250000]


def test_sampling_collects_rows_while_the_block_runs(authors, tmp_path):
    with upstream.sampling(tmp_path) as rows:
        until(lambda: len(rows) >= 4)
        entries = len(os.listdir(tmp_path))
        (tmp_path / "compiled").touch()
        until(lambda: rows[-1][-1] > entries)
    assert [row[1] for row in rows[:4]] == [1000, 3000, 2000, 2000]
    assert rows[0][2:] == [4.0, 600000, 350000, 250000, entries]
    assert [row[0] for row in rows] == sorted(row[0] for row in rows) and len(rows[0]) == len(upstream.COLUMNS)
    seen = len(rows)
    time.sleep(0.1)
    assert len(rows) == seen


def test_sampling_raises_what_stopped_its_reader(authors, tmp_path, monkeypatch):
    monkeypatch.setenv("STAND_IN_SMI", "1000,[N/A]")
    with pytest.raises(ValueError, match="N/A"), upstream.sampling(tmp_path) as rows:
        until(lambda: rows)
        time.sleep(0.1)
    assert [row[1] for row in rows] == [1000]


def test_sampling_raises_when_the_sampler_ended_by_itself(authors, tmp_path, monkeypatch):
    started, popen = [], subprocess.Popen
    monkeypatch.setattr(
        subprocess, "Popen", lambda *args, **options: started.append(popen(*args, **options)) or started[-1]
    )
    monkeypatch.setenv("STAND_IN_SMI", "1000,2000,end")
    with pytest.raises(RuntimeError, match="nvidia-smi ended with status 255 after 2 rows"):
        with upstream.sampling(tmp_path):
            until(lambda: started[0].poll() is not None)
    # an error of the block itself is not hidden by the end of the sampler
    with pytest.raises(KeyError, match="of the block"), upstream.sampling(tmp_path):
        until(lambda: started[1].poll() is not None)
        raise KeyError("of the block")


def serving(tmp_path):
    """The stand-in server through `serving`, with the environment that `serve` gives it."""
    return upstream.serving(tmp_path / "sessions", upstream.environment(tmp_path), subprocess.DEVNULL)


def test_wait_ready_returns_when_the_server_says_ready(authors, tmp_path):
    with serving(tmp_path) as server:
        listening, ready = upstream.wait_ready(server, time.time() + 60)
        assert listening < ready <= time.time()  # the first answer said "loading"
        assert server.poll() is None
    assert server.returncode == -15


def test_wait_ready_raises_the_message_of_a_failed_load(authors, tmp_path, monkeypatch):
    monkeypatch.setenv("STAND_IN_SERVER", "error")
    with serving(tmp_path) as server, pytest.raises(RuntimeError, match="did not load: RuntimeError: no CUDA"):
        upstream.wait_ready(server, time.time() + 60)


def test_wait_ready_raises_when_the_server_has_ended(authors, tmp_path, monkeypatch):
    monkeypatch.setenv("STAND_IN_SERVER", "exit")
    with serving(tmp_path) as server, pytest.raises(RuntimeError, match="ended with status 3"):
        upstream.wait_ready(server, time.time() + 60)


def test_wait_ready_ends_at_the_deadline(authors, tmp_path):
    with serving(tmp_path) as server, pytest.raises(TimeoutError):
        upstream.wait_ready(server, time.time() + 0.3)


def test_run_stops_a_child_at_the_deadline():
    command = [sys.executable, "-c", "import time; time.sleep(20)"]
    with pytest.raises(subprocess.TimeoutExpired):
        upstream.run(command, None, subprocess.DEVNULL, time.time() + 0.3)


def test_measure_starts_nothing_after_the_deadline(authors, tmp_path):
    out, commits = tmp_path / "start0", []
    with pytest.raises(TimeoutError):
        upstream.measure(out, time.time() - 1, lambda: commits.append(sorted(os.listdir(out))), 0, 10.0)
    assert commits == [["claimed"]]  # the attempt is taken first; no log, no result: nothing was started


def test_measure_runs_both_entry_points_and_keeps_what_m0_11_reads(authors, tmp_path, capsys):
    out, commits = tmp_path / "runs" / "M0-10" / "run" / "start1", []
    result = upstream.measure(out, time.time() + 60, lambda: commits.append(sorted(os.listdir(out))), 1, 10.0)

    assert commits[0] == ["claimed"]
    assert commits[-1] == ["claimed", "offline", "offline.log", "result.json", "server", "server.log"]
    assert sorted(os.listdir(out / "server")) == sorted([*KEPT[:-1], "client.json"])  # their server: no transcript
    assert sorted(os.listdir(out / "offline")) == KEPT
    assert json.loads((out / "result.json").read_text()) == result
    assert "[server] loading openmartdev/AwakenFullDuplex-Qwen3Omni\n[client] done" in (out / "server.log").read_text()
    assert "--- the end of offline.log\n[offline] 150 frames\nTORCH " in capsys.readouterr().out

    assert result["recording"] == "b" and result["release"] == "d4f5f5295fe483e6437148a3663b86b51fcc96fc"
    assert result["gpu"] == "NVIDIA H200, 570.86.15, 143771" and result["cores"] == os.cpu_count()
    assert result["container"] == {"TASK_ID": None, "REGION": None, "CLOUD_PROVIDER": None, "IMAGE_ID": None}
    assert result["body"] - result["booted"] == pytest.approx(2.5)
    paced, unpaced = result["server"], result["offline"]
    assert result["body"] <= paced["spawned"] < paced["listening"] < paced["ready"] < paced["ended"]
    assert paced["ended"] <= unpaced["spawned"] < unpaced["ended"] <= result["ended"]
    assert (paced["status"], paced["rchar"], paced["meta"], paced["client"]) == (-15, 7158278826, META, SUMMARY)
    assert (unpaced["torch"], unpaced["meta"]) == (TORCH, META)
    assert paced["rows"][0][1:] == [1000, 4.0, 600000, 350000, 250000, 0] and paced["rows"][-1][-1] == 1

    numbers = upstream.figures(result)
    assert numbers["body_s"] == 2.5 <= numbers["spawned_s"] <= numbers["listening_s"] < numbers["compiling_s"]
    assert numbers["compiling_s"] < numbers["ready_s"] < numbers["seconds"]
    assert numbers["server"]["gpu_mib_peak"] == 3000 and numbers["offline"]["torch_gib"] == [100.0, 110.0]

    with pytest.raises(RuntimeError, match="attempted before"):
        upstream.measure(out, time.time() + 60, lambda: None, 1, 10.0)


def test_measure_keeps_the_log_of_a_start_that_failed(authors, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("STAND_IN_SERVER", "error")
    out, commits = tmp_path / "start0", []
    with pytest.raises(RuntimeError, match="did not load"):
        upstream.measure(out, time.time() + 60, lambda: commits.append(sorted(os.listdir(out))), 0, 0)
    assert commits == [["claimed"], ["claimed", "result.json", "server.log"]]
    assert "--- the end of server.log\n[server] loading" in capsys.readouterr().out
    result = json.loads((out / "result.json").read_text())
    assert result["recording"] == "a" and result["gpu"].startswith("NVIDIA H200")
    assert set(result["server"]) == {"spawned", "rows"}


def test_measure_keeps_the_cold_start_when_the_client_fails(authors, tmp_path, monkeypatch):
    monkeypatch.setenv("STAND_IN_CLIENT", "exit")
    out = tmp_path / "start0"
    with pytest.raises(subprocess.CalledProcessError):
        upstream.measure(out, time.time() + 60, lambda: None, 0, 10.0)
    assert sorted(os.listdir(out)) == ["claimed", "result.json", "server.log"]
    result = json.loads((out / "result.json").read_text())
    paced = result["server"]
    assert set(paced) == {"spawned", "rows", "listening", "ready", "rchar"} and "offline" not in result
    assert paced["spawned"] < paced["listening"] < paced["ready"] and paced["rchar"] == 7158278826
    assert paced["rows"][0][0] < paced["ready"]


def test_measure_keeps_the_session_marks_when_the_sampler_fails(authors, tmp_path, monkeypatch):
    monkeypatch.setenv("STAND_IN_SMI", "1000,1000,1000,[N/A]")
    out = tmp_path / "start0"
    with pytest.raises(ValueError, match="N/A"):
        upstream.measure(out, time.time() + 60, lambda: None, 0, 10.0)
    assert "[client] done" in (out / "server.log").read_text()
    paced = json.loads((out / "result.json").read_text())["server"]
    assert set(paced) == {"spawned", "rows", "listening", "ready", "rchar", "ended"}
    assert paced["ready"] < paced["ended"] and [row[1] for row in paced["rows"]] == [1000, 1000, 1000]


def test_measure_keeps_the_cold_start_when_the_offline_session_fails(authors, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("STAND_IN_OFFLINE", "exit")
    out = tmp_path / "start2"
    with pytest.raises(subprocess.CalledProcessError):
        upstream.measure(out, time.time() + 60, lambda: None, 2, 10.0)
    assert sorted(os.listdir(out)) == ["claimed", "offline.log", "result.json", "server", "server.log"]
    assert "--- the end of offline.log\n[offline] no CUDA" in capsys.readouterr().out
    result = json.loads((out / "result.json").read_text())
    assert result["server"]["ready"] > result["booted"] and not {"offline", "ended"} & set(result)


def start():
    """What `measure` returns for a start that was ready after 10 s, with made-up rows every half second.

    The CPU seconds grow by 4.0 a row over the first nine rows, by 1.0 until the server is ready, by 0.5 during
    the session and by 2.0 after its end.
    """
    steps = [4.0] * 9 + [1.0] * 2 + [0.5] * 10 + [2.0] * 2
    cpu = [10.0 + sum(steps[:i]) for i in range(24)]
    rows = [[1004.5 + 0.5 * i, 1000 * i, cpu[i], 5000 * i, 2000 * i, 3000 * i, 3 * (i >= 6)] for i in range(24)]
    paced = {"spawned": 1004.0, "listening": 1006.0, "ready": 1010.0, "rchar": 7158278826, "ended": 1015.0}
    paced |= {"status": -15, "rows": rows, "meta": META, "client": SUMMARY}
    unpaced = {"spawned": 1017.0, "ended": 1040.0, "rows": [row[:1] + [112000] + row[2:] for row in rows[:3]]}
    unpaced |= {"torch": TORCH, "meta": META | {"wall_sec": 8.0}}
    result = {"container": {"TASK_ID": "ta-1"}, "cores": 24, "recording": "sick-dog", "booted": 1000.0, "body": 1002.5}
    return result | {"server": paced, "offline": unpaced, "ended": 1040.0}


def test_figures_are_the_numbers_of_the_report():
    session = {
        "frames": 150,
        "reason": "stop",
        "tick_ms": [50.1, 52.6, 60.0],
        "rtf_p90": 0.658,
        "component_p50_ms": {"encode": 3.1, "thinker": 31.5, "talker": 12.2, "decode": 3.1},
        "arm_gb": {"free_gb": 30.2, "need_gb": 21.5},
    }
    peaks = {"gpu_mib_peak": 23000, "used_kib_peak": 115000, "anon_kib_peak": 46000, "cached_kib_peak": 69000}
    assert upstream.figures(start()) == {
        "container": "ta-1",
        "recording": "sick-dog",
        "body_s": 2.5,
        "spawned_s": 4.0,
        "listening_s": 6.0,
        "compiling_s": 7.5,
        "ready_s": 10.0,
        "seconds": 40.0,
        "cores": 24,
        "cores_busy": {"load": 6.91, "session": 1.0, "peak": 8.0},
        "rchar_gib": 6.67,
        "server": session | peaks | {"in_out_ms": [131.2, 140.9, 163.0], "max_queue": 2},
        "offline": session
        | {"gpu_mib_peak": 112000, "used_kib_peak": 10000, "anon_kib_peak": 4000, "cached_kib_peak": 6000}
        | {"load_s": 15.0, "torch_gib": [100.0, 110.0]},
    }


def test_estimate_grows_both_sessions_with_the_recording():
    # 12 s were fed, 48 s will be: the paced session takes 36 s longer and the offline session 24 s
    assert upstream.estimate(start(), 45.0) == pytest.approx(40.0 + 36.0 + 24.0)
    assert upstream.estimate(start(), 9.0) == pytest.approx(40.0)


def test_host_says_what_the_outputs_of_the_container_may_depend_on(proc, tmp_path, monkeypatch):
    (proc / "cpuinfo").write_text("processor\t: 0\nmodel name\t: AMD EPYC 9654 96-Core Processor\nflags\t\t: fpu\n")
    version = tmp_path / "awaken" / ".venv" / "lib" / "python3.10" / "site-packages" / "torch" / "version.py"
    version.parent.mkdir(parents=True)
    version.write_text("__version__ = '2.8.0+cu128'\ndebug = False\ncuda: Optional[str] = '12.8'\nhip = None\n")
    printed = {
        ("nvidia-smi",): "| NVIDIA-SMI 570.172.08   Driver Version: 570.172.08   CUDA Version: 12.8 |\n",
        (*upstream.SMI, "--query-gpu=name,driver_version"): "NVIDIA H200, 570.172.08\n",
    }
    monkeypatch.setattr(upstream, "CHECKOUT", tmp_path / "awaken")
    monkeypatch.setattr(
        upstream.subprocess, "run", lambda command, **how: types.SimpleNamespace(stdout=printed[tuple(command)])
    )
    monkeypatch.setenv("MODAL_CLOUD_PROVIDER", "CLOUD_PROVIDER_AWS")
    monkeypatch.setenv("MODAL_REGION", "us-west")
    assert upstream.host() == {
        "cloud": "CLOUD_PROVIDER_AWS",
        "region": "us-west",
        "gpu": "NVIDIA H200",
        "driver": "570.172.08",
        "cuda": "12.8",
        "torch": "2.8.0+cu128 (CUDA 12.8)",
        "cpu": "AMD EPYC 9654 96-Core Processor",
    }
