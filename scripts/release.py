"""The released weights on Hugging Face (task M7-R1): push them, pull them, talk to them (`saplex.release`).

    modal run scripts/release.py::push [--public]                   the owner's side: upload and check
    modal run scripts/release.py::pull                              a user's side: download into `saplex-runs`
    modal run scripts/release.py::talk --wav question.wav [--head]  one question, the answer to answer.wav

`push` checks the MD5 of every file of the release on the volume of the runs, creates the model repository private if
it is missing, uploads the files and the model card in one commit, and checks the size and hash of every file that
the hub then states; `--public` downloads the repository whole again, checks every MD5 and only then makes it
public, and on a repository that exists it uploads nothing. A public repository is only checked, never written
(`saplex.release.push`). `pull` downloads into the volume of the runs, at the same paths, the files of the release
that it lacks, each checked before it takes its name, and never overwrites one with another MD5. Both read the token
of the secret `huggingface`. `talk` lets the engine as it is served (`configs/serve/profile_ja_live.yaml`), with
`--head` its head too (its MD5 checked first), answer a mono PCM16 file at 24 kHz with silence behind it up to
`--seconds` (`saplex.release.conversation`), at real-time pace on one H200, writes the agent's audio to `--out` and
prints the text. Modal carries the question to the job as its input; no volume gets it. A job ends at its deadline,
`--minutes` after the command.
"""

import json
import tempfile
import time
from pathlib import Path

import modal

from saplex import release
from saplex.cloud import paper, upstream, volume

ROOT = Path(__file__).resolve().parents[1]
PROFILE = "/configs/serve/profile_ja_live.yaml"
CARD = "/configs/MODEL_CARD.md"
PERSONA = "/configs/persona_ja.txt"  # the head's system message, as the worker reads it
GPU, CORES, GIB = "H200", (8, 24), (128, 192)  # as scripts/run_paper.py
REVISION = "import json; print(json.load(open('/locks/code.json'))['third_party/awaken']['revision'])"

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
token = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])  # read by huggingface_hub itself
hub = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface_hub==1.14.0", "pyyaml==6.0.3")
    .add_local_python_source("saplex")
    .add_local_file(ROOT / "configs" / "serve" / "profile_ja_live.yaml", PROFILE)
    .add_local_file(ROOT / "MODEL_CARD.md", CARD)
)
# The image of scripts/run_paper.py, layer for layer, up to what the engine as it is served reads.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .pip_install("uv==0.13.12")
    .add_local_file(ROOT / "locks" / "code.json", "/locks/code.json", copy=True)
    .run_commands(
        "git clone https://github.com/avera-labs/AwakenFullDuplex-Qwen3Omni /opt/awaken",
        f'git -C /opt/awaken checkout --detach "$(python -c "{REVISION}")"',
        "cd /opt/awaken && env -u UV_INDEX_URL UV_PYTHON_INSTALL_DIR=/opt/uv-python uv sync --locked",
    )
    .add_local_python_source("saplex", "replay")
    .add_local_dir(ROOT / "configs" / "serve", "/configs/serve")
    .add_local_file(ROOT / "configs" / "persona_ja.txt", PERSONA)
)
app = modal.App("saplex-release", tags={"task": "M7-R1"})
cpu = {"image": hub, "cpu": 4, "memory": 8192, "retries": 0, "timeout": 3600, "secrets": [token]}


@app.function(**cpu, volumes={volume.RUNS_MOUNT: runs.with_mount_options(read_only=True)})
def push_job(public: bool) -> dict:
    import huggingface_hub

    card = Path(CARD).read_text(encoding="utf-8")
    try:  # an error of the hub client holds its request, whose headers hold the token
        return release.push(volume.RUNS_MOUNT, release.files(PROFILE), card, public, huggingface_hub)
    except Exception as error:
        raise RuntimeError(f"{type(error).__name__}: {error}") from None


@app.function(**cpu, volumes={volume.RUNS_MOUNT: runs})
def pull_job() -> dict:
    import huggingface_hub

    try:  # as in `push_job`; a download that fails leaves nothing, so what is committed is the release's
        return release.pull(volume.RUNS_MOUNT, release.files(PROFILE), release.fetcher(huggingface_hub))
    except Exception as error:
        raise RuntimeError(f"{type(error).__name__}: {error}") from None
    finally:
        runs.commit()


@app.function(
    image=image,
    retries=0,
    timeout=600,
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs.with_mount_options(read_only=True)},
    gpu=GPU,
    cpu=CORES,
    memory=tuple(1024 * gib for gib in GIB),
    max_containers=1,
)
def talk_job(question: bytes, seconds: float, head: bool, deadline: float) -> dict:
    began = time.time()
    if head and (found := release.check(volume.RUNS_MOUNT, [release.HEAD]))["ok"] != [release.HEAD[0]]:
        raise RuntimeError(f"the head pack is not the release's: {found}")
    with tempfile.TemporaryDirectory() as work:
        args = {"question": f"{work}/question.wav", "answer": f"{work}/answer.wav", "seconds": seconds}
        Path(args["question"]).write_bytes(question)
        more = {"head": str(Path(release.HEAD[0]).parent) if head else "", "persona": PERSONA, "out": work}
        printed, _ = paper.call("talk", args | more, deadline)
        last = next(line for line in reversed(printed.splitlines()) if line.startswith(paper.MARK))
        found = json.loads(last[len(paper.MARK) :])
        answer = Path(args["answer"]).read_bytes()
    return found | {"answer": answer, "seconds": time.time() - began}


@app.local_entrypoint()
def push(public: bool = False, minutes: int = 60):
    print(json.dumps(push_job.with_options(timeout=60 * minutes).remote(public)))


@app.local_entrypoint()
def pull(minutes: int = 60):
    found = pull_job.with_options(timeout=60 * minutes).remote()
    kept, downloaded = len(found["kept"]), len(found["downloaded"])
    print(f"{volume.RUNS}: {kept} files of {release.REPO} kept, {downloaded} downloaded, every MD5 the release's")


@app.local_entrypoint()
def talk(wav: str, out: str = "answer.wav", head: bool = False, seconds: float = 0.0, minutes: int = 20):
    seconds = release.conversation(wav, seconds)
    job = talk_job.with_options(timeout=60 * minutes + 300)
    found = job.remote(Path(wav).read_bytes(), seconds, head, time.time() + 60 * minutes)
    Path(out).write_bytes(found.pop("answer"))
    prices = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
    cost = found["seconds"] * upstream.rate(prices, GPU, CORES[0], GIB[0])
    print(f"{found['text']}\n{out}: opened in {found['open_seconds']:.0f} s, {found['seconds']:.0f} s, ${cost:.2f}")
