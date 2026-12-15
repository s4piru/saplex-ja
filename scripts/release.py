"""The released weights on Hugging Face (task M7-R1): push them, pull them, talk to them (`saplex.release`).

    modal run scripts/release.py::push [--public]                   the owner's side: upload and check
    modal run scripts/release.py::pull                              a user's side: download into `saplex-runs`
    modal run scripts/release.py::talk --wav question.wav [--head]  one question, the answer to answer.wav

`push` checks the MD5 of every file of the release on the volume of the runs, creates the model repository private if
it is missing, uploads the files and the model card in one commit, and checks the size and hash of every file that
the hub then states; `--public` makes the repository public behind that check, and on a repository that exists it
uploads nothing. `pull` downloads into the volume of the runs, at the same paths, the files of the release that it
lacks, never overwrites one with another MD5, and checks them all. Both read the token of the secret `huggingface`.
`talk` lets the engine as it is served (`configs/serve/profile_ja_live.yaml`), with `--head` its head too, answer a
mono PCM16 file at 24 kHz with silence behind it up to `--seconds` (its length and 20 s if not given), at real-time
pace on one H200, writes the agent's audio to `--out` and prints the text. The question lives in the job's temporary
files only. A job ends at its deadline, `--minutes` after the command.
"""

import json
import tempfile
import time
import wave
from pathlib import Path

import modal

from saplex import release
from saplex.cloud import paper, upstream, volume

ROOT = Path(__file__).resolve().parents[1]
PROFILE = "/configs/serve/profile_ja_live.yaml"
CARD = "/configs/MODEL_CARD.md"
PERSONA = "/configs/persona_ja.txt"  # the head's system message, as the worker reads it
GPU, CORES, GIB = "H200", (8, 24), (128, 192)  # as scripts/run_paper.py
CAP_S = 180.0  # the session cap of the profile (2,250 frames)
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


def stated(api):
    """The commit of the repository and what the hub states of each of its files: name -> size, SHA-256 of a file in
    LFS or None, git object ID (`saplex.release.differ`)."""
    info = api.model_info(release.REPO, files_metadata=True)
    return info.sha, {f.rfilename: (f.size, f.lfs and f.lfs.sha256, f.blob_id) for f in info.siblings}


@app.function(**cpu, volumes={volume.RUNS_MOUNT: runs.with_mount_options(read_only=True)})
def push_job(public: bool) -> dict:
    from huggingface_hub import CommitOperationAdd, HfApi

    files = release.files(PROFILE)
    found = release.check(volume.RUNS_MOUNT, files)
    if found["missing"] or found["wrong"]:
        raise RuntimeError(f"not the release: {found}")
    card = Path(tempfile.mkdtemp(), "README.md")
    card.write_text(release.card(Path(CARD).read_text(encoding="utf-8")), encoding="utf-8")
    local = {name: Path(volume.RUNS_MOUNT, name) for name, _ in files} | {"README.md": card}
    api = HfApi()
    try:  # an error of the hub client holds its request, whose headers hold the token
        if not (public and api.repo_exists(release.REPO)):
            api.create_repo(release.REPO, private=True, exist_ok=True)
            adds = [CommitOperationAdd(name, str(path)) for name, path in local.items()]
            api.create_commit(release.REPO, adds, commit_message="The weights of saplex-ja (M7-R1)")
        commit, remote = stated(api)
        if bad := release.differ(local, remote):
            raise RuntimeError("\n".join(bad))
        if public:
            api.update_repo_settings(release.REPO, private=False)
    except Exception as error:
        raise RuntimeError(f"{type(error).__name__}: {error}") from None
    return {"url": f"https://huggingface.co/{release.REPO}", "commit": commit, "public": public, "files": len(local)}


@app.function(**cpu, volumes={volume.RUNS_MOUNT: runs})
def pull_job() -> dict:
    import shutil

    from huggingface_hub import hf_hub_download

    def download(name, path):
        with tempfile.TemporaryDirectory() as folder:
            try:
                shutil.copyfile(hf_hub_download(release.REPO, name, local_dir=folder), path)
            except Exception as error:  # as in `push_job`
                raise RuntimeError(f"{name}: {type(error).__name__}: {error}") from None

    try:
        return release.pull(volume.RUNS_MOUNT, release.files(PROFILE), download)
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
    print(f"{len(found['ok'])} files of {release.REPO} in the volume {volume.RUNS}, every MD5 right")


@app.local_entrypoint()
def talk(wav: str, out: str = "answer.wav", head: bool = False, seconds: float = 0.0, minutes: int = 20):
    with wave.open(wav, "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 24_000):
            raise ValueError(f"{wav}: a mono PCM16 file at 24 kHz is needed")
        seconds = max(seconds, f.getnframes() / 24_000) if seconds else f.getnframes() / 24_000 + 20
    if seconds > CAP_S:
        raise ValueError(f"a conversation of {seconds:.0f} s: the engine holds at most {CAP_S:.0f} s")
    job = talk_job.with_options(timeout=60 * minutes + 300)
    found = job.remote(Path(wav).read_bytes(), seconds, head, time.time() + 60 * minutes)
    Path(out).write_bytes(found.pop("answer"))
    prices = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
    cost = found["seconds"] * upstream.rate(prices, GPU, CORES[0], GIB[0])
    print(f"{found['text']}\n{out}: opened in {found['open_seconds']:.0f} s, {found['seconds']:.0f} s, ${cost:.2f}")
