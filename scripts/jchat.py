"""J-CHAT on Modal: windows of real dialogues for the ear (docs/spec/03-data-pipeline.md, "J-CHAT windows")."""

import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import modal

from saplex.cloud import commonvoice, japanese, volume
from saplex.datagen import encode

TASK = os.environ.get("SAPLEX_TASK", "M7-B1")
ROOT = Path(__file__).resolve().parents[1]
CORES, GIB = 4, 24
secret = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])
models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
data = modal.Volume.from_name(commonvoice.NAME)  # private; the windows and their audio are kept on it
base = modal.Image.debian_slim(python_version="3.12")
env = {"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK}
image = (
    base.uv_pip_install("torch==2.8.0", "moshi==0.2.13", "soundfile==0.14.0", "soxr==1.2.0")
    .env(env)
    .add_local_python_source("saplex")
    .add_local_file(ROOT / "locks" / "models.json", "/root/locks/models.json")
)
app = modal.App("saplex-jchat", image=image, tags={"task": TASK})


@app.function(secrets=[secret], timeout=120, retries=0)
def probe_job(url: str, size: int) -> str:
    """The answer of Hugging Face to a request of `url` with the token (nothing of the token is printed)."""
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return f"HTTP {response.status}: {response.read(size).decode('utf-8', 'replace')}"
    except urllib.error.HTTPError as error:
        return f"HTTP {error.code}: {error.read(400).decode('utf-8', 'replace')}"


@app.function(
    gpu="L4",
    cpu=CORES,
    memory=1024 * GIB,
    retries=2,
    timeout=3600,
    max_containers=3,
    volumes={volume.MOUNT: models, commonvoice.MOUNT: data},
    secrets=[secret],
)
def archive_job(deadline: float, subset: str, number: int) -> dict:
    """Cut the archive `number` of the training split of `subset` into windows and keep them on the data volume
    (a start that the provider took away continues after the archives it finished)."""
    import io

    import soundfile
    import soxr
    from moshi.models import loaders

    from saplex.cloud import jchat

    began = time.time()
    file = volume.snapshot(encode.REPO) / encode.FILE
    volume.verify("/root/locks/models.json", {"of the codec": {str(file.relative_to(volume.MOUNT))}.__contains__})
    mimi = loaders.get_mimi(str(file), device="cuda")
    mimi.set_num_codebooks(encode.CODEBOOKS)
    token, folder = os.environ["HF_TOKEN"], Path(tempfile.mkdtemp())
    fields = folder / "fields.json"
    jchat.fetch(jchat.BASE + jchat.listing(subset), fields, token)
    cuts, audio = jchat.shards(json.loads(fields.read_text(encoding="utf-8")))[number]
    name = f"{subset}-{number:05d}"
    if not (Path(jchat.ROOT, "windows", name) / "meta.json").exists():
        jchat.fetch(cuts, folder / "cuts.jsonl.gz", token)
        jchat.fetch(audio, folder / "recording.tar", token)

    def found():
        for cut, blob in jchat.dialogues(folder / "cuts.jsonl.gz", folder / "recording.tar"):
            volume.check_deadline(deadline)
            try:
                samples, rate = soundfile.read(io.BytesIO(blob), dtype="float32", always_2d=True)
            except soundfile.LibsndfileError:
                continue  # a file that does not decode is left out
            yield jchat.show(cut), cut["id"], soxr.resample(samples.mean(axis=1), rate, jchat.RATE)

    def encode_windows(waves):
        return encode.encode_many(mimi, [soxr.resample(wave, jchat.RATE, encode.RATE) for wave in waves], "cuda")

    def sink(path):
        return soundfile.SoundFile(path, "w", jchat.RATE, 1, format="FLAC")

    stats = jchat.part(jchat.ROOT, name, found, encode_windows, sink)
    data.commit()
    return {"archive": name, **stats, "seconds": time.time() - began}


@app.local_entrypoint()
def probe(path: str = "README.md", size: int = 600):
    from saplex.cloud import jchat

    print(probe_job.remote(jchat.BASE + path, size))


@app.local_entrypoint()
def main(subsets: str = "podcast,youtube", first: int = 0, count: int = 1, minutes: int = 60):
    """The archives `first` to `first + count` of each of `subsets`, three at a time, at list price."""
    prices = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
    rate = japanese.price(prices, CORES, GIB, "L4")
    calls = [
        (time.time() + 60 * minutes, kind, number)
        for kind in subsets.split(",")
        for number in range(first, first + count)
    ]
    print(f"{len(calls)} archives on L4: at most ${len(calls) * 60 * minutes * rate:.2f} at list price")
    total, spent = Counter(), 0.0
    for result in archive_job.starmap(calls):
        spent += result["seconds"] * rate
        for kind in ("windows", "seconds"):
            total.update({f"{kind}:{what}": value for what, value in result[kind].items()})
        print(f"{result['archive']}: {result['seconds']:.0f} s, ${result['seconds'] * rate:.2f}")
    print(json.dumps(dict(sorted(total.items()))), f"${spent:.2f}")


@app.function(secrets=[secret], timeout=120, retries=0)
def status_job(urls: list[str]) -> list[int]:
    """The status of a HEAD request of each of `urls` with the token."""
    codes = []
    for url in urls:
        request = urllib.request.Request(
            url, method="HEAD", headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                codes.append(response.status)
        except urllib.error.HTTPError as error:
            codes.append(error.code)
    return codes


@app.local_entrypoint()
def status():
    from saplex.cloud import jchat

    hub = "https://huggingface.co/datasets/"
    print(
        status_job.remote(
            [
                jchat.BASE + "filelists/podcast_train.txt",
                jchat.BASE + "transcribed_jchat/podcast_train.json",
                hub + "basis-ai/basis-conversations-1500/resolve/main/README.md",
                "https://huggingface.co/api/datasets/basis-ai/basis-conversations-1500/tree/main",
            ]
        )
    )


@app.function(secrets=[secret], timeout=300, retries=0)
def lists_job() -> dict:
    """Counts and one sample address of every list of the repository (nothing of the audio is read)."""
    from saplex.cloud import jchat

    token, found = os.environ["HF_TOKEN"], {}
    for subset in jchat.SUBSETS:
        for kind, path in (
            ("fields", f"transcribed_jchat/{subset}_train.json"),
            ("urls", f"filelists/{subset}_train.txt"),
        ):
            request = urllib.request.Request(jchat.BASE + path, headers={"Authorization": f"Bearer {token}"})
            with urllib.request.urlopen(request, timeout=120) as response:
                text = response.read().decode()
            if kind == "fields":
                fields = json.loads(text)
                found[subset + " fields"] = {name: [len(urls), urls[0], urls[-1]] for name, urls in fields.items()}
            else:
                urls = text.split()
                found[subset + " urls"] = [len(urls), urls[0], urls[-1]]
    return found


@app.local_entrypoint()
def lists():
    print(json.dumps(lists_job.remote(), indent=1))
