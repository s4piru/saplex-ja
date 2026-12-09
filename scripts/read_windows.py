"""Window audio of read speech for stage 1a on Modal (docs/spec/03-data-pipeline.md, "Window audio of read speech").

    SAPLEX_TASK=M7-B7 modal run --detach scripts/read_windows.py::main --archives 1,2,3,4
                                    ReazonSpeech: a part for each archive, on CPU, one container each
    SAPLEX_TASK=M7-B7 modal run --detach scripts/read_windows.py::common_voice --count 12000
                                    Common Voice (one of the day's downloads); waits for the owner (issue #215)

The parts go below `read_windows.ROOT` on the private volume `saplex-data`; a part is written whole when it is done
and a start that the provider took away skips the finished ones.
"""

import io
import json
import os
import tempfile
import time
from functools import partial
from pathlib import Path

import modal

from saplex.cloud import commonvoice, japanese, read_windows, reazon, volume

TASK = os.environ.get("SAPLEX_TASK", "M7-B7")
ROOT = Path(__file__).resolve().parents[1]
CORES, GIB = 2, 8
SEED = "M7-B7"  # of the order of the windows
data = modal.Volume.from_name(commonvoice.NAME)  # private: the audio of the windows stays on it
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("numpy>=1.26,<3", "soundfile==0.14.0", "soxr==1.2.0", "fugashi==1.5.2", "unidic-lite==1.0.8")
    .env({"SAPLEX_TASK": TASK})
    .add_local_python_source("saplex")
)
app = modal.App("saplex-read-windows", image=image, tags={"task": TASK})
JOB = {"cpu": CORES, "memory": 1024 * GIB, "retries": 2, "volumes": {commonvoice.MOUNT: data}}


def decode(blob):
    """The clip `blob` mono at RATE; nothing of one that does not decode."""
    import numpy as np
    import soundfile
    import soxr

    try:
        samples, rate = soundfile.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    except soundfile.LibsndfileError:
        return np.zeros(0, np.float32)
    mono = samples.mean(axis=1)
    return mono if rate == read_windows.RATE else soxr.resample(mono, rate, read_windows.RATE).astype(np.float32)


def sink(path):
    import soundfile

    return soundfile.SoundFile(path, "w", read_windows.RATE, 1, format="FLAC")


@app.function(timeout=3600, secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])], **JOB)
def reazon_job(deadline: float, number: int) -> dict:
    began, folder = time.time(), Path(tempfile.mkdtemp())
    volume.check_deadline(deadline)
    reazon.fetch(reazon.TABLE, folder / "table.tsv", os.environ["HF_TOKEN"])
    lines = (folder / "table.tsv").read_text(encoding="utf-8").splitlines()

    def shard():
        reazon.fetch(reazon.shard(number), folder / "shard.tar", os.environ["HF_TOKEN"])
        volume.check_deadline(deadline)
        return folder / "shard.tar"

    stats = read_windows.reazonspeech(read_windows.ROOT, number, lines, shard, decode, sink, SEED)
    data.commit()
    return {"archive": f"{number:03x}", **stats, "took": time.time() - began}


@app.function(timeout=3 * 3600, secrets=[modal.Secret.from_name("mdc", required_keys=["MDC_API_KEY"])], **JOB)
def common_voice_job(deadline: float, count: int, most: int, size: int) -> dict:
    began, archive = time.time(), Path(tempfile.mkdtemp(), "archive.tar.gz")
    commonvoice.fetch_archive(os.environ["MDC_API_KEY"], archive)
    volume.check_deadline(deadline)
    names = {"validated.tsv", "test.tsv", "dev.tsv", "clip_durations.tsv"}
    tables = {name: commonvoice.rows(blob) for name, blob in commonvoice.read_members(archive, names).items()}
    members = partial(commonvoice.read_members, archive)
    stats = read_windows.common_voice(read_windows.ROOT, tables, members, decode, sink, SEED, count, most, size)
    data.commit()
    return {"parts": stats, "took": time.time() - began}


def price() -> float:
    prices = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
    return japanese.price(prices, CORES, GIB)


@app.local_entrypoint()
def main(archives: str = "1,2,3,4", minutes: int = 60):
    """A part for each of the ReazonSpeech archives `archives` (numbers), all at once, at list price."""
    numbers, rate = [int(one) for one in archives.split(",")], price()
    print(f"{len(numbers)} archives on CPU: at most ${len(numbers) * 60 * minutes * rate:.2f} at list price")
    spent = hours = 0.0
    for result in reazon_job.starmap([(time.time() + 60 * minutes, number) for number in numbers]):
        spent, hours = spent + result["took"] * rate, hours + result["hours"]
        print(json.dumps(result))
    print(f"{hours:.2f} h, ${spent:.2f}")


@app.local_entrypoint()
def common_voice(count: int = 12000, most: int = 3, size: int = 2000, minutes: int = 120):
    """`count` windows of Common Voice in parts of `size`: one of the day's downloads of the archive."""
    print(f"Common Voice on CPU: at most ${60 * minutes * price():.2f} at list price")
    print(json.dumps(common_voice_job.remote(time.time() + 60 * minutes, count, most, size)))
