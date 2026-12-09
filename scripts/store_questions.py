"""Store the audio files of a folder on the volume of the runs as a set of E11 (task M7-A2), on CPU:

    modal run scripts/store_questions.py --source M6-06/inputs/ojt --name e11-ojt-m6 --group open-jtalk --voice ojt

The files are the questions of `saplex.eval.run.heard_items`, in the order of their names, `--turns` a
conversation, each cut to where it sounds. The set (`saplex.eval.sets`) goes to `M7-A1/sets/<name>/` with the
split `dev` and without texts: the files have none.
"""

import os
from pathlib import Path

import modal

from saplex.cloud import volume
from saplex.eval import run, sets

TASK = os.environ.get("SAPLEX_TASK", "M7-A2")
runs = modal.Volume.from_name(volume.RUNS)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("numpy==2.2.6")
    .add_local_python_source("saplex")
)
app = modal.App("saplex-store-questions", image=image, tags={"task": TASK})


def conversations(name, group, voice, items) -> tuple[dict, dict]:
    """The index of the set `name` for the conversations `items` of `heard_items` in the one voice `voice`, and
    the samples of every clip by its file."""
    index = {"name": name, "kind": "e11", "group": group, "split": "dev", "variant": "plain", "items": []}
    clips = {}
    for k, item in enumerate(items):
        files = [f"clips/{name}-{k:02d}-{turn}.wav" for turn in range(len(item["clips"]))]
        clips |= dict(zip(files, item["clips"], strict=True))
        asked = [{"file": file, "text": "", "role": "question"} for file in files]
        index["items"].append({"id": f"{name}-{k:02d}", "voice": voice, "clips": asked, "checks": []})
    return index, clips


@app.function(volumes={volume.RUNS_MOUNT: runs}, cpu=2, memory=4096, timeout=600)
def store_job(source: str, name: str, group: str, voice: str, turns: int) -> int:
    items = run.heard_items(Path(volume.RUNS_MOUNT, source), 10**9, turns)
    sets.write(Path(sets.HOMES[0], name), *conversations(name, group, voice, items))
    runs.commit()
    return len(items)


@app.local_entrypoint()
def main(source: str, name: str, group: str, voice: str, turns: int = 5):
    print(f"{store_job.remote(source, name, group, voice, turns)} conversations in {sets.HOMES[0]}/{name}")
