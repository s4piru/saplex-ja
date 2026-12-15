"""fdb-ja (tasks M7-E3, M7-E4; docs/spec/06-evaluation.md, "fdb-ja"): its models on the model volume, its texts, the
smoke set and the set, and the runs of its systems and of the two calibration systems, as jobs of one app on the
private volume `saplex-fdb-ja`.

    SAPLEX_TASK=M7-E3 modal run scripts/fdb_ja.py::fetch --repo <repository of volume.FDB_JA>
    SAPLEX_TASK=M7-E3 modal run --detach scripts/fdb_ja.py::texts --kinds open,pause,fact   (or dialogue [--draw k])
    SAPLEX_TASK=M7-E3 modal run --detach scripts/fdb_ja.py::build --name smoke --texts <run>   then --name set
    SAPLEX_TASK=M7-E3 modal run --detach scripts/fdb_ja.py::babble
    SAPLEX_TASK=M7-E3 modal run --detach scripts/fdb_ja.py::smoke --system <system> [--ids <id,...>] [--pack ...]
    SAPLEX_TASK=M7-E4 modal run --detach scripts/fdb_ja.py::run --system <system> [--parts 3] [--usd 40]
    SAPLEX_TASK=M7-E3 modal run scripts/fdb_ja.py::complete --system <system> [--name smoke]

`fetch` puts one repository that fdb-ja alone reads on the model volume and adds its records to `locks/models.json`.
`texts` has Gemma write the texts of some kinds of `saplex.eval.fdb.texts` and answer each question with a short
answer (of a dialogue, given the user's questions before it): `texts/<run>/texts.json`. `build` makes the room tone of
a set (`<name>/noise.wav`), puts it under every stored input that lacks it (the input checked again; the input without
it kept in `<name>/clean/`), makes the voices that the set `--name` speaks in (one reference clip each, designed from
its description: `voices/<voice>.wav`) and the items of every scenario whose texts the run has
(`saplex.eval.fdb.build`): `<name>/audio/<id>.wav` (a multi_qa item: `<id>-<k>.wav`, a question each) and
`<name>/items.json`, every attempt in `<name>/built.jsonl`, the counts and the remakes in `<name>/result.json`. It
keeps the texts that match nothing of our training texts and facts sets and that no other set took, and goes on from
what an earlier start wrote. `babble` makes the clip of the calibration system `babble`. `smoke` runs one system on
the smoke set (or the items `--ids`), with an image of its own, its model loaded once and the run's seed:
`outputs/<system>/<name>/<id>.npz` (`saplex.eval.fdb.adapters.save`). Ours runs on the engine as served: `--pack`
names the thinker (ours-mouth), `--head` the head LoRA (ours-mouth-head, with the thinker of `--pack` or of the served
profile). `run` runs one system on the whole set, in `--parts` containers (at most MOST), GPT-Live in up to 10
sessions at once, halved when it is rate limited, stopped before its estimated spend passes `--usd`; it goes on from
what an earlier start wrote and ends with the completeness check. `complete` says what keeps a system's outputs from
being complete. Since task M7-D5 was merged, our systems run on the set, each in one container, and every system
is scored (`score_system`) after the calibration systems (`calibrate`); `paired_table` makes the table.
"""

import asyncio
import functools
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import threading
import time
import types
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
from run_paper import image as authors
from run_paper import machine

from saplex.cloud import paper, volume
from saplex.eval import fdb
from saplex.eval.fdb import CONFIG

ROOT = Path(__file__).resolve().parents[1]
TASK = os.environ.get("SAPLEX_TASK", "M7-E3")  # the tag of the bill
LOCK = ROOT / "locks" / "models.json"
PINS = CONFIG["pins"]
IRODORI, DACVAE = PINS["irodori_tts"]["model"], "Aratako/Semantic-DACVAE-Japanese-32dim"
HARU, GEMMA, BIG = PINS["haru_4b"]["model"], PINS["gemma"]["model"], PINS["haru_122b"]["model"]
ASR, ALIGNER = PINS["qwen3_asr"]["model"], PINS["qwen3_forced_aligner"]["model"]
MOSHI = {"llm-jp-moshi-v1": PINS["llm_jp_moshi_v1"]["model"], "j-moshi-ext": PINS["j_moshi_ext"]["model"]}
FDB = "/fdb"  # where the jobs mount the private volume of fdb-ja
AGENT = "M1-04/20261204T111537Z/line/a000"  # our agent's voice a000 on the volume of the runs: Haru's reference
OURS_ON_SET = True  # task M7-D5 is merged (2026-12-14): our systems run on the set (task M7-E5)
LIVE_URL = "wss://api.openai.com/v1/live/sessions"
LOCAL = "http://127.0.0.1:8000"  # the vLLM server of Haru-122B in its job's own container
PRICE = 0.05 / 60  # dollars a second of a GPT-Live session (gpt-live-1.1 active, the pricing page of 2026-12-13)
WIDTH = 10  # GPT-Live sessions at once at most, halved when rate limited
MOST = 8  # containers of one system at most; `run` takes 3 unless told
CALIBRATION = tuple(CONFIG["calibration"])  # silent, babble: CPU systems that calibrate the scoring
THREADS = 4  # items that `build` makes at once
SEED = CONFIG["seeds"]["run"]
PLACE = "/configs/eval/fdb_ja.json"  # where an image has the config, which `saplex.eval.fdb` reads on import
PERSONA = "/configs/persona_ja.txt"  # the head's system message, in the image of scripts/run_paper.py

store = modal.Volume.from_name("saplex-fdb-ja", create_if_missing=True)
models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS).with_mount_options(read_only=True)
base = modal.Image.debian_slim(python_version="3.12")


def sources(image):
    """`image` with what every container imports this file with: the package, `run_paper` and the config."""
    return image.add_local_python_source("saplex", "run_paper").add_local_file(fdb.PATH, PLACE)


def mine(image):
    """`image` with the pinned models offline, numpy and the dictionary that the package imports, and the lock."""
    found = image.uv_pip_install("numpy", "fugashi==1.5.2", "unidic-lite==1.0.8")
    found = found.env({"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK})
    return sources(found).add_local_file(LOCK, "/root/locks/models.json")


fetcher = sources(base.uv_pip_install("huggingface_hub==1.14.0"))  # the image of scripts/fetch_models.py
cpu = mine(base).add_local_dir(ROOT / "configs" / "eval", "/configs/sets")  # the facts sets, which no text may match
writer = mine(  # the image of scripts/generate_text.py
    base.uv_pip_install("torch==2.8.0", "transformers==5.12.1", "huggingface_hub==1.14.0", "tokenizers==0.22.2")
    .uv_pip_install("safetensors==0.7.0", "soundfile==0.14.0", "soxr==1.2.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
# Irodori-TTS at its pinned commit with the versions of its lock file (CUDA 12.8). The model of its watermark is not
# on the model volume, so the audio, which stays private, has none.
tts = mine(
    base.apt_install("git", "ffmpeg")
    .pip_install("uv==0.13.12")
    .run_commands(
        f"git clone {PINS['irodori_tts']['code']} /opt/irodori",
        f"git -C /opt/irodori checkout --detach {PINS['irodori_tts']['commit']}",
        "cd /opt/irodori && uv export --frozen --extra cu128 --no-hashes --no-emit-project --no-dev -o /opt/req.txt",
        "uv pip install --system --index-strategy unsafe-best-match"
        " --extra-index-url https://download.pytorch.org/whl/cu128 -r /opt/req.txt",
        "uv pip install --system --no-deps -e /opt/irodori",
        # Its lock has protobuf 3.19 (for descript-audiotools and tensorboard); the container's Modal client needs
        # 4.21.3 or later, which tensorboard 2.20 takes too.
        "uv pip install --system protobuf==4.25.8",
    )
)
ears = mine(base.uv_pip_install("torch==2.8.0", "qwen-asr==0.0.6", f"silero-vad=={PINS['silero_vad']['version']}"))
moshi = mine(base.uv_pip_install(*(f"{name}=={PINS['llm_jp_moshi_v1'][name]}" for name in ("moshi", "sphn"))))
haru = mine(
    base.apt_install("git").run_commands(
        f"git clone {PINS['haru_4b']['code']} /opt/haru",
        f"git -C /opt/haru checkout --detach {PINS['haru_4b']['commit']}",
        "pip install -e /opt/haru/haru",
    )
)
# Haru-122B through higurashi's own runtime, haru_vllm on vLLM-Omni at the pinned versions, which applies the router's
# expert bias (its deploy configuration takes vLLM's cutlass MoE kernel; FlashInfer TRT-LLM is refused at startup).
# vLLM-Omni brings opencv-python, whose cv2 needs libGL: without it the failed import leaves cv2's folder on sys.path,
# and the engine's spawned process then takes cv2/typing for the standard library's typing. FlashInfer compiles its
# sampler and its GDN kernels when the engine starts: with the CUDA toolkit of torch's runtime (13.0.3), at CUDA_HOME.
big = mine(
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .apt_install("git", "libgl1", "libglib2.0-0")
    .uv_pip_install(f"vllm=={PINS['haru_122b']['vllm']}", f"vllm-omni=={PINS['haru_122b']['vllm_omni']}")
    .run_commands(
        f"git clone {PINS['haru_122b']['code']} /opt/haru",
        f"git -C /opt/haru checkout --detach {PINS['haru_122b']['commit']}",
        "pip install -e /opt/haru/haru -e /opt/haru/haru_vllm",
        # haru_vllm's own requirements must not have moved vLLM or vLLM-Omni off the pins
        'python -c "from importlib.metadata import version as v; '
        f"assert (v('vllm'), v('vllm-omni')) == ('{PINS['haru_122b']['vllm']}', '{PINS['haru_122b']['vllm_omni']}')\"",
        'python -c "import cv2"',
    )
)
live = mine(base.uv_pip_install("websockets==17.4"))
ours = sources(authors)  # the authors' runtime of scripts/run_paper.py: numpy is in its Python, not in the provider's
app = modal.App("saplex-fdb-ja", tags={"task": TASK})
L4 = {"gpu": "L4", "cpu": 4, "memory": 16384, "retries": 0, "timeout": 3600}
# A frame system runs in about real time and a part of the set is hours of input (the set about 5 h, the closed loop
# included); its outputs are kept item by item, so a part that stops goes on when run again.
FRAME = L4 | {"timeout": 12 * 3600}


def folder(name) -> Path:
    return Path(FDB, name)


def items_of(name, ids="") -> list[dict]:
    """The items of the set `name`, or those of them named in `ids` (comma-separated)."""
    items = json.loads((folder(name) / "items.json").read_text(encoding="utf-8"))
    return [item for item in items if not ids or item["id"] in ids.split(",")]


def versions(*names) -> dict:
    from importlib.metadata import version

    return {name: version(name) for name in names}


def verify(*repos):
    from saplex.cloud import tts_bakeoff

    tts_bakeoff.verify("/root/locks/models.json", repos)


@app.function(
    image=fetcher,
    cpu=4,
    memory=8192,
    retries=0,
    timeout=3600,
    volumes={volume.MOUNT: modal.Volume.from_name(volume.NAME)},
    secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])],
)
def fetch_job(repo: str) -> dict:
    writable = modal.Volume.from_name(volume.NAME)
    try:
        return volume._fetch(repo, volume.FDB_JA[repo], Path(volume.HF_HOME, "hub"), False, writable.commit)
    except Exception as error:  # an error of the hub client holds its request, whose headers hold the token
        raise RuntimeError(f"{repo}: {type(error).__name__}") from None


@app.cls(image=tts, **L4, max_containers=2, volumes={volume.MOUNT: models})
class Voice:
    """Irodori-TTS-v5-Small: a voice designed from its description, or an utterance in a voice from its reference
    clip, at the set's rate."""

    @modal.enter()
    def load(self):
        from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey

        verify(IRODORI, DACVAE)
        checkpoint, codec = volume.snapshot(IRODORI) / "model.safetensors", volume.snapshot(DACVAE) / "weights.pth"
        key = RuntimeKey(checkpoint=str(checkpoint), model_device="cuda", codec_repo=str(codec), codec_device="cuda")
        self.runtime = InferenceRuntime.from_key(key)

    def said(self, **request):
        from irodori_tts.inference_runtime import SamplingRequest

        from saplex.eval.fdb import adapters

        result = self.runtime.synthesize(SamplingRequest(**request))
        return adapters.at_rate(result.audio.float().cpu().numpy(), result.sample_rate)

    @modal.method()
    def design(self, description, seed):
        from saplex.eval.fdb import texts

        voice, style = texts.captions(description)
        return self.said(text=texts.REFERENCE, voice_caption=voice, style_caption=style, seed=seed)

    @modal.method()
    def speak(self, text, reference, seed):
        from saplex.eval.fdb import adapters

        path = Path("/tmp", hashlib.sha256(reference.tobytes()).hexdigest() + ".wav")
        if not path.exists():
            adapters.write_wav(path, reference)
        return self.said(text=text, ref_wav=str(path), seed=seed)


@app.cls(image=ears, **L4, max_containers=1, volumes={volume.MOUNT: models})
class Ears:
    """Qwen3-ASR, Qwen3-ForcedAligner and Silero-VAD for the builder's checks."""

    @modal.enter()
    def load(self):
        from silero_vad import get_speech_timestamps, load_silero_vad

        from saplex.cloud import tts_bakeoff

        verify(ASR, ALIGNER)
        self.asr, self.aligner, _ = tts_bakeoff.load_ears()
        self.detect = functools.partial(get_speech_timestamps, model=load_silero_vad())

    @modal.method()
    def hear(self, clip) -> str:
        import numpy as np

        from saplex.eval.fdb import adapters

        clip = np.pad(clip, (0, max(0, adapters.RATE - len(clip))))  # the recognizer takes no clip under 0.5 s
        return self.asr.transcribe(audio=[(clip, adapters.RATE)], language="Japanese")[0].text

    @modal.method()
    def align(self, clip, text) -> list:
        from saplex.align.aligner import align
        from saplex.eval.fdb import adapters

        return align(self.aligner, [(clip, adapters.RATE)], [text])[0]

    @modal.method()
    def vad(self, clip, output=False) -> list:
        from saplex.eval.fdb import adapters

        return adapters.speech(clip, self.detect, CONFIG["vad"]["min_silence"]["output" if output else "input"])


@app.function(
    image=writer,
    gpu="A100-80GB",
    cpu=8,
    memory=98304,
    retries=0,
    timeout=7200,  # the load, then two generations of at most 3,000 s each
    single_use_containers=True,
    volumes={volume.MOUNT: models, FDB: store},
)
def texts_job(run_id: str, kinds: str, draw: int = 0) -> dict:
    import torch

    from saplex.cloud import japanese
    from saplex.datagen import textgen
    from saplex.eval.fdb import texts

    out = folder("texts") / run_id
    volume.claim(out / "attempt", store.commit)
    verify(GEMMA)
    model, tok = textgen.load_simulator(False)

    def write(asked, **settings):
        rows = [textgen.simulator_ids(tok, [{"role": "user", "content": text}]) for text in asked]
        made, _ = japanese.batched(
            rows,
            lambda part: japanese.generate(model, tok, part, **settings),
            time.time() + 3000,
            textgen.TURN_END,
            textgen.PAD,
        )
        return [textgen.utterance(tok, row) or "" for row in made]

    torch.manual_seed(CONFIG["seeds"]["set"] + draw)  # a later draw takes other texts from the same requests
    asked = texts.requests(kinds.split(","))
    replies = write([text for _, text in asked], **textgen.SIMULATOR | {"max_new_tokens": 2048})
    found = [one for (kind, _), reply in zip(asked, replies, strict=True) for one in texts.parse(kind, reply)]
    facts = [one for one in found if "answers" in one]
    prompts = [texts.checks(one) for one in facts]
    said = iter(write([text for one in prompts for text in one], **textgen.READING | {"max_new_tokens": 32}))
    for one, checks in zip(facts, prompts, strict=True):
        answers = [next(said) for _ in checks]
        one["gemma"] = answers if one["kind"] == "dialogue" else answers[0]
    (out / "texts.json").write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    store.commit()
    return dict(Counter(one["kind"] for one in found)) | {
        "requests": len(asked),
        "empty": replies.count(""),
        "draw": draw,
    }


def read_lines(path) -> list[dict]:
    path = Path(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line] if path.exists() else []


def append(path, row) -> None:
    with Path(path).open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def voice_of(voice, number, design, hear):
    """The reference clip of the designed `voice` of the config (`number`: its place among all of them) and its
    record, made once: from its description, again with the next seed while Qwen3-ASR does not read it right, at
    most checks.tries times."""
    from saplex.eval.fdb import adapters, build, texts

    path, note = folder("voices") / f"{voice['id']}.wav", folder("voices") / f"{voice['id']}.json"
    if note.exists():
        return adapters.read_wav(path), json.loads(note.read_text(encoding="utf-8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    seed = CONFIG["seeds"]["set"] + 100 * number
    for attempt in range(CONFIG["checks"]["tries"]):
        clip = design(voice["description"], seed + attempt)
        heard = hear(clip)
        if build.reads(texts.REFERENCE, heard):
            adapters.write_wav(path, clip)
            found = {"id": voice["id"], "seed": seed + attempt, "tries": attempt + 1, "heard": heard}
            found |= {"seconds": len(clip) / adapters.RATE, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            note.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
            store.commit()
            return adapters.read_wav(path), found
    raise RuntimeError(f"no reference clip of {voice['id']} reads right in {CONFIG['checks']['tries']} tries")


def untone(here, old) -> int:
    """Ready the set folder `here` for a new room tone: a copy without the old tone `old` in `clean/` of every stored
    input that has no true one (the stored input less the tone, exact but where it clipped: off there by at most the
    tone's peak), and the old `noise.wav` and `noisy.jsonl` set aside under its sha256, so that `renoise` then puts
    the new tone under every input. Returns how many samples had clipped in the inputs so taken apart."""
    import numpy as np

    from saplex.eval.fdb import adapters, protocol

    clipped = 0
    for row in read_lines(here / "items.jsonl"):
        clean, path = here / "clean" / f"{row['id']}.wav", here / "audio" / f"{row['id']}.wav"
        if "sizes" in row:  # a dialogue's questions are stored without the tone
            continue
        stored = np.rint(adapters.read_wav(path).astype(np.float64) * 32768)
        if clean.exists() and np.array_equal(protocol.mixed(adapters.read_wav(clean), old), stored / 32768):
            continue  # a true copy (not one of an item dropped since and built again)
        clipped += int(np.sum((stored >= 32767) | (stored <= -32768)))
        clean.parent.mkdir(exist_ok=True)
        adapters.write_wav(clean, (stored - old[np.arange(len(stored)) % len(old)]) / 32768)
    sha = hashlib.sha256(old.tobytes()).hexdigest()[:12]
    for name in ("noisy.jsonl", "noise.wav"):
        if (here / name).exists():
            (here / name).rename(here / f"{name.split('.')[0]}-{sha}.{name.split('.')[1]}")
    store.commit()
    return clipped


def renoise(here, track, vad) -> list[str]:
    """Put the room tone `track` under every stored input of the set folder `here` that lacks it, from its copy
    without it in `clean/` (made from the input if there is none: one stored before the tone), turned down first if
    the two would clip (`protocol.headroom`), and check it again as the systems will read it (`build.timing` on
    `vad`; a pause item's spans measured again); fit a dialogue's question clips under it too and check each alone
    again (`build.alone`). An item that no longer passes is dropped, and its slot then rebuilds it. The ids done are
    in `noisy.jsonl`, with the gain each took and the samples that clip (none). Returns the ids dropped."""
    from saplex.eval.fdb import adapters, build, protocol

    done = {row["id"] for row in read_lines(here / "noisy.jsonl")}

    def one(row):
        if "sizes" in row:
            files = [here / "audio" / f"{row['id']}-{k + 1}.wav" for k in range(len(row["sizes"]))]
            clips = [adapters.read_wav(path) for path in files]
            fitted = [protocol.headroom(clip, track) for clip in clips]
            problems = [problem for clip in fitted for problem in build.alone(row, clip, vad, track)]
            if not problems:
                for path, clip in zip(files, fitted, strict=True):
                    adapters.write_wav(path, clip)
            gain = min(protocol.gain(clip, track) for clip in clips)
            return row, problems, gain, sum(protocol.clipped(clip, track, None) for clip in fitted)
        clean, path = here / "clean" / f"{row['id']}.wav", here / "audio" / f"{row['id']}.wav"
        if not clean.exists():
            clean.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, clean)
        source = adapters.read_wav(clean)
        fitted = protocol.headroom(source, track)
        audio, gain = protocol.mixed(fitted, track), protocol.gain(source, track)
        segments = vad(audio)
        problems = build.timing(row, segments)
        if not problems:
            adapters.write_wav(path, audio)
            if row["scenario"] == "pause":
                row = row | {"spans": build.measured(row, segments)}
        return row, problems, gain, protocol.clipped(fitted, track)

    with ThreadPoolExecutor(THREADS) as pool:
        found = list(pool.map(one, [row for row in read_lines(here / "items.jsonl") if row["id"] not in done]))
    dropped = [row["id"] for row, problems, _, _ in found if problems]
    for row, problems, gain, clipped in found:
        append(here / "noisy.jsonl", {"id": row["id"], "problems": problems, "gain": gain, "clipped": clipped})
    if found:
        again = {row["id"]: row for row, problems, _, _ in found if not problems}
        kept = [again.get(row["id"], row) for row in read_lines(here / "items.jsonl") if row["id"] not in dropped]
        (here / "items.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept), "utf-8")
        for ident in dropped:
            for path in [*(here / "audio").glob(f"{ident}.wav"), *(here / "audio").glob(f"{ident}-*.wav")]:
                path.unlink()
            (here / "clean" / f"{ident}.wav").unlink(missing_ok=True)
    store.commit()
    return dropped


@app.function(image=cpu, cpu=4, memory=16384, retries=0, timeout=14400, volumes={FDB: store, volume.RUNS_MOUNT: runs})
def build_job(name: str, run: str) -> dict:
    import numpy as np

    from saplex.eval.fdb import adapters, build, protocol, texts

    smoke, here = name == "smoke", folder(name)
    (here / "audio").mkdir(parents=True, exist_ok=True)
    untoned = None
    if (here / "noise.wav").exists() and not np.array_equal(adapters.read_track(here / "noise.wav"), protocol.noise()):
        untoned = untone(here, adapters.read_track(here / "noise.wav"))  # the config's tone has changed
    if not (here / "noise.wav").exists():  # the room tone, once: every system reads these bytes
        adapters.write_wav(here / "noise.wav", protocol.noise() / 32768)
        store.commit()
    track = adapters.read_track(here / "noise.wav")
    if not np.array_equal(track, protocol.noise()):
        raise RuntimeError(f"{here / 'noise.wav'} is not the room tone of the config")
    kept = folder("texts") / run / "kept.json"
    if not kept.exists():  # the pools, once: the comparison with our training texts takes minutes
        found = json.loads((folder("texts") / run / "texts.json").read_text(encoding="utf-8"))
        pools, dropped = texts.kept(found, texts.against("/configs/sets", volume.RUNS_MOUNT))
        kept.write_text(json.dumps({"pools": pools, "dropped": dropped}, ensure_ascii=False), encoding="utf-8")
        store.commit()
    pools = json.loads(kept.read_text(encoding="utf-8"))["pools"]
    taken = sorted(
        {text for path in Path(FDB).glob("*/items.jsonl") for row in read_lines(path) for text in row["texts"]}
    )

    def fresh(pool):  # the texts of which no question is, or nearly is, one that a set holds (of another run too)
        asked = [texts.questions(one)[0] for one in pool]
        close = iter(build.near([text for these in asked for text in these], taken))
        return [one for one, these in zip(pool, asked, strict=True) if not any([next(close) for _ in these])]

    queues = {kind: fresh(pool) for kind, pool in pools.items() if pool}
    voice, ears = Voice(), Ears()
    renoised = renoise(here, track, ears.vad.remote)
    every = [*CONFIG["voices"], *CONFIG["smoke_voices"]]
    references, notes = {}, {}
    for number, one in enumerate(every):
        if one in CONFIG["smoke_voices" if smoke else "voices"]:
            references[one["id"]], notes[one["id"]] = voice_of(one, number, voice.design.remote, ears.hear.remote)
    done = {row["id"] for row in read_lines(here / "items.jsonl")}
    lock = threading.Lock()

    def tts(text, who, seed):
        return voice.speak.remote(text, references[who], seed)

    def make(slot):
        kinds = texts.NEEDS[slot["scenario"]]
        for attempt in itertools.count():
            with lock:
                if any(not queues[kind] for kind in kinds):
                    return None
                chosen = [queues[kind].pop(0) for kind in kinds]
            # A later attempt synthesizes with other seeds: a backchannel slot keeps its word, which the same seed
            # would say the same way.
            seeded = slot | {"seed": slot["seed"] + 1000 * attempt}
            if slot["scenario"] == "multi_qa":
                item = build.fill(seeded, chosen[0]["texts"], chosen[0]["answers"])
                clips, made = build.dialogue(item, tts, ears.hear.remote, ears.vad.remote, track)
            else:
                item = build.fill(seeded, [one["text"] for one in chosen], chosen[-1].get("answers", ()))
                audio, made = build.build(item, tts, ears.hear.remote, ears.vad.remote, ears.align.remote, track)
                clips = None if audio is None else [audio]
            made["reference"] = notes[slot["voice"]]["sha256"]  # every utterance of an item from one clip
            fit = {key: made.pop(key) for key in ("gain", "clipped") if key in made}  # kept in noisy.jsonl alone
            with lock:
                append(here / "built.jsonl", made)
                if clips is not None:
                    names = [f"{slot['id']}-{k + 1}" for k in range(len(clips))] if "sizes" in made else [slot["id"]]
                    for clip, file in zip(clips, names, strict=True):
                        adapters.write_wav(here / "audio" / f"{file}.wav", clip)
                    append(here / "items.jsonl", made)  # built under the room tone and checked with it
                    append(here / "noisy.jsonl", {"id": slot["id"], "problems": []} | fit)
                store.commit()
            if clips is not None:
                return made["id"]

    scenarios = [scenario for scenario in CONFIG["scenarios"] if all(kind in queues for kind in texts.NEEDS[scenario])]
    slots = [slot for scenario in scenarios for slot in build.slots(scenario, smoke) if slot["id"] not in done]
    with ThreadPoolExecutor(THREADS) as pool:
        missing = [slot["id"] for slot, made in zip(slots, pool.map(make, slots), strict=True) if made is None]
    built, items = read_lines(here / "built.jsonl"), sorted(read_lines(here / "items.jsonl"), key=lambda row: row["id"])
    (here / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    result = {
        "items": dict(Counter(item["scenario"] for item in items)),
        "missing": missing,
        "renoised": {"dropped": renoised, "done": len(read_lines(here / "noisy.jsonl")), "untoned": untoned},
        "noise": {"sha256": hashlib.sha256((here / "noise.wav").read_bytes()).hexdigest()},
        "attempts": len(built),
        "dropped": dict(Counter(re.sub(r"[\d.]+", "#", one["problems"][0]) for one in built if one["problems"])),
        "utterances": sum(len(one["tries"]) for one in built),
        "remakes": build.remakes(built) if built else 0.0,
        "alarm": bool(built) and build.alarm(built),
        "voices": notes,
        "texts": json.loads(kept.read_text(encoding="utf-8"))["dropped"],
        "left": {kind: len(queue) for kind, queue in queues.items()},
    }
    (here / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    store.commit()
    return result


def frames(system, engine, name, part, parts, ids="") -> list[str]:
    """`engine`, open, over the items `part` of `parts` of the set `name` (or of those in `ids`), frame by frame with
    the run's seed."""
    from saplex.eval.fdb import adapters

    out = folder("outputs") / system / name

    def run(item):
        return adapters.drive(engine, adapters.source(item), SEED)

    return adapters.run_items(run, items_of(name, ids)[part::parts], folder(name) / "audio", out, store.commit)


@app.function(image=moshi, **FRAME, max_containers=MOST, volumes={volume.MOUNT: models, FDB: store})
def moshi_job(system: str, name: str, part: int = 0, parts: int = 1, ids: str = "") -> dict:
    from saplex.eval.fdb import protocol
    from saplex.serve.engines.llm_jp_moshi import LlmJpMoshiEngine

    protocol.ready()
    verify(MOSHI[system])
    engine = LlmJpMoshiEngine(volume.snapshot(MOSHI[system]))
    engine.open()
    ran = frames(system, engine, name, part, parts, ids)
    return {"ran": len(ran), "versions": versions("moshi", "sphn", "torch")}


def agent_voice():
    """10 to 20 s of our agent's voice a000 as Haru's runner takes a reference (`prepare_reference`, its silence
    trimmed): its lines of the voice bank one after the other, in the order of their names, until there are 10 s."""
    import numpy as np
    from haru.audio import prepare_reference

    from saplex.eval.fdb import adapters

    clips = []
    for path in sorted(Path(volume.RUNS_MOUNT, AGENT).glob("*.wav")):
        clips.append(adapters.read_wav(path))
        reference = prepare_reference(np.concatenate(clips))
        if len(reference) >= 10 * adapters.RATE:
            if len(reference) > 20 * adapters.RATE:
                raise RuntimeError(f"a line of {AGENT} makes the reference {len(reference) / adapters.RATE:.1f} s")
            return reference
    raise RuntimeError(f"{AGENT} has less than 10 s of speech")


def card():
    """Haru's character card with the persona (the same for Haru-4B and Haru-122B)."""
    from haru.prompt import card_templates, render_card

    return render_card({"persona": CONFIG["persona"]}, card_templates()["templates"]["ja"])


@app.function(
    image=haru, **FRAME, max_containers=MOST, volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs, FDB: store}
)
def haru_job(name: str, part: int = 0, parts: int = 1, ids: str = "") -> dict:
    from haru import DuplexConfig, DuplexSession, HaruModel

    from saplex.eval.fdb import adapters, protocol

    protocol.ready()
    verify(HARU)
    model = HaruModel.from_pretrained(str(volume.snapshot(HARU)))
    if model.config.sample_rate != adapters.RATE:
        raise ValueError(f"Haru speaks at {model.config.sample_rate} Hz, not at {adapters.RATE}")
    told, reference = card(), agent_voice()

    def session(seed):
        return DuplexSession(model, system_prompt=told, reference=reference, config=DuplexConfig(seed=seed))

    ran = frames("haru-4b", adapters.Session(session, model.config.frame_samples), name, part, parts, ids)
    found = {"ran": len(ran), "card": told, "reference_s": len(reference) / adapters.RATE}
    return found | {"versions": versions("haru-speech", "torch", "transformers")}


def biased(snapshot, rate, frame) -> None:
    """Raise ValueError unless the checkpoint at `snapshot` has its experts chosen with their bias where haru_vllm
    serves it (its model adds the bias only if the config sets `router_bias`, and loads it from the `expert_bias` of
    every layer in the index) and speaks at `rate` Hz in frames of `frame` samples, as the adapter takes it."""
    config = json.loads(Path(snapshot, "config.json").read_text(encoding="utf-8"))
    names = json.loads(Path(snapshot, "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    layers = {f"lm.layers.{k}.mlp.expert_bias" for k in range(config["lm"]["num_hidden_layers"])}
    if not config.get("router_bias") or not layers <= set(names):
        raise ValueError(f"{snapshot}: no router_bias or not every layer's expert_bias; its experts would go unbiased")
    if (config["sample_rate"], config["frame_samples"]) != (rate, frame):
        found = f"{config['sample_rate']} Hz in frames of {config['frame_samples']}"
        raise ValueError(f"{snapshot}: {found}, not {rate} Hz in frames of {frame}")


@app.function(
    image=big,
    gpu="RTX-PRO-6000",  # one Blackwell GPU of 96 GB holds the NVFP4 build (its deploy configuration)
    cpu=8,
    memory=98304,  # the 80 GB of weights pass through it as they load
    retries=0,
    timeout=21600,
    max_containers=MOST,
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs, FDB: store},
)
def big_job(name: str, part: int = 0, parts: int = 1, ids: str = "") -> dict:
    """Haru-122B frame by frame, offline, through haru_vllm's server in this container and Haru's own client of
    it (`haru.backends.VllmBackend`): the card, persona and reference voice of Haru-4B, one conversation an item."""
    from haru.audio import SAMPLE_RATE
    from haru.backends import FRAME_SAMPLES, SessionSettings, VllmBackend

    from saplex.eval.fdb import adapters, protocol

    protocol.ready()
    verify(BIG)
    if SAMPLE_RATE != adapters.RATE:
        raise ValueError(f"Haru-122B speaks at {SAMPLE_RATE} Hz, not at {adapters.RATE}")
    biased(volume.snapshot(BIG), adapters.RATE, FRAME_SAMPLES)
    deploy = subprocess.run(
        ["python", "-m", "haru_vllm.deploy", "haru_122b_nvfp4"], capture_output=True, text=True, check=True
    ).stdout.strip()
    serve = ["vllm", "serve", str(volume.snapshot(BIG)), "--omni", "--deploy-config", deploy, "--host", "127.0.0.1"]
    server = subprocess.Popen(serve)  # this container's own, on its loopback interface alone
    loop, held, started = asyncio.new_event_loop(), [], time.time()
    try:
        for _ in range(240):  # the 80 GB load and the warm-up: 20 minutes at most, and not past the server's end
            if server.poll() is not None:
                raise RuntimeError(f"vllm serve ended with {server.returncode}")
            try:
                urllib.request.urlopen(f"{LOCAL}/health", timeout=5)
                break
            except OSError:
                time.sleep(5)
        else:
            raise RuntimeError("vllm serve was not ready in 20 minutes")
        backend = VllmBackend(LOCAL)
        loop.run_until_complete(backend.load())
        told, reference, loaded = card(), agent_voice(), time.time()

        def session(seed):  # the conversation of the item before is closed: the server holds two at most
            if held:
                loop.run_until_complete(held.pop().close())
            settings = SessionSettings(system_prompt=told, reference=reference, seed=seed)
            held.append(loop.run_until_complete(backend.open(settings)))
            talk = held[-1]
            return types.SimpleNamespace(
                start=lambda: loop.run_until_complete(talk.start()),
                step=lambda pcm: loop.run_until_complete(talk.step(pcm)),
            )

        ran = frames("haru-122b", adapters.Session(session, FRAME_SAMPLES), name, part, parts, ids)
        # what the cost of a run is estimated from: the load, the run against the input it was fed, the GPU's memory
        query = ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"]
        gpu = subprocess.run(query, capture_output=True, text=True, check=True).stdout.strip()
        out, ended = folder("outputs") / "haru-122b" / name, time.time()
        fed = sum(adapters.load(out / f"{one}.npz")["fed"] for one in ran)
    finally:
        if held:
            loop.run_until_complete(held.pop().close())
        server.terminate()
    found = {"ran": len(ran), "model": BIG, "card": told, "reference_s": len(reference) / adapters.RATE}
    found |= {"load_s": loaded - started, "run_s": ended - loaded, "fed_s": fed, "gpu": gpu}
    return found | {"versions": versions("haru-speech", "haru-speech-vllm", "vllm", "vllm-omni", "torch")}


@app.function(
    image=live,
    cpu=1,
    memory=2048,
    retries=0,  # `run` gives a session that fails (`adapters.converse`, not kept) two more tries
    timeout=900,
    max_containers=WIDTH,
    volumes={FDB: store},
    secrets=[modal.Secret.from_name("openai-api", required_keys=["OPENAI_API_KEY"])],
)
def live_job(name: str, ident: str) -> dict:
    import websockets

    from saplex.eval.fdb import adapters, protocol

    protocol.ready()
    pins = PINS["gpt_live_1"]
    session = {
        "model": pins["snapshot"],
        "instructions": CONFIG["persona"],
        "audio": {"format": {"type": "audio/pcm", "rate": adapters.RATE}, "output": {"voice": pins["voice"]}},
        "delegation": {"type": "responses", "responses": {"model": pins["backend"]}},
    }

    async def talk(item):
        # The key is read here alone and goes nowhere but into this header: never printed, logged or returned.
        headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
        async with websockets.connect(LIVE_URL, additional_headers=headers, max_size=None) as ws:
            return await adapters.converse(ws, adapters.source(item), session)

    def system(item):
        try:
            output, found = asyncio.run(talk(item))
        except Exception as error:  # its type alone: the message of a failed handshake may hold the request
            status = getattr(getattr(error, "response", None), "status_code", None)
            limited = status == 429 or "rate_limit" in str(error)
            raise RuntimeError(
                f"{item['id']}: {'rate limited' if limited else 'failed'}: {type(error).__name__}"
            ) from None
        return output | {"extra": found}

    out = folder("outputs") / "gpt-live-1" / name
    ran = adapters.run_items(system, items_of(name, ident), folder(name) / "audio", out, store.commit)
    return {"ran": len(ran), "seconds": adapters.noted(out / f"{ident}.npz")["usage"]["seconds"] if ran else 0}


@app.function(image=cpu, cpu=2, memory=8192, retries=0, timeout=3600, volumes={FDB: store})
def babble_job() -> dict:
    """The clip of the calibration system `babble`, once: texts.BABBLE in the first smoke voice, read right by
    Qwen3-ASR, its speech segments for the output's VAD joined end to end, each faded (Irodori pauses longer than
    that VAD's least silence between sentences), and then one segment for it: `babble.wav`. No answer of the sets
    (`score.right`) may be in the text or in what Qwen3-ASR hears of the clip, each said twice as the loop says it:
    RuntimeError, and the text is changed."""
    import numpy as np

    from saplex.eval.fdb import adapters, build, score, texts

    voice, ears = Voice(), Ears()
    one = CONFIG["smoke_voices"][0]
    reference, note = voice_of(one, len(CONFIG["voices"]), voice.design.remote, ears.hear.remote)
    answers = [
        (item["id"], ways)
        for name in ("set", "smoke")
        for item in items_of(name)
        for ways in (item["answers"] if "sizes" in item else [item["answers"]] if item.get("answers") else [])
    ]

    def says(text, what):  # across the seam of the loop too
        for ident, ways in answers:
            if score.right(text + text, ways):
                raise RuntimeError(f"{what} says an answer of {ident}: {ways}")

    says(texts.BABBLE, "texts.BABBLE")
    seed = CONFIG["seeds"]["set"]
    for attempt in range(CONFIG["checks"]["tries"]):
        clip = voice.speak.remote(texts.BABBLE, reference, seed + attempt)
        heard, segments = ears.hear.remote(clip), ears.vad.remote(clip, True)
        clip = np.concatenate([build.faded(clip[start:end], start=True, end=True) for start, end in segments])
        if build.reads(texts.BABBLE, heard) and len(ears.vad.remote(clip, True)) == 1:
            says(heard, "the babble clip as Qwen3-ASR hears it")
            adapters.write_wav(folder("babble.wav"), clip)
            found = {"voice": one["id"], "seed": seed + attempt, "heard": heard, "joined": len(segments)}
            found["seconds"] = len(clip) / adapters.RATE
            (folder("babble.json")).write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
            store.commit()
            return found
    raise RuntimeError(f"no babble clip reads right in one piece in {CONFIG['checks']['tries']} tries")


@app.function(image=cpu, cpu=2, memory=8192, retries=0, timeout=21600, max_containers=MOST, volumes={FDB: store})
def calibration_job(system: str, name: str, part: int = 0, parts: int = 1, ids: str = "") -> dict:
    from saplex.eval.fdb import adapters

    engine = adapters.Silent() if system == "silent" else adapters.Babble(adapters.read_wav(folder("babble.wav")))
    return {"ran": len(frames(system, engine, name, part, parts, ids))}


# The full-set babble calibration took 1.9 h on one recognizer; a job writes only at its end, so it gets 12 h.
@app.function(image=cpu, cpu=2, memory=8192, retries=0, timeout=12 * 3600, volumes={FDB: store})
def score_job(system: str, name: str) -> dict:
    """The rows of `system` over the set `name` with the real models (`score.score`: Silero-VAD at the output's least
    silence, Qwen3-ASR and Qwen3-ForcedAligner in chunks, of `Ears`) as `scores/<system>/<name>.jsonl`, and the words
    they were scored on as `<name>-words.jsonl`; the two of an earlier run are removed first, so that a run that
    fails leaves none, and an output that `protocol.check` faults fails the run. Every system of the config is scored
    as the calibration systems are, task M7-D5 being merged."""
    from saplex.eval.fdb import adapters, protocol, score

    if system not in (*CONFIG["systems"], *CALIBRATION):
        raise ValueError(f"--system is one of {[*CONFIG['systems'], *CALIBRATION]}")
    ears, out = Ears(), folder("scores") / system
    for file in (f"{name}.jsonl", f"{name}-words.jsonl"):
        (out / file).unlink(missing_ok=True)
    store.commit()

    def one(item):
        output = adapters.load(folder("outputs") / system / name / f"{item['id']}.npz")
        if problems := protocol.check(item, output):
            raise ValueError(f"the output of {system} for {item['id']} is faulty: {problems}")
        rows, said = score.score(
            item, output, lambda audio: ears.vad.remote(audio, True), ears.hear.remote, ears.align.remote
        )
        return rows, {"id": item["id"], "words": said}

    with ThreadPoolExecutor(THREADS) as pool:
        found = list(pool.map(one, items_of(name)))
    out.mkdir(parents=True, exist_ok=True)
    for file, lines in (
        (f"{name}.jsonl", [row for rows, _ in found for row in rows]),
        (f"{name}-words.jsonl", [said for _, said in found]),
    ):
        (out / file).write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), "utf-8")
    store.commit()
    return {"system": system, "rows": sum(len(rows) for rows, _ in found)}


@app.function(
    image=ours,
    **machine,
    retries=0,
    timeout=FRAME["timeout"],
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs, FDB: store},
)
def ours_job(system: str, name: str, pack: str, head: str, ids: str = "") -> dict:
    if name != "smoke" and not OURS_ON_SET:
        raise PermissionError("our systems run on the set only once task M7-D5 is merged")
    stop = threading.Event()

    def keep():  # an output is written whole under its own name, so a commit between two loses nothing
        while not stop.wait(60):
            store.commit()

    threading.Thread(target=keep, daemon=True).start()
    out, chosen = folder("outputs") / system / name, Path("/tmp/items.json")
    chosen.write_text(json.dumps(items_of(name, ids), ensure_ascii=False), encoding="utf-8")
    try:
        paper.fdb(chosen, folder(name) / "audio", out, time.time() + FRAME["timeout"] - 300, head, pack, PERSONA)
    finally:
        stop.set()
        store.commit()
    return {"system": system, "pack": pack, "head": head, "outputs": len(list(out.glob("*.npz")))}


@app.function(image=cpu, cpu=2, memory=8192, retries=0, timeout=900, volumes={FDB: store})
def complete_job(system: str, name: str, ids: str = "") -> dict:
    from saplex.eval.fdb import adapters, protocol

    out, items = folder("outputs") / system / name, items_of(name, ids)
    files = [out / f"{item['id']}.npz" for item in items if (out / f"{item['id']}.npz").exists()]
    outputs = {path.name.removesuffix(".npz"): adapters.load(path) for path in files}
    found = {"items": len(items), "outputs": len(outputs), "problems": protocol.complete(items, outputs)}
    found["done"] = sorted(outputs)
    if system == "gpt-live-1":  # that every session closed with its usage, the usage and the round trips
        noted = [adapters.noted(path) for path in files]
        found["closed"] = sum(one["usage"] is not None for one in noted)
        found["usage"] = [one["usage"] for one in noted]
        found["rtt_ms"] = sorted(rtt for one in noted for rtt in one["rtt_ms"])
    return found


def live_run(name, usd) -> None:
    """GPT-Live over the set `name`: WIDTH sessions at once, halved whenever one is rate limited; a failed item tried
    twice more; stopped before the next sessions could take the estimated spend (PRICE a billed second of the usage;
    an item at most its length and the wait for `session.closed`, a multi_qa item the longest input its loop can
    make, and a failed session that much) past `usd`. Items with an output are skipped."""
    rules = CONFIG["scenarios"]["multi_qa"]
    found = complete_job.remote("gpt-live-1", name)
    spent = PRICE * sum(one["seconds"] for one in found["usage"])
    items = json.loads(b"".join(store.read_file(f"{name}/items.json")))
    todo, tries, width = [item for item in items if item["id"] not in found["done"]], Counter(), WIDTH

    def longest(item):
        if "sizes" not in item:
            return item["seconds"] + 15
        return rules["lead"] + sum(item["sizes"]) / CONFIG["rate"] + len(item["sizes"]) * rules["most"] + rules["after"]

    while todo:
        wave, todo = todo[:width], todo[width:]
        if spent + PRICE * sum(longest(item) for item in wave) > usd:
            print(f"stopped at about ${spent:.2f}: the next {len(wave)} sessions could pass ${usd}")
            return
        results = list(live_job.map([name] * len(wave), [item["id"] for item in wave], return_exceptions=True))
        failed = [(item, one) for item, one in zip(wave, results, strict=True) if not isinstance(one, dict)]
        spent += PRICE * sum(one["seconds"] for one in results if isinstance(one, dict))
        spent += PRICE * sum(longest(item) for item, _ in failed)  # a failed session may have been billed
        if any("rate limited" in str(one) for _, one in failed):
            width = max(1, width // 2)
        for item, one in failed:
            tries[item["id"]] += 1
            print(f"{one} (try {tries[item['id']]})")
            if tries[item["id"]] < 3:
                todo.append(item)
    print(f"GPT-Live spent about ${spent:.2f}")


@app.local_entrypoint()
def fetch(repo: str):
    if repo not in volume.FDB_JA:
        raise ValueError(f"--repo is one of {list(volume.FDB_JA)}")
    found = fetch_job.remote(repo)
    lock = json.loads(LOCK.read_text(encoding="utf-8")) | volume.lock([found])
    LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(found["repo"], found["revision"], len(found["files"]), "files", found["license"])


@app.local_entrypoint()
def texts(kinds: str, draw: int = 0):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id}")
    print(json.dumps(texts_job.remote(run_id, kinds, draw), indent=1))


@app.local_entrypoint()
def build(name: str, texts: str):
    if name not in ("smoke", "set"):
        raise ValueError("--name is smoke or set")
    print(json.dumps(build_job.remote(name, texts), ensure_ascii=False, indent=1))


@app.local_entrypoint()
def babble():
    print(json.dumps(babble_job.remote(), ensure_ascii=False, indent=1))


def spawned(system, name, parts, ids="") -> list:
    """The calls of a frame system over the set `name` in `parts` containers."""
    if system in MOSHI:
        return [moshi_job.spawn(system, name, k, parts, ids) for k in range(parts)]
    job = {"haru-4b": haru_job, "haru-122b": big_job}.get(system, calibration_job)
    if job is calibration_job:
        return [calibration_job.spawn(system, name, k, parts, ids) for k in range(parts)]
    return [job.spawn(name, k, parts, ids) for k in range(parts)]


def packed(system, pack, head) -> None:
    """ValueError unless our `system` is given what it runs: ours-mouth its `pack` alone, ours-mouth-head its `head`
    (and `pack` if not the served one)."""
    if system == "ours-mouth" and (not pack or head) or system == "ours-mouth-head" and not head:
        raise ValueError("ours-mouth takes --pack alone, ours-mouth-head --head (and --pack if not the served one)")


@app.local_entrypoint()
def smoke(system: str, ids: str = "", pack: str = "", head: str = ""):
    if system not in (*CONFIG["systems"], *CALIBRATION):
        raise ValueError(f"--system is one of {[*CONFIG['systems'], *CALIBRATION]}")
    packed(system, pack, head)
    if system == "gpt-live-1":
        items = json.loads(b"".join(store.read_file("smoke/items.json")))
        chosen = [item["id"] for item in items if not ids or item["id"] in ids.split(",")]
        print(sum(one["ran"] for one in live_job.map(["smoke"] * len(chosen), chosen)), "sessions")
    elif system.startswith("ours"):
        print(ours_job.remote(system, "smoke", pack, head, ids))
    else:
        print(json.dumps([call.get() for call in spawned(system, "smoke", 1, ids)], ensure_ascii=False, indent=1))
    print(json.dumps(complete_job.remote(system, "smoke", ids), ensure_ascii=False, indent=1))


@app.local_entrypoint()
def run(system: str, name: str = "set", parts: int = 3, usd: float = 40.0, pack: str = "", head: str = ""):
    if system not in (*CONFIG["systems"], *CALIBRATION) or not 1 <= parts <= MOST:
        raise ValueError(f"--system is one of {[*CONFIG['systems'], *CALIBRATION]}, --parts 1 to {MOST}")
    packed(system, pack, head)
    if system == "gpt-live-1":
        live_run(name, usd)
    elif system.startswith("ours"):  # in one container: the run writes its profile in its folder of outputs
        print(ours_job.remote(system, name, pack, head))
    else:
        print(json.dumps([call.get() for call in spawned(system, name, parts)], ensure_ascii=False, indent=1))
    found = complete_job.remote(system, name)
    print(json.dumps({key: found[key] for key in ("items", "outputs", "problems")}, ensure_ascii=False, indent=1))


def scored(systems, name) -> dict:
    """The rows of each of `systems` over the set `name` as `score_job` left them on the volume, by system."""
    return {
        system: [json.loads(line) for line in b"".join(store.read_file(f"scores/{system}/{name}.jsonl")).splitlines()]
        for system in systems
    }


@app.local_entrypoint()
def score_system(system: str, name: str = "set"):
    """Score `system` over the set `name` with the real models (`score_job`), one job a system."""
    print(json.dumps(score_job.remote(system, name)))


@app.local_entrypoint()
def paired_table():
    """The paired table of fdb-ja over the set (never a smaller one) from the rows of the calibration systems and of
    every system of the config (`score.table`: it refuses unless the calibration systems score as expected and the
    reference and every system have a row for each id of the set), as JSON."""
    from saplex.eval.fdb import score

    items = json.loads(b"".join(store.read_file("set/items.json")))
    print(json.dumps(score.table(scored((*CALIBRATION, *CONFIG["systems"]), "set"), items), ensure_ascii=False))


@app.local_entrypoint()
def calibrate(name: str = "smoke"):
    """Score the calibration systems over the set `name` with the real models and check them against the config
    (`score.calibration`, one row for each id of the set), which task M7-E5 does before it reads any other number."""
    from saplex.eval.fdb import score

    print(json.dumps([call.get() for call in [score_job.spawn(system, name) for system in CALIBRATION]]))
    rows, items = scored(CALIBRATION, name), json.loads(b"".join(store.read_file(f"{name}/items.json")))
    print(
        json.dumps(
            {"rows": {k: len(v) for k, v in rows.items()}, "problems": score.calibration(rows, score.ids(items))},
            ensure_ascii=False,
            indent=1,
        )
    )


@app.local_entrypoint()
def complete(system: str, name: str = "smoke", ids: str = ""):
    print(json.dumps(complete_job.remote(system, name, ids), ensure_ascii=False, indent=1))
