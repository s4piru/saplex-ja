"""fdb-ja (tasks M7-E3, M7-E4; docs/spec/06-evaluation.md, "fdb-ja"): its models on the model volume, its texts, the
smoke set and the set, and the runs of its six systems, as jobs of one app on the private volume `saplex-fdb-ja`.

    SAPLEX_TASK=M7-E3 modal run scripts/fdb_ja.py::fetch                  Irodori-TTS, its codec, Haru-4B, J-Moshi-ext
    SAPLEX_TASK=M7-E3 modal run --detach scripts/fdb_ja.py::texts         Gemma 4 31B writes and checks the texts
    SAPLEX_TASK=M7-E3 modal run --detach scripts/fdb_ja.py::build --name smoke --texts <run>   then --name set
    SAPLEX_TASK=M7-E3 modal run --detach scripts/fdb_ja.py::smoke --system <system> [--pack <run>] [--head <run>]
    SAPLEX_TASK=M7-E3 modal run scripts/fdb_ja.py::complete --system <system> [--name smoke]

`fetch` puts the four repositories that fdb-ja alone reads on the model volume and adds their records to
`locks/models.json`. `texts` has Gemma write the questions of the kinds of `saplex.eval.fdb.texts` and answer each
question with a short answer: `texts/<run>/texts.json`. `build` makes the voices that the set `--name` speaks in
(one reference clip each, designed from its description: `voices/<voice>.wav`) and its items
(`saplex.eval.fdb.build`): `<name>/audio/<id>.wav` and `<name>/items.json`, every attempt in `<name>/built.jsonl`,
the counts and the remakes in `<name>/result.json`. It keeps the texts that match nothing of our training texts and
facts sets and that no other set took, and goes on from what an earlier start wrote. `smoke` runs one system on the
smoke set, with an image of its own, its model loaded once and the run's seed: `outputs/<system>/<name>/<id>.npz`
(`saplex.eval.fdb.adapters.save`). Ours runs on the engine as served: `--pack` names the thinker (ours-mouth),
`--head` the head LoRA (ours-mouth-head, with the thinker of `--pack` or of the served profile). `complete` says what
keeps a system's outputs from being complete. Nothing here scores (the owner's firewall), and our systems never run
on the set before task M7-D5 is merged.
"""

import asyncio
import functools
import hashlib
import itertools
import json
import os
import re
import threading
import time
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
HARU, GEMMA = PINS["haru_4b"]["model"], PINS["gemma"]["model"]
ASR, ALIGNER = PINS["qwen3_asr"]["model"], PINS["qwen3_forced_aligner"]["model"]
MOSHI = {"llm-jp-moshi-v1": PINS["llm_jp_moshi_v1"]["model"], "j-moshi-ext": PINS["j_moshi_ext"]["model"]}
FDB = "/fdb"  # where the jobs mount the private volume of fdb-ja
AGENT = "M1-04/20261204T111537Z/line/a000"  # our agent's voice a000 on the volume of the runs: Haru's reference
OURS_ON_SET = False  # task M7-E5 turns it on, once task M7-D5 is merged
LIVE_URL = "wss://api.openai.com/v1/live/sessions"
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
live = mine(base.uv_pip_install("websockets==17.4"))
ours = sources(authors)  # the authors' runtime of scripts/run_paper.py: numpy is in its Python, not in the provider's
app = modal.App("saplex-fdb-ja", tags={"task": TASK})
L4 = {"gpu": "L4", "cpu": 4, "memory": 16384, "retries": 0, "timeout": 3600}


def folder(name) -> Path:
    return Path(FDB, name)


def items_of(name) -> list[dict]:
    return json.loads((folder(name) / "items.json").read_text(encoding="utf-8"))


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
def fetch_job() -> list:
    writable = modal.Volume.from_name(volume.NAME)
    found = []
    for repo, revision in volume.FDB_JA.items():
        try:
            found.append(volume._fetch(repo, revision, Path(volume.HF_HOME, "hub"), False, writable.commit))
        except Exception as error:  # an error of the hub client holds its request, whose headers hold the token
            raise RuntimeError(f"{repo}: {type(error).__name__}") from None
    return found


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
    def vad(self, clip) -> list:
        from saplex.eval.fdb import adapters

        return adapters.speech(clip, self.detect, CONFIG["vad"]["min_silence"]["input"])


@app.function(
    image=writer,
    gpu="A100-80GB",
    cpu=8,
    memory=98304,
    retries=0,
    timeout=3600,
    single_use_containers=True,
    volumes={volume.MOUNT: models, FDB: store},
)
def texts_job(run_id: str) -> dict:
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

    torch.manual_seed(CONFIG["seeds"]["set"])
    asked = texts.requests()
    replies = write([text for _, text in asked], **textgen.SIMULATOR | {"max_new_tokens": 1024})
    found = [one for (kind, _), reply in zip(asked, replies, strict=True) for one in texts.parse(kind, reply)]
    facts = [one for one in found if "answers" in one]
    said = write(
        [texts.CHECK.format(question=one["text"]) for one in facts], **textgen.READING | {"max_new_tokens": 32}
    )
    for one, answer in zip(facts, said, strict=True):
        one["gemma"] = answer
    (out / "texts.json").write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    store.commit()
    return dict(Counter(one["kind"] for one in found)) | {"requests": len(asked), "empty": replies.count("")}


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


@app.function(image=cpu, cpu=4, memory=16384, retries=0, timeout=14400, volumes={FDB: store, volume.RUNS_MOUNT: runs})
def build_job(name: str, run: str) -> dict:
    from saplex.eval.fdb import adapters, build, texts

    smoke, here = name == "smoke", folder(name)
    (here / "audio").mkdir(parents=True, exist_ok=True)
    kept = folder("texts") / run / "kept.json"
    if not kept.exists():  # the pools, once: the comparison with our training texts takes minutes
        found = json.loads((folder("texts") / run / "texts.json").read_text(encoding="utf-8"))
        pools, dropped = texts.kept(found, texts.against("/configs/sets", volume.RUNS_MOUNT))
        kept.write_text(json.dumps({"pools": pools, "dropped": dropped}, ensure_ascii=False), encoding="utf-8")
        store.commit()
    pools = json.loads(kept.read_text(encoding="utf-8"))["pools"]
    taken = {text for path in Path(FDB).glob("*/built.jsonl") for row in read_lines(path) for text in row["texts"]}
    queues = {kind: [one for one in pool if one["text"] not in taken] for kind, pool in pools.items()}
    voice, ears = Voice(), Ears()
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
            item = build.fill(seeded, [one["text"] for one in chosen], chosen[-1].get("answers", ()))
            audio, made = build.build(item, tts, ears.hear.remote, ears.vad.remote, ears.align.remote)
            made["reference"] = notes[slot["voice"]]["sha256"]  # every utterance of an item from one clip
            with lock:
                append(here / "built.jsonl", made)
                if audio is not None:
                    adapters.write_wav(here / "audio" / f"{slot['id']}.wav", audio)
                    append(here / "items.jsonl", made)
                store.commit()
            if audio is not None:
                return made["id"]

    slots = [
        slot for scenario in CONFIG["scenarios"] for slot in build.slots(scenario, smoke) if slot["id"] not in done
    ]
    with ThreadPoolExecutor(THREADS) as pool:
        missing = [slot["id"] for slot, made in zip(slots, pool.map(make, slots), strict=True) if made is None]
    built, items = read_lines(here / "built.jsonl"), sorted(read_lines(here / "items.jsonl"), key=lambda row: row["id"])
    (here / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    result = {
        "items": dict(Counter(item["scenario"] for item in items)),
        "missing": missing,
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


def frames(system, engine, name, part, parts) -> list[str]:
    """`engine`, open, over the items `part` of `parts` of the set `name`, frame by frame with the run's seed."""
    from saplex.eval.fdb import adapters

    out = folder("outputs") / system / name

    def run(item):
        return adapters.drive(engine, item["audio"], SEED)

    return adapters.run_items(run, items_of(name)[part::parts], folder(name) / "audio", out, store.commit)


@app.function(image=moshi, **L4, max_containers=3, volumes={volume.MOUNT: models, FDB: store})
def moshi_job(system: str, name: str, part: int = 0, parts: int = 1) -> dict:
    from saplex.eval.fdb import protocol
    from saplex.serve.engines.llm_jp_moshi import LlmJpMoshiEngine

    protocol.ready()
    verify(MOSHI[system])
    engine = LlmJpMoshiEngine(volume.snapshot(MOSHI[system]))
    engine.open()
    ran = frames(system, engine, name, part, parts)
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


@app.function(image=haru, **L4, max_containers=3, volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs, FDB: store})
def haru_job(name: str, part: int = 0, parts: int = 1) -> dict:
    from haru import DuplexConfig, DuplexSession, HaruModel
    from haru.prompt import card_templates, render_card

    from saplex.eval.fdb import adapters, protocol

    protocol.ready()
    verify(HARU)
    model = HaruModel.from_pretrained(str(volume.snapshot(HARU)))
    if model.config.sample_rate != adapters.RATE:
        raise ValueError(f"Haru speaks at {model.config.sample_rate} Hz, not at {adapters.RATE}")
    card = render_card({"persona": CONFIG["persona"]}, card_templates()["templates"]["ja"])
    reference = agent_voice()

    def session(seed):
        return DuplexSession(model, system_prompt=card, reference=reference, config=DuplexConfig(seed=seed))

    ran = frames("haru-4b", adapters.Session(session, model.config.frame_samples), name, part, parts)
    found = {"ran": len(ran), "card": card, "reference_s": len(reference) / adapters.RATE}
    return found | {"versions": versions("haru-speech", "torch", "transformers")}


@app.function(
    image=live,
    cpu=1,
    memory=2048,
    retries=2,  # a session that fails is not kept (`adapters.converse`), so its item is run again
    timeout=900,
    max_containers=10,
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

    async def talk(audio):
        # The key is read here alone and goes nowhere but into this header: never printed, logged or returned.
        headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
        async with websockets.connect(LIVE_URL, additional_headers=headers, max_size=None) as ws:
            return await adapters.converse(ws, audio, session)

    def system(item):
        try:
            output, found = asyncio.run(talk(item["audio"]))
        except Exception as error:  # its type alone: the message of a failed handshake may hold the request
            raise RuntimeError(f"{item['id']}: the session failed: {type(error).__name__}") from None
        return output | {"extra": found}

    item = next(one for one in items_of(name) if one["id"] == ident)
    out = folder("outputs") / "gpt-live-1" / name
    return {"ran": len(adapters.run_items(system, [item], folder(name) / "audio", out, store.commit))}


@app.function(
    image=ours, **machine, retries=0, timeout=3600, volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs, FDB: store}
)
def ours_job(system: str, name: str, pack: str, head: str) -> dict:
    if name != "smoke" and not OURS_ON_SET:
        raise PermissionError("our systems run on the set only once task M7-D5 is merged")
    stop = threading.Event()

    def keep():  # an output is written whole under its own name, so a commit between two loses nothing
        while not stop.wait(60):
            store.commit()

    threading.Thread(target=keep, daemon=True).start()
    out = folder("outputs") / system / name
    try:
        paper.fdb(folder(name) / "items.json", folder(name) / "audio", out, time.time() + 3300, head, pack, PERSONA)
    finally:
        stop.set()
        store.commit()
    return {"system": system, "pack": pack, "head": head, "outputs": len(list(out.glob("*.npz")))}


@app.function(image=cpu, cpu=2, memory=8192, retries=0, timeout=900, volumes={FDB: store})
def complete_job(system: str, name: str) -> dict:
    from saplex.eval.fdb import adapters, protocol

    out = folder("outputs") / system / name
    files = [path for path in sorted(out.glob("*.npz")) if not path.name.endswith(".part.npz")]
    outputs = {path.name.removesuffix(".npz"): adapters.load(path) for path in files}
    items = items_of(name)
    found = {"items": len(items), "outputs": len(outputs), "problems": protocol.complete(items, outputs)}
    if system == "gpt-live-1":  # that every session closed with its usage, the usage and the round trips
        noted = [adapters.noted(path) for path in files]
        found["closed"] = sum(one["usage"] is not None for one in noted)
        found["usage"] = [one["usage"] for one in noted]
        found["rtt_ms"] = sorted(rtt for one in noted for rtt in one["rtt_ms"])
    return found


@app.local_entrypoint()
def fetch():
    found = fetch_job.remote()
    lock = json.loads(LOCK.read_text(encoding="utf-8")) | volume.lock(found)
    LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    for one in found:
        print(one["repo"], one["revision"], len(one["files"]), "files", one["license"])


@app.local_entrypoint()
def texts():
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id}")
    print(json.dumps(texts_job.remote(run_id), indent=1))


@app.local_entrypoint()
def build(name: str, texts: str):
    if name not in ("smoke", "set"):
        raise ValueError("--name is smoke or set")
    print(json.dumps(build_job.remote(name, texts), ensure_ascii=False, indent=1))


@app.local_entrypoint()
def smoke(system: str, pack: str = "", head: str = ""):
    if system not in CONFIG["systems"]:
        raise ValueError(f"--system is one of {CONFIG['systems']}")
    if system == "ours-mouth" and (not pack or head) or system == "ours-mouth-head" and not head:
        raise ValueError("ours-mouth takes --pack alone, ours-mouth-head --head (and --pack if not the served one)")
    if system in MOSHI:
        print(moshi_job.remote(system, "smoke"))
    elif system == "haru-4b":
        print(json.dumps(haru_job.remote("smoke"), ensure_ascii=False, indent=1))
    elif system == "gpt-live-1":
        ids = [item["id"] for item in json.loads(b"".join(store.read_file("smoke/items.json")))]
        print(sum(one["ran"] for one in live_job.map(["smoke"] * len(ids), ids)), "sessions")
    else:
        print(ours_job.remote(system, "smoke", pack, head))


@app.local_entrypoint()
def complete(system: str, name: str = "smoke"):
    print(json.dumps(complete_job.remote(system, name), ensure_ascii=False, indent=1))
