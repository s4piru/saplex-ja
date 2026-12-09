"""The streaming ear as cloud jobs (docs/spec/04-thinker-training.md, "Streaming ear"): what the jobs of
scripts/streaming_ear.py run.

`train` teaches the student (`saplex.model.ear`, `saplex.train.ear_train`) on windows of the J-CHAT training parts
and of read speech on the private data volume, with the offline encoder as the teacher on the same mel frames
(`ear.causal`). `ears`, `through` and `alone` put an ear in the place of the frozen thinker's own, for the runners
of the native mode (`saplex.eval.native`); `gap` and `table` pair an ear with another one or with an arm of the
Mimi ear, clip by clip.

Torch, transformers, safetensors and soundfile are imported inside the functions that run in a container, and so
is what the engine's Python does not need for `tower`.
"""

import contextlib
import copy
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from saplex.cloud import japanese, jchat, volume
from saplex.datagen import heldout

PREFIX = "audio_tower."  # in the name of a weight of the thinker's audio encoder in the checkpoint
SIZE = 4  # clips of one update, as in D2
AHEAD = 8  # updates whose clips are read ahead
WATCHED = 32  # windows of the training set, and of the held-out parts of `dev`, measured at every checkpoint
MARGIN = 0.8  # of the memory of the GPU that the worst batch may need
CLOSE = 0.05  # of the mean size of a value, what the student's layers may differ by from the library's on a chunk


def tower():
    """The thinker's audio encoder alone, frozen, with its weights from the snapshot on the model volume: the
    thinker itself is not loaded."""
    from safetensors import safe_open
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

    root = japanese.snapshot()
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))["thinker_config"]["audio_config"]
    encoder = Qwen3OmniMoeAudioEncoder(Qwen3OmniMoeAudioEncoderConfig.from_dict(config))
    names = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    state = {}
    for file in sorted({file for name, file in names.items() if PREFIX in name}):
        with safe_open(root / file, "pt") as shard:
            state |= {name.split(PREFIX)[1]: shard.get_tensor(name) for name in shard.keys() if PREFIX in name}
    encoder.load_state_dict(state)
    return encoder.requires_grad_(False).eval()


def drawn(found, hours, seed) -> list[tuple[str, int, int]]:
    """`hours` hours of the windows `found`, drawn with `seed`: windows in a random order until the hours are
    reached (all of them if they are fewer)."""
    kept, left = [], hours * 3600 * jchat.RATE
    for at in np.random.default_rng(seed).permutation(len(found)):
        if left <= 0:
            break
        kept.append(found[at])
        left -= found[at][2] - found[at][1]
    return kept


def conversation(names) -> list[tuple[str, int, int]]:
    """Every window of the J-CHAT training parts `names`, as its audio file, its first sample and the one behind
    its last. A part or a show that is held out raises (`saplex.cloud.jchat.parts`, `configs/eval/heldout.json`)."""
    found = []
    for folder in jchat.parts(jchat.ROOT, names):
        found += [(str(folder / "audio.flac"), *one) for one in jchat.stored(folder)]
    return found


def read(root) -> list[tuple[str, int, int]]:
    """Every window of the finished parts of read speech below `root` (`saplex.cloud.read_windows`), as
    `conversation` gives them. A clip that the corpus holds out raises (`heldout.check_clips`)."""
    heldout.check_clips(root)
    folders = [meta.parent for meta in sorted(Path(root).glob("*/meta.json"))]
    return [(str(folder / "audio.flac"), *one) for folder in folders for one in jchat.stored(folder)]


def windows(sources, hours, seed) -> list[tuple[str, int, int]]:
    """The windows that a run trains on: of each source `(share, windows)` its share of the hours drawn with
    `seed` (`drawn`), of `hours` in all or fewer: as many as the source with the fewest hours for its share has."""
    have = [sum(last - first for _, first, last in found) / jchat.RATE / 3600 for _, found in sources]
    hours = min(hours, *(one / share for (share, _), one in zip(sources, have, strict=True)))
    return [window for share, found in sources for window in drawn(found, share * hours, seed)]


def watched(root=jchat.ROOT) -> list[tuple[str, int, int]]:
    """WATCHED windows spread evenly over the held-out J-CHAT parts of the split `dev`: never trained on, read at
    every checkpoint."""
    found = []
    for file in sorted(Path(root, "heldout", "dev").glob("*/train.npz")):
        found += [(str(file.parent / "audio.flac"), *one) for one in jchat.stored(file.parent)]
    return [found[int(at)] for at in np.linspace(0, len(found) - 1, WATCHED)]


def clip(window):
    """The audio of a window of `windows`: mono, 16 kHz."""
    import soundfile

    file, first, last = window
    return soundfile.read(file, start=first, stop=last, dtype="float32")[0]


def mels(extractor, waves, device):
    """The mel frames [B, bins, frames] of the clips `waves` as the student hears them (`ear.stream`; `extractor`
    is `ear.causal` of Whisper's), and the mel frames of each clip."""
    from saplex.model import ear

    found = extractor(
        [ear.stream(wave) for wave in waves],
        sampling_rate=16000,
        padding=True,
        truncation=False,
        return_attention_mask=True,
        return_tensors="pt",
        device=device,
    )
    return found["input_features"].to(device), found["attention_mask"].sum(-1).tolist()


def train(out, commit, deadline, found, steps, seed, every, keep, start=None) -> dict:
    """Train the student for `steps` updates of SIZE windows of `found` (`windows`) in the folder `out`, from a new
    student or from the trained parameters of the file `start` (`ear_train.run`: a checkpoint every `every` updates,
    which the next call with the same arguments goes on from). Before the first update the SIZE longest windows go
    through teacher and student with the backward pass: a run whose worst batch needs more than MARGIN of the GPU's
    memory ends there. At every checkpoint `out`/dev.jsonl gets the distance on WATCHED training windows and on
    those of `watched`, and the peak of the GPU's memory; every `keep` updates the trained parameters are kept as
    `model-<step>.pt`."""
    import torch
    from transformers import WhisperFeatureExtractor

    from saplex.model import ear
    from saplex.train import ear_train, thinker_train

    began, out = time.time(), Path(out)
    japanese.verify("/root/locks/models.json", weights=False)
    extractor = ear.causal(
        WhisperFeatureExtractor.from_pretrained(japanese.REPO, revision=volume.MODELS[japanese.REPO])
    )
    teacher, encoder = tower().to("cuda", torch.bfloat16), tower().to("cuda")
    device = encoder.conv_out.weight.device
    torch.manual_seed(seed)  # the LoRA of a new student
    named = ear_train.load(encoder, start) if start else ear_train.student(encoder)
    encoder.train()
    manifest = hashlib.sha256(json.dumps(found).encode()).hexdigest()
    longest = sorted(range(len(found)), key=lambda at: found[at][1] - found[at][2])[:SIZE]
    pool, waiting = ThreadPoolExecutor(2 * SIZE), {}

    def batch(step):
        for later in range(step, step + AHEAD):
            if later not in waiting:
                picked = longest if later == 0 else thinker_train.picks(len(found), SIZE, seed, later)
                waiting[later] = [pool.submit(clip, found[at]) for at in picked]
        return step, *mels(extractor, [one.result() for one in waiting.pop(step)], device)

    ear_train.compare(encoder, teacher, *batch(0)[1:]).backward()
    encoder.zero_grad(set_to_none=True)
    worst = torch.cuda.max_memory_allocated() + 2 * sum(4 * p.numel() for p in named.values())  # with AdamW's
    total = torch.cuda.mem_get_info()[1]
    if worst > MARGIN * total:
        raise RuntimeError(f"the longest batch needs {worst / 2**30:.1f} GiB of {total / 2**30:.1f}")
    seen = [found[at] for at in thinker_train.order(len(found), seed, 0, 1)[:WATCHED]]
    groups = [
        [mels(extractor, [clip(one) for one in rows[at : at + SIZE]], device) for at in range(0, WATCHED, SIZE)]
        for rows in (seen, watched())
    ]

    def hook(step):
        row = {"step": step, "train": ear_train.measure(encoder, teacher, groups[0])}
        row |= {"dev": ear_train.measure(encoder, teacher, groups[1]), "peak": torch.cuda.max_memory_allocated()}
        with (out / "dev.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(row) + "\n")
        if step % keep == 0:
            ear_train.save(encoder, out / f"model-{step:06d}.pt")
        commit()

    reached = ear_train.run(out, encoder, teacher, batch, steps, seed, manifest, deadline, every, hook)
    skipped = out / "skipped.txt"
    result = {
        "reached": reached,
        "windows": len(found),
        "hours": sum(last - first for _, first, last in found) / jchat.RATE / 3600,
        "parts": len({file for file, _, _ in found}),
        "manifest": manifest,
        "worst": worst,
        "peak": torch.cuda.max_memory_allocated(),
        "memory": total,
        "skipped": len(set(skipped.read_text().split())) if skipped.exists() else 0,
        "seconds": time.time() - began,
    }
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
    commit()
    return result


def same(thinker) -> float:
    """What the student's reading of the thinker's encoder differs by, in the mean and as a share of the mean
    size of a value, from the library's own forward pass on one chunk of 104 mel frames that is one block (the
    same frames at every call; in bf16 single values differ by more). RuntimeError above CLOSE: the layers would
    not be read as the library reads them."""
    import torch

    from saplex.model import ear

    tower, device = thinker.audio_tower, thinker.device
    mel = torch.randn(1, tower.num_mel_bins, ear.MEL * ear.PER, generator=torch.Generator().manual_seed(0))
    mel = mel.to(device, thinker.dtype)
    with torch.no_grad():
        theirs = tower(
            padded_feature=mel,
            chunk_lengths=torch.tensor([ear.MEL * ear.PER], device=device),
            valid_indices=torch.arange(ear.PER, device=device),
            cu_seqlens=torch.tensor([0, ear.PER], device=device, dtype=torch.int32),
        ).last_hidden_state.float()
        ours = ear.hear(tower, mel, ear.PER)[0].float()
    apart = ((ours - theirs).abs().mean() / theirs.abs().mean()).item()
    if apart > CLOSE:
        raise RuntimeError(f"the student's layers differ from the library's by {apart:.3f} of the mean value")
    return apart


def ears(thinker, model=None) -> dict:
    """The ears that are measured, by name: what stands in the place of the thinker's encoder. `offline` is the
    encoder itself (None), `before` the student with the teacher's weights, and with the file `model` of trained
    parameters `after` is the trained student."""
    from saplex.model import ear
    from saplex.train import ear_train

    found = {"offline": None, "before": ear.Tower(copy.deepcopy(thinker.audio_tower))}
    if model:
        trained = copy.deepcopy(thinker.audio_tower)
        ear_train.load(trained, model)
        found["after"] = ear.Tower(trained.eval())
    return found


@contextlib.contextmanager
def through(thinker, tower, extractor):
    """Inside the block the thinker hears through `tower` (None: its own encoder). The block gets what a clip
    (mono, 16 kHz) is made before it is heard, and what makes its mel frames: for a student `ear.stream` and the
    mel of a stream (`ear.causal`: no later sample in a mel frame), for its own encoder the clip and `extractor`."""
    from saplex.model import ear

    own = thinker.audio_tower
    if tower is not None:
        thinker.audio_tower = tower
    try:
        if tower is None:
            yield (lambda wave: wave), extractor
        else:
            yield (lambda wave: ear.stream(wave, tower.k)), ear.causal(extractor)
    finally:
        thinker.audio_tower = own


def alone(thinker, tok, extractor, tokens, folder, persona, size, count, prepare, deadline) -> dict:
    """The first `count` items (0: all) of the stored set `folder` (kind `cer` or `facts`, not sealed) through the
    ear that is in place, with the runners of the native mode: its numbers and one row per item."""
    from saplex.eval import native

    index = native.read(folder, 0)

    def reply(talks):
        volume.check_deadline(deadline)
        return native.write(thinker, tok, extractor, tokens, persona, talks)

    def hear(clips):
        volume.check_deadline(deadline)
        return [japanese.text(tokens, ids) for ids in japanese.transcribe(thinker, tok, extractor, clips)]

    return native.held(folder, index["kind"], index["items"][: count or None], reply, hear, size, prepare)


def gap(index, rows, other, clips=None) -> dict:
    """The character error rate of the ear with the rows `rows` (as `native.heard` gives them) on a stored set less
    that of another measure of the same clips, with its 95% interval (`paired.cer_shift`, the other first; the
    clips of one `dialogue` of the index are drawn together), and as `capped` the same with the errors of a clip
    counted up to the length of its reference (`cap`): a gap that is in `diff` alone comes from text written
    beyond the references, not from what was heard of them. The reference of a clip is its text in the index; what
    was heard of a clip that is `unscored` in the index, no item any more, is left out.
    `other` is the rows of another ear, or with `clips` the (reference, transcript) of every clip of an arm of the
    Mimi ear and the names of its clips (`rows` and `ids` of the set in a measure file of `scripts/measure_ear.py`).
    ValueError unless rows are those of the items of the set index `index` in their order, and `clips` their
    clips."""
    from saplex.eval import paired

    items, left = index["items"], set(index.get("unscored", ()))

    def heard(names, texts, wrong):
        found = [(name, text) for name, text in zip(names, texts, strict=True) if name not in left]
        if [name for name, _ in found] != [item["id"] for item in items]:
            raise ValueError(wrong)
        return [(item["clips"][0]["text"], text) for item, (_, text) in zip(items, found, strict=True)]

    def checked(rows):
        wrong = "the rows are not those of the items of the set in their order"
        return heard([row["id"] for row in rows], [row["heard"] for row in rows], wrong)

    if clips is None:
        first = checked(other)
    else:  # a clip of a set of the kind cer is named by its item and the number 0
        wrong = "the arm is not measured on the clips of the set in their order"
        first = heard([name.removesuffix("-0") for name in clips], [text for _, text in other], wrong)
    second, talks = checked(rows), [item.get("dialogue", item["id"]) for item in items]
    return paired.cer_shift(first, second, talks) | {"capped": paired.cer_shift(first, second, talks, cap=True)}


def table(out, sets, arm=None) -> dict:
    """For each stored set of `sets` (its index by name) that the measure run in the folder `out` kept: `gap` of
    every student less the offline encoder and, with the content `arm` of a measure file of an arm of the Mimi ear
    (`scripts/measure_ear.py`), less the arm."""
    found = {}
    for name, index in sets.items():
        files = sorted(Path(out).glob(f"*/{name}.json"))
        rows = {file.parent.name: json.loads(file.read_text(encoding="utf-8"))["rows"] for file in files}
        for one in (one for one in rows if one != "offline"):
            found[f"{name}: {one} less offline"] = gap(index, rows[one], rows["offline"])
            if arm:
                found[f"{name}: {one} less the arm"] = gap(index, rows[one], arm["rows"][name], arm["ids"][name])
    return found


def shift(root, sets, rows, against) -> dict:
    """For each stored set of `sets` (its index by name): `gap` of the rows kept in the folder `rows` below `root`
    (as `M7-B11/<run id>/hear/model-000750/clip`) less those kept in the folder `against`, or less the arm of the
    Mimi ear whose measure file `against` is. No ear hears anything: the kept transcripts are scored again."""

    def kept(folder, name):
        return json.loads(Path(root, folder, f"{name}.json").read_text(encoding="utf-8"))["rows"]

    if not against.endswith(".json"):
        return {name: gap(index, kept(rows, name), kept(against, name)) for name, index in sets.items()}
    arm = json.loads(Path(root, against).read_text(encoding="utf-8"))
    return {name: gap(index, kept(rows, name), arm["rows"][name], arm["ids"][name]) for name, index in sets.items()}
