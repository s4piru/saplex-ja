"""Window audio of read speech for stage 1a (docs/spec/03-data-pipeline.md, "Window audio of read speech").

The windows of ReazonSpeech and of Common Voice in the folder format of the J-CHAT windows, with the audio that the
ear hears and without Mimi codes: below ROOT/<corpus>/ a `held.json` (the clips the corpus keeps for evaluation)
and a folder for each part with `audio.flac` (mono, RATE, the windows one after the other, each whole frames),
`train.npz` (`ends`: the frame behind each window), `train.json` (the sentence of each) and, written last,
`meta.json` (the clip names of each window and the counts). Audio of real people stays on the private volume.
"""

import json
from pathlib import Path

import numpy as np

from saplex.cloud import commonvoice, jchat, reazon
from saplex.cloud.user_side import order
from saplex.datagen import heldout

ROOT = "/data/read-windows"  # on the private data volume `saplex-data`
RATE, FRAME = jchat.RATE, jchat.FRAME


def singles(texts, seed) -> list[list[tuple[str, str]]]:
    """A window for every clip of `texts` (its sentence by its name), in the order of sha256(seed:name)."""
    return [[(name, texts[name])] for name in sorted(texts, key=lambda name: order(seed, name))]


def held(root, names):
    """Write the clip names `names` that the corpus below `root` keeps for evaluation to `root/held.json`."""
    Path(root).mkdir(parents=True, exist_ok=True)
    Path(root, "held.json").write_text(json.dumps(sorted(names)), encoding="utf-8")


def part(folder, windows, wave, sink) -> dict:
    """Write the part `folder` (below the root of its corpus, which has `held.json`), unless a start before this
    one finished it, and return its counts. `windows` are the clips of each window, `(name, sentence)`; `wave(name)`
    gives the samples of a clip at RATE, empty for one that is left out, and then its window is left out; `sink`
    opens the audio file. A window is its clips one after the other, padded with zeros to whole frames."""
    folder = Path(folder)
    if (folder / "meta.json").exists():
        return json.loads((folder / "meta.json").read_text(encoding="utf-8"))["stats"]
    heldout.check_clips(folder.parent, [name for window in windows for name, _ in window])
    folder.mkdir(parents=True, exist_ok=True)
    frames, sentences, clips = [], [], []
    with sink(folder / "audio.flac") as audio:
        for window in windows:
            waves = [wave(name) for name, _ in window]
            if not all(len(one) for one in waves):
                continue
            joined = np.concatenate(waves)
            audio.write(np.pad(joined, (0, -len(joined) % FRAME)))
            frames.append(-(-len(joined) // FRAME))
            sentences.append("".join(sentence for _, sentence in window))
            clips.append([name for name, _ in window])
    np.savez(folder / "train.npz", ends=np.cumsum(frames, dtype=np.int64))
    (folder / "train.json").write_text(json.dumps(sentences, ensure_ascii=False), encoding="utf-8")
    stats = {"windows": len(clips), "left out": len(windows) - len(clips), "hours": sum(frames) * FRAME / RATE / 3600}
    meta = {"clips": clips, "stats": stats}
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return stats


def reazonspeech(root, number, lines, shard, decode, sink, seed) -> dict:
    """The part `archive-<number>` of ReazonSpeech below `root`/reazonspeech: a window for every clip of the archive
    `number` of the corpus that decodes, of at most CLIP_MS. `lines` are those of the table (`reazon.TABLE`);
    `shard()` downloads the archive and gives its path, which a finished part does not call; `decode(blob)` gives
    the samples of a clip at RATE. `held.json` names the clips of the archives `reazon.HELD`."""
    root = Path(root, "reazonspeech")
    held(root, [name for one in reazon.HELD for name in reazon.sentences(lines, one, 1)])
    folder = root / f"archive-{number:03x}"
    if (folder / "meta.json").exists():
        return json.loads((folder / "meta.json").read_text(encoding="utf-8"))["stats"]
    texts = reazon.sentences(lines, number, 1)
    blobs = dict(reazon.clips(shard(), texts))
    longest = commonvoice.CLIP_MS * RATE // 1000

    def wave(name):
        heard = decode(blobs.pop(name, b""))
        return heard if len(heard) <= longest else heard[:0]

    return part(folder, singles(texts, seed), wave, sink)


def common_voice(root, tables, members, decode, sink, seed, count, most, size) -> dict:
    """The parts `part-NNN` of `size` windows each below `root`/common-voice: `count` windows of 1 to `most` clips
    (`commonvoice.windows`, drawn with `seed`) of the tables `tables` (`validated.tsv`, `dev.tsv`, `test.tsv`,
    `clip_durations.tsv`, as `commonvoice.rows` reads them); `members(names)` gives the files of the clips `names`.
    `held.json` names every clip of the dev and test sets and of their speakers (`commonvoice.held_clips`)."""
    root, kept = Path(root, "common-voice"), tables["test.tsv"] + tables["dev.tsv"]
    held(root, commonvoice.held_clips(tables["validated.tsv"], kept))
    durations = {row["clip"]: int(row["duration[ms]"]) for row in tables["clip_durations.tsv"]}
    chosen = commonvoice.windows(tables["validated.tsv"], kept, durations, count, most, seed)
    blobs = members({clip["path"] for window in chosen for clip in window})
    stats = {}
    for at in range(0, len(chosen), size):
        windows = [[(clip["path"], clip["sentence"]) for clip in window] for window in chosen[at : at + size]]
        name = f"part-{at // size:03d}"
        stats[name] = part(root / name, windows, lambda clip: decode(blobs.get(clip, b"")), sink)
    return stats
