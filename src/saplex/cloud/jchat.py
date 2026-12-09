"""J-CHAT, dialogues of podcasts and of YouTube, as real speech for the ear (docs/spec/03-data-pipeline.md,
"J-CHAT windows").

CC BY-NC 4.0, to be used solely for the purpose of Article 30-4 of the Japanese Copyright Act; the owner approved
the use on 2026-12-08. The repository `sarulab-speech/J-CHAT` on Hugging Face holds lists only, behind a gate that
the owner's account has passed. `transcribed_jchat/<subset>_train.json` holds the fields of a Shar of lhotse: the
addresses, on the authors' own storage (s3ds.mdx.jp, read without a token), of `cuts.<n>.jsonl.gz` (a line of
JSON for every dialogue: its words with their times, as the recognizer reazonspeech-nemo-v2 wrote them, and the
turns of a diarizer) and of `recording.<n>.tar` (a mono FLAC of 22.05 kHz for every dialogue, named by its id).
A job streams the archives it needs and keeps, on the private data volume, the windows it cuts from them: their
Mimi codes, their words and their audio at 16 kHz. The speaker labels are never read.
"""

import gzip
import hashlib
import json
import tarfile
from collections import Counter
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import numpy as np

from saplex.cloud import reazon

REVISION = "c1976b48a28a4b3e76f7de6df4fdbffb2e5f13ea"  # of 2025-02-09, read from the Hugging Face API on 2026-12-08
BASE = f"https://huggingface.co/datasets/sarulab-speech/J-CHAT/resolve/{REVISION}/"
SUBSETS = ("podcast", "youtube")
SPLITS = ("dev", "sealed")  # of the shows that are held out for evaluation
ROOT = "/data/jchat"  # on the private data volume: `windows/<part>/` for training, `heldout/<split>/<part>/`
RATE = 16000  # Hz, of the audio that is kept and that the filters hear
FRAME = 1280  # samples of one frame of the codec, 80 ms: a window is whole frames
STEP = 320  # samples of the 20 ms whose level decides what a pause is
SHORT, LONG = 5.0, 30.0  # seconds of the shortest and of the longest window
PAUSE, EDGE = 0.2, 0.1  # seconds of the shortest pause a window is cut at, and of it that stay at each end
SIZE, HOP = 1024, 256  # samples of the spectra of the filters: 64 ms, 16 ms apart
LAG = 12  # spectra between two moments that music holds and speech does not: 0.19 s
PITCH = range(40, 229)  # samples of a period of a voice: 400 Hz down to 70 Hz
CLEAR = 0.5  # of the level of a moment, what its strongest period has to hold to count as one voice
# What a window is dropped for, in this order: the measure of `measures`, and the value it has to reach.
FILTERS = (("noise", "range", 13.0), ("music", "change", 0.18), ("voices", "voiced", 0.3))


def listing(subset) -> str:
    """The file of the repository that lists the archives of the training split of `subset`."""
    return f"transcribed_jchat/{subset}_train.json"


def shards(fields) -> list[tuple[str, str]]:
    """The addresses of the dialogues and of the audio of every archive that the listing `fields` names."""
    return [
        (urljoin(BASE, cuts), urljoin(BASE, audio))
        for cuts, audio in zip(*map(fields.get, ("cuts", "recording")), strict=True)
    ]


def fetch(url, dest, token):
    """Download `url` to the path `dest`; the token goes to Hugging Face only."""
    reazon.download(url, dest, token if urlsplit(url).netloc == "huggingface.co" else None)


def dialogues(cuts, archive):
    """The manifest and the audio file of every dialogue of one archive: the lines of `cuts` and the files of
    `archive` (a file object) in one pass, in their common order. A dialogue without audio is left out."""
    with gzip.open(cuts, "rt", encoding="utf-8") as lines, tarfile.open(fileobj=archive, mode="r|") as tar:
        for member in tar:  # a stream: nothing is unpacked, no member name becomes a path
            name, _, kind = member.name.removeprefix("./").rpartition(".")
            if member.isfile() and kind not in ("json", "nometa"):  # those describe the file before them
                cut = json.loads(next(lines))
                if cut["id"] != name:
                    raise ValueError(f"the archive has {name} where its list has {cut['id']}")
                if kind != "nodata":
                    yield cut, tar.extractfile(member).read()
            tar.members.clear()  # Python up to 3.12 keeps a record of every member, also in a stream


def show(cut) -> str:
    """What the hold-out groups by for the dialogue `cut`. The corpus names no show, channel or episode (the ids
    are hashes, the same id is in both subsets); the only source it names is the shard of the original corpus
    that the dialogue came from (`custom.shard_origin`, an address that holds a subset and a number): about 3,000
    dialogues of many shows, so a show is never in two splits unless it spans two shards."""
    return cut["custom"]["shard_origin"]


def words(cut) -> list[tuple[float, float, str]]:
    """The start, the end and the text of every word that the recognizer found in the dialogue `cut`."""
    return [(one["start"], one["start"] + one["duration"], one["text"]) for one in cut["supervisions"] if "text" in one]


def sentence(heard, start, stop) -> str:
    """The words of `heard` (see `words`) that lie in the window from `start` to `stop` seconds, by their middle."""
    return "".join(text for first, last, text in heard if start <= (first + last) / 2 < stop)


def held(show) -> str | None:
    """The evaluation split that keeps the show `show` out of training: "dev" for one show in a hundred,
    "sealed" for another one, by a hash of its id; None for a show to train on."""
    return {0: "dev", 1: "sealed"}.get(int.from_bytes(hashlib.sha256(show.encode()).digest()[:8], "big") % 100)


def windows(wave) -> list[tuple[int, int]]:
    """The first sample and the end of the windows of the dialogue `wave` (at RATE), each SHORT to LONG seconds in
    whole frames. A pause is PAUSE or more of 20 ms steps that are 30 dB below the loud steps of the dialogue, or
    within 6 dB of its quiet ones. While more than a window is left, it is cut at the widest pause that leaves
    a window (the later of two); a stretch with no such pause is passed over up to its next pause. EDGE of the
    pause stays at each end of a window; the rest of the pause is in no window."""
    steps = wave[: len(wave) // STEP * STEP].reshape(-1, STEP)
    if not len(steps):
        return []
    level = 10 * np.log10(np.mean(steps.astype(np.float64) ** 2, axis=1) + 1e-10)
    quiet, loud = np.percentile(level, [5, 95])
    sound = np.concatenate([[True], level > max(quiet + 6, loud - 30), [True]])
    turns = np.flatnonzero(sound[1:] != sound[:-1])  # the steps at which a silence starts, and at which it ends
    lo, hi, least, edge = (round(seconds * RATE / STEP) for seconds in (SHORT, LONG, PAUSE, EDGE))
    pauses = [(int(a), int(b)) for a, b in zip(turns[0::2], turns[1::2], strict=True) if b - a >= least]
    at = pauses[0][1] if pauses and pauses[0][0] == 0 else 0
    end = pauses[-1][0] if pauses and pauses[-1][1] == len(steps) else len(steps)
    found = []
    while end - at + 2 * edge > hi:
        reach = [(b - a, a, b) for a, b in pauses if lo <= a - at + 2 * edge <= hi]
        if reach:
            found.append((at, max(reach)[1]))
        at = max(reach)[2] if reach else min((b for a, b in pauses if a > at), default=end)
    found.append((at, end))
    cut = []
    for first, last in found:
        start, stop = max(0, first - edge) * STEP, min(len(steps), last + edge) * STEP
        stop = start + (stop - start) // FRAME * FRAME
        if SHORT * RATE <= stop - start <= LONG * RATE:
            cut.append((start, stop))
    return cut


def measures(wave) -> dict[str, float]:
    """What the filters hear in the window `wave` (at RATE), from its spectra of 64 ms: `range`, the dB between
    its loud and its quiet moments (speech has pauses and closures, heavy noise fills them); `change`, how
    much the shape of the spectrum differs between two loud moments 0.19 s apart, from 0 (the same, as held
    notes of music are) to 1 and beyond; `voiced`, the share of its loud moments in which one period of a voice
    stands out (two voices at once, or noise, leave none)."""
    pieces = np.lib.stride_tricks.sliding_window_view(wave, SIZE)[::HOP] * np.hanning(SIZE)
    power = np.abs(np.fft.rfft(pieces, axis=1)) ** 2
    level = 10 * np.log10(power.sum(axis=1) + 1e-10)
    quiet, top = np.percentile(level, [5, 95])
    loud = level > top - 20
    shape = np.log(power + 1e-10 * power.sum(axis=1, keepdims=True) + 1e-20)
    shape -= shape.mean(axis=1, keepdims=True)
    shape /= np.linalg.norm(shape, axis=1, keepdims=True) + 1e-10
    both = loud[:-LAG] & loud[LAG:]
    alike = np.sum(shape[:-LAG][both] * shape[LAG:][both], axis=1)
    taper = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(SIZE))) ** 2)  # what the Hann window does to a period
    period = np.fft.irfft(power[loud], axis=1)
    clear = (period[:, PITCH] / taper[PITCH]).max(axis=1) * taper[0] / (period[:, 0] + 1e-20)
    return {
        "range": float(top - quiet),
        "change": float(1 - alike.mean()) if both.any() else 1.0,
        "voiced": float(np.mean(clear > CLEAR)),
    }


def dropped(wave) -> str | None:
    """The filter that drops the window `wave` (the first of FILTERS whose measure is too low), or None."""
    heard = measures(wave)
    return next((name for name, measure, least in FILTERS if heard[measure] < least), None)


def store(folder, split, codes, shows, cuts, starts, sentences, stats=None):
    """Write the windows of one part to `folder` in the format of the windows of stage 1a: `train.npz` (`codes`
    [T, 8] of all windows and `ends`, the frame behind each), `train.json` (the sentence of each: the words of the
    recognizer of the corpus, so a label of a recognizer and not a reference) and, last, `meta.json` (the show, the
    dialogue and the first second in it of each window, and `stats`). `split` is None for training windows, or the
    evaluation split of the part: a show that belongs elsewhere raises."""
    if wrong := sorted({name for name in shows if held(name) != split}):
        raise ValueError(f"{len(wrong)} shows of the split {split or 'train'} belong to another split")
    folder = Path(folder)
    lengths = [len(one) for one in codes]
    np.savez(folder / "train.npz", codes=np.concatenate([np.zeros((0, 8), np.int16), *codes]), ends=np.cumsum(lengths))
    (folder / "train.json").write_text(json.dumps(sentences, ensure_ascii=False), encoding="utf-8")
    meta = {"revision": REVISION, "shows": shows, "cuts": cuts, "starts": starts, "stats": stats}
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def part(root, name, found, encode, sink, batch=32) -> dict:
    """Cut one archive into the part `name` below `root`, unless a start before this one finished it, and return
    its counts: windows and seconds by what became of them ("train", "dev", "sealed", or the filter that dropped
    them, or "empty": no word of the recognizer), and `heard`, the seconds read. `found()` gives the show, the id,
    the wave (at RATE) and the words (see `words`) of each dialogue; `encode` gives the codes [T, 8] of each of a
    list of windows; `sink(path)` opens the audio file of a part, in which the windows follow each other as in
    `train.npz` (FRAME samples for a frame). The windows of a held-out show go to `heldout/<split>/<name>/`,
    never to `windows/<name>/`."""
    folders = {None: Path(root, "windows", name), **{split: Path(root, "heldout", split, name) for split in SPLITS}}
    done = folders[None] / "meta.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))["stats"]
    kept = {split: {"codes": [], "shows": [], "cuts": [], "starts": [], "texts": [], "wait": []} for split in folders}
    audio, count, seconds, chars = {}, Counter(), Counter(), Counter()

    def flush(split):
        rows = kept[split]
        if split not in audio:
            folders[split].mkdir(parents=True, exist_ok=True)
            audio[split] = sink(folders[split] / "audio.flac")
        order = sorted(range(len(rows["wait"])), key=lambda at: -len(rows["wait"][at]))  # one length in a call
        codes = dict(zip(order, encode([rows["wait"][at] for at in order]), strict=True))
        for at, wave in enumerate(rows["wait"]):
            rows["codes"].append(codes[at])
            audio[split].write(wave)
        rows["wait"].clear()

    for source, cut, wave, heard in found():
        split = held(source)
        seconds["heard"] += len(wave) / RATE
        for start, stop in windows(wave):
            text = sentence(heard, start / RATE, stop / RATE)
            what = dropped(wave[start:stop]) or ("empty" if not text else None) or split or "train"
            count[what] += 1
            seconds[what] += (stop - start) / RATE
            chars[what] += len(text)
            if what in ("train", *SPLITS):
                rows = kept[split]
                rows["shows"].append(source)
                rows["cuts"].append(cut)
                rows["starts"].append(start / RATE)
                rows["texts"].append(text)
                rows["wait"].append(wave[start:stop])
                if len(rows["wait"]) == batch:
                    flush(split)
    stats = {
        "windows": dict(count),
        "seconds": {what: round(length, 2) for what, length in seconds.items()},
        "chars": dict(chars),  # of the words of the recognizer in the windows of each kind: speech has some
    }
    for split in (*SPLITS, None):  # the training part last: its `meta.json` says that the archive is done
        rows = kept[split]
        if rows["wait"]:
            flush(split)
        if split in audio:
            audio[split].close()
        if split in audio or split is None:  # an archive of held-out shows only has an empty training part
            folders[split].mkdir(parents=True, exist_ok=True)
            store(
                folders[split], split, rows["codes"], rows["shows"], rows["cuts"], rows["starts"], rows["texts"], stats
            )
    return stats
