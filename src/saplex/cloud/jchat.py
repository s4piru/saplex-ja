"""J-CHAT, dialogues of podcasts and of YouTube, as real speech for the ear (docs/spec/03-data-pipeline.md,
"J-CHAT windows").

CC BY-NC 4.0, to be used solely for the purpose of Article 30-4 of the Japanese Copyright Act; the owner approved
the use on 2026-12-08. The repository `sarulab-speech/J-CHAT` on Hugging Face holds lists only, behind a gate that
the owner's account has passed. `transcribed_jchat/<subset>_train.json` holds the fields of a Shar of lhotse: the
addresses, on the authors' own storage (s3ds.mdx.jp, read without a token), of `cuts.<n>.jsonl.gz` (a line of
JSON for every dialogue: its words with their times, as the recognizer reazonspeech-nemo-v2 wrote them, and the
turns of a diarizer) and of `recording.<n>.tar` (a mono FLAC of 22.05 kHz for every dialogue, named by its id).
A job streams the archives it needs and keeps, on the private data volume, the windows it cuts from them: their
Mimi codes, their words and their audio at 16 kHz. The speaker labels are never stored: `manifest` reads them
in memory, to keep a turn cut out of a dialogue to one speaker and to tell its speakers apart
(`saplex.datagen.user_side.talker`).
"""

import bisect
import gzip
import hashlib
import json
import tarfile
from collections import Counter
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import numpy as np

from saplex.cloud import reazon
from saplex.datagen import heldout
from saplex.text.cer import normalize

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
LEAD = 0.2  # seconds before a window in which the recognizer starts the word that the window begins with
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


def speakers(cut) -> list[tuple[float, float, str]]:
    """The start, the end and the speaker label of every turn of the diarizer in the dialogue `cut`."""
    return [
        (one["start"], one["start"] + one["duration"], one["speaker"])
        for one in cut["supervisions"]
        if "speaker" in one and "text" not in one
    ]


def spoken(cut) -> list[float]:
    """The start of every word of the recognizer and of every turn of the diarizer in the dialogue `cut`, of any
    speaker, in order: what `rules.end_proof` reads behind a window's last word."""
    return sorted(one["start"] for one in cut["supervisions"])


def alone(turns, start, end) -> str | None:
    """The speaker heard alone from `start` to `end` s of a dialogue with the diarizer turns `turns` (`speakers`):
    the one label of the turns that overlap that stretch; None if there are two or none."""
    labels = {label for first, last, label in turns if first < end and last > start}
    return labels.pop() if len(labels) == 1 else None


def turns_and_spoken(cut) -> tuple[list[tuple[float, float, str]], list[float]]:
    """The diarizer turns (`speakers`) and the starts of speech (`spoken`) of the dialogue `cut`."""
    return speakers(cut), spoken(cut)


def manifest(part, token, folder, listings, read=turns_and_spoken) -> dict:
    """What `read(cut)` gives (by default the diarizer turns, `speakers`, and the starts of speech, `spoken`) of
    every dialogue of the stored part `part` (a folder named `<subset>-<number>`), by its id, from the manifest of
    the part's archive, read again into `folder`; `listings` keeps the archives of a subset from one call to the
    next."""
    subset, number = Path(part).name.rsplit("-", 1)
    if subset not in listings:
        fetch(BASE + listing(subset), Path(folder, "fields.json"), token)
        listings[subset] = shards(json.loads(Path(folder, "fields.json").read_text(encoding="utf-8")))
    fetch(listings[subset][int(number)][0], Path(folder, "cuts.jsonl.gz"), token)
    wanted, found = set(json.loads(Path(part, "meta.json").read_text(encoding="utf-8"))["cuts"]), {}
    with gzip.open(Path(folder, "cuts.jsonl.gz"), "rt", encoding="utf-8") as lines:
        for line in lines:
            cut = json.loads(line)
            if cut["id"] in wanted:
                found.setdefault(cut["id"], read(cut))
    return found


def sentences(heard, spans) -> list[str]:
    """The words of `heard` (see `words`) of each window of one dialogue, `spans` (its first and last second, in
    order). A word belongs to the window in which it starts, else to the window that begins at most LEAD after its
    start, else to none. Its end says nothing: the corpus gives the time to the next word as a word's duration, so
    the last word before a pause lasts through the pause."""
    texts = [""] * len(spans)
    starts = [first for first, _ in spans]
    for first, _, text in heard:
        at = bisect.bisect_right(starts, first) - 1  # the last window that begins at or before the word
        if at >= 0 and first < spans[at][1]:
            texts[at] += text
        elif at + 1 < len(spans) and starts[at + 1] - LEAD <= first:
            texts[at + 1] += text
    return texts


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
    dialogue and the first second in it of each window, `stats`, `sentences_rule` 2: by `sentences`, and
    `codes_rule` 2: from the audio of the corpus at 24 kHz; a part without them has the words by their middle and
    codes of its audio at 16 kHz). `split` is None for training windows, or the evaluation split of the part: a show
    that belongs elsewhere raises."""
    if wrong := sorted({name for name in shows if held(name) != split}):
        raise ValueError(f"{len(wrong)} shows of the split {split or 'train'} belong to another split")
    folder = Path(folder)
    lengths = [len(one) for one in codes]
    np.savez(folder / "train.npz", codes=np.concatenate([np.zeros((0, 8), np.int16), *codes]), ends=np.cumsum(lengths))
    (folder / "train.json").write_text(json.dumps(sentences, ensure_ascii=False), encoding="utf-8")
    meta = {
        "revision": REVISION,
        "shows": shows,
        "cuts": cuts,
        "starts": starts,
        "stats": stats,
        "sentences_rule": 2,
        "codes_rule": 2,
    }
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def retext(folder, cuts, write=True) -> tuple[int, list[str]]:
    """Give the stored part `folder` the sentences of `sentences`, from `cuts` (the manifest line of each of its
    dialogues, by id), and return how many sentences changed and the sentences now. A part whose `meta.json` has
    `sentences_rule` 2 is left as it is. The first call keeps the old sentences as `train.v1.json` and writes
    `train.json`, then `meta.json` with the rule, so a call that stopped halfway is done again in full; with `write`
    False nothing is written."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if meta.get("sentences_rule") == 2:
        return 0, json.loads((folder / "train.json").read_text(encoding="utf-8"))
    old = folder / "train.v1.json"
    stored = (old if old.exists() else folder / "train.json").read_text(encoding="utf-8")
    texts = json.loads(stored)
    frames = np.diff(np.load(folder / "train.npz")["ends"], prepend=0)
    rows = {}
    for at, (cut, start, length) in enumerate(zip(meta["cuts"], meta["starts"], frames, strict=True)):
        first = round(start * RATE)  # in samples, so that the span is the one `part` gives `sentences`
        rows.setdefault(cut, []).append((at, (first / RATE, (first + int(length) * FRAME) / RATE)))
    new = list(texts)
    for cut, found in rows.items():
        for (at, _), text in zip(found, sentences(words(cuts[cut]), [span for _, span in found]), strict=True):
            new[at] = text
    if write:
        if not old.exists():
            old.write_text(stored, encoding="utf-8")
        (folder / "train.json").write_text(json.dumps(new, ensure_ascii=False), encoding="utf-8")
        (folder / "meta.json").write_text(
            json.dumps(meta | {"sentences_rule": 2}, ensure_ascii=False), encoding="utf-8"
        )
    return sum(a != b for a, b in zip(texts, new, strict=True)), new


def part(root, name, found, encode, sink, batch=32) -> dict:
    """Cut one archive into the part `name` below `root`, unless a start before this one finished it, and return
    its counts: windows and seconds by what became of them ("train", "dev", "sealed", or the filter that dropped
    them, or "empty": no word of the recognizer), and `heard`, the seconds read. `found()` gives the show, the id,
    the wave at RATE and at the 24 kHz of the codec, and the words (see `words`) of each dialogue; `encode` gives the
    codes [T, 8] of each of a list of windows at 24 kHz; `sink(path)` opens the audio file of a part, in which the
    windows follow each other as in `train.npz` (FRAME samples for a frame). The windows of a held-out show go to
    `heldout/<split>/<name>/`, never to `windows/<name>/`."""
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
        order = sorted(range(len(rows["wait"])), key=lambda at: -len(rows["wait"][at][0]))  # one length in a call
        codes = dict(zip(order, encode([rows["wait"][at][1] for at in order]), strict=True))
        for at, (wave, _) in enumerate(rows["wait"]):
            rows["codes"].append(codes[at])
            audio[split].write(wave)
        rows["wait"].clear()

    for source, cut, wave, full, heard in found():
        split = held(source)
        seconds["heard"] += len(wave) / RATE
        spans = windows(wave)
        texts = sentences(heard, [(start / RATE, stop / RATE) for start, stop in spans])
        for (start, stop), text in zip(spans, texts, strict=True):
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
                piece = full[start * 3 // 2 : stop * 3 // 2]  # whole frames of the codec at 24 kHz: starts are STEPs
                piece = np.pad(piece, (0, (stop - start) * 3 // 2 - len(piece)))  # a resampled end may lack a sample
                rows["wait"].append((wave[start:stop], piece))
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


def parts(root, names=None) -> list[Path]:
    """The finished parts below `root`/windows that a trainer reads: those `names` (a list of part names, as
    `podcast-00001`), or all of them. ValueError for a name that the rules of `configs/eval/heldout.json` or the
    folder `root`/heldout hold out, and for a part with a show that `held` holds out."""
    root = Path(root)
    apart = {one.name for split in SPLITS for one in (root / "heldout" / split).glob("*")}
    if wrong := sorted(apart.intersection(names or ())):
        raise ValueError(f"held-out J-CHAT parts named for training: {', '.join(wrong)}")
    heldout.check_parts("jchat", names or ())
    found = {
        meta.parent: set(json.loads(meta.read_text(encoding="utf-8"))["shows"])
        for meta in sorted((root / "windows").glob("*/meta.json"))
    }
    # all parts leave out the empty training part of an archive of held-out shows only
    chosen = [one for one, shows in found.items() if (one.name in names if names is not None else shows)]
    if missing := sorted(set(names or ()) - {one.name for one in chosen}):
        raise FileNotFoundError(f"no finished J-CHAT part: {', '.join(missing)}")
    for one in chosen:
        if leaked := sorted(name for name in found[one] if held(name)):
            raise ValueError(f"the part {one.name} has {len(leaked)} held-out shows")
    return chosen


def check_sentences(folders):
    """Raise ValueError if one of the stored parts `folders` still has the sentences of the old rule (its
    `meta.json` is without `sentences_rule` 2, see `retext`): a trainer reads the sentences of `sentences` only."""
    old = [
        Path(one).name
        for one in folders
        if json.loads(Path(one, "meta.json").read_text("utf-8")).get("sentences_rule") != 2
    ]
    if old:
        raise ValueError(f"{len(old)} J-CHAT parts have the sentences of the old rule: {', '.join(old[:5])}")


def stored(folder) -> list[tuple[int, int]]:
    """The windows of the stored part in `folder`: of each its first sample in `audio.flac` and the one behind its
    last."""
    ends = (np.load(Path(folder, "train.npz"))["ends"] * FRAME).tolist()
    return list(zip([0, *ends[:-1]], ends, strict=True))


def talks(part) -> tuple[list[str], list[str]]:
    """The sentence of every window of the stored held-out part `part` and an id of its dialogue: the name of the
    part and the number of the dialogue in it, no name of the corpus. ValueError for a part with the sentences of
    the first rule."""
    meta = json.loads((part / "meta.json").read_text(encoding="utf-8"))
    if meta.get("sentences_rule") != 2:
        raise ValueError(f"the part {part.name} has the sentences of the first rule: `retext` rewrites them")
    numbers = {cut: number for number, cut in enumerate(dict.fromkeys(meta["cuts"]))}
    texts = json.loads((part / "train.json").read_text(encoding="utf-8"))
    return texts, [f"{part.name}/{numbers[cut]}" for cut in meta["cuts"]]


def dev_set(root, count, resample) -> tuple[dict, dict]:
    """The index and the clips (by file, mono floats at 24 kHz) of the stored set `cer-jchat-dev`: `count`
    windows with a text, spread evenly over the held-out parts of the split dev below `root`, each with the words of
    the recognizer of the corpus as its text (`sentences_rule` 2, see `talks`) and with its `dialogue`: the windows
    of one dialogue are not independent. `resample(wave)` takes a wave from RATE to 24 kHz. The text is recognizer
    output and no reference: a number against it is relative."""
    import soundfile

    rows = []
    for part in sorted(one.parent for one in Path(root, "heldout", "dev").glob("*/meta.json")):
        found = stored(part)
        if found and soundfile.info(part / "audio.flac").frames != found[-1][1]:
            raise ValueError(f"the audio of the part {part.name} is not as long as its codes")
        rows += [(part, *row) for row in zip(*talks(part), found, strict=True) if normalize(row[0])]
    chosen = [rows[int(at)] for at in np.linspace(0, len(rows) - 1, min(count, len(rows)))]
    items, clips = [], {}
    for number, (folder, text, talk, (first, last)) in enumerate(chosen):
        wave, _ = soundfile.read(folder / "audio.flac", start=first, stop=last, dtype="float32")
        name = f"jc-{number:03d}"
        clips[f"clips/{name}-0.wav"] = resample(wave)
        clip = {"file": f"clips/{name}-0.wav", "text": text, "role": "statement"}
        items.append({"id": name, "voice": name, "dialogue": talk, "clips": [clip], "checks": []})
    index = {"name": "cer-jchat-dev", "kind": "cer", "group": "jchat", "split": "dev", "variant": "plain"}
    note = "the texts are the output of reazonspeech-nemo-v2 in the corpus, no human reference: a CER is relative"
    return index | {"note": note, "sentences_rule": 2, "items": items}, clips


def dev_texts(root, index) -> dict:
    """The index `index` of the set `cer-jchat-dev` as it was built under the first sentence rule, from every
    window with a text then, now with the texts and dialogues of `talks`: the same items and clips, so that what
    was heard of them stays valid. A window whose text now has no character that a CER counts is no item any more:
    its id is in `unscored`. ValueError unless the texts of the index are those that `retext` kept of the held-out
    parts of the split dev below `root`, in their order."""
    rows = []
    for part in sorted(one.parent for one in Path(root, "heldout", "dev").glob("*/meta.json")):
        first = json.loads((part / "train.v1.json").read_text(encoding="utf-8"))
        rows += [row for row in zip(first, *talks(part), strict=True) if row[0].strip()]
    items = index["items"]
    if [item["clips"][0]["text"] for item in items] != [was for was, _, _ in rows]:
        raise ValueError("the set does not have the windows with a text under the first rule, in their order")
    new = [
        item | {"dialogue": talk, "clips": [item["clips"][0] | {"text": text}]}
        for item, (_, text, talk) in zip(items, rows, strict=True)
    ]
    unscored = [item["id"] for item in new if not normalize(item["clips"][0]["text"])]
    kept = [item for item in new if item["id"] not in unscored]
    return index | {"sentences_rule": 2, "unscored": unscored, "items": kept}
