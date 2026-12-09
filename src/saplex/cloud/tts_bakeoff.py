"""The TTS bake-off (task M1-03): what is synthesized, the two jobs, and the numbers of the report.

`plan` turns the 200 sentences of `tests/fixtures/tts_sentences.tsv` and the candidate voices into the clips of a
run. `synthesize` makes them with Qwen3-TTS (`saplex.datagen.tts`) in one job, `recognize` hears them with Qwen3-ASR
and times their words with the forced aligner in a second job, because the two packages pin different versions of
transformers. Everything else runs where the command runs, on text and numbers: `tabulate` gives the numbers of
every clip and `render` the tables. Audio stays on the volume of the runs.

torch and qwen_asr are imported inside `load_ears`, which runs in the second job only.
"""

import math
import statistics
import time
from importlib.metadata import version
from itertools import accumulate
from pathlib import Path

import numpy as np

from saplex.align.aligner import align
from saplex.cloud import volume
from saplex.cloud.japanese import share, spread, table
from saplex.datagen import tts
from saplex.datagen.quality import check_clip, levels, plain
from saplex.datagen.voices import AGENT, REFERENCE
from saplex.text.cer import cer, normalize
from saplex.text.kana import count_morae, numerals, to_kana

# The most clips times frame limit in one call of the TTS. Peak memory on an L4 with both checkpoints loaded and
# clips of 310 frames: 10.75 GiB for 6, 13.66 for 12, 19.47 for 24, out of memory for 32: 7.84 GiB + 1.6 MiB a clip
# and frame (M7-B4 report). 6,000 caps the worst batch (a clip that runs to the limit) at about 17.2 of the 22 GiB
# and leaves a batch of 24 whole up to 72 morae (B4 questions: median 64).
FRAMES = 6000
DESIGN, BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
ASR, ALIGNER = "Qwen/Qwen3-ASR-1.7B", "Qwen/Qwen3-ForcedAligner-0.6B"
# The candidate voices: an id and the description that VoiceDesign gets. `a` is a voice for the agent, `u` one for
# a user. The descriptions are Japanese: a folder on the volume gives the tokenizer another pattern for Latin words
# than the hub id does (docs/reports/M1-03-tts.md).
VOICES = {
    "af1": AGENT,
    "am1": "三十代の男性。穏やかで少し低めの声で、丁寧にはっきりと、ややゆっくり話す。",
    "af2": "二十代後半の女性。やわらかく親しみやすい声で、聞き取りやすく、落ち着いた速さで話す。",
    "am2": "二十代後半の男性。明るく親しみやすい声で、聞き取りやすく、落ち着いた速さで話す。",
    "uf1": "二十代の女性。高めの明るい声で、早口で元気に話す。",
    "um1": "四十代の男性。低い声で、少しぼそぼそと、普通の速さで話す。",
    "uf2": "六十代の女性。低めの落ち着いた声で、ゆっくり話す。",
    "um2": "二十代の男性。明るい声で、早口で話す。",
    "uf3": "十代後半の女性。かわいらしい高い声で、普通の速さで話す。",
    "um3": "七十代の男性。しわがれた声で、ゆっくりと話す。",
}
BAND = {"a": (7.0, 7.5), "u": (6.5, 9.5)}  # morae a second (design-plan 5.3)
FULL = (100, 4, 6)  # the whole matrix: sentences of each half, agent voices, user voices
LONG = 30  # morae from which the rate inside a clip is compared
COLUMNS = ("id", "kind", "display", "reading", "target", "yomi")


def sentences(path) -> list[dict]:
    """The rows of the sentence fixture: `id`, `kind` (`plain`, `kana`, or what makes a hard sentence hard),
    `display`, and where the script fixes them `reading` (the sentence in katakana as pronounced, the target in
    square brackets), `target` (the hard span of `display`) and `yomi` (the target in hiragana)."""
    lines = (line.split("\t") for line in Path(path).read_text(encoding="utf-8").splitlines()[1:])
    return [dict(zip(COLUMNS, fields + [""] * (len(COLUMNS) - len(fields)), strict=True)) for fields in lines]


def said(sentence) -> str:
    """The kana that a clip of `sentence` should be heard as: the reading that the script fixes, or the reading
    that the dictionary gives its text."""
    return sentence["reading"].replace("[", "").replace("]", "") or to_kana(sentence["display"])


def spoken(sentence, recipe) -> str:
    """The text that the TTS is given: the sentence as written, or with its target in kana for the recipe `kana`."""
    kana = sentence["display"].replace(sentence["target"], sentence["yomi"])
    return kana if recipe == "kana" else sentence["display"]


def plan(rows, count, agents, users) -> tuple[list, list]:
    """What a run synthesizes: `count` sentences of each half of `rows` (plain and kana-only; hard), spread over
    the half, for the first `agents` agent voices and `users` user voices.

    Returns the voices (`id`, `seed`: the position of the voice in `VOICES`, the same in every run, `description`,
    `text` and `morae` of the reference clip) and the cells. A cell is one
    voice in one recipe: `name`, `voice`, `icl`, `seed` and its `rows` (`id`, `text`, `morae`), the shortest first,
    so that the rows of a batch end together. The recipes of an agent voice: `icl` (all sentences, the model
    continues the reference), `kana` (the hard ones with the target in kana), `xvec` (all, speaker embedding only),
    `seed2` and `seed3` (the hard ones again with other seeds). A user voice speaks half of the plain ones (`user`).
    """
    plain = spread([row for row in rows if row["kind"] in ("plain", "kana")], count)
    hard = spread([row for row in rows if row["kind"] not in ("plain", "kana")], count)
    names = [name for name in VOICES if name[0] == "a"][:agents] + [name for name in VOICES if name[0] == "u"][:users]
    recipes = {
        "a": [("icl", True, 1, plain + hard), ("kana", True, 1, hard), ("xvec", False, 1, plain + hard)]
        + [("seed2", True, 2, hard), ("seed3", True, 3, hard)],
        "u": [("user", True, 1, spread(plain, max(1, count // 2)))],
    }
    voices, cells = [], []
    for name in names:
        text, voice = REFERENCE[name[0]], {"id": name, "seed": list(VOICES).index(name), "description": VOICES[name]}
        voices.append(voice | {"text": text, "morae": count_morae(to_kana(text))})
        for recipe, icl, seed, part in recipes[name[0]]:
            lines = [{"id": row["id"], "text": spoken(row, recipe), "morae": count_morae(said(row))} for row in part]
            lines.sort(key=lambda line: line["morae"])
            cells.append({"name": recipe, "voice": name, "icl": icl, "seed": seed, "rows": lines})
    return voices, cells


def verify(lock, repos):
    """Raise unless the files of the model repositories `repos` on the volume are the ones that the lock file
    `lock` pins (spec 01, Locks)."""
    folders = {repo: str(volume.snapshot(repo).relative_to(volume.MOUNT)) for repo in repos}
    volume.verify(lock, {f"of {repo}": lambda name, f=folder: name.startswith(f) for repo, folder in folders.items()})


def synthesize(out, deadline, design, base, voices, cells, batch, write, save, earlier=None) -> dict:
    """The clips of `plan` as files below `out`, written with `write(path, samples)`: `<recipe>/<voice>/<row>.wav`,
    and `reference/<voice>/reference.wav` for the clip that VoiceDesign makes of a voice and Base clones.

    `design` and `base` are the two checkpoints. The seed of a reference is the seed of its voice, the seed of a
    batch 1000 times the seed of its cell plus the index of its first row. A batch that runs out of GPU memory is
    made in two halves (and so on, down to one clip), and so is one whose clips times its frame limit pass FRAMES:
    each half is a batch of its own, with the seed and the frame limit of its own rows, and `rows` of a clip is the
    size of the piece that made it. The batches run the largest first; a batch whose clips are all in `earlier`
    (what an earlier start of the job saved) is taken from there. At the deadline the job stops between two batches
    and keeps what it has, and after every batch it calls `save` with what it would return then, so that neither a
    slow run nor a job that the provider takes away loses the clips that were paid for. A run that came to its end
    makes the first batch it made once more and says whether the samples are the same (`repeat`).

    Returns `clips` (per clip: `file`, `cell`, `voice`, `row`, `seed`, `samples`, `capped`, `similarity` to the
    reference of its voice, `rows` of its batch and `seconds`, its share of the seconds of the batch), `batches`
    (made, planned) and `repeat`.
    """
    clips, kept, prompts = [], {}, {}

    def keep(cell, voice, row, seed, wav, frames, seconds, rows):
        name = f"{cell}/{voice}/{row}.wav"
        Path(out, name).parent.mkdir(parents=True, exist_ok=True)
        write(Path(out, name), wav)
        mine, reference = tts.embedding(base, wav), kept[voice][1]
        close = float(mine @ reference / (np.linalg.norm(mine) * np.linalg.norm(reference)))
        clip = {"file": name, "cell": cell, "voice": voice, "row": row, "seed": seed, "samples": len(wav)}
        clips.append(clip | {"capped": tts.capped(wav, frames), "similarity": close, "rows": rows, "seconds": seconds})

    def piece(cell, start, size):  # one call of the TTS: [(part, frames, seed, wavs, seconds)]
        part = cell["rows"][start : start + size]
        frames, seed = tts.frame_limit(max(row["morae"] for row in part)), 1000 * cell["seed"] + start
        if (cell["voice"], cell["icl"]) not in prompts:
            wav, text = kept[cell["voice"]][0], REFERENCE[cell["voice"][0]]
            prompts[cell["voice"], cell["icl"]] = tts.prompt(base, wav, text, cell["icl"])
        tts.seed(seed)
        before = time.time()
        wavs = tts.clone(base, prompts[cell["voice"], cell["icl"]], [row["text"] for row in part], frames)
        return [(part, frames, seed, wavs, (time.time() - before) / len(part))]

    def batch_of(cell, start, size=batch):  # the pieces of a batch: halves while it is over FRAMES
        part = cell["rows"][start : start + size]
        if len(part) > 1 and len(part) * tts.frame_limit(max(row["morae"] for row in part)) > FRAMES:
            half = (len(part) + 1) // 2
            return batch_of(cell, start, half) + batch_of(cell, start + half, len(part) - half)
        return halving(lambda first, count: piece(cell, first, count), start, len(part))

    def load(cell, start):  # the worst first: a batch that does not fit shows in the first minutes
        part = cell["rows"][start : start + batch]
        return -len(part) * tts.frame_limit(max(row["morae"] for row in part))

    for voice in voices:
        volume.check_deadline(deadline)
        frames = tts.frame_limit(voice["morae"])
        tts.seed(voice["seed"])
        before = time.time()
        wav = tts.design(design, voice["text"], voice["description"], frames)
        kept[voice["id"]] = (wav, tts.embedding(base, wav))
        keep("reference", voice["id"], "reference", voice["seed"], wav, frames, time.time() - before, 1)
    batches = sorted(
        ((cell, start) for cell in cells for start in range(0, len(cell["rows"]), batch)), key=lambda b: load(*b)
    )
    result, first = {"clips": clips, "batches": [0, len(batches)], "repeat": None}, None
    made = {(c["cell"], c["voice"], c["row"]): c for c in (earlier or {}).get("clips", []) if c["cell"] != "reference"}
    for cell, start in batches:
        if time.time() >= deadline:
            break
        names = [(cell["name"], cell["voice"], row["id"]) for row in cell["rows"][start : start + batch]]
        if all(name in made for name in names):  # made by an earlier start of this job
            clips += [made[name] for name in names]
        else:
            pieces = batch_of(cell, start)
            for part, frames, seed, wavs, seconds in pieces:
                for row, wav in zip(part, wavs, strict=True):
                    keep(cell["name"], cell["voice"], row["id"], seed, wav, frames, seconds, len(part))
            first = first or ((cell, start), [wav for one in pieces for wav in one[3]])
        result["batches"][0] += 1
        save(result)
    if first and result["batches"][0] == len(batches):
        again = [wav for one in batch_of(*first[0]) for wav in one[3]]
        result["repeat"] = all(np.array_equal(one, two) for one, two in zip(first[1], again, strict=True))
    return result


def halving(make, start, count) -> list:
    """`make(start, count)`, a list for the items `start` to `start + count`; when the GPU runs out of memory, the
    lists of the two halves (and so on, down to one item, which fails as it did), after the cache is freed."""
    try:
        return make(start, count)
    except Exception as error:
        import torch

        if not isinstance(error, torch.OutOfMemoryError) or count == 1:
            raise
    import torch

    torch.cuda.empty_cache()
    half = (count + 1) // 2
    return halving(make, start, half) + halving(make, start + half, count - half)


def load_ears():
    """Qwen3-ASR and the forced aligner from the model volume, on the GPU in bf16 if there is one, else on the CPU
    in float32, and where they run. A transcript is at most 128 tokens."""
    import torch
    from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner

    gpu = torch.cuda.is_available()
    where = {"dtype": torch.bfloat16, "device_map": "cuda:0"} if gpu else {}
    asr = Qwen3ASRModel.from_pretrained(str(volume.snapshot(ASR)), max_new_tokens=128, **where)
    aligner = Qwen3ForcedAligner.from_pretrained(str(volume.snapshot(ALIGNER)), **where)
    names = {name: version(name) for name in ("qwen-asr", "transformers", "torch")}
    return asr, aligner, {"gpu": torch.cuda.get_device_name(0) if gpu else "cpu", "versions": names}


def asked(rows, clips) -> list[dict]:
    """What the second job is given of `clips`: `file` and `text`, the text that the TTS was given, the longest
    clip first (a batch that does not fit shows at once). A clip under half a second is left out: the recognizer's
    package does not take one."""
    by_id = {row["id"]: row for row in rows}
    long = sorted((clip for clip in clips if clip["samples"] >= tts.RATE // 2), key=lambda clip: -clip["samples"])
    return [{"file": clip["file"], "text": spoken(sentence(by_id, clip), clip["cell"])} for clip in long]


def recognize(out, deadline, asr, aligner, clips, batch, read) -> list[dict]:
    """For each of `clips` (`file` below `out`, read with `read(path)`, and `text`): `heard`, the transcript of
    Qwen3-ASR, and `words`, `[word, start, end]` in seconds for the words into which the aligner cuts `text`. The
    aligner times the words it is given whether or not the clip says them. `level` and `before` are the levels
    of the clip and of its part before the first word (`saplex.datagen.quality.levels`)."""

    def hear(start, count):
        part = clips[start : start + count]
        audio = [(read(Path(out, clip["file"])), tts.RATE) for clip in part]
        heard = asr.transcribe(audio=audio, language=tts.LANGUAGE)
        timed = align(aligner, audio, [clip["text"] for clip in part])
        return [
            {"file": clip["file"], "heard": one.text, "words": [list(word) for word in words]}
            | levels(wave, words, tts.RATE)
            for clip, one, words, (wave, _) in zip(part, heard, timed, audio, strict=True)
        ]

    rows = []
    for start in range(0, len(clips), batch):
        volume.check_deadline(deadline)
        rows += halving(hear, start, min(batch, len(clips) - start))  # a batch out of GPU memory: its halves
    return rows


def sentence(by_id, clip) -> dict:
    """The row of the fixture that a clip speaks; for the reference clip of a voice a row with its text."""
    reference = {"kind": "reference", "display": REFERENCE[clip["voice"][0]], "reading": "", "target": "", "yomi": ""}
    return by_id.get(clip["row"], reference)


def drift(words):
    """The morae a second of speech in the second half of `words` over those in the first half: above 1 the
    speech gets faster. The halves are cut where half of the morae are spoken. The morae of a word are those of
    its dictionary reading and its time is its own, so a pause between two words counts for neither half. None if
    a half has no morae or no time."""
    morae = [count_morae(to_kana(text)) for text, _, _ in words]
    cut = next(k for k, run in enumerate(accumulate(morae), 1) if 2 * run >= sum(morae))
    first, second = (
        (sum(morae[part]), sum(end - start for _, start, end in words[part])) for part in (slice(cut), slice(cut, None))
    )
    if not all((*first, *second)):
        return None
    return (second[0] / second[1]) / (first[0] / first[1])


def numbers(row, clip, heard) -> dict:
    """The numbers of one clip: `row` is its sentence, `clip` what `synthesize` kept of it, `heard` what
    `recognize` returned for it (None for a clip that was not sent).

    `kana`, `dictionary` and `written` are (edit distance, characters of the reference) of the transcript: in kana
    against `said`, in kana against the dictionary reading of the text, and as written against the text. The
    transcript has kanji, and its kana are the dictionary's guess, so `kana` counts a right reading that the
    dictionary reads otherwise and misses a wrong one that the recognizer writes with the right kanji. By the
    aligner, `span` is the time from the start of the first word to the end of the last and `speech` the sum of
    the times of the words; `rate` is the morae of `said` over `speech`, so the pauses between words do not count.
    `spelled` and `read` say of a hard sentence whether the transcript has the target as written, and whether its
    kana have the reading of the target. Digits of the transcript are read as the number they write. `problems`
    is what the quality gates find (`saplex.datagen.quality.check_clip`), and a clip without any `passes`.
    """
    text, words = (heard["heard"], heard["words"]) if heard else ("", [])
    want, got, seconds = normalize(said(row)), normalize(to_kana(numerals(text))), clip["samples"] / tts.RATE
    morae, kana = count_morae(want), cer([(want, got)])
    start, end = (words[0][1], words[-1][2]) if words else (0.0, 0.0)
    speech = sum(stop - begin for _, begin, stop in words)
    short, ends = seconds < morae / 10, plain(got).endswith(plain(want)[-3:])
    target = row["reading"].partition("[")[2].partition("]")[0]
    one = {
        **{key: clip[key] for key in ("file", "cell", "voice", "row", "capped", "similarity")},
        "kind": row["kind"],
        "kana": (kana["distance"], kana["reference_chars"]),
        "dictionary": tuple(cer([(to_kana(row["display"]), got)])[key] for key in ("distance", "reference_chars")),
        "written": tuple(cer([(row["display"], text)])[key] for key in ("distance", "reference_chars")),
        "empty": not got,
        "digits": any(c.isdecimal() for c in text),
        "begins": got.startswith(want[:3]),
        "ends": ends,
        "short": short,
        "word": plain(got) == plain(want),
        **{key: heard.get(key) if heard else None for key in ("level", "before")},
        "morae": morae,
        "seconds": seconds,
        "span": end - start,
        "speech": speech,
        "rate": morae / speech if speech else None,
        "drift": drift(words) if speech and morae >= LONG else None,
        "lead": start if words else None,
        "tail": seconds - end if words else None,
        "spelled": row["target"] in text if target else None,
        "read": target in got if target else None,
    }
    one["problems"] = check_clip(one)
    return one | {"passes": not one["problems"]}


def tabulate(rows, clips, heard) -> list[dict]:
    """`numbers` for every clip of `clips`; `rows` are the sentences and `heard` what `recognize` returned."""
    by_id, by_file = {row["id"]: row for row in rows}, {row["file"]: row for row in heard}
    return [numbers(sentence(by_id, clip), clip, by_file.get(clip["file"])) for clip in clips]


def summary(found) -> dict:
    """The numbers of a group of clips (what `numbers` returned for each), as the cells of the tables."""

    def rate(key):
        return f"{sum(row[key][0] for row in found) / sum(row[key][1] for row in found):.3f}"

    def middle(values, digits=2):
        return f"{statistics.median(values):.{digits}f}" if values else "-"

    each = sorted(row["kana"][0] / row["kana"][1] for row in found)
    timed = [row for row in found if row["rate"]]
    low, high = BAND[found[0]["voice"][0]]
    drifts = [row["drift"] for row in found if row["drift"]]
    hard = [row for row in found if row["spelled"] is not None]
    out = {
        **{key: sum(row[key] for row in found) for key in ("capped", "short", "empty", "digits")},
        "clips": len(found),
        "kana": rate("kana"),
        "median": middle(each, 3),
        "p95": f"{each[math.ceil(0.95 * len(each)) - 1]:.3f}",
        "above": " / ".join(share(sum(value > limit for value in each), len(each)) for limit in (0.10, 0.20)),
        "dictionary": rate("dictionary"),
        "written": rate("written"),
        "begins": share(sum(row["begins"] for row in found), len(found)),
        "ends": share(sum(row["ends"] for row in found), len(found)),
        "passes": share(sum(row["passes"] for row in found), len(found)),
        "targets": len(hard),
        "spelled": sum(row["spelled"] for row in hard),
        "read": sum(row["read"] for row in hard),
        "neither": sum(not row["spelled"] and not row["read"] for row in hard),
        "timed": len(timed),
        "similarity": f"{statistics.mean(row['similarity'] for row in found):.3f}",
        "least": f"{min(row['similarity'] for row in found):.3f}",
        "drift": f"{middle(drifts)} ({len(drifts)})",
    }
    if not timed:
        return out | dict.fromkeys(("rate", "paused", "spread", "band", "lead", "tail"), "-")
    rates, morae = [row["rate"] for row in timed], sum(row["morae"] for row in timed)
    return out | {
        "rate": f"{morae / sum(row['speech'] for row in timed):.2f}",
        "paused": f"{morae / sum(row['span'] for row in timed):.2f}",
        "spread": f"{middle(rates)} / {statistics.pstdev(rates):.2f}",
        "band": share(sum(low <= value <= high for value in rates), len(rates)),
        "lead": f"{middle([row['lead'] for row in timed])} / {max(row['lead'] for row in timed):.2f}",
        "tail": f"{middle([row['tail'] for row in timed])} / {max(row['tail'] for row in timed):.2f}",
    }


HEARD = {
    "clips": "Clips",
    "capped": "At the limit",
    "short": "Too short",
    "empty": "No transcript",
    "digits": "Digits in the transcript",
    "kana": "Kana CER",
    "median": "Median of the clips",
    "p95": "95th percentile",
    "above": "Above 0.10 / above 0.20",
    "dictionary": "Kana CER against the dictionary reading",
    "written": "CER as written",
    "begins": "Start heard",
    "ends": "End heard",
    "passes": "Pass",
}
TARGETS = {"targets": "Targets", "spelled": "Written back", "read": "Reading in the kana", "neither": "Neither"}
PACE = {
    "timed": "Clips with word times",
    "rate": "Morae a second of speech, all clips together",
    "paused": "With the pauses",
    "spread": "Median / deviation of the clips",
    "band": "Clips in the band",
    "drift": "Second half over first half, median (clips)",
    "lead": "Lead s, median / longest",
    "tail": "Tail s, median / longest",
    "similarity": "Similarity to the reference, mean",
    "least": "Lowest",
}


def grouped(found, second, columns) -> str:
    """A table of `columns` (key of `summary` -> title) with one line for every recipe and every value of the key
    `second` among the clips `found`, in the order met."""
    groups = {}
    for row in found:
        groups.setdefault((row["cell"], row[second]), []).append(row)
    lines = [[*key, *(summary(rows)[column] for column in columns)] for key, rows in groups.items()]
    return table(["Recipe", second.capitalize(), *columns.values()], lines)


def tries(found) -> str:
    """How many hard sentences of an agent voice pass at the first try, within two and within three: the clips of
    the recipes `icl`, `seed2` and `seed3` are the three tries of a sentence. A voice of which no sentence has
    all three, in a run that was cut short, has no line."""
    passed = {}
    for row in found:
        if row["cell"] in ("icl", "seed2", "seed3") and row["spelled"] is not None:
            passed.setdefault(row["voice"], {}).setdefault(row["row"], {})[row["cell"]] = row["passes"]
    lines = []
    for voice, rows in passed.items():
        full = [[one[cell] for cell in ("icl", "seed2", "seed3")] for one in rows.values() if len(one) == 3]
        if full:
            lines.append([voice, len(full), *(share(sum(any(one[:k]) for one in full), len(full)) for k in (1, 2, 3))])
    return table(["Voice", "Sentences with three tries", "First try", "Within two", "Within three"], lines)


def listening(found, run) -> str:
    """The 30 clips of every agent voice that a human should hear, of the recipe `icl`: the sentences of the kind
    `accent`, then of the others the ten with the highest kana CER and ten spread over the rest."""
    lines = []
    for voice in dict.fromkeys(row["voice"] for row in found if row["cell"] == "icl"):
        mine = [row for row in found if row["cell"] == "icl" and row["voice"] == voice]
        accent = [row for row in mine if row["kind"] == "accent"]
        rest = sorted(
            (row for row in mine if row["kind"] != "accent"), key=lambda row: -row["kana"][0] / row["kana"][1]
        )
        picked = (("accent", accent), ("highest kana CER", rest[:10]), ("spread", spread(rest[10:], 10)))
        names = "; ".join(f"{why}: {' '.join(row['row'] for row in rows)}" for why, rows in picked if rows)
        lines.append(f"- `modal volume get {volume.RUNS} M1-03/{run}/icl/{voice}/ <folder>`, {names}")
    return "\n".join(lines) + "\n"


def morae_of(voices, cells) -> int:
    """The morae of every clip of a plan, the reference clips among them."""
    return sum(voice["morae"] for voice in voices) + sum(row["morae"] for cell in cells for row in cell["rows"])


def estimate(made, heard, found, morae) -> tuple[float, float]:
    """The seconds of the two jobs for a matrix of `morae` morae, by the seconds a mora of this run: what a job
    spent outside its batches stays as it is. A batch that is not full costs more a clip, so a small run puts the
    large one too high."""
    clips, rows = sum(clip["seconds"] for clip in made["clips"]), heard["seconds"]["rows"]
    scale = morae / sum(row["morae"] for row in found)
    return made["seconds"]["job"] + (scale - 1) * clips, heard["seconds"]["job"] + (scale - 1) * rows


def render(made, heard, found, usd, morae=None) -> str:
    """The section of the report for one run: `made` and `heard` are what the two jobs returned, `found` what
    `tabulate` gives for them, `usd` the price of a second of their container. With `morae`, the morae of the whole
    matrix, it ends with the time and the cost of that run."""
    audio, clips = sum(row["seconds"] for row in found), sum(clip["seconds"] for clip in made["clips"])
    seconds, ears = made["seconds"], heard["seconds"]
    on = [
        f"`{job['gpu']}` with " + ", ".join(f"{name} {number}" for name, number in job["versions"].items())
        for job in (made, heard)
    ]
    done, planned = made["batches"]
    agents = [row for row in found if row["voice"][0] == "a"]
    lines = [
        f"Run `{made['run']}`: synthesis on {on[0]}; recognition on {on[1]}.\n",
        f"- Synthesis: {seconds['verify']:.1f} s for the hashes, {seconds['load']:.1f} s for the two loads, "
        f"{seconds['job']:.1f} s in the job (${seconds['job'] * usd:.3f} at list price). {done} of {planned} batches"
        + ("" if done == planned else " (stopped at the deadline)")
        + f", {len(found)} clips, {audio:.1f} s of audio in {clips:.1f} s: a real-time factor of {clips / audio:.3f}, "
        f"{3600 * len(found) / clips:.0f} clips an hour, ${clips / audio * 3600 * usd:.3f} for an hour of audio.",
        f"- Memory: {made['peak_bytes'] / 2**30:.2f} GiB on the GPU at the peak, {made['host_bytes'] / 2**30:.2f} "
        f"GiB on the host. The first batch made twice with one seed: "
        + {None: "not made twice", True: "the same samples", False: "other samples"}[made["repeat"]]
        + ".",
        f"- Recognition and word times: {ears['verify']:.1f} s for the hashes, {ears['load']:.1f} s for the loads, "
        f"{ears['rows']:.1f} s for {len(heard['rows'])} clips, {ears['job']:.1f} s in the job "
        f"(${ears['job'] * usd:.3f}).\n",
        "What the recognizer hears, by recipe and voice:\n",
        grouped(found, "voice", HEARD),
        "Speaking rate, silence at the ends and the voice, by recipe and voice:\n",
        grouped(found, "voice", PACE),
        "The agent voices together, by recipe and kind of sentence:\n",
        grouped(agents, "kind", {key: HEARD[key] for key in ("clips", "digits", "kana", "dictionary")} | TARGETS),
        "Tries of a hard sentence:\n",
        tries(agents),
        "To hear, for every agent voice (the rows are the sentences of the fixture):\n",
        listening(found, made["run"]),
    ]
    if morae:
        synthesis, recognition = estimate(made, heard, found, morae)
        lines.append(
            f"The whole matrix has {morae} morae against the {sum(row['morae'] for row in found)} of this run: about "
            f"{synthesis:.0f} s of synthesis and {recognition:.0f} s of recognition, "
            f"${(synthesis + recognition) * usd:.2f} at list price.\n"
        )
    return "\n".join(lines)
