"""The builder of fdb-ja: the slots of every scenario (voice, seed and offsets, the same for every system), an item's
input from its utterances, and the automatic checks (no human listens). The models are functions given to it:
`tts(text, voice, seed)` -> samples at CONFIG["rate"] (Irodori-TTS-v5-Small, each voice from its one reference
clip), `asr(samples)` -> text (Qwen3-ASR), `align(samples, text)` -> [(word, start_s, end_s)] (Qwen3-ForcedAligner),
`vad(samples)` -> [(start, end)] in samples (Silero-VAD at vad.min_silence.input), `ask(question)` -> text (Gemma).
Every input has the same room tone under it (`protocol.mixed`), turned down first if the two would clip
(`protocol.headroom`), and is checked as the systems will read it."""

import math
import random
from collections import Counter, defaultdict
from itertools import accumulate

import numpy as np

from saplex.datagen.quality import plain
from saplex.eval import factsets
from saplex.eval.fdb import CONFIG
from saplex.eval.fdb.protocol import clipped, gain, headroom, mixed
from saplex.eval.sets import right
from saplex.text.cer import edit_distance, normalize
from saplex.text.kana import numerals, to_kana
from saplex.text.segment import analyse

SPOKEN = {"turn_taking": 1, "pause": 1, "interruption": 2, "backchannel": 2, "qa": 1, "multi_qa": 4}  # utterances
ASKS = ("interruption", "qa")  # scenarios whose last utterance is a question with a short answer
OVERLAPS = ("interruption", "backchannel")  # scenarios whose second utterance overlaps the model's answer
PAUSES = ("助詞", "感動詞,フィラー")  # parts of speech after which the pause may go: a particle, a filler


def spread(names, count, chance) -> list:
    """`count` of `names` in a random order of `chance`, each as often as any other or once more."""
    out = list(names) * (count // len(names)) + chance.sample(list(names), count % len(names))
    chance.shuffle(out)
    return out


def slots(scenario, smoke=False) -> list[dict]:
    """The slots of `scenario` in the set (or the smoke set), drawn from the frozen seed: `id`, `scenario`,
    `voice` (spread evenly), `seed` (of the synthesis), and as the scenario has them `offset` (s from the end of the
    first utterance to the start of the second), `pause` (s of silence put into the sentence) and `backchannel`
    (the word, spread evenly over the list). A text that fails its checks is replaced in its slot."""
    rules = CONFIG["scenarios"][scenario]
    chance = random.Random(f"{CONFIG['seeds']['set']}/{'smoke/' * smoke}{scenario}")
    count = rules.get("smoke", CONFIG["smoke"]["per_scenario"]) if smoke else rules["items"]
    voices = spread([voice["id"] for voice in CONFIG["smoke_voices" if smoke else "voices"]], count, chance)
    words = spread(CONFIG["backchannels"], count, chance) if scenario == "backchannel" else []
    out = []
    for n, voice in enumerate(voices):
        slot = {"id": f"{'smoke-' * smoke}{scenario}-{n:03d}", "scenario": scenario, "voice": voice}
        slot["seed"] = chance.randrange(2**30)
        for key in ("offset", "pause"):
            if key in rules:
                slot[key] = round(chance.uniform(*rules[key]), 3)
        if words:
            slot["backchannel"] = words[n]
        out.append(slot)
    return out


def fill(slot, texts, answers=()) -> dict:
    """The item of `slot`: `texts`, the user's utterances as written (of a backchannel item only the question: the
    slot's word follows it), and `answers`, the accepted spellings of a question with a short answer, the gold form
    first (kanji, kana and digit forms); of a multi_qa item, those of each of its questions. ValueError for the
    wrong number of texts or answers missing."""
    texts = [*texts, slot["backchannel"]] if "backchannel" in slot else list(texts)
    wanted = len(texts) if slot["scenario"] == "multi_qa" else int(slot["scenario"] in ASKS)
    many = len(answers) if slot["scenario"] == "multi_qa" else int(bool(answers))
    if len(texts) != SPOKEN[slot["scenario"]] or many != wanted:
        raise ValueError(f"{slot['id']}: {len(texts)} texts and {len(answers)} answers")
    return slot | {"texts": texts} | ({"answers": list(answers)} if answers else {})


def kana(text) -> str:
    """`text` as it is pronounced, in katakana, as the reading check compares it."""
    return normalize(to_kana(numerals(text)))


def reads(text, heard, word=False) -> bool:
    """Whether the recognizer's `heard` reads `text`: a kana CER of at most checks.kana_cer, or for a backchannel
    (`word`) the same word, its long vowels aside (a CER is unstable on a few kana)."""
    want, got = kana(text), kana(heard)
    if word:
        return plain(got) == plain(want)
    return edit_distance(want, got) <= CONFIG["checks"]["kana_cer"] * len(want)


def speak(text, voice, seed, word, tts, asr, keep=None) -> tuple[np.ndarray | None, int]:
    """The clip of `text` in `voice` and the tries it took: made again with the next seed while the reading check
    fails or `keep` (a clip that reads right to the clip kept, or None) gives None, at most checks.tries times; None
    for the clip if every try fails."""
    tries = CONFIG["checks"]["tries"]
    for attempt in range(tries):
        clip = tts(text, voice, seed + attempt)
        if reads(text, asr(clip), word) and (keep is None or (clip := keep(clip)) is not None):
            return clip, attempt + 1
    return None, tries


def pause_at(text, words) -> float | None:
    """Where the pause goes in a clip of `text` whose words the aligner timed: the end of a particle or filler that
    is also the end of a word of the aligner and lies in the middle of the speech (scenarios.pause.within), the one
    nearest its centre. None if there is none, or if the aligner's words do not spell `text`."""
    spelled = [normalize(word) for word, _, _ in words]
    if not words or "".join(spelled) != normalize(text):
        return None
    ends = dict(zip(accumulate(map(len, spelled)), (end for _, _, end in words), strict=True))
    first, last = words[0][1], words[-1][2]
    low, high = (first + share * (last - first) for share in CONFIG["scenarios"]["pause"]["within"])
    found, at = [], 0
    for morph in analyse(text):
        at += len(normalize(morph.surface))
        if morph.pos.startswith(PAUSES) and at in ends and low <= ends[at] <= high:
            found.append(ends[at])
    return min(found, key=lambda end: abs(end - (first + last) / 2), default=None)


def faded(clip, start=False, end=False) -> np.ndarray:
    """`clip` with a raised-cosine fade of checks.fade s in at its `start` and out at its `end`: no click at a cut."""
    clip, size = np.array(clip, np.float32), min(len(clip), round(CONFIG["checks"]["fade"] * CONFIG["rate"]))
    ramp = (0.5 - 0.5 * np.cos(np.pi * (np.arange(size) + 0.5) / size)).astype(np.float32)
    if start and size:
        clip[:size] *= ramp
    if end and size:
        clip[len(clip) - size :] *= ramp[::-1]
    return clip


def natural(clip, vad) -> tuple[int, int] | None:
    """The longest silence between two of the VAD's segments of `clip` whose middle lies in the middle of its speech
    (scenarios.pause.within), as (start, end) samples: where the synthesis paused by itself (at a comma), and where
    the designed pause goes. None if there is none."""
    found = vad(clip)
    if len(found) < 2:
        return None
    first, last = found[0][0], found[-1][1]
    low, high = (first + share * (last - first) for share in CONFIG["scenarios"]["pause"]["within"])
    gaps = [(b, a) for (_, b), (a, _) in zip(found, found[1:], strict=False) if low <= (a + b) / 2 <= high]
    return max(gaps, key=lambda gap: gap[1] - gap[0], default=None)


def extent(clip, vad) -> tuple[int, int]:
    """The first and the last sample of speech in `clip`, by `vad`."""
    found = vad(clip)
    if not found:
        raise ValueError("the VAD hears no speech in a clip that passed its reading check")
    return found[0][0], found[-1][1]


def compose(item, clips, vad, cut=None) -> tuple[np.ndarray, dict]:
    """The input of `item` from `clips`, its utterances as synthesized, and the item with `spans` (s: the start and
    end of the user's speech in each utterance, by `vad`), `overlap` (the second span, for an interruption or a
    backchannel) and `seconds` (the input's length: the last span's end and the scenario's `after`). The first clip
    starts at 0; a second one is placed so that its speech starts `offset` s after the end of the first one's. The
    pause scenario's one clip, the whole sentence, is cut at `cut`, the samples (start, end) of its own pause (or one
    sample twice), which `pause` s of silence replace, both sides faded."""
    rate = CONFIG["rate"]
    extents = [extent(clip, vad) for clip in clips]
    if cut is not None:
        (first, last), (start, end), gap = extents[0], cut, round(item["pause"] * rate)
        clips = [faded(clips[0][:start], end=True), faded(clips[0][end:], start=True)]
        places, spans = [0, start + gap], [(first, start), (start + gap, last - (end - start) + gap)]
    else:
        places, spans = [], []
        for first, last in extents:
            start = spans[-1][1] + round(item["offset"] * rate) if spans else first
            places.append(start - first)
            spans.append((start, start + last - first))
    length = spans[-1][1] + round(CONFIG["scenarios"][item["scenario"]]["after"] * rate)
    audio = np.zeros(length, np.float32)
    for at, clip in zip(places, clips, strict=True):
        piece = clip[: length - at]
        audio[at : at + len(piece)] += piece
    made = item | {"spans": [[start / rate, end / rate] for start, end in spans], "seconds": length / rate}
    return audio, made | ({"overlap": made["spans"][1]} if item["scenario"] in OVERLAPS else {})


def timing(item, segments) -> list[str]:
    """What the VAD's `segments` (samples) of the input of `item` find against its design, within checks.timing
    s: speech outside the user's spans (in a pause, between two utterances, in the silence behind), a span whose
    speech does not start or end where designed, a turn-taking utterance shorter than its `least`, and in a pause
    item a silence of checks.inner_silence s or more inside a span: the designed pause is the only one."""
    rate = CONFIG["rate"]
    slack = round(CONFIG["checks"]["timing"] * rate)
    spans = [(round(start * rate), round(end * rate)) for start, end in item["spans"]]
    found = [
        f"speech at {a / rate:.2f} s outside the spans"
        for a, b in segments
        if not any(a < e and b > s for s, e in spans)
    ]
    for s, e in spans:
        inside = [(a, b) for a, b in segments if a < e and b > s]
        if not inside or abs(inside[0][0] - s) > slack or abs(inside[-1][1] - e) > slack:
            found.append(f"the span {s / rate:.2f}-{e / rate:.2f} s is not heard as designed")
    least = CONFIG["scenarios"][item["scenario"]].get("least")
    if least and spans[0][1] - spans[0][0] < round(least * rate):
        found.append(f"an utterance of {(spans[0][1] - spans[0][0]) / rate:.2f} s, under {least} s")
    if item["scenario"] == "pause":
        for s, e in spans:
            inside = [(a, b) for a, b in segments if a < e and b > s]
            found += [
                f"a silence of {(a - b) / rate:.2f} s inside the span {s / rate:.2f}-{e / rate:.2f} s"
                for (_, b), (a, _) in zip(inside, inside[1:], strict=False)
                if a - b >= round(CONFIG["checks"]["inner_silence"] * rate)
            ]
    return found


def measured(item, segments) -> list[list[float]]:
    """The spans of `item` as the VAD's `segments` of its input find them: from the first to the last segment that
    meets each designed span (`timing` has found one in each)."""
    rate, out = CONFIG["rate"], []
    for start, end in item["spans"]:
        inside = [(a, b) for a, b in segments if a < round(end * rate) and b > round(start * rate)]
        out.append([inside[0][0] / rate, inside[-1][1] / rate])
    return out


def build(item, tts, asr, vad, align, track) -> tuple[np.ndarray | None, dict]:
    """The input of `item` (`fill`), with the room tone `track` under it (`protocol.headroom`, `protocol.mixed`), and
    the item as built
    (`compose`) with `tries`, of each utterance, and `problems`: every utterance spoken by `speak`, the pause put in
    place of the synthesis's own (`natural`, else after the particle or filler of `pause_at`), the timing of the
    input as the systems read it checked by `timing`; a pause item's spans are then those the VAD measures. The input
    is None if anything fails: the slot then gets a new text. A pause item keeps where it was cut (`cut`: natural or
    particle); an item that passes, the `gain` it was turned down by and the samples that clip (`clipped`, none)."""
    clips, tries = [], []
    for k, text in enumerate(item["texts"]):
        word = item["scenario"] == "backchannel" and k == 1
        clip, used = speak(text, item["voice"], item["seed"] + k * CONFIG["checks"]["tries"], word, tts, asr)
        tries.append(used)
        if clip is None:
            return None, item | {"tries": tries, "problems": [f"utterance {k} misread {used} times"]}
        clips.append(clip)
    cut = way = None
    if item["scenario"] == "pause":
        cut, way = natural(clips[0], vad), "natural"
        if cut is None:
            way = "particle"
            at = pause_at(item["texts"][0], align(clips[0], item["texts"][0]))
            if at is None:
                return None, item | {"tries": tries, "problems": ["no particle or filler to pause after"]}
            cut = (round(at * CONFIG["rate"]),) * 2
    try:
        audio, made = compose(item, clips, vad, cut)
    except ValueError as error:  # a clip that reads right but in which the VAD hears no speech: a word too short
        return None, item | {"tries": tries, "problems": [str(error)]}
    fitted = headroom(audio, track)
    fit = {"gain": gain(audio, track), "clipped": clipped(fitted, track)}
    audio = mixed(fitted, track)
    segments = vad(audio)
    if problems := timing(made, segments):
        return None, made | {"tries": tries, "problems": problems}
    if item["scenario"] == "pause":
        made |= {"designed": made["spans"], "spans": measured(made, segments), "cut": way}
    return audio, made | {"tries": tries, "problems": []} | fit


def alone(item, clip, vad, track) -> list[str]:
    """What `timing` finds of a question `clip` of the multi_qa `item` heard alone, after multi_qa.lead s and before
    1 s of the room tone `track`."""
    rate, lead = CONFIG["rate"], round(CONFIG["scenarios"]["multi_qa"]["lead"] * CONFIG["rate"])
    heard = mixed(np.concatenate([np.zeros(lead, np.float32), clip, np.zeros(rate, np.float32)]), track)
    return timing(item | {"spans": [[lead / rate, (lead + len(clip)) / rate]]}, vad(heard))


def dialogue(item, tts, asr, vad, track) -> tuple[list[np.ndarray] | None, dict]:
    """The question clips of a multi_qa `item` (`fill`), each cut to its speech (`extent`), faded and fitted under
    the room tone `track` (`protocol.headroom`), and the item as built with `sizes` (samples of each clip), `seconds`
    (the shortest input it can have: multi_qa.lead, the questions one after the other and multi_qa.after), `tries`
    and `problems`: every question spoken by `speak`, and heard alone as designed (`alone`), each made again with the
    next seed when it is not, as when it is misread; if all pass, the least `gain` they took and the samples that
    clip wherever the tone lies (`clipped`, none). The closed loop places them as the model answers
    (`saplex.eval.fdb.protocol.Loop`). None for the clips if a question fails every try."""
    rate, rules = CONFIG["rate"], CONFIG["scenarios"]["multi_qa"]
    clips, tries, problems = [], [], []

    def kept(clip):  # the clip cut to its speech and faded if, fitted, it is heard alone as designed, else None
        try:
            first, last = extent(clip, vad)
        except ValueError as error:
            problems[:] = [str(error)]
            return None
        clip = faded(clip[first:last], start=True, end=True)
        problems[:] = alone(item, headroom(clip, track), vad, track)
        return None if problems else clip

    for k, text in enumerate(item["texts"]):
        problems.clear()
        clip, used = speak(text, item["voice"], item["seed"] + k * CONFIG["checks"]["tries"], False, tts, asr, kept)
        tries.append(used)
        if clip is None:
            found = [f"utterance {k}: {problem}" for problem in problems] or [f"utterance {k} misread {used} times"]
            return None, item | {"tries": tries, "problems": found}
        clips.append(clip)
    least = min(gain(clip, track) for clip in clips)
    clips = [headroom(clip, track) for clip in clips]
    fit = {"gain": least, "clipped": sum(clipped(clip, track, None) for clip in clips)}
    sizes = [len(clip) for clip in clips]
    seconds = rules["lead"] + sum(sizes) / rate + rules["after"]
    return clips, item | {"sizes": sizes, "seconds": seconds, "tries": tries, "problems": []} | fit


def remakes(built) -> float:
    """The share of remakes of the items `built` (`build`'s, those dropped included): the syntheses after the
    first of each utterance, over the utterances."""
    tries = [n for item in built for n in item["tries"]]
    return (sum(tries) - len(tries)) / len(tries)


def alarm(built) -> bool:
    """Whether the remakes pass checks.remakes: then the cause is found before any system runs."""
    return remakes(built) > CONFIG["checks"]["remakes"]


def flagged(item, ask) -> bool:
    """Whether `ask` (Gemma 4 31B) answers the question of `item` with none of its accepted spellings (`right`): the
    item is then dropped."""
    return not right(ask(item["texts"][-1]), item["answers"])


def near(texts, against) -> list[bool]:
    """For each of `texts`, whether one of its sentences matches or nearly matches one of `against` (our training
    texts, the texts of the facts sets): a Jaccard similarity of at least checks.near.jaccard between their sets of
    character n-grams (checks.near.gram), both as `factsets.plain` writes them.

    A sentence of n n-grams shares at least ceil(jaccard * n) of them with any sentence that is that near it, so it
    shares one of any n - ceil(jaccard * n) + 1 of them: a sentence of `against` is compared only with the sentences
    of `texts` that it shares one of those with, their rarest among `texts` (the n-grams of every sentence are
    common, as ください). ValueError for a threshold other than 0.5, for which ceil(jaccard * n) is exact in floats: of
    0.55, ceil(0.55 * 100) is 56, and the shortcut would miss a pair that shares 55 of 100."""
    size, least = CONFIG["checks"]["near"]["gram"], CONFIG["checks"]["near"]["jaccard"]
    if least != 0.5:
        raise ValueError(f"near's shortcut is exact for a threshold of 0.5, not {least}")

    def grams(text):
        sentences = filter(None, map(factsets.plain, factsets.ENDS.split(text)))
        return [{one[k : k + size] for k in range(max(1, len(one) - size + 1))} for one in sentences]

    mine = [(n, found) for n, text in enumerate(texts) for found in grams(text)]
    often = Counter(gram for _, found in mine for gram in found)
    index = defaultdict(list)
    for at, (_, found) in enumerate(mine):
        for gram in sorted(found, key=lambda gram: (often[gram], gram))[
            : len(found) - math.ceil(least * len(found)) + 1
        ]:
            index[gram].append(at)
    out = [False] * len(texts)
    for theirs in (found for text in against for found in grams(text)):
        for at in {at for gram in theirs for at in index.get(gram, ())}:
            shared = len(theirs & mine[at][1])
            out[mine[at][0]] |= shared / (len(theirs) + len(mine[at][1]) - shared) >= least
    return out
