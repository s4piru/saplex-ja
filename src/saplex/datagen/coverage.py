"""Coverage sentences (task M1-10; docs/spec/05-talker.md, "Coverage"): sentences for the agent's voice that hold
the tokens the talker has to read.

The targets are tokens of the thinker's vocabulary (`docs/decisions/0037-coverage-targets.md`). The generator
writes one sentence for EACH targets; a sentence is kept if it passes the filter of a reply and holds one of its
targets as a token. The sentences are asked for in rounds, and every round asks first for the targets that the
kept sentences hold least often. `run` is the job on a GPU; the rest needs the dictionary only.
"""

import json
import random
import time
from collections import Counter
from pathlib import Path

from saplex.datagen.filters import ReplySpec, accept_reply, keep_reply
from saplex.datagen.schema import Utterance
from saplex.text import charset, mask
from saplex.text.segment import TAGGER, analyse

EACH = 2  # targets of a sentence
SENTENCES = 8  # of a script: a record of about a minute
ROUND, ROUNDS = 5000, 8  # sentences asked for in a round, and the rounds at most
MOST = 128  # rows of a batch: the generator is alone on the GPU
ASK = (
    "音声で話すエーアイの「サプ」が、相手に話している文を一つ書いてください。\n"
    "次のものを全部、文の中に使います。\n{words}\n"
    "です・ます調の自然な話し言葉で、二十字から五十字くらいの一文にします。\n"
    "書いた文はそのまま声に出して読まれます。ひらがな、カタカナ、漢字、句読点だけを使います。\n"
    "アルファベット、算用数字、記号、絵文字、かっこは使いません。数字は漢数字で書きます。\n"
    "文だけを一行で書きます。説明は書きません。"
)
WORD = {False: "・「{}」という言葉", True: "・漢字の「{}」が入った言葉"}  # by whether the target is one kanji


def targets(tokens) -> dict[int, str]:
    """The tokens to cover, by id (`tokens`: the bytes of the thinker's ordinary tokens): a kanji of the first
    level of JIS X 0208 alone, or several characters with a kanji that the dictionary knows as one word. The
    vocabulary also holds Chinese words written with the allowed characters; the dictionary does not know them."""
    found = {}
    for token, data in sorted(tokens.items()):
        text, rest = mask.split(data)
        if rest or not charset.KANJI.intersection(text) or not charset.ALLOWED.issuperset(text):
            continue
        if charset.PUNCTUATION.intersection(text):
            continue
        words = TAGGER(text)
        if text in charset.LEVEL1 if len(text) == 1 else len(words) == 1 and not words[0].is_unk:
            found[token] = text
    return found


def japanese_tokens(tokens) -> list[int]:
    """The ids of the tokens that are text of allowed characters alone: what a reply can be written with."""
    parts = {token: mask.split(data) for token, data in tokens.items()}
    return [token for token, (text, rest) in parts.items() if text and not rest and charset.ALLOWED.issuperset(text)]


def assign(wanted, seen, count, seed) -> list[list[int]]:
    """The targets of `count` sentences, EACH a sentence, from the ids `wanted`: the targets that `seen` counts
    least often first, every target once before any comes again."""
    rng = random.Random(seed)
    order = sorted(wanted, key=lambda token: (seen[token], rng.random()))
    return [[order[n % len(order)] for n in range(EACH * k, EACH * k + EACH)] for k in range(count)]


def ask(words) -> list[dict]:
    """The conversation that asks the generator for one sentence with the targets `words`."""
    lines = "\n".join(WORD[len(word) == 1].format(word) for word in words)
    return [{"role": "user", "content": ASK.format(words=lines)}]


def reason(text, ids, wanted, spec) -> str:
    """Why the sentence `text` with the thinker's ids `ids` is not kept ("" if it is): `cut` (the generator did
    not end it), a rule of the reply filter (`saplex.datagen.filters`), or `target`: none of `wanted` is one of
    its tokens."""
    if text is None:
        return "cut"
    return accept_reply(text, ids, spec)[1] or ("" if set(wanted).intersection(ids) else "target")


def manifest(name, text, ids, wanted, tokens) -> list[dict]:
    """One row for every token of the sentence that is a target (`wanted`: the targets by id): the `id` of the
    sentence, `token`, `target`, the `word` of the dictionary that the target lies in with its `reading` in this
    sentence, and the sentence as `context`."""
    rows, data, morphs = [], b"", analyse(text)
    for token in ids:
        start = len(data.decode(errors="ignore"))
        data += tokens[token]
        if token in wanted:
            inside = [m for m in morphs if m.start < start + len(wanted[token]) and start < m.end]
            row = {"id": name, "token": token, "target": wanted[token], "word": "".join(m.surface for m in inside)}
            rows.append(row | {"reading": "".join(m.reading for m in inside), "context": text})
    return rows


def coverage(wanted, sentences, least=(1, 3)) -> dict:
    """How many of the ids `wanted` the `sentences` (lists of ids) hold: `tokens`, the number of ids, and for
    every n of `least` the ids that occur n times or more."""
    seen = Counter(token for ids in sentences for token in ids)
    return {"tokens": len(set(wanted))} | {n: sum(seen[token] >= n for token in set(wanted)) for n in least}


def render(folder, kept=None) -> str:
    """The table of what the sentences of the text run in `folder` (see `save`) cover; with `kept`, the ids of
    the sentences in the records, of these alone. A reading is one that the dictionary gives a kanji's word."""
    from saplex.cloud.japanese import share, table
    from saplex.cloud.voice_bank import lines

    listed = json.loads(Path(folder, "targets.json").read_text(encoding="utf-8"))
    wanted = {int(token): text for token, text in listed["targets"].items()}
    spoken = [row for row in lines(folder, 10**9) if kept is None or row["id"] in kept]
    sentences, ids = [row["ids"] for row in spoken], {row["id"] for row in spoken}
    heard = {}
    for line in Path(folder, "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] in ids and len(row["target"]) == 1:
            heard.setdefault(row["token"], set()).add(row["reading"])
    kanji = [token for token, text in wanted.items() if len(text) == 1]
    sets = (("Kanji of the first level", kanji), ("Words with a kanji", set(wanted) - set(kanji)))
    rows = [
        [name, found["tokens"], share(found[1], found["tokens"]), share(found[3], found["tokens"])]
        for name, found in (
            (name, coverage(tokens, sentences)) for name, tokens in (*sets, ("All", listed["vocabulary"]))
        )
    ]
    several = sum(len(readings) >= 2 for readings in heard.values())
    return (
        table([f"Tokens of the thinker in {len(sentences)} sentences", "Tokens", "In a sentence", "In three"], rows)
        + f"\n{share(several, len(kanji))} of the kanji are heard in words with two readings or more.\n"
    )


def write(tok, gtok, tokens, wanted, count, seed, generate) -> tuple[list, list, list, dict]:
    """`count` sentences at most, in rounds: the kept sentences as `(Utterance, targets asked for)`, the rows of
    `readings.jsonl` (as `saplex.datagen.textgen.dialogues` gives them, by the number of the sentence), the
    sentences that were not kept and the count of every outcome. `generate(step, rows)` gives the ids that the
    generator writes after each prompt of `rows` (step `sentence` or `reading`); a round that the deadline cuts
    ends the writing."""
    from saplex.datagen import textgen

    spec, seen, kept, fixed, rejects, counts = ReplySpec(tokens), Counter(), [], [], [], Counter()

    def readings(conversations):
        rows = generate("reading", [textgen.simulator_ids(gtok, messages) for messages in conversations])
        return [textgen.utterance(gtok, row) or "" for row in rows]

    for number in range(ROUNDS):
        asked = assign(wanted, seen, min(ROUND, count - len(kept)), 1000 * seed + number)
        if not asked:
            break
        try:
            prompts = [textgen.simulator_ids(gtok, ask([wanted[token] for token in one])) for one in asked]
            texts = [textgen.utterance(gtok, row) for row in generate("sentence", prompts)]
            ids = [None if text is None else tok(text)["input_ids"] for text in texts]
            reasons = [reason(*one, spec) for one in zip(texts, ids, asked, strict=True)]
            passed = [n for n, why in enumerate(reasons) if not why]
            read = dict(zip(passed, textgen.read([texts[n] for n in passed], readings), strict=True))
        except TimeoutError:
            break
        for n, why in enumerate(reasons):
            # Compared again, one by one: a sentence of this round that was kept may have made this one a duplicate.
            why = why or ("" if read[n] else "reading") or accept_reply(texts[n], ids[n], spec)[1]
            counts[why or "kept"] += 1
            if why:
                rejects.append({"reason": why, "text": texts[n], "targets": [wanted[token] for token in asked[n]]})
                continue
            keep_reply(texts[n], ids[n], spec)
            kana, spans = read[n]
            fixed += [{"sentence": len(kept), "span": span, "reading": given} for span, given, _ in spans]
            kept.append((Utterance("agent", texts[n], kana, ids[n], "statement", ""), asked[n]))
            seen.update(token for token in set(ids[n]) if token in wanted)
    return kept, fixed, rejects, dict(counts)


def save(out, kept, fixed, wanted, tokens, result, rejects):
    """Write the files of a run below `out`, as `saplex.cloud.voice_bank.lines` reads them: `scripts/<run>-NNNN.jsonl`
    with SENTENCES sentences each and `readings.jsonl`; and `manifest.jsonl` (see `manifest`; the id of a sentence
    is the id of its row, `NNNN-TT`), `targets.json` (the targets by id, and the ids of `japanese_tokens`),
    `result.json` and `rejects.json`."""
    run = Path(out).name
    Path(out, "scripts").mkdir()
    rows, lines = [], []
    for start in range(0, len(kept), SENTENCES):
        part = kept[start : start + SENTENCES]
        text = "".join(one.to_json() + "\n" for one, _ in part)
        Path(out, "scripts", f"{run}-{start // SENTENCES:04d}.jsonl").write_text(text, encoding="utf-8")
        for turn, (one, _) in enumerate(part):
            name = f"{start // SENTENCES:04d}-{turn:02d}"
            rows += manifest(name, one.display, one.token_ids, wanted, tokens)
    for row in fixed:
        script, turn = divmod(row["sentence"], SENTENCES)
        lines.append({"family": f"{run}-{script:04d}", "turn": turn, "span": row["span"], "reading": row["reading"]})
    for name, content in (("readings", lines), ("manifest", rows)):
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in content)
        Path(out, f"{name}.jsonl").write_text(text, encoding="utf-8")
    listed = {"targets": wanted, "vocabulary": japanese_tokens(tokens)}
    for name, content in (("result", result), ("rejects", rejects), ("targets", listed)):
        Path(out, f"{name}.json").write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")


def run(out, commit, deadline, lock, count, seed, stand_in) -> dict:
    """Write `count` coverage sentences at most below `out` (see `save`) and return the numbers of the run. The
    generator is alone on the GPU; with `stand_in` it is a small random model on the CPU."""
    import torch

    from saplex.cloud import japanese, volume
    from saplex.datagen import textgen

    started = time.time()
    textgen.verify(lock)
    tokens, tok = japanese.vocabulary(), japanese.tokenizer()
    wanted = targets(tokens)
    volume.check_deadline(deadline)
    simulator, gtok = textgen.load_simulator(stand_in)
    loaded, steps, calls = time.time(), {"sentence": {}, "reading": {}}, []
    settings = {"sentence": textgen.SIMULATOR | {"max_new_tokens": 72}, "reading": textgen.READING}

    def generate(step, rows):
        def batch(part):
            calls.append(len(part))
            torch.manual_seed(1_000_000 * seed + len(calls))
            return japanese.generate(simulator, gtok, part, **settings[step])

        ids, numbers = japanese.batched(rows, batch, deadline, textgen.TURN_END, textgen.PAD, MOST)
        print(f"{step}: {len(rows)} rows in {numbers['seconds']:.1f} s", flush=True)
        for name, value in numbers.items():
            before = steps[step].get(name, 0)
            steps[step][name] = max(before, value) if name in ("batch", "peak") else before + value
        return ids

    kept, fixed, rejects, counts = write(tok, gtok, tokens, wanted, count, seed, generate)
    sentences = [one.token_ids for one, _ in kept]
    kanji = [token for token, text in wanted.items() if len(text) == 1]
    result = {
        "run": Path(out).name,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "gen": {"simulator": volume.MODELS[textgen.GEMMA], "tokenizer": volume.MODELS[japanese.REPO]},
        "seed": seed,
        "counts": counts,
        "sentences": len(kept),
        "coverage": {
            "kanji": coverage(kanji, sentences),
            "words": coverage(set(wanted) - set(kanji), sentences),
            "vocabulary": coverage(japanese_tokens(tokens), sentences),
        },
        "steps": steps,
        "seconds": {"load": loaded - started, "job": time.time() - started},
    }
    save(out, kept, fixed, wanted, tokens, result, rejects)
    commit()
    for one, asked in kept[:8]:
        print(f"{[wanted[token] for token in asked]}: {one.display}")
    for reject in rejects[:12]:
        print(f"not kept, {reject['reason']}, {reject['targets']}: {reject['text']}")
    return result
