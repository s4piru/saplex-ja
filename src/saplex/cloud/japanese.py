"""The probe of the frozen thinker's Japanese (task M0-12): what the jobs of scripts/probe_japanese.py run.

Step 1 transcribes Common Voice clips through the original audio encoder and counts the character errors. Step 2
collects replies to user messages under the Japanese persona. Step 3 answers questions that need a proper name or a
number, without and with the content mask of design-plan 4.4. Every text is written greedily, as the model card
evaluates the model.

Nothing here imports the provider's client. torch, transformers, soundfile and soxr (the extra `thinker`) are
imported inside the functions that run in a container.
"""

import functools
import hashlib
import io
import json
import resource
import time
import unicodedata
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from saplex import locks
from saplex.cloud import volume
from saplex.text import charset, mask
from saplex.text.cer import cer, edit_distance, normalize

REPO = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
END, PAD, AUDIO = 151_645, 151_643, 151_675  # <|im_end|>, <|endoftext|> and <|audio_pad|>
IDS = 151_676  # the ids of the tokenizer
ROWS = 152_064  # the rows of the embedding table and of the LM head; the last 388 belong to no token
NEW_TOKENS = 128  # the longest text the thinker may write
FIRST, MOST = 8, 32  # the rows of the first batch of a step, and of its largest batch
PACKAGES = ("torch", "transformers", "tokenizers", "numpy", "soundfile", "soxr")


def audio_tokens(frames) -> int:
    """The placeholders that the thinker needs for a clip of `frames` mel frames (100 a second).

    The formula of `_get_feat_extract_output_lengths` in transformers 5.12.1, processing_qwen3_omni_moe.py.
    """
    rest = (frames % 100 - 1) // 2 + 1
    return ((rest - 1) // 2 + 1 - 1) // 2 + 1 + frames // 100 * 13


def asr_prompt(placeholders) -> str:
    """The prompt of the model card for speech recognition: no system message, the audio, then the request."""
    audio = "<|audio_start|>" + "<|audio_pad|>" * placeholders + "<|audio_end|>"
    return f"<|im_start|>user\n{audio}Transcribe the Japanese audio into text.<|im_end|>\n<|im_start|>assistant\n"


def chat_prompt(persona, text) -> str:
    """What the chat template of the model makes of a system message and one user message."""
    return f"<|im_start|>system\n{persona}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


def spread(items, count) -> list:
    """`count` of `items` at equal distances, the first one among them; all of them if there are no more."""
    return items[:: max(1, len(items) // count)][:count]


def batch_size(free, used, rows, most) -> int:
    """The rows of the batches after the first one: as many as fit into 80% of the `free` bytes when the `rows`
    rows of the first batch needed `used` bytes; at least one, at most `most`."""
    return most if used <= 0 else max(1, min(most, int(0.8 * free * rows / used)))


def snapshot() -> Path:
    """The directory of the thinker's files in the cache on the model volume."""
    return Path(volume.HF_HOME, "hub", "models--" + REPO.replace("/", "--"), "snapshots", volume.MODELS[REPO])


def verify(lock, weights, repo=REPO):
    """Raise unless the files of the thinker on the model volume are the ones that the lock file `lock` pins
    (spec 01, Locks): all of them with `weights`, without it all but the weights. `repo` names another model."""
    prefix = str(volume.snapshot(repo).relative_to(volume.MOUNT))
    files = {f"below {prefix}": lambda name: name.startswith(prefix) and (weights or not name.endswith(".safetensors"))}
    volume.verify(lock, files)


def vocabulary() -> dict[int, bytes]:
    """The bytes of the thinker's ordinary tokens by id, from its snapshot on the model volume. Raises unless
    their counts are the ones that the content mask was worked out on."""
    tokens = mask.token_bytes(json.loads((snapshot() / "vocab.json").read_text(encoding="utf-8")))
    if (census := mask.census(tokens)) != mask.CENSUS:
        raise RuntimeError(f"the vocabulary has {census}, expected {mask.CENSUS}")
    return tokens


def tokenizer():
    """The tokenizer of the thinker from the cache on the model volume, checked against the ids of this module."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(REPO, revision=volume.MODELS[REPO])
    tok.padding_side = "left"  # a reply follows its prompt at once; the processor of the model pads text this way
    special = [tok.convert_tokens_to_ids(token) for token in ("<|im_end|>", "<|endoftext|>", "<|audio_pad|>")]
    if not tok.is_fast or len(tok) != IDS or special != [END, PAD, AUDIO]:
        raise RuntimeError(f"the tokenizer has {len(tok)} ids and {special} for the three special tokens")
    return tok


def load(stand_in):
    """The thinker, its tokenizer and its feature extractor from the cache on the model volume.

    Only the thinker class is loaded, in bf16, and moved to the GPU. With `stand_in` the thinker is a small one with
    random weights on the CPU, built from the configuration of the real one: it writes nonsense through the same
    code.
    """
    import torch
    from transformers import WhisperFeatureExtractor
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeThinkerConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeThinkerForConditionalGeneration as Thinker,
    )

    revision, tok = volume.MODELS[REPO], tokenizer()
    extractor = WhisperFeatureExtractor.from_pretrained(REPO, revision=revision)
    if stand_in:
        torch.manual_seed(0)
        small = Qwen3OmniMoeThinkerConfig.from_pretrained(REPO, revision=revision).to_dict()
        small["text_config"] |= {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4}
        small["text_config"] |= {"num_key_value_heads": 2, "head_dim": 16, "moe_intermediate_size": 32}
        small["text_config"] |= {"num_experts": 4, "num_experts_per_tok": 2}
        small["audio_config"] |= {"d_model": 64, "encoder_layers": 2, "encoder_attention_heads": 4}
        small["audio_config"] |= {"encoder_ffn_dim": 128, "downsample_hidden_size": 32, "output_dim": 64}
        small["vision_config"] |= {"hidden_size": 32, "depth": 1, "num_heads": 2, "intermediate_size": 64}
        small["vision_config"] |= {"out_hidden_size": 64, "deepstack_visual_indexes": []}
        # torch 2.8 has the grouped matrix product of the default experts implementation for a GPU only.
        thinker = Thinker(Qwen3OmniMoeThinkerConfig.from_dict(small, experts_implementation="eager"))
    else:
        thinker, report = Thinker.from_pretrained(
            REPO, revision=revision, dtype=torch.bfloat16, output_loading_info=True
        )
        # The checkpoint also holds Qwen's own talker and its vocoder. Nothing of the thinker may be absent.
        other = {key.split(".")[0] for key in report["unexpected_keys"]} - {"talker", "code2wav"}
        absent = sorted(report["missing_keys"]) + [str(key) for key in report["mismatched_keys"]]
        if absent or other:
            raise RuntimeError(f"the thinker did not load whole: {len(absent)} keys, {absent[:3]}; unused {other}")
        thinker.to("cuda")
    if thinker.lm_head.weight.shape[0] != ROWS:
        raise RuntimeError(f"the LM head has {thinker.lm_head.weight.shape[0]} rows, expected {ROWS}")
    return thinker.requires_grad_(False).eval(), tok, extractor


def content_mask(tokens):
    """The content mask of design-plan 4.4 over the logits: a function from the ids written so far to the rows
    that may not come next. `tokens` are the bytes of the vocabulary; the rows are worked out once for each open
    character."""
    import torch

    @functools.cache
    def rows(tail):
        banned = torch.ones(ROWS, dtype=torch.bool)
        banned[mask.allowed_ids(tokens, tail, END)] = False
        return banned

    return lambda written: rows(mask.split(mask.reply_bytes(tokens, written, END))[1])


def generate(thinker, tok, prompts, audio=None, banned=None, **settings) -> list[list[int]]:
    """The ids that the thinker writes after each of `prompts`: the most likely id each time, until END or for
    NEW_TOKENS ids. A row that has ended is filled with PAD.

    `prompts` are texts, or lists of ids that are not tokenized again. `audio` holds the features of the clips
    whose placeholders the prompts have. `banned` is what `content_mask` returned: with it no id is written that
    the mask does not allow. `settings` replace those of `generate` below: sampling, the limit, or the ids that
    end and fill a row of another model than the thinker.
    """
    text = isinstance(prompts[0], str)
    enc = (
        tok(prompts, return_tensors="pt", padding=True)
        if text
        else tok.pad({"input_ids": prompts}, return_tensors="pt")
    )
    enc = enc.to(thinker.device)
    width = enc["input_ids"].shape[1]  # the prompts are padded on the left, so every reply starts here

    def masked(ids, scores):  # the prompt with what was written so far, and the logits of the next id
        for row, written in enumerate(ids[:, width:].tolist()):
            scores[row, banned(written).to(scores.device)] = float("-inf")
        return scores

    # The checkpoint sets none of these for the thinker, and the default of the library is 20 new ids.
    settings = {"max_new_tokens": NEW_TOKENS, "do_sample": False, "eos_token_id": END, "pad_token_id": PAD} | settings
    out = thinker.generate(**enc, **(audio or {}), **settings, logits_processor=[masked] if banned else None)
    return out[:, width:].tolist()


def features(thinker, extractor, waves) -> tuple[list[int], dict]:
    """What the thinker's own ear needs for `waves` (mono, 16 kHz): the placeholders of each clip, and the features
    of all of them as the arguments of the model."""
    found = extractor(
        waves, sampling_rate=16000, padding=True, truncation=False, return_attention_mask=True, return_tensors="pt"
    )
    counts = [audio_tokens(frames) for frames in found["attention_mask"].sum(-1).tolist()]
    audio = {
        "input_features": found["input_features"].to(thinker.device, thinker.dtype),
        "feature_attention_mask": found["attention_mask"].to(thinker.device),
    }
    # The model writes its audio vectors over the placeholders in their order and compares no count: with one
    # placeholder too few in a row, every later row would hear the audio of another clip.
    vectors = thinker.get_audio_features(**audio).last_hidden_state.shape[0]
    if vectors != sum(counts):
        raise RuntimeError(f"the audio encoder gives {vectors} vectors for the placeholders {counts}")
    return counts, audio


def transcribe(thinker, tok, extractor, waves) -> list[list[int]]:
    """The ids that the thinker writes for each of `waves` (mono, 16 kHz) when it is asked for the transcript."""
    counts, audio = features(thinker, extractor, waves)
    prompts = [asr_prompt(count) for count in counts]
    if [tok(prompt)["input_ids"].count(AUDIO) for prompt in prompts] != counts:
        raise RuntimeError(f"the prompts do not have the placeholders {counts}")
    return generate(thinker, tok, prompts, audio)


def heard(head, counts, tail) -> list[list[int]]:
    """The ids of a prompt for each clip that the thinker hears through its own ear: `head`, as many placeholders
    as `counts` says for the clip, `tail`."""
    return [[*head, *[AUDIO] * count, *tail] for count in counts]


def heard_logits(thinker, extractor, waves, head, tail, written):
    """The logits [N, ROWS] of the thinker, through its own ear, for the N ids that it is made to write: for each of
    `waves` it reads `head`, the clip, `tail` and its row of `written`, and the logits are those that give each id
    of the rows, row after row."""
    import torch

    counts, audio = features(thinker, extractor, waves)
    rows = [prompt + list(ids[:-1]) for prompt, ids in zip(heard(head, counts, tail), written, strict=True)]
    width = max(map(len, rows))
    ids = torch.tensor([row + [PAD] * (width - len(row)) for row in rows], device=thinker.device)
    at = torch.zeros_like(ids, dtype=torch.bool)
    for number, (row, wrote) in enumerate(zip(rows, written, strict=True)):
        at[number, len(row) - len(wrote) : len(row)] = True
    filled = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows], device=thinker.device)
    return thinker(input_ids=ids, attention_mask=filled, **audio).logits[at]


def batched(rows, write, deadline, end=END, pad=PAD, most=MOST) -> tuple[list, dict]:
    """What `write` returns for `rows`, called with FIRST of them and then with batches whose size follows from the
    GPU memory that the first batch needed (`most` rows at most), and the numbers of the step. `end` and `pad` are
    the ids that end and fill a row: the thinker's, or those of another model. A batch that the GPU memory does
    not hold is written again in two halves, and so are the batches after it: later rows of a step can be longer
    than its first ones."""
    import torch

    cuda, started, held = torch.cuda.is_available(), time.time(), 0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        held = torch.cuda.memory_allocated()
    volume.check_deadline(deadline)
    ids = write(rows[:FIRST])
    peak, total = (torch.cuda.max_memory_allocated(), torch.cuda.mem_get_info()[1]) if cuda else (0, 0)
    size = batch_size(total - held, peak - held, len(ids), most)
    start, largest = FIRST, min(FIRST, len(rows))
    while start < len(rows):
        volume.check_deadline(deadline)
        try:
            part = write(rows[start : start + size])
        except torch.OutOfMemoryError:
            if size == 1:
                raise
            part, size = None, size // 2
        if part is None:  # outside the handler, which holds the tensors of the failed call
            torch.cuda.empty_cache()
            continue
        ids, start, largest = ids + part, start + size, max(largest, len(part))
    return ids, {
        "rows": len(rows),
        "seconds": time.time() - started,
        "batch": largest,  # the largest one that was written
        "peak": torch.cuda.max_memory_allocated() if cuda else 0,
        "tokens": sum(len(row) - row.count(pad) for row in ids),  # with the end of a row that ended
        "cut": sum(end not in row for row in ids),
    }


def decode(data):
    """The clip of the file content `data` as mono samples at 16 kHz, its own sample rate and its channels."""
    import soundfile
    import soxr

    wave, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return soxr.resample(wave.mean(axis=1), rate, 16000), rate, wave.shape[1]


def audio(root, clips) -> tuple[dict, dict]:
    """The clips of the manifest entries `clips` below `root`, decoded, the longest first, and how many of them
    have each format. Raises if a file is not the one of its entry."""
    waves, formats = {}, Counter()
    for name in sorted(clips, key=lambda name: -clips[name]["duration_ms"]):
        data = Path(root, "clips", name).read_bytes()
        if hashlib.sha256(data).hexdigest() != clips[name]["sha256"]:
            raise RuntimeError(f"{name} is not the clip of the manifest")
        waves[name], rate, channels = decode(data)
        formats[f"{rate} Hz, {channels} ch"] += 1
    return waves, dict(formats)


def stand_in_clips(root, count) -> dict:
    """Write `count` clips of noise with a made-up sentence below `root`, laid out like the data volume, and return
    their manifest entries: the clips of a run that has a stand-in for the thinker."""
    import numpy
    import soundfile

    noise, clips = numpy.random.default_rng(0), {}
    Path(root, "clips").mkdir()
    for number in range(count):
        path = Path(root, "clips", f"common_voice_ja_{number}.mp3")
        rate, ms = (32000, 48000)[number % 2], 1500 + 700 * number
        soundfile.write(path, 0.1 * noise.standard_normal(rate * ms // 1000), rate, format="MP3")
        clips[path.name] = {"sha256": locks.sha256(path), "duration_ms": ms}
    sentences = dict.fromkeys(clips, "これは試験のための文です。")
    Path(root, "references.json").write_text(json.dumps(sentences, ensure_ascii=False), encoding="utf-8")
    return clips


def text(tokens, ids) -> str:
    """What the ids `ids` of a row spell, with U+FFFD where their bytes are not UTF-8."""
    return mask.reply_bytes(tokens, ids, END).decode(errors="replace")


def reply_numbers(tokens, written) -> dict:
    """`charset.reply_stats` of the replies with the ids `written`, and how many of them have no other disallowed
    character than blanks, hold an invalid byte sequence, or are empty.

    Bytes that are not UTF-8, such as a character that the last id left open, count as an invalid byte sequence and
    not as a disallowed character.
    """
    data = [mask.reply_bytes(tokens, ids, END) for ids in written]
    replies = [reply.decode(errors="ignore") for reply in data]
    return {
        **charset.reply_stats(replies),
        "blanks_only": sum(charset.reply_classes(reply) - {"kanji_only"} == {"space"} for reply in replies),
        "invalid": sum(mask.invalid_sequences(reply) > 0 for reply in data),
        "empty": sum(not reply for reply in data),
    }


def decision(step2, off) -> dict:
    """The default of `content_mask` from the numbers of the replies written without the mask: step 2 and step 3."""
    disallowed, replies = (step2[key] + off[key] for key in ("disallowed", "replies"))
    return {
        "replies": replies,
        "disallowed": disallowed,
        "content_mask": charset.content_mask_default(disallowed, replies),
    }


def run(out, commit, deadline, lock, root, inputs, stand_in) -> dict:
    """The three steps of the probe; returns their numbers.

    `inputs` has `clips` (entries of the manifest; the clips and `references.json` are below `root`), `persona`,
    `messages` and `questions`. `lock` is the lock file of the models. The numbers so far and what the thinker
    wrote are kept below `out` after each step, and `commit` makes them durable. With `stand_in`, see `load`.
    """
    import torch

    started = time.time()
    waves, formats = audio(root, inputs["clips"])  # first: a clip that cannot be read ends the job before the load
    references = json.loads(Path(root, "references.json").read_text(encoding="utf-8"))
    verify(lock, weights=not stand_in)
    tokens = vocabulary()
    verified = time.time()
    volume.check_deadline(deadline)  # the hash pass over the weights is the longest wait before the load
    thinker, tok, extractor = load(stand_in)
    cuda = torch.cuda.is_available()
    weights, total = (torch.cuda.memory_allocated(), torch.cuda.mem_get_info()[1]) if cuda else (0, 0)
    versions = {"CUDA": torch.version.cuda, "Unicode": unicodedata.unidata_version}
    result = {
        "run": Path(out).name,
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "versions": {name: version(name) for name in PACKAGES} | versions,
        "memory": {"weights": weights, "total": total},
        "seconds": {"verify": verified - started, "load": time.time() - verified},
    }

    def keep(name, rows):
        """Write the texts of a step, and the numbers so far, below `out`."""
        result["seconds"]["job"] = time.time() - started
        result["memory"]["host"] = 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KiB on Linux
        for file, content in ((name, rows), ("result", result)):
            Path(out, f"{file}.json").write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
        commit()

    def hear(names):
        return transcribe(thinker, tok, extractor, [waves[name] for name in names])

    def reply(texts, banned=None):
        prompts = [chat_prompt(inputs["persona"], user) for user in texts]
        ids, numbers = batched(prompts, lambda batch: generate(thinker, tok, batch, banned=banned), deadline)
        return ids, numbers | reply_numbers(tokens, ids)

    names = list(waves)
    ids, numbers = batched(names, hear, deadline)
    heard = [text(tokens, row) for row in ids]
    alone = [text(tokens, hear([name])[0]) for name in names[:FIRST]]  # a batch can change what a clip gives
    pairs = [(references[name], hypothesis) for name, hypothesis in zip(names, heard, strict=True)]
    result["asr"] = numbers | cer(pairs)
    result["asr"] |= {
        "audio_seconds": sum(inputs["clips"][name]["duration_ms"] for name in names) / 1000,
        "formats": formats,
        "references_with_digits": sum(any(c.isdecimal() for c in reference) for reference, _ in pairs),
        "alone": len(alone),
        "same_alone": sum(one == many for one, many in zip(alone, heard[:FIRST], strict=True)),
    }
    distances = [edit_distance(normalize(reference), normalize(hypothesis)) for reference, hypothesis in pairs]
    rows = zip(names, distances, heard, strict=True)
    keep("transcripts", [{"clip": name, "distance": d, "transcript": hypothesis} for name, d, hypothesis in rows])

    ids, result["replies"] = reply(inputs["messages"])
    rows = zip(inputs["messages"], ids, strict=True)
    keep("replies", [{"user": user, "reply": text(tokens, row)} for user, row in rows])

    off, plain = reply(inputs["questions"])
    on, masked = reply(inputs["questions"], content_mask(tokens))
    answers = [
        {"question": question, "off": text(tokens, a), "on": text(tokens, b)}
        for question, a, b in zip(inputs["questions"], off, on, strict=True)
    ]
    result["questions"] = {"off": plain, "on": masked, "changed": sum(row["off"] != row["on"] for row in answers)}
    result["decision"] = decision(result["replies"], plain)
    keep("questions", answers)
    if not all(charset.is_allowed_text(mask.split(mask.reply_bytes(tokens, row, END))[0]) for row in on):
        raise RuntimeError("the content mask let a disallowed character through")
    return result


def price(prices, cores, gib, gpu=None) -> float:
    """USD per second of a container at its request. `prices` is the content of `locks/prices.json`, where a price
    is an exact quotient such as "4.99/3600"."""

    def exact(quotient):
        dollars, seconds = quotient.split("/")
        return float(dollars) / float(seconds)

    unit = prices["usd_per_second"]
    return (exact(unit["gpu"][gpu]) if gpu else 0) + cores * exact(unit["cpu_core"]) + gib * exact(unit["memory_gib"])


def estimate(result, clips, messages, questions) -> float:
    """The seconds of a run with that many rows per step, by the seconds per row of `result`; what `result` spent
    outside its steps stays as it is."""
    off, on = result["questions"]["off"], result["questions"]["on"]
    steps = [(result["asr"], clips), (result["replies"], messages), (off, questions), (on, questions)]
    fixed = result["seconds"]["job"] - sum(step["seconds"] for step, _ in steps)
    return fixed + sum(step["seconds"] * rows / step["rows"] for step, rows in steps)


def table(head, rows) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "".join("| " + " | ".join(str(cell) for cell in line) + " |\n" for line in lines)


def share(part, whole) -> str:
    return f"{part} ({100 * part / whole:.1f}%)"


def shown(character) -> str:
    """A character as a table cell can hold it: itself, or its code point if it is a blank or cannot be printed."""
    plain = character.isprintable() and character not in " |`"
    return f"`{character}`" if plain else f"U+{ord(character):04X}"


def render(result, usd_per_second, full=None) -> str:
    """The section of the report for what `run` returned, at the price of the job's container. With `full`, the
    rows of the full run (clips, messages, questions), it ends with the time and the cost of that run."""
    seconds, memory, asr, versions = (result[key] for key in ("seconds", "memory", "asr", "versions"))
    off, on = result["questions"]["off"], result["questions"]["on"]
    steps = {"Step 1, transcripts": asr, "Step 2, replies": result["replies"], "Step 3, mask off": off}
    steps["Step 3, mask on"] = on
    replies = (result["replies"], off, on)
    decision = result["decision"]
    lines = [
        f"Run `{result['run']}` on {result['gpu'] or 'a CPU, with stand-ins for the thinker and the clips'}: "
        + ", ".join(f"{name} {found}" for name, found in versions.items())
        + f". The job took {seconds['job']:.0f} s, which is ${seconds['job'] * usd_per_second:.2f} at the price of "
        f"its container. GPU memory: {memory['total'] / 2**30:.1f} GiB, of which the weights hold "
        f"{memory['weights'] / 2**30:.1f} GiB. Host memory at its peak: {memory['host'] / 2**30:.1f} GiB.\n",
        table(
            ["Phase", "Seconds", "Rows", "Largest batch", "Tokens written", f"Texts cut at {NEW_TOKENS} tokens"]
            + ["GPU memory at the peak, GiB"],
            [["Clips decoded, files of the thinker hashed", f"{seconds['verify']:.1f}", "", "", "", "", ""]]
            + [["Thinker loaded", f"{seconds['load']:.1f}", "", "", "", "", ""]]
            + [
                [name, f"{step['seconds']:.1f}", step["rows"], step["batch"], step["tokens"], step["cut"]]
                + [f"{step['peak'] / 2**30:.1f}"]
                for name, step in steps.items()
            ],
        ),
        table(
            ["Step 1", ""],
            [
                ["Clips", asr["rows"]],
                ["Audio, seconds", f"{asr['audio_seconds']:.1f}"],
                ["Sample rate and channels", ", ".join(f"{name}: {count}" for name, count in asr["formats"].items())],
                ["References with a digit", asr["references_with_digits"]],
                ["Characters of the references", asr["reference_chars"]],
                ["Edit distance", asr["distance"]],
                ["Character error rate", f"{100 * asr['cer']:.2f}%"],
                ["Empty transcripts", asr["empty"]],
                ["Transcripts with a digit", asr["with_digits"]],
                ["Clips of the first batch with the same transcript alone", f"{asr['same_alone']} of {asr['alone']}"],
            ],
        ),
        table(
            ["Replies", "Step 2", "Step 3, mask off", "Step 3, mask on"],
            [
                ["All", *(step["replies"] for step in replies)],
                ["With a disallowed character", *(share(step["disallowed"], step["replies"]) for step in replies)],
                ["Of these, with blanks only", *(step["blanks_only"] for step in replies)],
                ["With Chinese text", *(share(step["chinese"], step["replies"]) for step in replies)],
                *([f"Class `{name}`", *(step[name] for step in replies)] for name in charset.CLASSES),
                ["With an invalid byte sequence", *(step["invalid"] for step in replies)],
                ["Empty", *(step["empty"] for step in replies)],
                ["Most frequent disallowed characters"]
                + [", ".join(f"{shown(c)} {count}" for c, count in step["characters"]) for step in replies],
            ],
        ),
        table(
            ["Step 3 and the decision", ""],
            [
                [
                    "Questions with another reply when the mask is on",
                    f"{result['questions']['changed']} of {on['replies']}",
                ],
                ["Replies without the mask, steps 2 and 3", decision["replies"]],
                ["Of these, with a disallowed character", share(decision["disallowed"], decision["replies"])],
                ["Default of `content_mask` by the rule of design-plan 4.4", decision["content_mask"]],
            ],
        ),
    ]
    if full:
        needs = estimate(result, *full)
        lines.append(
            f"By the seconds per row of this run, the full run ({full[0]} clips, {full[1]} messages, {full[2]} "
            f"questions) takes about {needs:.0f} s, which is ${needs * usd_per_second:.2f}.\n"
        )
    return "\n".join(lines)


def fill(report, heading, section) -> str:
    """The text of a report with what stands below the line `heading`, up to the next heading of its level,
    replaced by `section`."""
    head, _, rest = report.partition(heading + "\n")
    after = rest.find("\n## ")
    return head + heading + "\n\n" + section + (rest[after:] if after >= 0 else "")
