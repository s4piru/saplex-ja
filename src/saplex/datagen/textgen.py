"""Text generation (task M1-02): the scripts of dialogues between a simulated user and the frozen thinker, as the
job of scripts/generate_text.py writes them.

A script alternates user and agent for 4 to 8 exchanges. Gemma 4 31B writes the user's side from a role, a topic, a
register and the dialogue so far; in SECOND of the scripts the thinker writes it instead, in text mode, from the same
request. The frozen thinker answers under the Japanese persona, sampled under the content
mask; the IDs it wrote are what is saved, and its text is only ever read off them. Gemma is then asked how the
numbers, dates and names of every utterance are read (`saplex.datagen.readings`).

Nothing here imports the provider's client. torch and transformers (the extra `thinker`) are imported inside the
functions that run in a container.
"""

import json
import math
import random
import resource
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from importlib.metadata import version
from pathlib import Path

from saplex.cloud import japanese, volume
from saplex.datagen import prompts, readings
from saplex.datagen.barge_in import LEFT
from saplex.datagen.filters import MAX_TOKENS, REASONS, ReplySpec, accept_reply, keep_reply, sentences
from saplex.datagen.schema import Utterance
from saplex.datagen.voices import BACKCHANNELS
from saplex.text import charset
from saplex.text.mask import invalid_sequences

GEMMA = "google/gemma-4-31B-it"
PAD, EOS, BOS, TOOL_RESPONSE, CHANNEL_END, TURN_END = 0, 1, 2, 50, 101, 106  # of Gemma; a turn ends with TURN_END
STOP = {"eos_token_id": [EOS, TURN_END, TOOL_RESPONSE], "pad_token_id": PAD}  # as its generation_config.json
# The sampling of the plan for the thinker. Without `top_k` 0 the library would also cut to the 50 most likely
# ids. One id more than a reply may have: a row that has not ended by then is too long.
THINKER = {"max_new_tokens": MAX_TOKENS + 1, "do_sample": True, "temperature": 0.7, "top_p": 0.9, "top_k": 0}
# The sampling that the model card of Gemma 4 gives for every use. 96 ids are about 25 s of speech: two typed
# utterances of three sentences have 39 and 54 ids for 83 and 102 morae.
SIMULATOR = STOP | {"max_new_tokens": 96, "do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64}
READING = STOP | {"max_new_tokens": 128, "do_sample": False}  # a reading is looked up, not invented
JUDGE = STOP | {"max_new_tokens": 4, "do_sample": False}  # yes or no
# Stage 4a (docs/spec/03-data-pipeline.md, "Timeline rules"): the user speaks over BARGE of the answers and
# starts at STARTS of the tokens of the answer; the agent says about OVER tokens more, a second, before it yields.
# At least LEFT tokens stay unsaid: nobody speaks over the last word of an answer. SHORT of the utterances that
# are written to speak over an answer are a stop phrase.
BARGE, STARTS, OVER, SHORT = 0.35, (0.35, 0.70), 5, 0.15
EXCHANGES = (4, 8)  # of a script, user then agent each
TRIES = 5  # how often an utterance is written before its script is given up
PACKAGES = ("torch", "transformers", "tokenizers", "fugashi", "unidic-lite")
USER_REASONS = ("cut", "empty", "characters", "length")  # why an utterance of the simulator is not kept
MONOLOGUE = (110, 240, 4)  # characters of a monologue, fewest and most (20 to 40 s said), and its fewest sentences
LONG = 320  # tokens that the simulator may write for a monologue
# Of the scripts, those whose user the thinker writes, a second writer beside Gemma for the diversity of the user's
# side (design-plan 5.2 asks for 30% by a second LLM; the thinker is the only confirmed one, decision 0135).
SECOND = 0.35


@dataclass
class Script:
    family: str  # the id of the script family (spec 03): this script and whatever is derived from its text
    persona: str
    topic: str
    style: str
    kinds: list[str]  # the kind of the user's utterance in each exchange
    turns: list[Utterance] = field(default_factory=list)  # user, agent, user, ...
    heard: dict = field(default_factory=dict)  # stage 4a: {index of a reply the user speaks over: its tokens heard}
    second: bool = False  # the thinker writes the user's side (SECOND)


def draw(run_id, seed, count, single=False, monologue=False) -> list[Script]:
    """`count` scripts without their turns: role, topic, register, the number of exchanges and the kind of each
    user utterance, drawn with `seed` and the number of the script, and whether the thinker writes its user's side
    (SECOND). A script does not open with a short reaction. With `single` a script is one question and its answer
    (the single-turn sets), with `monologue` one exchange and then a monologue of the user and what the agent says
    to it (stage 4b)."""
    names = list(prompts.KINDS)
    shares = [share for share, _ in prompts.KINDS.values()]
    scripts = []
    for number in range(count):
        rng = random.Random(f"{seed}:{number}")
        drawn = [rng.choice(texts) for texts in (prompts.PERSONAS, prompts.topics(), prompts.STYLES)]
        kinds = ["question"] if single else rng.choices(names, shares, k=rng.randint(*EXCHANGES))
        while kinds[0] == "short":
            kinds[0] = rng.choices(names, shares)[0]
        kinds = [kinds[0], "monologue"] if monologue else kinds
        scripts.append(Script(f"{run_id}-{number:04d}", *drawn, kinds, second=rng.random() < SECOND))
    return scripts


def pause(family, exchange, kind, over=False) -> bool:
    """Whether the user's utterance of the exchange `exchange` of the script `family`, of the kind `kind`, is asked
    for a thinking pause at a place of the writer's choosing (`prompts.PAUSE`): THINK percent of the drawn kinds
    other than `short`, and never one that speaks over a reply (`over`). It depends on these alone, so a check of
    a run draws it again."""
    if kind not in prompts.KINDS or kind == "short" or over:
        return False
    return random.Random(f"{family}:{exchange}:pause").random() * 100 < prompts.THINK


def fillers(family) -> list[str]:
    """The two fillers of `prompts.FILLERS` that `prompts.PAUSE` shows to the writer of the script `family`."""
    return random.Random(f"{family}:fillers").sample(prompts.FILLERS, 2)


def endings(family) -> list[str]:
    """The two endings of `prompts.ENDINGS` that the trailing kind shows to the writer of the script `family`."""
    return random.Random(f"{family}:endings").sample(prompts.ENDINGS, 2)


def verify(lock):
    """Raise unless the files of both models that are no weights (tokenizers, vocabulary, configuration) are the
    ones that the lock file `lock` pins. The caller hashed the weights: the two models are most of the volume
    (docs/decisions/0009-gpu-jobs-do-not-hash.md)."""
    for repo in (japanese.REPO, GEMMA):
        japanese.verify(lock, weights=False, repo=repo)


def load_simulator(stand_in):
    """Gemma 4 31B in bf16 on the GPU, and its tokenizer, from the cache on the model volume. With `stand_in` the
    model is a small one with random weights on the CPU, built from the configuration of the real one."""
    import torch
    from transformers import AutoTokenizer
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration as Gemma

    revision = volume.MODELS[GEMMA]
    tok = AutoTokenizer.from_pretrained(GEMMA, revision=revision)
    names = ("<pad>", "<eos>", "<bos>", "<|tool_response>", "<channel|>", "<turn|>")
    special = [tok.convert_tokens_to_ids(name) for name in names]
    expected = [PAD, EOS, BOS, TOOL_RESPONSE, CHANNEL_END, TURN_END]
    if not tok.is_fast or tok.padding_side != "left" or not tok.chat_template or special != expected:
        raise RuntimeError(f"the tokenizer of {GEMMA} pads on the {tok.padding_side} and has {special} for {names}")
    if stand_in:
        torch.manual_seed(0)
        small = Gemma4Config.from_pretrained(GEMMA, revision=revision).to_dict()
        small["vision_config"] = None
        small["text_config"] |= {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 6}
        small["text_config"] |= {"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16}
        small["text_config"] |= {"global_head_dim": 32, "num_global_key_value_heads": 1}
        small["text_config"]["layer_types"] = ["sliding_attention"] * 5 + ["full_attention"]
        return Gemma(Gemma4Config.from_dict(small)).requires_grad_(False).eval(), tok
    # The class for text alone would find none of these keys and write from random weights without an error.
    model, report = Gemma.from_pretrained(GEMMA, revision=revision, dtype=torch.bfloat16, output_loading_info=True)
    absent = sorted(set(report["missing_keys"]) - {"lm_head.weight"})  # the head is the embedding table
    other = [*report["unexpected_keys"], *map(str, report["mismatched_keys"])]
    if absent or other:
        raise RuntimeError(f"{GEMMA} did not load whole: {len(absent)} keys absent, {absent[:3]}; unused {other[:3]}")
    return model.to("cuda").requires_grad_(False).eval(), tok


def simulator_ids(tok, messages) -> list[int]:
    """The prompt of Gemma for the conversation `messages`, as ids: its chat template with thinking off."""
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, add_special_tokens=False)["input_ids"]  # the template writes <bos> itself
    if ids.count(BOS) != 1:
        raise RuntimeError(f"a prompt of the simulator has {ids.count(BOS)} <bos>")
    return ids


def utterance(tok, row) -> str | None:
    """The text of a row that Gemma wrote; None if it did not end its turn within the limit."""
    if TURN_END not in row:
        return None
    kept = row[: row.index(TURN_END)]
    if CHANNEL_END in kept:  # a thought block of its own, whose label `thought` is ordinary text: cut by id
        kept = kept[len(kept) - kept[::-1].index(CHANNEL_END) :]
    return tok.decode(kept, skip_special_tokens=True).strip()


def written(tokens, row) -> str | None:
    """The text of a row that the thinker wrote as the user (SECOND); None if it did not end within the limit.
    `tokens` are the bytes of its ordinary tokens."""
    return japanese.text(tokens, row) if japanese.END in row else None


def user_reason(text, kind="") -> str:
    """The rule of USER_REASONS that the utterance `text` of the simulator breaks ("" if none): it did not end,
    it says nothing, it has a character outside the allowed set (a letter, a digit, a line break), or it is of
    the kind `monologue` and has not the length of one (MONOLOGUE)."""
    if text is None:
        return "cut"
    if not text:
        return "empty"
    if not charset.is_allowed_text(text):
        return "characters"
    low, high, parts = MONOLOGUE
    return "length" if kind == "monologue" and not (low <= len(text) <= high and sentences(text) >= parts) else ""


def prompt_ids(tok, persona, turns) -> list[int]:
    """The prompt of the thinker for its next reply, as ids: the persona and `turns`, the utterances so far with
    the user's last. An earlier reply enters with the ids that the thinker wrote; it is not tokenized again."""
    ids = tok(f"<|im_start|>system\n{persona}<|im_end|>\n")["input_ids"]
    for turn in turns:
        if turn.role == "user":
            ids += tok(f"<|im_start|>user\n{turn.display}<|im_end|>\n<|im_start|>assistant\n")["input_ids"]
        else:
            ids += [*turn.token_ids, *tok("<|im_end|>\n")["input_ids"]]
    return ids


def read(displays, ask) -> list[tuple[str, list] | None]:
    """For each of `displays` its kana reading and the rows (span, reading given, reading of the dictionary) of
    its spans; None if the generator's answer cannot be used or a word is left without kana. `ask` gives the
    generator's answer to each conversation; an utterance without a span is not asked about."""
    spans = [readings.spans(display) for display in displays]
    asked = [n for n, found in enumerate(spans) if found]
    requests = [prompts.reading(displays[n], [displays[n][a:b] for a, b, _ in spans[n]]) for n in asked]
    answers = dict(zip(asked, ask(requests) if requests else [], strict=True))
    out = []
    for n, display in enumerate(displays):
        fixed, problems = readings.parse(display, answers.get(n, ""))
        kana = readings.reading(display, fixed)
        usable = not problems and kana and readings.SPOKEN.issuperset(kana)
        out.append((kana, [(display[a:b], fixed[a, b], known) for a, b, known in spans[n]]) if usable else None)
    return out


def variants(folder) -> tuple[list[Script], dict]:
    """The finished scripts of the run in `folder` with all their turns, and the spans of every turn whose
    reading the generator fixed there: what `dialogues` with a seed starts from."""
    drawn = json.loads(Path(folder, "record.json").read_text(encoding="utf-8"))["scripts"]
    scripts = []
    for row in drawn:
        if row["finished"]:
            lines = Path(folder, "scripts", f"{row['family']}.jsonl").read_text(encoding="utf-8").splitlines()
            turns = [Utterance.from_json(line) for line in lines]
            drawn = (row[name] for name in ("family", "persona", "topic", "style", "kinds"))
            scripts.append(Script(*drawn, turns, second=row.get("second", False)))  # a run before SECOND has none
    known = {(script.family, turn): [] for script in scripts for turn in range(len(script.turns))}
    for line in Path(folder, "readings.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        known[row["family"], row["turn"]].append((row["span"], row["reading"], row["dictionary"]))
    return scripts, known


def given(run_id, texts) -> tuple[list[Script], dict]:
    """Scripts of one exchange whose user utterance is given, the sentence of a recorded clip (the user side of
    real speech, `saplex.cloud.user_side`): the script of the n-th of `texts` has the number n. With them what
    `dialogues` takes as `known`: no span of a given sentence has a reading, its clip is not synthesized."""
    kinds = ["question" if text.endswith("？") else "statement" for text in texts]
    scripts = [
        Script(f"{run_id}-{number:04d}", "", "", "", [kind], [Utterance("user", text, "", None, kind, "")])
        for number, (text, kind) in enumerate(zip(texts, kinds, strict=True))
    ]
    return scripts, {(script.family, 0): [] for script in scripts}


def heard_tokens(ids, tokens, rng) -> int | None:
    """How many of the tokens `ids` of a reply the user hears if the user speaks over it (a whole number of
    characters, and LEFT tokens fewer than the reply has at most); None if nobody speaks over it. `tokens` are the
    bytes of the tokens."""
    if rng.random() >= BARGE:
        return None
    count = round(len(ids) * rng.uniform(*STARTS)) + OVER
    while count < len(ids) and invalid_sequences(b"".join(tokens[one] for one in ids[:count])):
        count += 1
    return count if count <= len(ids) - LEFT else None


def as_heard(script, tokens) -> list[Utterance]:
    """The turns of `script` as the user heard them: a reply that the user spoke over has only its tokens heard."""
    said = list(script.turns)
    for turn, count in script.heard.items():
        if turn < len(said):
            ids = said[turn].token_ids[:count]
            said[turn] = replace(said[turn], display=japanese.text(tokens, ids), token_ids=ids)
    return said


def fitting(scripts, tokens, gtok, write) -> dict:
    """{family: {reply: whether what the script says behind it fits}} for every reply of `scripts` with a turn
    behind it: whether the user's next utterance and all that follows fit the dialogue as heard where the composer
    lets the user speak over the reply (stage 4a, a barge-in drawn in the audio, `saplex.datagen.timeline`). The
    judge (`prompts.judge`) reads the reply as the user hears it at the earliest place drawn, its first STARTS[0]
    of tokens (to a whole character) and "…"; a later place lets the user hear more of it. `tokens` are the bytes
    of the thinker's tokens, `gtok` the tokenizer of Gemma, and `write(rows)` the ids that Gemma writes after each
    prompt of `rows`."""
    asked = []
    for script in scripts:
        said = [(turn.role, turn.display) for turn in script.turns]
        for reply in range(1, len(said) - 1, 2):
            ids = script.turns[reply].token_ids
            count = math.ceil(len(ids) * STARTS[0])
            while count and invalid_sequences(b"".join(tokens[one] for one in ids[:count])):
                count -= 1
            heard = [*said[:reply], ("agent", japanese.text(tokens, ids[:count]) + "…")]
            asked.append((script.family, reply, prompts.judge(heard, said[reply + 1 :])))
    rows = write([simulator_ids(gtok, messages) for _, _, messages in asked]) if asked else []
    found = {}
    for (family, reply, _), row in zip(asked, rows, strict=True):
        found.setdefault(family, {})[str(reply)] = "はい" in gtok.decode(row, skip_special_tokens=True)
    return found


def converse(scripts, speak, counts, after=lambda exchange, alive: None):
    """Fill `scripts` exchange by exchange. `speak[role](scripts)` gives the next utterance of each script, or
    the reason why what was written is not kept; such an utterance is written again, TRIES times in all, and a
    script that still has none ends there, unfinished. `counts[role]` counts every outcome. A script that has
    the utterance already keeps it; `after(exchange, alive)` sees the scripts that have this exchange."""
    alive = list(scripts)
    for exchange in range(EXCHANGES[1]):
        alive = [script for script in alive if len(script.kinds) > exchange]
        for role in ("user", "agent"):
            pending = [script for script in alive if len(script.turns) == 2 * exchange + (role == "agent")]
            for _ in range(TRIES):
                if not pending:
                    break
                made = speak[role](pending)
                for script, found in zip(pending, made, strict=True):
                    counts[role][found if isinstance(found, str) else "kept"] += 1
                    if not isinstance(found, str):
                        script.turns.append(found)
                pending = [script for script, found in zip(pending, made, strict=True) if isinstance(found, str)]
            alive = [script for script in alive if script not in pending]
        after(exchange, alive)


def dialogues(scripts, persona, tokens, tok, gtok, write, known=None, seed=None) -> tuple[dict, list, list]:
    """Fill `scripts`, and return the outcomes of every utterance that was written (counted by role), the
    utterances that were not kept (with the writer of the script's user, `second`), and one row for every span of
    a finished script whose reading the generator fixed.

    `persona` is the system message of the thinker, `tokens` the bytes of its ordinary tokens, `tok` and `gtok` the
    tokenizers of the thinker and of Gemma. `write(step, rows)` gives the ids that the model of the step ("user",
    "second": the thinker as the user of a script of SECOND, "agent", "reading" or "judge") writes after each prompt
    of `rows`. An utterance of the user is asked for a thinking pause where `pause` says so.

    With `seed` the scripts come with their turns and with `known`, the spans of those turns (`variants`), and
    become dialogues of stage 4a: the user speaks over answers that `heard_tokens` draws, and what follows is
    kept if the judge finds that it fits the dialogue as heard, and written again from there if not. SHORT of
    them are written again unjudged, as a stop phrase. The outcomes are counted under `barge`: `kept`, `again`,
    `new` for an answer that was itself written again, and `stop`.
    """
    spec, counts = ReplySpec(tokens), {"user": Counter(), "agent": Counter()}
    spans, rejects = dict(known or {}), []

    def over(exchange, alive):
        reply, cut = 2 * exchange + 1, []
        for script in alive:
            rng = random.Random(f"{seed}:{script.family}:{exchange}")
            count = heard_tokens(script.turns[reply].token_ids, tokens, rng)
            if count is not None and exchange + 1 < len(script.kinds):
                script.heard[reply] = count
                cut.append((script, rng.random() < SHORT))
        asked = [script for script, short in cut if not short and len(script.turns) > reply + 1]
        told = [[(turn.role, turn.display) for turn in as_heard(script, tokens)] for script in asked]
        asks = [prompts.judge(said[:reply] + [("agent", said[reply][1] + "…")], said[reply + 1 :]) for said in told]
        rows = write("judge", [simulator_ids(gtok, messages) for messages in asks]) if asks else []
        said = ["はい" in gtok.decode(row, skip_special_tokens=True) for row in rows]
        fits = dict(zip(map(id, asked), said, strict=True))
        for script, short in cut:
            found = "new" if id(script) not in fits else "kept" if fits[id(script)] else "again"
            counts["barge"]["stop" if short else found] += 1
            if not fits.get(id(script)):
                del script.turns[reply + 1 :]
                script.kinds[exchange + 1] = "stop_phrase" if short else script.kinds[exchange + 1]

    def ask(conversations):
        rows = write("reading", [simulator_ids(gtok, messages) for messages in conversations])
        return [utterance(gtok, row) or "" for row in rows]

    def voiced(role, pending, texts, ids, reasons) -> list:
        """The utterance of each script of `pending`, or the reason why its text is not kept: the one of
        `reasons`, or its reading."""
        passed = [n for n, reason in enumerate(reasons) if not reason]
        found = dict(zip(passed, read([texts[n] for n in passed], ask), strict=True))
        made = []
        for n, script in enumerate(pending):
            if reasons[n] or found[n] is None:
                made.append(reasons[n] or "reading")
                rejects.append({"role": role, "reason": made[-1], "text": texts[n], "second": script.second})
                continue
            kana, spans[script.family, len(script.turns)] = found[n]
            asked = texts[n].endswith("？")  # the agent has no drawn kind: a reply is a question or a statement
            kind = script.kinds[len(script.turns) // 2] if role == "user" else ("statement", "question")[asked]
            made.append(Utterance(role, texts[n], kana, ids[n], kind, ""))  # the voice comes with the synthesis
        return made

    def user(pending):
        asks = []
        for script in pending:
            said = [turn.display + "…" * (at in script.heard) for at, turn in enumerate(as_heard(script, tokens))]
            kind, last = script.kinds[len(said) // 2], len(said) - 1 in script.heard
            history = list(zip(said[0::2], said[1::2], strict=True))
            asked = fillers(script.family) if pause(script.family, len(said) // 2, kind, last) else ()
            drawn = script.persona, script.topic, script.style
            asks.append(prompts.simulator(*drawn, kind, history, last, asked, endings(script.family)))
        gemma = [n for n, script in enumerate(pending) if not script.second]
        thinker = [n for n, script in enumerate(pending) if script.second]
        texts = {}
        if gemma:
            rows = write("user", [simulator_ids(gtok, asks[n]) for n in gemma])
            texts |= {n: utterance(gtok, row) for n, row in zip(gemma, rows, strict=True)}
        if thinker:  # the same request, in the thinker's chat template: a system and a user message
            rows = [tok(japanese.chat_prompt(*(one["content"] for one in asks[n])))["input_ids"] for n in thinker]
            texts |= {n: written(tokens, row) for n, row in zip(thinker, write("second", rows), strict=True)}
        texts = [texts[n] for n in range(len(pending))]
        kinds = [script.kinds[len(script.turns) // 2] for script in pending]
        reasons = [user_reason(text, kind) for text, kind in zip(texts, kinds, strict=True)]
        return voiced("user", pending, texts, [None] * len(texts), reasons)

    def agent(pending):
        rows = write("agent", [prompt_ids(tok, persona, as_heard(script, tokens)) for script in pending])
        ids = [row[: row.index(japanese.END)] if japanese.END in row else row for row in rows]  # the end is stripped
        texts = [japanese.text(tokens, row) for row in rows]
        reasons = [accept_reply(text, saved, spec)[1] for text, saved in zip(texts, ids, strict=True)]
        made = voiced("agent", pending, texts, ids, reasons)
        for n, found in enumerate(made):
            if isinstance(found, str):
                continue
            # Compared again, one by one: a reply of this batch that was kept may have made this one a duplicate.
            kept, reason = accept_reply(found.display, found.token_ids, spec)
            decoded = tok.decode(found.token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if decoded != found.display:
                raise RuntimeError(f"the ids {found.token_ids} decode to {decoded!r}, saved as {found.display!r}")
            if kept:
                keep_reply(found.display, found.token_ids, spec)
            else:
                made[n] = reason
                rejects.append({"role": "agent", "reason": reason, "text": found.display, "second": pending[n].second})
        return made

    if seed is None:
        converse(scripts, {"user": user, "agent": agent}, counts)
    else:
        counts["barge"] = Counter()
        converse(scripts, {"user": user, "agent": agent}, counts, over)
    rows = [
        {"family": script.family, "turn": turn, "display": script.turns[turn].display, "span": span}
        | {"reading": given, "dictionary": known, "agree": readings.fold(given) == readings.fold(known)}
        for script in scripts
        if finished(script)
        for turn in range(len(script.turns))
        for span, given, known in spans[script.family, turn]
    ]
    return {role: dict(found) for role, found in counts.items()}, rejects, rows


def finished(script) -> bool:
    return len(script.turns) == 2 * len(script.kinds)


def save(out, scripts, rows, result, record):
    """Write the files of a run below `out`: `scripts/<family>.jsonl` with one `Utterance` a line for every
    finished script, `readings.jsonl` with the rows `rows`, `result.json` and `record.json`."""
    Path(out, "scripts").mkdir()
    for script in filter(finished, scripts):
        lines = "".join(turn.to_json() + "\n" for turn in script.turns)
        Path(out, "scripts", f"{script.family}.jsonl").write_text(lines, encoding="utf-8")
    lines = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    Path(out, "readings.jsonl").write_text(lines, encoding="utf-8")
    heard = {script.family: script.heard for script in filter(finished, scripts) if script.heard}
    if heard:  # a run of stage 4a
        Path(out, "heard.json").write_text(json.dumps(heard), encoding="utf-8")
    for name, content in (("result", result), ("record", record)):
        Path(out, f"{name}.json").write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")


def run(
    out, commit, deadline, lock, persona, code, count, seed, stand_in, single=False, source="", monologue=False, said=()
) -> dict:
    """Write `count` scripts (`single`: of one question and its answer) and return the numbers of the run. With
    `source`, the folder of a run, its first `count` scripts become dialogues of stage 4a (`dialogues`): the run
    also leaves `heard.json`, for every script the tokens heard of the replies that the user speaks over. With
    `monologue` a script is an exchange, a monologue of the user and the reply to it (stage 4b), and the numbers
    have under `backchannels` the ids of the backchannels that the agent can say with one or two tokens. With
    `said`, sentences of recorded clips, the scripts are those of `given`: the thinker answers each sentence.

    `persona` is the system message of the thinker, `code` the commit of the checkout that started the job, `lock`
    the lock file of the models. Below `out` the run leaves the files of `save`: the scripts, the readings that
    the generator fixed, `result.json` (the numbers that are returned) and `record.json` (the scripts as drawn,
    every call of `generate` with its seed and its rows, and what was written and not kept); `commit` makes them
    durable. With `stand_in` both models are small random ones on the CPU.
    """
    import torch

    started = time.time()
    verify(lock)
    tokens = japanese.vocabulary()
    verified = time.time()
    volume.check_deadline(deadline)
    thinker, tok, _ = japanese.load(stand_in)
    cuda = torch.cuda.is_available()
    held, total = (torch.cuda.memory_allocated(), torch.cuda.mem_get_info()[1]) if cuda else (0, 0)
    host = 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KiB on Linux
    loaded = time.time()
    print(f"the thinker is loaded: {loaded - verified:.0f} s, {held} of {total} bytes of GPU memory", flush=True)
    volume.check_deadline(deadline)
    simulator, gtok = load_simulator(stand_in)
    both = torch.cuda.memory_allocated() if cuda else 0
    seconds = {"verify": verified - started, "thinker": loaded - verified, "simulator": time.time() - loaded}
    print(f"the simulator is loaded: {seconds['simulator']:.0f} s, {both - held} bytes of GPU memory", flush=True)
    # A dialogue reaches the thinker piece by piece; the pieces must be the ids of the whole prompt.
    hello = Utterance("user", "こんにちは。", "コンニチワ", None, "statement", "")
    if prompt_ids(tok, persona, [hello]) != tok(japanese.chat_prompt(persona, hello.display))["input_ids"]:
        raise RuntimeError("the prompt of the thinker in pieces is not the tokenization of the whole prompt")

    simulated, ends = (simulator, gtok), (TURN_END, PAD)
    long = SIMULATOR | {"max_new_tokens": LONG} if monologue else SIMULATOR
    models = {"user": (*simulated, long, *ends), "reading": (*simulated, READING, *ends)}
    models["judge"] = (*simulated, JUDGE, *ends)
    banned, own = japanese.content_mask(tokens), (japanese.END, japanese.PAD)
    models["agent"] = (thinker, tok, THINKER | {"banned": banned}, *own)
    second = THINKER | {"max_new_tokens": long["max_new_tokens"]}  # the thinker as the user, with Gemma's limit
    models["second"] = (thinker, tok, second | {"banned": banned}, *own)
    steps, calls = {step: {} for step in models}, []

    def write(step, rows):
        """The ids that the model of `step` writes after each of `rows`, in batches; every batch has its own
        seed."""
        model, its_tok, settings, end, pad = models[step]

        def batch(part):
            calls.append({"step": step, "seed": 1_000_000 * seed + len(calls), "rows": len(part)})
            torch.manual_seed(calls[-1]["seed"])
            return japanese.generate(model, its_tok, part, **settings)

        ids, numbers = japanese.batched(rows, batch, deadline, end, pad)
        print(f"{step}: {len(rows)} rows in {numbers['seconds']:.1f} s, call {len(calls)}", flush=True)
        for name, value in numbers.items():
            before = steps[step].get(name, 0)
            steps[step][name] = max(before, value) if name in ("batch", "peak") else before + value
        return ids

    if said:
        scripts, known = given(Path(out).name, said)
    else:
        scripts, known = variants(source) if source else (draw(Path(out).name, seed, count, single, monologue), None)
        scripts = scripts[:count]
    counts, rejects, rows = dialogues(scripts, persona, tokens, tok, gtok, write, known, seed if source else None)
    done = list(filter(finished, scripts))
    versions = {"CUDA": torch.version.cuda, "Unicode": unicodedata.unidata_version}
    result = {
        "run": Path(out).name,
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "versions": {name: version(name) for name in PACKAGES} | versions,
        "gen": {"thinker": volume.MODELS[japanese.REPO], "simulator": volume.MODELS[GEMMA], "code_rev": code},
        "seed": seed,
        "source": str(source),
        "sampling": {"thinker": THINKER, "simulator": SIMULATOR, "reading": READING, "second": second},
        "memory": {"total": total, "thinker": held, "simulator": both - held, "host_thinker": host},
        "seconds": seconds,
        "steps": steps,
        "counts": counts,
        "dialogues": {"started": len(scripts), "finished": len(done), "exchanges": sum(len(s.kinds) for s in done)},
        "readings": {"spans": len(rows), "agree": sum(row["agree"] for row in rows)},
        "calls": len(calls),
    }
    if monologue:
        said = {item: tok(item)["input_ids"] for item in BACKCHANNELS["a"]}
        result["backchannels"] = {item: ids for item, ids in said.items() if len(ids) <= 2}
    result["memory"]["host"] = 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["seconds"]["job"] = time.time() - started
    drawn = [
        {"family": s.family, "persona": s.persona, "topic": s.topic, "style": s.style, "kinds": s.kinds}
        | {"second": s.second, "finished": finished(s)}
        for s in scripts
    ]
    save(out, scripts, rows, result, {"scripts": drawn, "calls": calls, "rejects": rejects})
    commit()
    # What the models wrote, for the eye: two dialogues, and the first utterances that were not kept.
    for script in (done or scripts)[:2]:
        print("\n".join([f"--- {script.family}", *(f"{turn.role}: {turn.display}" for turn in script.turns)]))
    for reject in rejects[:20]:
        print(f"not kept, {reject['role']}, {reject['reason']}: {reject['text']}")
    return result


def topics(write, gtok) -> list[dict]:
    """Candidates for `prompts.topics()`, as {category, domain, topic}: Gemma is asked for eight topics of each of
    `prompts.CATEGORIES` in each of `prompts.DOMAINS` (`prompts.TOPIC_ASK`). `write(rows)` gives the ids that it
    writes after each prompt of `rows`. A line is kept if it has allowed characters only, 4 to 24 of them and no
    。, and if no line before it was the same."""
    asks = [(category, domain) for category in prompts.CATEGORIES for domain in prompts.DOMAINS]
    shown = [prompts.TOPIC_ASK.format(category=category, domain=domain) for category, domain in asks]
    rows = write([simulator_ids(gtok, [{"role": "user", "content": text}]) for text in shown])
    found, seen = [], set()
    for (category, domain), row in zip(asks, rows, strict=True):
        for line in (utterance(gtok, row) or "").splitlines():
            topic = line.strip()
            if charset.is_allowed_text(topic) and 4 <= len(topic) <= 24 and "。" not in topic and topic not in seen:
                seen.add(topic)
                found.append({"category": category, "domain": domain, "topic": topic})
    return found


def estimate(result, dialogues) -> float:
    """The seconds of a run with `dialogues` dialogues, by the seconds per started dialogue of `result`; what
    `result` spent outside its three steps stays as it is. Larger batches write a row faster, so a run with more
    dialogues tends to stay below this."""
    steps = sum(step.get("seconds", 0) for step in result["steps"].values())
    return result["seconds"]["job"] - steps + steps * dialogues / result["dialogues"]["started"]


def render(result, usd_per_second, full=None) -> str:
    """The section of the report for what `run` returned, at the price of the job's container. With `full`, the
    dialogues of the full run, it ends with the time and the cost of that run."""
    seconds, memory, counts = (result[key] for key in ("seconds", "memory", "counts"))
    written = {role: sum(found.values()) for role, found in counts.items()}

    def count(role, reason):
        return japanese.share(counts[role].get(reason, 0), max(1, written[role]))

    names = {"user": "User utterances (Gemma)", "agent": "Agent replies (thinker)", "reading": "Readings (Gemma)"}
    names["second"] = "User utterances (thinker)"
    names["judge"] = "What follows a barge-in, judged (Gemma)"
    over = counts.get("barge", {})  # stage 4a
    lines = [
        f"Run `{result['run']}` on {result['gpu'] or 'a CPU, with stand-ins for both models'}, seed "
        f"{result['seed']}, code `{result['gen']['code_rev']}`: "
        + ", ".join(f"{name} {found}" for name, found in result["versions"].items())
        + f". The job took {seconds['job']:.0f} s, which is ${seconds['job'] * usd_per_second:.2f} at the price of "
        f"its container. GPU memory: {memory['total'] / 2**30:.1f} GiB, of which the thinker holds "
        f"{memory['thinker'] / 2**30:.1f} GiB and the simulator {memory['simulator'] / 2**30:.1f} GiB. Host memory "
        f"at its peak: {memory['host_thinker'] / 2**30:.1f} GiB up to the load of the thinker, "
        f"{memory['host'] / 2**30:.1f} GiB over the job.\n",
        japanese.table(
            ["Phase", "Seconds", "Rows", "Largest batch", "Tokens written", "Tokens a second"]
            + ["Rows without their end", "GPU memory at the peak, GiB"],
            [["Small files hashed, vocabulary read", f"{seconds['verify']:.1f}", "", "", "", "", "", ""]]
            + [["Thinker loaded", f"{seconds['thinker']:.1f}", "", "", "", "", "", ""]]
            + [["Simulator loaded", f"{seconds['simulator']:.1f}", "", "", "", "", "", ""]]
            + [
                [names[name], f"{step['seconds']:.1f}", step["rows"], step["batch"], step["tokens"]]
                + [f"{step['tokens'] / step['seconds']:.0f}", step["cut"], f"{step['peak'] / 2**30:.1f}"]
                for name, step in result["steps"].items()
                if step
            ],
        ),
        japanese.table(
            ["Utterances", "User", "Agent"],
            [["Written", written["user"], written["agent"]]]
            + [["Kept (the acceptance rate)", count("user", "kept"), count("agent", "kept")]]
            + [[f"Not kept: `{reason}`", count("user", reason), ""] for reason in USER_REASONS]
            + [[f"Not kept: `{reason}`", "", count("agent", reason)] for reason in REASONS]
            + [["Not kept: `reading`", count("user", "reading"), count("agent", "reading")]],
        ),
        japanese.table(
            ["Dialogues and readings", ""],
            [
                ["Dialogues started", result["dialogues"]["started"]],
                ["Dialogues finished", result["dialogues"]["finished"]],
                ["Exchanges of the finished dialogues", result["dialogues"]["exchanges"]],
                ["Spans with a reading from the generator, in the finished dialogues", result["readings"]["spans"]],
                ["Of these, read like the dictionary", result["readings"]["agree"]],
                ["Calls of `generate`, each with its seed", result["calls"]],
                *([f"Answers spoken over, what follows: `{name}`", found] for name, found in over.items()),
            ],
        ),
    ]
    if full:
        needs = estimate(result, full)
        lines.append(
            f"By the seconds per dialogue of this run, the full run ({full} dialogues) takes about {needs:.0f} s, "
            f"which is ${needs * usd_per_second:.2f}.\n"
        )
    return "\n".join(lines)
