"""Head data (task M7-D2; docs/spec/03-data-pipeline.md, "Head data"): the jobs of `scripts/head_data.py`.

`write` reads training records of the user side (the folders of a manifest of M7-A3), plans a head record over
the first exchanges of each (`saplex.datagen.head.plan`), has the head hear the user's turns through the code of
the runtime (`saplex.serve.engines.head`, offline: no clock, every slice at once) and Gemma write the reading of
every script. `build` composes the records once the readings are spoken and timed, and `label` has a mouth say
how much a script helps it (`margins`).
"""

import itertools
import json
import math
import re
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from saplex.align.mapping import token_onsets
from saplex.cloud import commonvoice, japanese, volume
from saplex.datagen import fresh, head, heldout, shards, textgen
from saplex.datagen.augment import resampled
from saplex.datagen.backchannel import sound
from saplex.datagen.encode import RATE, encode
from saplex.datagen.filters import ReplySpec, accept_reply
from saplex.datagen.quality import check_record
from saplex.datagen.schema import DialogueMeta, Utterance
from saplex.datagen.streams import CONFIDENCE, Rejection, build_stream
from saplex.datagen.timeline import SAMPLES
from saplex.datagen.voices import spoken
from saplex.serve.engines import script
from saplex.serve.protocol import SAMPLE_RATE
from saplex.serve.relay import MIC_PEAK
from saplex.text.kana import to_kana
from saplex.text.segment import analyse

ROOT = f"{commonvoice.MOUNT}/head"  # the head records, on the private data volume (real voices): `<set>/shards/`
PART = 200  # records of a part of a set, which is written when it is done
# Of the delegated turns, as planned. A turn `cut` needs a next turn of the user that is no short reaction, so it
# is planned as `read` in every single turn and in the last turn of a record: about a third of them stay.
SHARES = {"read": 0.52, "cut": 0.28, "early": 0.10, "none": 0.10}
FED = (0.6, 8, 3)  # of the turns `cut` have their script cut; the fewest tokens fed, and tokens left unfed
FILLERS = ("はい", "そうですね", "なるほど", "ええ")  # of the agent's backchannel bank: what the mouth fills with
TWICE = ("そうですね", 0.25, 0.15)  # the filler that follows another one, in which share of the turns, seconds behind
FACT = "M7-B4/"  # the folders of the fresh questions of stage 1b (`scripts/fresh_questions.py`): the pool `fact`
SHORT = 3  # tokens of a script that `build` counts as short: the head often stops there behind a stopped script
HOLD = {  # what the mouth says without a script: the head failed, or the turn was over 32 s
    "failed": (
        "すみません、うまく聞き取れませんでした。もういちどお願いできますか。",
        "ごめんなさい、いまのはよく分かりませんでした。もういちど言ってもらえますか。",
    ),
    "long": (
        "すみません、少し長くて追いきれませんでした。短く区切って、もういちどお願いできますか。",
        "ごめんなさい、長いお話で聞ききれませんでした。要点だけ、もういちど教えてもらえますか。",
    ),
}
READ = (
    "次の「答え」は、話し相手のエーアイが書いた返事です。これを、そのまま声に出して読める話し言葉に直してください。\n"
    "決まり:\n"
    "- 内容と順番は変えず、付け足しません。数、時刻、日付、名前は、答えにあるとおりに残します。\n"
    "- 数字は漢数字で書きます。アルファベットや記号は使わず、英語の言葉はカタカナで書きます。\n"
    "- ひらがな、カタカナ、漢字と、句読点の「、」「。」「？」だけを使います。\n"
    "- 答えが文の途中で切れているときは、切れている最後の部分だけを省いて、文を言い切ります。\n"
    "- 一文か二文にして、直した文だけを書きます。\n"
    "答え：{written}"
)
WRITES = (5, 1.6)  # frames from the start of a script to its first token, and for a token, as the served head has
PAUSED = 0.5  # of the turns `early` have their SE in a pause of the user, if the turn has one (`head.pause`)
SLOW, REST = 2, 150  # the comparison of issue #171: slices of the head between two frames, quiet frames behind a turn


def folders(names) -> list[tuple[str, str, Path]]:
    """The folders `names` of a manifest (`configs/data/user_side_mix.json`), once each: its name, its pool and
    where its shards are: on the private data volume if the name is a path, else on the volume of the runs. A
    folder of fresh questions (FACT) is of the pool `fact` and has no shards: `stored` takes the folder itself."""
    found = {}
    for name in names:
        pool = "real" if name.startswith("/") else "processed" if name.startswith("M7-A3/") else "plain"
        pool = "fact" if name.startswith(FACT) else pool
        where = Path(name if name.startswith("/") else f"{volume.RUNS_MOUNT}/{name}")
        found[name] = (name, pool, where if pool == "fact" else where / "shards")
    return list(found.values())


def stored(pool, folder):
    """The source records of the training split in a folder of `folders`, as they come: those of its shards that
    have their audio, or for the pool `fact` the plain synthetic utterances of the folder, each with `meta` and
    `wave`, the user's audio at 24 kHz (`audio.flac` of the folder below `fresh/` of the data volume has them at
    `fresh.USER_RATE`, one after the other, and `train.npz` their last frames)."""
    if pool != "fact":
        for record in itertools.chain.from_iterable(map(shards.read_shard, sorted(folder.glob("*.tar")))):
            if record["meta"].split == "train" and record["audio"]:
                yield record
        return
    import soundfile

    rows = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    ends = np.load(folder / "train.npz")["ends"].tolist()
    file = str(Path(commonvoice.MOUNT, "fresh", *folder.parts[-3:], "audio.flac"))
    step = SAMPLES * fresh.USER_RATE // RATE  # samples of a frame in that file
    for row, first, last in zip(rows, [0, *ends[:-1]], ends, strict=True):
        if (row["source"], row["kind"], row["split"]) != ("synthetic", "plain", "train"):
            continue
        wave, _ = soundfile.read(file, start=first * step, stop=last * step, dtype="float32")
        meta = DialogueMeta(
            id=row["id"],
            split="train",
            stage=["1b"],
            seed=row["seed"],
            frames=last - first,
            persona="persona_ja",
            agent_voice="a000",
            user_voice=row["voice"],
            noise_dbfs=0.0,
            events=[],
            heard_tokens={},
            gen={},
            rights_id="synthetic-ja-v0",
        )
        yield {"meta": meta, "wave": resampled(wave, (last - first) * SAMPLES).astype(np.float32)}


def unpack(audio) -> tuple[np.ndarray, np.ndarray]:
    """The two channels of an `audio.flac`, float32."""
    import io

    import soundfile

    both, _ = soundfile.read(io.BytesIO(audio), dtype="float32", always_2d=True)
    return both[:, 0], both[:, 1]


def parts(record):
    """The exchanges of a source record from its first one on, as `saplex.datagen.head.compose` takes them (no
    `tail` yet), up to the first one that is no user's turn with an answer that nobody speaks over; and
    `quiet(count)`, frames of its user's channel that are quiet to the runtime's rule (`head.loud`), as often as
    they are needed.

    A turn of the user is the frames from its first loud one to the last one of its speech: behind the end that
    its event has, as long as a loud frame follows within `script.LIKELY` frames. A record whose room is loud to
    the rule gives nothing: its turn does not end before the answer, or fewer than `script.END` of its frames are
    quiet with their neighbours.

    An utterance of the pool `fact` (`stored`) is one turn that nobody answers in its source: the mouth takes the
    floor 2 to 6 frames behind it, and the quiet frames are silence, as the utterance has it around its speech."""
    if "wave" in record:
        frames = record["wave"].reshape(-1, SAMPLES)
        said = np.flatnonzero(head.loud(record["wave"]))
        if not len(said):
            return [], None
        offset = 2 + zlib.crc32(record["meta"].id.encode()) % 5
        one = {"user": frames[said[0] : said[-1] + 1], "kind": "statement", "last": int(said[-1]), "offset": offset}
        return [one], lambda count: np.zeros((count, SAMPLES), np.float32)
    meta, frames = record["meta"], record["meta"].frames
    user, agent = (channel[: frames * SAMPLES] for channel in unpack(record["audio"]))
    if len(user) < frames * SAMPLES:
        return [], None
    said, events, made = head.loud(user), meta.events, []
    label, fed = (np.asarray(record[name]).tolist() for name in ("label", "fed"))
    pool = user.reshape(-1, SAMPLES)[np.convolve(said, np.ones(5), "same") == 0]
    if len(pool) < script.END:
        return [], None
    for at in range(0, len(events) - 1, 2):
        asked, answer = events[at], events[at + 1]
        if (asked["type"], answer["type"]) != ("user_turn", "agent_turn") or answer.get("yielded"):
            break
        se, last = answer["se_f"], asked["end_f"]
        first = next((frame for frame in range(max(asked["start_f"] - 3, 0), last + 1) if said[frame]), None)
        while last <= se + script.END and said[last + 1 : last + 1 + script.LIKELY].any():
            last += 1 + int(np.argmax(said[last + 1 : last + 1 + script.LIKELY]))
        stop = (events[at + 2].get("start_f", frames) - 3 if at + 2 < len(events) else frames) * SAMPLES
        pcm = agent[se * SAMPLES : stop]
        sounds = np.flatnonzero(np.abs(pcm) > 1e-4)
        if first is None or last > se + script.END or not len(sounds) or (made and first <= made[-1]["last"]):
            break
        last = max(frame for frame in range(first, last + 1) if said[frame])
        rows = [(frame - se, label[frame], fed[frame]) for frame in range(se, answer["ss_f"] + 1)]
        made.append({"user": user.reshape(-1, SAMPLES)[first : last + 1], "kind": asked["kind"], "last": last})
        made[-1] |= {"offset": se - last, "rows": rows, "pcm": pcm[: sounds[-1] + 1]}
    return made, lambda count: pool[np.arange(count) % len(pool)].copy()


def glued(exchanges, steps, quiet) -> list[dict]:
    """The user's turns of the steps `steps` (`head.plan`): the exchanges of `parts`, `glue` of them as one turn
    with four quiet frames between two, each with its `tail`, the quiet frames that the head hears behind it."""
    made, at = [], 0
    for step in steps:
        mine = exchanges[at : at + step["glue"]]
        frames = [piece for part in mine for piece in (part["user"], quiet(4))][:-1]
        made.append(mine[-1] | {"user": np.concatenate(frames), "kind": mine[0]["kind"]})
        made[-1]["tail"] = quiet(script.LIKELY)
        at += step["glue"]
    return made


def hear(beside, clips, steps, quiet, rng=None, slow=False) -> list:
    """What the head writes for every turn of the rule over the user's turns `clips` (`glued`), through `beside`
    (`saplex.serve.engines.head.Beside` with a feed that does nothing): every frame is heard as the engine
    gives it, and the head has all the time it wants before the next (with `slow`, SLOW slices, and REST quiet
    frames behind a turn). The tokens of each script, None for a turn without (over 32 s, or the head failed).

    The mouth delegates where `head.compose` has it do so: two frames behind its SE, which is before the user's
    last loud frame in a turn `early` of `steps`; the delegation of a cut script goes over to the next turn.
    With `rng`, a turn `cut` gets `fed`, the tokens that the mouth is fed before the user speaks again (FED;
    None: all); the head then keeps one more of its script as the turn before, as it does when the next turn
    stops it. Where the user goes on inside a clip behind a pause that ends a turn of the rule, the head keeps of
    its script what the served head would have written until then (WRITES; not with `slow`, which stops it)."""
    beside.start(math.inf)
    ticks, found, began = itertools.count(), [], 0
    for clip, step in zip(clips, steps, strict=True):
        rest = quiet(REST if slow else script.END + 2)
        early = step["early"] if step["kind"] == "early" else -max(1, clip["offset"])
        asks = None if step["kind"] == "self" else len(clip["user"]) + 1 - early  # the frame of DELEGATE
        for at, pcm in enumerate([*clip["user"], *clip["tail"], *rest]):
            wrote = beside.turn.script
            beside.hear(pcm, bool(np.abs(pcm).max() > MIC_PEAK))
            began = began if wrote or not beside.turn.script else beside.frame
            if at and beside.turn.frames == 1 and beside.head.said and not slow:  # a new turn inside the clip
                ready = int((beside.frame - began - WRITES[0]) / WRITES[1]) + 1
                beside.head.said -= len(beside.head.written) - min(max(ready, 0), len(beside.head.written))
            beside.asked = beside.asked or at == asks
            if slow:
                beside.work(next(ticks) + 2 * SLOW, lambda: next(ticks))
            else:
                beside.work(math.inf)
            if beside.turn.quiet == script.END and beside.turn.frames:
                found.append(None)
            if found and beside.turn.quiet >= script.END and beside.turn.script and not beside.dead:
                found[-1] = list(beside.head.written)
        if step["kind"] == "cut":
            whole = found[-1] or []
            if rng is not None:
                cut = len(whole) > FED[1] + FED[2] and rng.random() < FED[0]
                step["fed"] = int(rng.integers(FED[1], len(whole) - FED[2])) if cut else None
            if step.get("fed") is not None:
                beside.head.said -= len(whole) - step["fed"] - 1
                beside.asked = True
    return found


def same(beside, late, exchanges, quiet) -> Counter:
    """Issue #171 on the user's turns of `exchanges` (`parts`), two glued into one so that a turn has a pause and
    often a second window of the ear, all read as they are heard: the `turns`, and those with the same script as
    served (`beside`) and without prefill (`late`: `late`), as served and with SLOW slices a frame (`slow`), and
    the latter without prefill (`slow late`)."""
    steps = [{"kind": "read", "glue": 2}] * (len(exchanges) // 2)
    clips = glued(exchanges, steps, quiet)
    served, slow, other, both = (
        hear(one, clips, steps, quiet, slow=slowly) for one in (beside, late) for slowly in (False, True)
    )
    found = Counter(turns=len(served), long=sum(len(clip["user"]) > 100 for clip in clips))
    for name, ours, theirs in (("late", served, other), ("slow", served, slow), ("slow late", slow, both)):
        found[name] = sum(a == b for a, b in zip(ours, theirs, strict=True))
    return found


def details(written) -> tuple[list[str], list]:
    """The numbers of the script `written`, in digits (`fresh.digits`: 五時 is 5時) with the character behind each
    if that is kana or kanji (its counter), and the names that the dictionary finds in it."""
    numbers = [found.group() for found in re.finditer(r"\d+(?:\.\d+)?[ぁ-んァ-ヶ一-龥]?", fresh.digits(written))]
    return numbers, [one for one in analyse(written) if "固有名詞" in one.pos]


def kinds_of(written) -> list[str]:
    """What the script `written` has for the mouth to copy: `number` (one that is no time), `time` (a number
    before 時, 分, 秒, 月, 日, 年 or 曜), `name`, or `plain` alone."""
    numbers, names = details(written)
    times = [number for number in numbers if number[-1] in "時分秒月日年曜"]
    found = ["time"] * bool(times) + ["number"] * (len(times) < len(numbers)) + ["name"] * bool(names)
    return found or ["plain"]


def faithful(written, reading) -> bool:
    """Whether the reading `reading` of the script `written` has every number of the script with its counter and
    every name of it (`details`), a name as written or as it is read, and is not written in kana alone where the
    script has kanji."""
    numbers, names = details(written)
    theirs, kana = fresh.digits(reading), to_kana(reading)
    if not all(re.search(rf"(?<![\d.]){re.escape(number)}", theirs) for number in numbers):
        return False
    if re.search("[一-龥]", written) and not re.search("[一-龥]", reading):
        return False
    return all(one.surface in reading or (one.reading and one.reading in kana) for one in names)


def ends(tokens, ids) -> list[int]:
    """The characters that the first tokens of `ids` spell, for each of them (`tokens`: their bytes)."""
    data = list(itertools.accumulate((tokens.get(one, b"") for one in ids), initial=b""))[1:]
    return [len(one.decode(errors="ignore")) for one in data]


def readings(written, tok, tokens, ask) -> tuple[list, Counter]:
    """A row for the synthesis (`display`, `reading`, `ids`, `text`) for each script of the texts `written`, None
    where there is none, and why not, counted. `ask(conversations, limit)` gives Gemma's answer to each ("" for one
    that does not end within `limit` tokens), written without sampling; `tok` and `tokens` are the tokenizer of the
    thinker and the bytes of its tokens. A reading is kept if it passes the filter of a reply (`accept_reply`: the
    characters, two sentences and 60 tokens at most), is `faithful` and has a kana reading (`textgen.read`)."""
    answers = ask([[{"role": "user", "content": READ.format(written=one)}] for one in written], 96)
    rows, why = [], Counter()
    for one, answer in zip(written, answers, strict=True):
        ids = tok(answer)["input_ids"]
        reason = accept_reply(answer, ids, ReplySpec(tokens))[1] if answer else "cut"
        reason = reason or ("" if faithful(one, answer) else "detail")
        why[reason or "kept"] += 1
        rows.append(None if reason else {"display": answer, "ids": ids})
    kept = [at for at, row in enumerate(rows) if row]
    read = textgen.read([rows[at]["display"] for at in kept], lambda asked: ask(asked, 128))
    for at, found in zip(kept, read, strict=True):
        if found is None:
            why["kept"], why["kana"], rows[at] = why["kept"] - 1, why["kana"] + 1, None
        else:
            fixed = [(span, kana) for span, kana, _ in found[1]]
            rows[at] |= {"reading": found[0], "text": spoken(rows[at]["display"], fixed)}
    return rows, why


def write(out, commit, deadline, lock, persona, names, count, seed, compare=0) -> dict:
    """The job `write`: `plan.json` (for every head record its source, its steps and the scripts of the head),
    `rows.json` (the readings and the holding answers, as the synthesis takes them) and `fillers.json` (the
    tokens of FILLERS) below `out`, and the numbers of the run. `names` are the folders of the sources, `count`
    the records that are planned, from every folder as many. A folder that is done is in `plans/` and a restart
    reads it there.

    With `compare`, the head also hears the turns of that many dialogues with and without prefill (`same`, issue
    #171), and the result has what it counts under `same`."""
    import torch

    from saplex.serve.engines.head import Beside, Head

    started = time.time()
    textgen.verify(lock)
    tokens, sources = japanese.vocabulary(), folders(names)
    thinker, tok, extractor = japanese.load(False)
    one = Head(thinker, tok, extractor, persona)
    one.open()
    beside, late = (Beside(one, lambda token: None, SAMPLE_RATE, prefill) for prefill in (True, False))
    loaded, each = time.time(), -(-count // len(sources))
    plans, equal = [], Counter()
    for number, (name, pool, folder) in enumerate(sources):
        done = Path(out, "plans", f"{number:04d}.json")
        if not done.exists():
            volume.check_deadline(deadline)
            found = []
            shares = {"read": 1.0} if pool == "fact" else SHARES
            for record in stored(pool, folder):
                if len(found) == each:
                    break
                heldout.check([record["meta"].user_voice])
                exchanges, quiet = parts(record)
                rng = np.random.default_rng(zlib.crc32(f"{seed}:{name}:{record['meta'].id}".encode()))
                kinds = [part["kind"] for part in exchanges]
                steps = head.plan(kinds, [len(part["user"]) for part in exchanges], rng, shares) if kinds else []
                if not steps:
                    continue
                clips = glued(exchanges, steps, quiet)
                for clip, step in zip(clips, steps, strict=True):
                    said = head.loud(clip["user"])  # a pause of its last turn of the rule: the others end before
                    paused = head.pause(said[head.turns(said)[-1][0] :], rng) if step["kind"] == "early" else None
                    if paused and rng.random() < PAUSED:
                        step["early"] = paused
                if compare and len(exchanges) > 1:
                    compare -= 1
                    equal += same(beside, late, exchanges, quiet)
                written = hear(beside, clips, steps, quiet, rng)
                if pool == "fact" and not any(details(japanese.text(tokens, written[-1] or []))):
                    continue  # an utterance of facts is planned if the head's script has a number or a name
                found.append({"folder": name, "pool": pool, "id": record["meta"].id, "steps": steps})
                found[-1] |= {"scripts": written, "turns": [len(head.turns(head.loud(c["user"]))) for c in clips]}
            done.parent.mkdir(parents=True, exist_ok=True)
            done.write_text(json.dumps(found), encoding="utf-8")
            commit()
            print(f"{name}: {len(found)} records, {time.time() - loaded:.0f} s", flush=True)
        plans += json.loads(done.read_text(encoding="utf-8"))
    heard = time.time()
    del beside, late, one
    simulator, gtok = textgen.load_simulator(False)

    def ask(conversations, limit):
        settings = textgen.STOP | {"max_new_tokens": limit, "do_sample": False}
        rows = [textgen.simulator_ids(gtok, messages) for messages in conversations]
        write = lambda part: japanese.generate(simulator, gtok, part, **settings)  # noqa: E731
        made, _ = japanese.batched(rows, write, deadline, textgen.TURN_END, textgen.PAD)
        return [textgen.utterance(gtok, row) or "" for row in made]

    asked = {}  # (record, turn of the rule) of every script that is read
    for at, record in enumerate(plans):
        turn = 0
        for k, (step, turns) in enumerate(zip(record["steps"], record["turns"], strict=True)):
            turn += turns
            if step["kind"] not in ("self", "none") and record["scripts"][turn - 1]:
                asked[at, k] = japanese.text(tokens, record["scripts"][turn - 1])
    made, why = readings(list(asked.values()), tok, tokens, ask)
    rows = []
    for (at, k), row in zip(asked, made, strict=True):
        if row:
            rows.append(row | {"id": f"{at:04d}-{k:02d}", "role": "agent", "kind": "statement"})
            plans[at]["steps"][k]["row"] = rows[-1]["id"]
    for kind, lines in HOLD.items():
        for k, line in enumerate(lines):
            rows.append({"id": f"{kind}-{k:02d}", "role": "agent", "kind": "statement", "display": line, "text": line})
            rows[-1] |= {"ids": tok(line)["input_ids"], "reading": to_kana(line)}
    rows = [row | {"target": "", "yomi": "", "heard": None} for row in rows]
    Path(out, "plan.json").write_text(json.dumps(plans), encoding="utf-8")
    Path(out, "fillers.json").write_text(json.dumps({one: tok(one)["input_ids"] for one in FILLERS}), encoding="utf-8")
    Path(out, "rows.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    lengths = sorted(len(one) for record in plans for one in record["scripts"] if one)
    result = {"records": len(plans), "by_pool": Counter(record["pool"] for record in plans)}
    result |= {"steps": Counter(step["kind"] for record in plans for step in record["steps"])}
    result |= {"scripts": len(lengths), "tokens": [lengths[len(lengths) * q // 4] for q in (1, 2, 3) if lengths]}
    result |= {"whole": sum(n < head.MOST for n in lengths), "readings": why, "rows": len(rows), "same": equal}
    result |= {"turns": sum(len(record["scripts"]) for record in plans)}
    result |= {"seconds": {"load": loaded - started, "hear": heard - loaded, "read": time.time() - heard}}
    result |= {"gpu": torch.cuda.get_device_name(), "peak": torch.cuda.max_memory_allocated()}
    Path(out, "result.json").write_text(json.dumps(result), encoding="utf-8")
    commit()
    return result


def said(row, clip, words, spans, read, tokens=None, written=None):
    """What `head.compose` reads of the reply `row` (a row of `rows.json`) with the clip `clip` (its numbers, as
    `tts_bakeoff.tabulate` gives them), the aligner's `words` and the characters `spans` of its tokens; None if
    its timing is not sure. With `written`, the tokens of the script that it reads, `need` (`head.needs`), and
    None too for a reading that is not `faithful`."""
    timing = token_onsets(row["display"], row["reading"], [tuple(span) for span in spans], words)
    if timing.confidence < CONFIDENCE or len(timing.onset_s) != len(row["ids"]):
        return None
    cand = dict.fromkeys(timing.bunsetsu_starts, 1) | dict.fromkeys(timing.morph_starts, 2)
    made = {"ids": row["ids"], "onsets": timing.onset_s, "cand": cand, "pauses": timing.pauses, "need": []}
    made |= {"pcm": read(clip["file"]), "end": words[-1][2], "timing": timing, "row": row, "voice": clip["voice"]}
    if written:
        text = japanese.text(tokens, written)
        if not faithful(text, row["display"]):
            return None
        made["need"] = head.needs(text, ends(tokens, written), row["display"], ends(tokens, row["ids"]))
    return made


def alone(one, spec):
    """The turn in which the mouth says the reading `one` (`said`) by itself: `rows` and `pcm` of a part of
    `head.compose`; None if the planner rejects it."""
    reply = Utterance("agent", one["row"]["display"], one["row"]["reading"], one["ids"], "statement", one["voice"])
    made = build_stream(reply, one["timing"], spec, {})
    if isinstance(made, Rejection):
        return None
    label, fed, _, stats = made
    clip = stats["clip"] * SAMPLES  # the sample, from the SE, at which the clip starts
    pcm = np.concatenate([np.zeros(max(0, clip), np.float32), one["pcm"][max(0, -clip) :]])
    return {"rows": [(k, y, x) for k, (y, x) in enumerate(zip(label, fed, strict=True))], "pcm": pcm}


def build(plans, rows, found, heard, seen, read, fillers, selves, spec, stream, pack, gen, tokens, seed, first, counts):
    """The head records of the plans `plans` (`plan.json`; `first` is the number of the first), one after the
    other; `counts` counts what became of each (`kept`, or why not), the kinds of the agent's turns and the
    scripts.

    `rows` are the rows of `rows.json` by id, and `found`, `heard`, `seen`, `read` what `saplex.cloud.records.turns`
    takes for their clips. `fillers` has for each of FILLERS the `(ids, clip)` of the mouth's fillers: a turn
    starts with one of them and the comma that closes it, as a phrase of a reply is closed before a pause, and in
    the share of TWICE the filler of TWICE follows another one, behind a pause of its own. `selves` has
    `(record, exchange)`
    of the delegated turns that the mouth answers by itself after all, with the reading (`margins`); a turn whose
    script has a number or a name (`details`) stays delegated. A record
    ends before the first delegated exchange whose reading has no usable clip. `spec`, `stream`, `pack`, `gen`
    and `tokens` are those of `saplex.cloud.records.build`. `counts` also has the scripts of the kept records
    that are read, by what they have (`script number`, `script time`, `script name`, `script plain`) and those
    of SHORT tokens at most (`script short`).
    """
    sources, comma = {}, next(one for one, text in tokens.items() if text == "、".encode())

    def filler(rng):
        again, share, gap = TWICE
        name = sorted(fillers)[int(rng.integers(len(fillers)))]
        ids, clip = fillers[name][int(rng.integers(len(fillers[name])))]
        second = None  # of a second filler: the token with which it starts, the sample at which it sounds
        if name != again and rng.random() < share:
            more, other = fillers[again][int(rng.integers(len(fillers[again])))]
            quiet = np.zeros(round(gap * RATE), np.float32)
            second = (len(ids) + 1, len(clip) + len(quiet) + sound(other)[0])
            ids, clip = [*ids, comma, *more], np.concatenate([clip, quiet, other])
        return [*ids, comma], clip, second

    def ready(row, written=None):
        clip = found.get(row)
        if clip is None or not clip["passes"]:
            return None
        return said(rows[row], clip, heard[clip["file"]], seen[clip["file"]], read, tokens, written)

    holds = {kind: [one for k in range(len(HOLD[kind])) if (one := ready(f"{kind}-{k:02d}"))] for kind in HOLD}
    for number, record in enumerate(plans, first):
        name, folder = f"h-{number:06d}", record["folder"]
        if folder not in sources:  # the records of a folder, as they come: the plans follow their order
            sources = {folder: stored(*folders([folder])[0][1:])}
        source = next(one for one in sources[folder] if one["meta"].id == record["id"])
        rng = np.random.default_rng(zlib.crc32(f"{seed}:{name}".encode()))
        exchanges, quiet = parts(source)
        steps, turn, mine, kinds = [], 0, [], Counter()
        for k, (planned, turns) in enumerate(zip(record["steps"], record["turns"], strict=True)):
            turn += turns
            one = dict(planned)
            if one["kind"] == "none":
                pool = holds["long" if one["glue"] > 1 else "failed"]
                one["said"] = pool[int(rng.integers(len(pool)))] if pool else None
            elif one["kind"] != "self":
                one["said"] = ready(one["row"], record["scripts"][turn - 1]) if "row" in one else None
            if one["kind"] != "self" and one["said"] is None:
                break
            lone = {}
            fresh_turn = not steps or steps[-1].get("fed") is None  # no delegation goes over to this turn
            text = japanese.text(tokens, record["scripts"][turn - 1] or [])
            if (number, k) in selves and one["kind"] == "read" and fresh_turn and not any(details(text)):
                lone = alone(one["said"], spec) or {}
                one = {"kind": "self", "glue": 1} if lone else one
            if one["kind"] not in ("self", "none"):
                kinds.update(f"script {kind}" for kind in kinds_of(text))
                kinds.update(["script short"] * (len(record["scripts"][turn - 1]) <= SHORT))
            one["filler"] = filler(rng)
            steps.append(one)
            mine.append(lone)
        if not steps:
            counts["no reading"] += 1
            continue
        if steps[-1]["kind"] == "cut":  # no turn of the user is left to speak over it
            steps[-1]["kind"] = "read"
        clips = [part | lone for part, lone in zip(glued(exchanges, steps, quiet), mine, strict=True)]
        line = head.compose(clips, quiet, steps, record["scripts"], rng, spec)
        if isinstance(line, Rejection):
            counts[line.reason] += 1
            continue
        with stream() as step:
            user, agent = encode(step, line["user"], line["agent"])
        old = source["meta"]
        more = {"source": f"{folder}:{old.id}", "pool": record["pool"]}
        more |= {"user_side": old.gen["user_side"]} if "user_side" in old.gen else {}
        meta = DialogueMeta(
            id=name,
            split="train",
            stage=["head"],
            seed=seed,
            frames=len(line["label"]),
            persona="persona_ja",
            agent_voice=old.agent_voice,
            user_voice=old.user_voice,
            noise_dbfs=old.noise_dbfs,
            events=line["events"],
            heard_tokens=line["heard"],
            gen=gen | more,
            rights_id=old.rights_id,
        )
        arrays = {name: line[name] for name in ("fed", "label", "cls")} | {"user_codes": user, "agent_codes": agent}
        made = {"meta": meta, "audio": pack(line["user"], line["agent"])} | arrays
        made = head.with_scripts(made, line["scripts"])
        if problems := check_record(made, spec, tokens):
            counts[problems[0][:40]] += 1
            continue
        counts["kept"] += 1
        counts.update(kinds)
        counts.update(f"turn {event['head']}" for event in line["events"] if event["type"] == "agent_turn")
        told = [event for event in made["meta"].events if event["type"] == "script"]
        counts.update(f"script {'whole' if event['confirmed'] else 'cut'}" for event in told)
        yield made


def margins(turns, margin, alone=None) -> list[tuple[int, int]]:
    """The delegated turns that the mouth answers by itself: `(record, exchange)` of the rows `turns` of
    `labels.json`, `[record, exchange, loss with the script, loss without, tokens]`, whose script lowers the
    mouth's loss on the reading (nats a token) by less than `margin` or, with `alone`, whose reading the mouth
    gives a loss below `alone` without the script, whatever the script does (decision 0114)."""
    return [
        (record, exchange)
        for record, exchange, helped, without, _ in turns
        if (without - helped < margin if alone is None else without < alone)
    ]


def started(path, told, parts) -> None:
    """Keeps in the file `path` what a job was started with, `told`, beside the folder `parts` of what it has
    done. ValueError if the parts there are of a start with something else, or of one that kept nothing: a job
    goes on from the parts that it finds, and would take them for its own."""
    path = Path(path)
    before = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if before != told and (before is not None or Path(parts).exists()):
        raise ValueError(f"{parts} was not made by a start with {path.name} as now: remove it, or start as before")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(told), encoding="utf-8")


def gains(model, record, alone, spec, pad) -> list[list]:
    """For every turn `read` of the head record `record`: its exchange, the loss of the mouth `model` on the word
    pieces of its reading (nats a token) with the scripts of the record as positions of text
    (`duplex_data.scripted`), the same without the script of that turn, and the word pieces. `alone` are the
    tokens of the persona before the frames; a mouth with the streaming ear hears the wave of the record
    (`duplex_data.user_wave`)."""
    import torch
    from torch.nn.functional import cross_entropy

    from saplex.train import duplex_data, duplex_loss, thinker_data

    heard = {"wave": duplex_data.user_wave(record)} if model.ear is not None else {}
    example = duplex_data.two_channel(record | heard, alone, spec)
    device, script, events = model.pin.device, record["script"], record["meta"].events

    def loss(rows, frames):
        made = duplex_data.scripted(example, rows, len(alone))
        at = np.flatnonzero(made["audio"])[frames]
        with torch.no_grad(), torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            states = model(duplex_loss.inputs(model, thinker_data.batch([made], pad)))[0, at]
            return float(cross_entropy(model.logits(states), torch.as_tensor(made["targets"][at], device=device)))

    found = []
    for k, turn in enumerate(event for event in events if event["type"] == "agent_turn"):
        mine = [e for e in events if e["type"] == "script" and turn["se_f"] < e["start_f"] <= turn["ss_f"]]
        words = np.flatnonzero(np.asarray(record["cls"])[: turn["ss_f"] + 1] == duplex_data.WORD)
        frames = words[words >= turn["se_f"]][turn["filler"] :]
        if turn["head"] == "read" and len(mine) == 1 and len(frames):
            others = script[(script[:, 0] < mine[0]["start_f"]) | (script[:, 0] > mine[0]["end_f"])]
            found.append([k, loss(script, frames), loss(others, frames), len(frames)])
    return found


def label(out, commit, deadline, model, alone, name, pack, spec, pad) -> dict:
    """The job `label` for the set `name` of head records and the mouth `model` of the pack `pack`: `labels.json`
    below `out` with `turns`, the rows `[record, exchange, loss with the script, loss without, word pieces]` of
    every turn `read` (`gains`), and the deciles of what the script takes off the loss. A shard that is done is in
    `labels/` and a restart reads it there, for the same set and pack alone (`started`); a record that the memory
    of the GPU does not hold is left out and counted."""
    import torch

    started(Path(out, "label.json"), {"set": name, "pack": pack}, Path(out, "labels"))
    turns, left = [], 0
    for path in sorted(Path(ROOT, name, "shards").glob("*.tar")):
        done = Path(out, "labels", f"{path.stem}.json")
        if not done.exists():
            volume.check_deadline(deadline)
            rows = []
            for record in shards.read_shard(path):
                try:
                    rows += [[int(record["meta"].id[2:]), *one] for one in gains(model, record, alone, spec, pad)]
                except torch.OutOfMemoryError:
                    left += 1
                    torch.cuda.empty_cache()
            done.parent.mkdir(parents=True, exist_ok=True)
            done.write_text(json.dumps(rows), encoding="utf-8")
            commit()
        turns += json.loads(done.read_text(encoding="utf-8"))
    taken = sorted(alone - helped for _, _, helped, alone, _ in turns)
    result = {"set": name, "pack": pack, "read": len(turns), "left": left}
    result |= {"deciles": [round(taken[len(taken) * q // 10], 3) for q in range(1, 10) if taken]}
    Path(out, "labels.json").write_text(json.dumps(result | {"turns": turns}), encoding="utf-8")
    commit()
    return result
