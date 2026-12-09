"""The records of real conversations (task M7-A9; docs/spec/03-data-pipeline.md, "Real conversations").

`convert` takes the tracks of one conversation (24 kHz, one for each speaker) and the turns of each speaker and
returns records. The models are given as functions, so that the same code runs on the stand-ins of the tests and on
the models of `scripts/basis.py`:

- `models.hear(clips)`: the ids that the thinker writes for clips (24 kHz) when asked for the transcript;
- `models.words(clips, texts)`: `[(word, start_s, end_s)]` of the aligner for each clip and its text;
- `models.spell(ids)`: the text of token ids;
- `models.codes(user, agent)`: the Mimi codes `[T, 8]` of two channels.

For every ordered pair (agent, user) the stretches with these two speakers only are cut (`saplex.datagen.basis`),
every agent turn in them is heard again, tokenized by the thinker's tokenizer, timed and made a stream turn, and
the stretches are laid out and encoded. A turn that cannot be placed leaves out the stretch around it if it is long,
and is dropped alone if it is short (a backchannel). Speakers get labels that say nothing about the dataset.
"""

from collections import Counter

from saplex.align.mapping import char_spans, token_onsets
from saplex.datagen import basis
from saplex.datagen.quality import check_record
from saplex.datagen.readings import reading
from saplex.datagen.schema import DialogueMeta, Utterance
from saplex.datagen.streams import FRAME, Rejection, build_stream
from saplex.datagen.timeline import RATE, SAMPLES
from saplex.text import charset

SPEECH = 30.0  # s of speech that a speaker needs to be taken as an agent or a user
BATCH = 16  # clips that the thinker hears in one call
STAGE = ("4a",)  # the stage whose data these records are (plan v2, A9)


def label(number, speaker) -> str:
    """The label of a speaker of the conversation `number`: `bs-` and two numbers, nothing of the dataset."""
    return f"bs-{number:03d}-{speaker}"


def speakers(by_speaker) -> list[int]:
    """The speakers with at least SPEECH seconds of turns, in the order of their keys."""
    return [who for who, rows in sorted(by_speaker.items()) if sum(e - s for s, e in rows) >= SPEECH]


def place(models, tok_ids, clips, spec, tokens) -> list[dict | str]:
    """For each of `clips` (24 kHz), `{ids, display, timing}` of the agent's turn in it, or the reason why it cannot
    be placed: `silent` (no text), `characters` (a character that the scripts do not allow, or ids that are not
    text), `alignment` (the aligner did not find it)."""
    out = [None] * len(clips)
    texts = []
    for at, ids in enumerate(tok_ids):
        display = models.spell(ids) if ids else ""
        if not display.strip():
            out[at] = "silent"
        elif "�" in display or not charset.is_allowed_text(display) or any(i not in tokens for i in ids):
            out[at] = "characters"
        else:
            texts.append(at)
    words = models.words([clips[at] for at in texts], [models.spell(tok_ids[at]) for at in texts])
    for at, found in zip(texts, words, strict=True):
        ids, display = tok_ids[at], models.spell(tok_ids[at])
        spans = char_spans([models.spell(ids[: k + 1]) for k in range(len(ids))])
        timing = token_onsets(display, reading(display, {}), spans, found)
        made = build_stream(Utterance("agent", display, reading(display, {}), ids, "statement", "bs"), timing, spec, {})
        out[at] = (
            made
            if isinstance(made, Rejection)
            else {"ids": ids, "display": display, "built": made, "end": found[-1][2]}
        )
        if isinstance(made, Rejection):
            out[at] = "alignment"
        else:
            out[at]["onsets"] = timing.onset_s
    return out


def convert(number, tracks, by_speaker, models, spec, tokens, gen, seed=0) -> tuple[list[dict], dict]:
    """The records of the conversation `number` and what became of its time and its turns. `tracks` maps a speaker
    to its track (float32, 24 kHz, as long as the conversation), `by_speaker` to its turns (`basis.turns`).
    `tokens` are the bytes of the thinker's tokens by id (`japanese.vocabulary`); `gen` goes to the meta of every
    record. A conversation that is held out raises (`basis.refuse`)."""
    basis.refuse(number)
    total = len(next(iter(tracks.values()))) / RATE
    stats = Counter()
    pairs = [(a, u) for a in speakers(by_speaker) for u in speakers(by_speaker) if a != u]
    first = {pair: basis.windows(by_speaker, *pair, total) for pair in pairs}
    asked = sorted(
        {
            (a, turn)
            for (a, _), (frames, _) in first.items()
            for f0, f1 in frames
            for turn in by_speaker[a]
            if turn[0] >= f0 * FRAME and turn[1] <= f1 * FRAME
        }
    )
    clips = {key: tracks[key[0]][slice(*basis.clip_range(key[1]))] for key in asked}
    heard = {}
    for start in range(0, len(asked), BATCH):
        part = asked[start : start + BATCH]
        done = place(models, models.hear([clips[key] for key in part]), [clips[key] for key in part], spec, tokens)
        heard |= dict(zip(part, done, strict=True))
    stats["agent turns heard"] = len(heard)
    for placed in heard.values():
        stats["turns placed" if isinstance(placed, dict) else f"turns lost: {placed}"] += 1
    records = []
    for (agent, user), (_, used) in first.items():
        lost = [t for t in by_speaker[agent] if isinstance(heard.get((agent, t)), str) and t[1] - t[0] > basis.BACK_S]
        frames, used = basis.windows(by_speaker, agent, user, total, cuts=lost)
        stats.update({f"seconds: {why}": seconds for why, seconds in used.items()})
        for at, (f0, f1) in enumerate(frames):
            name = f"bs-{number:03d}-{agent}{user}-{at:03d}"
            spoken = []
            for turn in by_speaker[agent]:
                one = heard.get((agent, turn))
                if not isinstance(one, dict) or not (f0 * FRAME <= turn[0] and turn[1] <= f1 * FRAME):
                    continue
                begin = basis.clip_range(turn)[0]
                spoken.append(
                    {
                        "frame": begin // SAMPLES - f0,
                        "pcm": clips[agent, turn],
                        "stream": one["built"],
                        "onsets": one["onsets"],
                        "end": one["end"],
                    }
                )
            said = [
                (max(s, f0 * FRAME) - f0 * FRAME, min(e, f1 * FRAME) - f0 * FRAME)
                for s, e in by_speaker[user]
                if s < f1 * FRAME and e > f0 * FRAME
            ]
            lay = basis.lay(f1 - f0, tracks[user][f0 * SAMPLES : f1 * SAMPLES], spoken, said, spec)
            stats["turns dropped: too close"] += len(lay["dropped"])
            user_codes, agent_codes = models.codes(lay["user"], lay["agent"])
            meta = DialogueMeta(
                id=name,
                split="train",
                stage=list(STAGE),
                seed=seed,
                frames=f1 - f0,
                persona="persona_ja",
                agent_voice=label(number, agent),
                user_voice=label(number, user),
                noise_dbfs=0.0,
                events=lay["events"],
                heard_tokens=lay["heard"],
                gen=gen,
                rights_id=basis.RIGHTS,
            )
            one = {"meta": meta, "user_codes": user_codes, "agent_codes": agent_codes} | {
                k: lay[k] for k in ("fed", "label", "cls")
            }
            if problems := check_record(one, spec, tokens):
                stats["records refused: " + problems[0][:20]] += 1
                continue
            records.append(one | {"audio": None})
            for event in lay["events"]:
                stats[f"events: {event['type']}"] += 1
            stats["seconds in records"] += (f1 - f0) * FRAME
    return records, dict(stats)
