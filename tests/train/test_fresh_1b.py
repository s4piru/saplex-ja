"""Stage 1b on the fresh questions, for a thinker with the streaming ear (docs/spec/04-thinker-training.md, "Guards
of stage 1b"): the weights of the details, the leak checks, the longest micro-batches, the dev measure of every
pack and the early stopping."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).parents[1] / "model")]
import test_student_script  # noqa: E402
from test_student_script import digits, windows  # noqa: E402
from test_thinker import VOCAB  # noqa: E402
from test_thinker_ear import student  # noqa: E402
from test_thinker_train import END, HEAD, PAD, TAIL, Tok, model  # noqa: E402

from saplex.datagen import user_side  # noqa: E402
from saplex.model import ear, lora, thinker  # noqa: E402
from saplex.train import guards, thinker_data, thinker_loss  # noqa: E402

pytestmark = pytest.mark.torch
script = test_student_script.script  # the script with the ids of the tiny thinker, and audio files that are arrays
STEP = ear.STEP
BOX = {"type": "number", "surface": "17箱", "forms": ["十七箱", "17箱"]}
CUP = {"type": "number", "surface": "4杯", "forms": ["四杯", "4杯"]}
TOKENS = {20: b"17", 21: "箱".encode(), 22: "です".encode(), 23: "箱".encode()[:2], 24: "箱".encode()[2:]}


def row(text, found=(), pair=None, kind="plain", voice="u001", split="train", frame=None):
    made = {"text": text, "details": list(found), "pair": pair, "kind": kind, "voice": voice, "split": split}
    return made | {"frame": frame}


def folder_of(script, folder, rows, sizes, answers, seed=0):
    """A folder of fresh questions: the windows of its utterances, the teacher's answers and the meta."""
    audio = windows(script, folder, [one["text"] for one in rows], sizes, seed=seed)
    (folder / "answers.json").write_text(json.dumps(answers), encoding="utf-8")
    (folder / "meta.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return audio


def test_the_answers_weigh_the_ids_of_a_detail_and_the_longest_micro_batches_are_tried(script, tmp_path, monkeypatch):
    assert script.pieces(TOKENS, [22, 20, 23, 24, END]) == ["です", "17", "", "箱", ""]  # a character in two ids
    rows = [row("十七箱を送ります。", [BOX]), row("はい。")]
    folder_of(script, tmp_path / "q", rows, [4, 5], [[22, 20, 23, 24, END], [22, END]])
    windows(script, tmp_path / "w", ["6", "7", "8"], [3, 9, 6], seed=1)
    monkeypatch.setattr(script.japanese, "vocabulary", lambda: TOKENS)
    tiny = student()
    state = {key: value.detach().clone() for key, value in thinker.trainable_state(tiny).items()}
    # The teacher reads without the LoRA of the thinker; the ear's own LoRA and its rows stay.
    ones = {key: torch.ones_like(value) for key, value in state.items()}
    off = {key for key, value in script.bare(ones).items() if not value.any()}
    assert off == {key for key in state if key.startswith("lora.") and ".B." in key} and len(off) == 8
    assert all(value.all() for key, value in script.bare(ones).items() if key not in off)
    settings = {"details": 2.5, "batch": 2, "streams": 16}
    asked = ("1b", [], [tmp_path / "w"], digits, "p", settings)  # the sentences of a stream are joined
    _, made, update = script.staged(*asked, state=state, taught=[tmp_path / "q"], student=True)
    assert made(0)["weights"] == [1.0, 2.5, 2.5, 2.5, 1.0] and made(1)["weights"] == [1.0, 1.0]
    # The longest utterances (frames and ids of the answer), each with one of the longest windows, or streams.
    alone, streams = script.sized(["6", "7", "8"], script.audible([tmp_path / "w"], "train")[1], 200)
    assert alone == [4, 10, 7] and settings["worst"] == [(0, 1), (1, 2)]
    assert settings["worst_stream"] == list(zip([0, 1], script.largest(streams, 2), strict=True))
    assert len(made((1, 0))["heard"]["wave"]) == 3 * STEP and len(made(1)["heard"]["wave"]) == 9 * STEP  # 1 * 3 // 2
    tried = []

    def watching(model, window):
        read = [one["wave"] for one in window[0]["heard"]]
        tried.append([[len(wave) // STEP for wave in waves] for waves in (window[0]["wave"], read)])
        return update(model, window)

    monkeypatch.setattr(script.japanese, "written_logits", lambda lm, prompts, written: torch.zeros(7, VOCAB))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2**30)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, 140 * 2**30))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    script.fits(tiny, "1b", (None, made, watching), settings["worst"])
    script.fits(tiny, "1b", (None, made, watching), settings["worst_stream"], True)
    assert tried[0] == [[4, 5], [9, 6]] and tried[1][0] == [4, 5] and min(tried[1][1]) > 9
    # The loss: an id that copies a detail counts 2.5 times in the distillation, the read-out is added as before.
    tiny.eval()  # no dropout: the two updates see one model
    batch = thinker_data.batch([made(0), made(1)], PAD)
    heavy = update(tiny, [batch])
    plain = update(tiny, [{name: value for name, value in batch.items() if name != "weights"}])
    with torch.no_grad():
        logits, _ = thinker_loss.target_logits(tiny, batch)
        marked = thinker_loss.distill(logits[1:4], torch.zeros(3, VOCAB)).item()
    assert heavy - plain == pytest.approx(1.5 * marked / 7, rel=1e-4) and plain > 0
    assert tiny.ear.conv_out.weight.grad.any()


def test_the_leak_checks_of_the_fresh_questions_raise_before_the_first_update(script, tmp_path, monkeypatch):
    sets = tmp_path / "sets"
    real = {"group": "common-voice", "items": [{"clips": [{"text": "駅前のパン屋さんは人気です。"}], "checks": []}]}
    for name, index in (("facts-common-voice-dev", real), ("e11-dev-voices", {"group": "dev-voices", "items": 0})):
        (sets / name).mkdir(parents=True)
        (sets / name / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(script, "SETS", ("/none", str(sets)))
    facts = json.loads(script.V2.read_text(encoding="utf-8"))
    named = next(fact for fact in facts["dev"] if fact["type"] == "name")
    fine = [
        row("明日は雨が降りそうなので、もう一度確認してください。"),
        row("はい、そうです。", kind="real", voice="u180"),
    ]
    folder_of(script, tmp_path / "fine", fine, [2, 3], [[END], [END]])
    assert script.checked([tmp_path / "fine"]) == fine  # the label of a recording is no designed voice
    for wrong, message in (
        (row("はい。", voice="u180"), "held-out voices in training data: u180"),
        (row("はい。", split="dev"), "1 utterances of the training folders are not of the split train"),
        (row(f"今日は{named['key']}さんに会いました。"), "1 training texts share"),
        (row(facts["real_questions"]["name"][0]), "1 training texts share"),
        (row("駅前のパン屋さんは人気です。", kind="real", voice="cv-1"), "1 training texts share"),
    ):
        folder_of(script, tmp_path / "wrong", [fine[0], wrong], [2, 3], [[END], [END]])
        with pytest.raises(ValueError, match=message):
            script.checked([tmp_path / "fine", tmp_path / "wrong"])
    (sets / "facts-common-voice-dev" / "index.json").unlink()
    with pytest.raises(ValueError, match="no stored set of real speech"):
        script.checked([tmp_path / "fine"])


def test_the_dev_questions_are_of_the_split_dev_and_share_nothing_with_the_training_questions(script):
    pair = {"id": "p000001", "role": "a", "changed": 0}
    seen = [row("十七箱を送ります。", [BOX], pair), row("はい、そうです。", kind="real", voice="rs-0a1b2c3d4e")]
    fine = [
        row("十七箱です。", [BOX], pair | {"id": "p000002"}, split="dev"),  # a designed voice speaks in both splits
        row("いいえ。", kind="real", voice="rs-ffffffffff", split="dev"),
    ]
    script.apart(fine, seen)
    for wrong, message in (
        (row("四杯です。"), "1 utterances of the dev folders are not of the split dev"),
        (row("十七箱を送ります。", split="dev"), "1 texts, pairs or recordings of the dev folders"),
        (row("四杯を送ります。", [CUP], pair | {"role": "b"}, split="dev"), "1 texts, pairs or recordings"),
        (row("はい。", kind="real", voice="rs-0a1b2c3d4e", split="dev"), "1 texts, pairs or recordings"),
    ):
        with pytest.raises(ValueError, match=message):
            script.apart([*fine, wrong], seen)
    script.apart(fine, seen, {"rs-0a1b2c3d4e"})  # a recording of the read-out that no dev question has
    with pytest.raises(ValueError, match="1 recordings of the dev folders are in the windows of the read-out"):
        script.apart(fine, seen, {"rs-ffffffffff"})


def test_a_window_of_the_read_out_with_the_recording_of_a_dev_question_is_left_out(script, tmp_path):
    windows(script, tmp_path / "w", ["6", "7", "8"], [3, 9, 6], seed=1)
    windows(script, tmp_path / "j", ["9"], [4], seed=2)  # a part of J-CHAT names no clip
    clips = {"clips": [["000/a.flac"], ["000/b.flac"], ["000/c.flac"]], "stats": {}}
    (tmp_path / "w" / "meta.json").write_text(json.dumps(clips), encoding="utf-8")
    (tmp_path / "j" / "meta.json").write_text(json.dumps({"show": "s"}), encoding="utf-8")
    folders = [tmp_path / "w", tmp_path / "j"]
    read = script.recordings(folders)
    assert list(read) == [(str(tmp_path / "w"), at) for at in range(3)]
    assert read[str(tmp_path / "w"), 1] == {user_side.label("000/b.flac")} and len(set().union(*read.values())) == 3
    texts, kept = script.audible(folders, "train", without={(str(tmp_path / "w"), 1)})
    assert texts == ["6", "8", "9"] and [(last - first) // STEP for _, first, last in kept] == [3, 6, 4]
    settings = {"batch": 2}
    folder_of(script, tmp_path / "q", [row("はい。")], [4], [[22, END]])
    asked = ("1b", [], folders, digits, "p", settings)
    _, made, _ = script.staged(*asked, taught=[tmp_path / "q"], student=True, unheard={(str(tmp_path / "w"), 1)})
    assert settings["worst"] == [(0, 1)]  # the longest window left: 8, of 6 frames, the second of those kept
    assert len(made((0, 1))["heard"]["wave"]) == 6 * STEP


def facts_set(count):
    """A stored set of kind facts: item n has n + 1 clips and its check behind the last."""
    rng = np.random.default_rng(0)
    return {
        "kind": "facts",
        "items": [
            {
                "id": f"f{n}",
                "clips": [
                    {"file": f"f{n}-{k}.wav", "text": f"{n}{k}", "pcm": rng.standard_normal(2400 * (k + 2))}
                    for k in range(n + 1)
                ],
                "checks": [{"turn": n, "type": "number", "answer": ["7"], "distance": "same" if n == 0 else "next"}],
            }
            for n in range(count)
        ],
    }


def test_a_conversation_is_read_turn_after_turn_and_every_clip_is_heard_alone(script, tmp_path, monkeypatch):
    tiny, mimi, asked = student(), model(), []

    def generate(**arguments):
        asked.append(arguments["inputs_embeds"])
        return torch.tensor([[7, END]] * len(arguments["inputs_embeds"]))

    tiny.lm.generate = mimi.lm.generate = generate
    monkeypatch.setattr(script.japanese, "text", lambda tokens, ids: "".join(str(one) for one in ids if one != END))
    rng = np.random.default_rng(1)
    first, second = (rng.standard_normal(STEP * frames).astype(np.float32) for frames in (3, 2))
    assert thinker_data.NEXT == "<|im_end|>\n<|im_start|>user\n<|audio_start|>"
    monkeypatch.setattr(thinker_data, "NEXT", "\n6")
    said = script.conversed(tiny, Tok(), {}, "p", [([first, second], ["8"]), ([second], [])])
    assert said == ["7", "7"] and asked[0].shape[:2] == (2, 3 + 3 + 2 + 2 + 2 + 2)  # head, clip, tail, 8 6, clip, tail
    read = asked[0]
    with torch.no_grad():
        alone = [
            thinker_loss.inputs(tiny, thinker_data.batch([thinker_data.heard(HEAD, wave, TAIL, [END])], PAD))[0]
            for wave in (first, second)
        ]
    assert torch.allclose(read[0, 3:6], alone[0][3:6]) and torch.allclose(read[0, 10:12], alone[1][3:5])  # from empty
    assert torch.equal(read[0, 8], tiny.lm.model.embed_tokens.weight[8]) and torch.equal(read[1, 7:], alone[1])
    assert not read[1, :7].any()  # the shorter conversation is filled up at the left
    # A stored set: the clips up to the check, the reply behind the last one scored; the audio adapter reads codes.
    index = facts_set(3)
    monkeypatch.setattr(script.eval_sets, "load", lambda folder: index)
    monkeypatch.setattr(script, "set_folder", lambda name: name)
    found = script.facts_of(tiny, Tok(), {}, "p", "facts-a", time.time() + 60)
    assert found["right"] == 3 and [one["said"] for one in found["rows"]] == [["7"], ["7", "7"], ["7", "7", "7"]]
    assert found["distance"] == {"same": [1, 1], "next": [2, 2]} and [len(read) for read in asked[1:]] == [3, 2, 1]
    codes = np.arange(8 * 12).reshape(12, 8) % thinker.CARD
    monkeypatch.setattr(script, "set_codes", lambda name: tmp_path / name)
    texts = [clip["text"] for item in index["items"] for clip in item["clips"]]
    kept = (texts, codes, [0, 2, 4, 6, 8, 10], [2, 4, 6, 8, 10, 12])
    monkeypatch.setattr(script, "stored", lambda folders, name: kept)
    asked.clear()
    assert script.facts_of(mimi, Tok(), {}, "p", "facts-a", time.time() + 60)["right"] == 3
    with torch.no_grad():
        assert torch.allclose(asked[0][0, -4:-2], mimi.hear(torch.as_tensor(codes[0:2])), atol=1e-6)  # of item f0
    monkeypatch.setattr(script, "stored", lambda folders, name: (texts[::-1], *kept[1:]))
    with pytest.raises(ValueError, match="the codes kept of the set facts-a are not of its clips"):
        script.facts_of(mimi, Tok(), {}, "p", "facts-a", time.time() + 60)
    monkeypatch.setattr(script.eval_sets, "load", lambda folder: index | {"kind": "cer"})
    with pytest.raises(ValueError, match="of the kind cer, not facts"):
        script.facts_of(tiny, Tok(), {}, "p", "facts-a", time.time() + 60)


def test_the_dev_measure_has_the_facts_the_replies_the_losses_and_the_ear_without_the_lora(
    script, tmp_path, monkeypatch
):
    pair = {"id": "p000001", "role": "a", "changed": 0}
    dev = [
        row("十七箱を送ります。", [BOX], pair, frame="send"),
        row("十七箱です。", [BOX], pair | {"role": "b"}),
        row("はい。"),
    ]
    folder_of(script, tmp_path / "dev", dev, [2, 3, 2], [[20, 21, END], [22, END], [22, END]])
    train = [row(f"{n}", [CUP, BOX][: n + 1], frame="send") for n in range(7)]
    folder_of(script, tmp_path / "train", train, [2] * 7, [[20 + n % 3, END] for n in range(7)], seed=1)
    tiny, off = student(), []
    for name, parameter in tiny.named_parameters():
        if ".B." in name and thinker.is_lora(name):
            torch.nn.init.ones_(parameter)  # a LoRA of the thinker that the stage has trained
    tiny.lm.generate = lambda **arguments: torch.tensor([[20, 21, END]] * len(arguments["inputs_embeds"]))
    monkeypatch.setattr(
        script.japanese, "text", lambda tokens, ids: "".join(tokens.get(one, b"").decode() for one in ids)
    )
    monkeypatch.setattr(script, "facts_of", lambda model, tok, tokens, persona, name, deadline: {"right": len(name)})
    teacher = []

    def written(lm, prompts, ids):
        loras = [p for name, p in tiny.named_parameters() if ".B." in name and thinker.is_lora(name)]
        teacher.append((all(not p.any() for p in loras), [len(one) for one in ids]))
        return torch.zeros(sum(map(len, ids)), VOCAB)

    heard = {"cer": 0.2, "shift": {"low": -0.01}}

    def sets(model, tok, tokens, names, folder, deadline, more, against):
        layers = [module for module in model.lm.modules() if isinstance(module, lora.LoRALinear)]
        off.append((names, folder, list(more), against, all(layer.off for layer in layers)))
        return {"cer-common-voice-dev": {"clip": heard}}

    monkeypatch.setattr(script.japanese, "written_logits", written)
    monkeypatch.setattr(script, "heard_sets", sets)
    late = time.time() + 60
    asked = (tiny, Tok(), TOKENS, "p", [tmp_path / "dev"], [tmp_path / "train"], tmp_path / "rows", late, "M/clip")
    found = script.measured(*asked)
    assert found["facts"] == {name: {"right": len(name)} for name in script.FACTS}
    # Of the replies the measure keeps the text: what they show is read from it (`guards.answered`).
    assert found["dev"] == {"replies": ["17箱"] * 3}
    shown = guards.answered(["17箱"] * 3, script.metas([tmp_path / "dev"]), script.metas([tmp_path / "train"]))
    assert shown["right"] == [True, True, True] and shown["pairs"] == [True] and shown["swap"] == [False]
    # The losses: every dev question, and as many of the training questions, spread; the teacher reads without LoRA.
    assert teacher == [(True, [3, 2, 2]), (True, [2, 2, 2])] and tiny.training
    assert [len(found["loss"][name]) for name in ("dev", "train")] == [3, 3]
    with torch.no_grad():
        _, example, _ = script.uttered([tmp_path / "train"], Tok(), HEAD, TAIL, "p", True)
        logits, _ = thinker_loss.target_logits(tiny.eval(), thinker_data.batch([example(2)], PAD))
        assert found["loss"]["train"][1] == pytest.approx(
            thinker_loss.distill(logits, torch.zeros(2, VOCAB)).item() / 2
        )
    assert off == [(script.DEV[:1], tmp_path / "rows/off", [], "M/clip", True)]
    assert all(p.all() for name, p in tiny.named_parameters() if ".B." in name and thinker.is_lora(name))
    assert guards.numbers(found | {"facts": {}, "dev": shown})["pairs"] == [1, 1]
    # A measure whose hearing failed on the GPU is not kept: the job stops, and a run that is taken up makes it.
    thinker.save_trainable(tiny, tmp_path / "start.pt")
    monkeypatch.setattr(script, "runs", SimpleNamespace(commit=lambda: None))
    kept = script.watched(tmp_path / "run", tiny, tmp_path / "start.pt", lambda rows: script.measured(*asked))
    assert kept[0]["hear"] == found["hear"] and (tmp_path / "run/dev/000000.json").exists()
    heard = {"error": "CUDA out of memory."}
    with pytest.raises(RuntimeError, match="no hearing of cer-common-voice-dev"):
        script.watched(tmp_path / "lost", tiny, tmp_path / "start.pt", lambda rows: script.measured(*asked))
    assert not (tmp_path / "lost/dev").exists()


def measure_of(right, loss=1.0):
    return {
        "facts": {"designed": {"right": right, "rows": [{}] * 9}},
        "dev": {"replies": ["17箱ですね。", "はい。"], "swap": [True, True]},  # with a swap test of an older reading
        "loss": {"dev": [loss, loss], "train": [loss, loss]},
        "hear": {"cer-common-voice-dev": {"clip": {"cer": 0.2, "shift": {"low": -0.01}}}},
    }


def test_every_pack_is_measured_once_and_the_run_stops_after_two_without_a_gain(script, tmp_path, monkeypatch):
    windows(script, tmp_path / "w", ["6", "7", "8", "9"], [4, 5, 3, 6])
    settings = {"batch": 2, "accumulate": 1, "steps": 10, "every": 2, "rates": {"adapter": 1e-3}}
    made = script.staged("1a", [], [tmp_path / "w"], Tok(), "p", settings, student=True)
    tiny, out, loads, made_for = student(), tmp_path / "run", [], []
    start = tmp_path / "start.pt"
    thinker.save_trainable(tiny, start)
    monkeypatch.setattr(script, "runs", SimpleNamespace(commit=lambda: None))
    load = thinker.load_trainable
    monkeypatch.setattr(thinker, "load_trainable", lambda model, file: loads.append(file.name) or load(model, file))
    rights = iter([5, 6, 6, 6, 9, 10, 11])  # step 0, a gain at 2, none at 4 and 6: the run stops at 6

    def measure(rows):
        made_for.append(rows.relative_to(out).as_posix())
        return measure_of(next(rights))

    def watch():
        return guards.stalled([guards.score(one) for one in script.watched(out, tiny, start, measure).values()])

    late = time.time() + 600
    result = script.run(out, tiny, "1a", settings, made, 0, 0, late, lambda: None, watch)
    assert result["reached"] == 6 and loads == ["start.pt", "model-000002.pt", "model-000004.pt", "model-000006.pt"]
    assert made_for == ["hear/model-000000", "hear/model-000002", "hear/model-000004", "hear/model-000006"]
    assert sorted(file.name for file in (out / "dev").iterdir()) == [f"{step:06d}.json" for step in (0, 2, 4, 6)]
    assert not (out / "model-000008.pt").exists()
    found = script.watched(out, tiny, start, measure)  # kept: nothing is measured again
    assert list(found) == [0, 2, 4, 6] and guards.best([guards.score(one) for one in found.values()]) == 1
    assert len(made_for) == 4 and found[2] == measure_of(6)
    # Taken up, the run that had stopped trains no more; with a measure missing, that pack alone is made again.
    before = tiny.ear.conv_out.weight.detach().clone()
    assert script.run(out, tiny, "1a", settings, made, 0, 0, late, lambda: None, watch)["reached"] == 6
    assert torch.equal(tiny.ear.conv_out.weight, before) and len(made_for) == 4
    (out / "dev/000004.json").unlink()
    assert script.run(out, tiny, "1a", settings, made, 0, 0, late, lambda: None, watch)["reached"] == 10
    assert (
        made_for[4:] == ["hear/model-000004", "hear/model-000008", "hear/model-000010"]
        and loads[4] == "model-000004.pt"
    )


def test_stage_1b_measures_its_packs_and_hears_the_kept_one_with_and_without_the_lora(script, tmp_path, monkeypatch):
    out, tiny, calls = tmp_path / "M7-B4/run", student(), []
    found = {0: measure_of(5), 250: measure_of(8, 0.5), 500: measure_of(8), 750: measure_of(7)}
    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(script, "TASK", "M7-B4")
    monkeypatch.setattr(script, "runs", SimpleNamespace(commit=lambda: None))
    clock = [50.0]  # the seconds of the job: 10 to load, 100 in the updates, 7 a dev measure, 5 a hearing

    def spend(seconds):
        clock[0] += seconds

    monkeypatch.setattr(script, "time", SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr(script, "loaded", lambda stand_in, start: spend(10) or (tiny, Tok(), None))
    monkeypatch.setattr(script.japanese, "vocabulary", lambda: TOKENS)
    monkeypatch.setattr(script, "recorded_parts", lambda folder, named: calls.append(("parts", named)) or {})
    monkeypatch.setattr(script, "window_groups", lambda named, parts=None: {named: [named]})
    seen = [row("a", [CUP], {"id": "p"}, frame="send"), row("b", kind="real")]
    monkeypatch.setattr(script, "checked", lambda folders: seen)
    dev = [row("十七箱を送ります。", [BOX], frame="send", split="dev")]
    dev += [row("四杯です。", [CUP], kind="real", voice="rs-1", split="dev")]  # a recording that the read-out has too
    monkeypatch.setattr(
        script, "recordings", lambda folders: {(one, at): {f"rs-{at}"} for one in folders for at in (0, 1)}
    )
    monkeypatch.setattr(script, "metas", lambda folders: {"M7-B4/b/dev-000": dev}[folders[0]])
    monkeypatch.setattr(
        script, "staged", lambda *given: calls.append(("staged", given[2], given[7], given[9])) or "made"
    )
    monkeypatch.setattr(script, "fits", lambda model, stage, made, worst, stream: 2**30)
    monkeypatch.setattr(
        script, "watched", lambda folder, model, start, measure: spend(7) or calls.append(("dev", start)) or found
    )
    monkeypatch.setattr(thinker, "load_trainable", lambda model, file: calls.append(("load", file.name)))
    monkeypatch.setattr(thinker, "save_trainable", lambda model, file: calls.append(("save", file.name)))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "tiny")

    def run(folder, model, stage, settings, made, overfit, seed, deadline, commit, watch):
        folder.mkdir(parents=True, exist_ok=True)
        spend(100)
        return {"reached": 750, "stopped": watch(), "seconds": {}}

    def sets(model, tok, tokens, names, folder, deadline, more, against):
        layers = [module for module in model.lm.modules() if isinstance(module, lora.LoRALinear)]
        calls.append(("hear", names, folder.relative_to(out).as_posix(), list(more), all(one.off for one in layers)))
        spend(5)
        return {"rows": folder.name}

    monkeypatch.setattr(script, "run", run)
    monkeypatch.setattr(script, "heard_sets", sets)

    def asked(details=2.5, steps=2000):
        settings = {"steps": steps, "batch": 2, "student": {"details": details, "worst": [(0, 0)], "streams": 60}}
        asked = ["run", 9.0, "1b", settings, "M7-B4/b/train-000", "M7-B11/a/model-000750.pt", "p", 0, 0, "jchat"]
        return [*asked, "M7-B11/a/hear/clip", "M7-B4/b/dev-000"]

    result = script.train_job.local(*asked())
    assert result["stopped"] and result["kept"] == 250 and result["questions"] == {"plain": 1, "real": 1, "paired": 1}
    assert list(result["dev"]) == [0, 250, 500, 750] and result["dev"][250]["facts"] == {"designed": [8, 9]}
    assert result["dev"][250]["worse"] == [] and result["worst"] == 2**30 and "model.pt" not in str(calls)
    # What the stored replies show is read again, the swap test against the training questions of the frame.
    assert (result["dev"][250]["right"], result["dev"][250]["swap"], result["dev"][250]["pairs"]) == (0.5, 0.0, [0, 0])
    start = tmp_path / "M7-B11/a/model-000750.pt"
    assert calls[:2] == [
        ("parts", "jchat"),
        ("staged", ["jchat"], ["M7-B4/b/train-000"], {("jchat", 1)}),
    ]  # the read-out, the questions, and the window of the read-out that is left out
    assert result["unheard"] == 1
    assert calls[2:-3] == [("dev", start)] * 3  # in the run, for the numbers, and for whether the run has ended
    assert calls[-3:] == [
        ("load", "model-000250.pt"),
        ("hear", script.DEV, "hear/model-000250", script.DEV[:1], False),  # with its streams
        ("hear", script.DEV, "hear/model-000250/off", [], True),
    ]
    kept = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert kept["kept"] == 250 and kept["heard"] == {"on": {"rows": "model-000250"}, "off": {"rows": "off"}}
    # The seconds of the parts add up to those of the job: a dev measure inside the updates is counted once.
    assert result["seconds"] == {"load": 10.0, "train": 100.0, "dev": 7.0, "hear": 24.0}
    assert sum(result["seconds"].values()) == clock[0] - 50.0
    # A run that stopped at its last step and is taken up holds the start pack: `model.pt` is the last pack.
    count = len(calls)
    assert script.train_job.local(*asked(steps=750))["reached"] == 750
    assert calls[count + 2 : count + 5] == [("dev", start), ("load", "model-000750.pt"), ("save", "model.pt")]
    # Taken up with another argument that the run or a kept measure depends on, the job stops before it reads.
    count = len(calls)
    for at, other in (
        (4, "M7-B4/b/train-001"),
        (5, "M7-B11/a/model-000500.pt"),
        (9, "jchat,read:reazonspeech"),
        (10, "M7-B11/a/hear/other"),
        (11, "M7-B4/c/dev-000"),
    ):
        with pytest.raises(ValueError, match="was started as"):
            script.train_job.local(*asked()[:at], other, *asked()[at + 1 :])
    with pytest.raises(ValueError, match="was started as"):
        script.train_job.local(*asked(details=3.0))
    assert len(calls) == count
    # The dev folders are checked against the training questions before an example is made.
    dev[1]["split"] = "train"
    with pytest.raises(ValueError, match="1 utterances of the dev folders are not of the split dev"):
        script.train_job.local(*asked())
    assert calls[count:] == [("parts", "jchat")]
    # The dev measure is of stage 1b of the streaming ear, with the rows that its hearing is paired with.
    for stage, against, dev in (
        ("1b", "", "M7-B4/b/dev-000"),
        ("1a", "M/clip", "M7-B4/b/dev-000"),
        ("1b", "M/clip", ""),
    ):
        with pytest.raises(ValueError, match="with --dev for its stage 1b"):
            script.train_job.local("r", 9.0, stage, {"steps": 1}, "w", "M/s", "p", 0, 0, "", against, dev)


def test_the_entries_of_stage_1b_ask_for_the_dev_folders_and_for_the_facts_of_a_pack(script, monkeypatch, capsys):
    from test_tts_bakeoff import Job

    assert script.FACTS == ["facts-dev-voices", "facts-common-voice-dev"]
    done = {"reached": 250, "steps": 2000, "seconds": {"load": 1.0}, "log": None, "allocated": 0, "kept": 250}
    job = Job(done | {"dev": {"250": {"swap": 0.0}}, "unheard": 48})
    monkeypatch.setattr(script, "train_job", job)
    script.train.info.raw_f(stage="1b", data="q", start="M/s", heard="jchat", against="M/clip", dev="M/dev-000")
    assert job.asked[1][-3:] == ("jchat", "M/clip", "M/dev-000")
    student = job.asked[1][3]["student"]
    assert (student["streams"], student["details"], student["every"]) == (60, 2.5, 250)
    assert student["rates"] == {"adapter": 2e-5, "lora": 1e-4} and student["steps"] == 2000
    shown = capsys.readouterr().out
    assert "48 windows of the read-out hold a recording of a dev question and were left out" in shown
    assert 'the dev measure of each pack: {"250": {"swap": 0.0}}' in shown
    codes = Job({})
    rows = [{"outcome": "right", "by": None, "diff": 0.1}]
    facts = {"right": 7, "rows": [{}] * 9, "distance": {"same": [3, 4]}}
    job = Job({"seconds": 60.0, "facts": {"facts-dev-voices": facts}, "paired": {"all": rows}})
    monkeypatch.setattr(script, "set_codes_job", codes)
    monkeypatch.setattr(script, "facts_job", job)
    script.facts.info.raw_f(start="M4-03/s", against="M7-B4/run/dev/000250.json")
    assert codes.asked[1] == (script.FACTS,) and job.asked[1][2:] == (
        "M4-03/s",
        script.persona(),
        "M7-B4/run/dev/000250.json",
    )
    shown = capsys.readouterr().out
    assert "facts-dev-voices                7 of 9" in shown and json.dumps(rows[0]) in shown
