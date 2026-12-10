"""scripts/train_thinker.py for a thinker with the streaming ear (docs/spec/04-thinker-training.md, "Trainer"):
the pack decides the ear, the windows are their audio, the longest micro-batch is tried first, and `hear` keeps
its rows, the streams among them."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).parents[1] / "model")]
from test_ear import extractor  # noqa: E402
from test_thinker import CONTROL, LM, VOCAB  # noqa: E402
from test_thinker_ear import encoder, student  # noqa: E402
from test_thinker_train import END, HEAD, PAD, SPEC, TAIL, Tok  # noqa: E402

from saplex.model import ear, lora, thinker  # noqa: E402
from saplex.train import ear_train, thinker_data, thinker_loss, thinker_train  # noqa: E402

pytestmark = pytest.mark.torch
ROOT = Path(__file__).parents[2]
STEP = ear.STEP


@pytest.fixture
def script(monkeypatch):
    """The script with the ids of the tiny thinker, and audio files that are arrays: `kept` by their path."""
    script = pytest.importorskip("train_thinker")
    monkeypatch.setattr(script, "SPEC", SPEC)
    monkeypatch.setattr(script.japanese, "END", END)
    monkeypatch.setattr(script.japanese, "PAD", PAD)
    monkeypatch.setattr(script, "turn_parts", lambda tok, persona: (HEAD, TAIL))
    monkeypatch.setattr(script, "ASR", ["1\n2\n3", "4\n5"])
    monkeypatch.setattr(script, "EAR", ("1\n2", "3"))
    script.kept = {}
    files = SimpleNamespace(
        info=lambda file: SimpleNamespace(frames=len(script.kept[str(file)])),
        read=lambda file, start, stop, dtype: (script.kept[str(file)][start:stop], 16000),
    )
    monkeypatch.setitem(sys.modules, "soundfile", files)
    # In the place of soxr: the nearest sample.
    nearest = lambda wave, rate, to: wave[np.arange(len(wave) * to // rate) * rate // to]  # noqa: E731
    monkeypatch.setitem(sys.modules, "soxr", SimpleNamespace(resample=nearest))
    return script


def windows(script, folder, sentences, sizes, audio=None, seed=0):
    """A folder of windows as J-CHAT and the read speech have them, without codes; its audio is noise."""
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "train.npz", ends=np.cumsum(sizes))
    (folder / "train.json").write_text(json.dumps(sentences), encoding="utf-8")
    audio = audio or folder / "audio.flac"
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(b"")
    script.kept[str(audio)] = np.random.default_rng(seed).standard_normal(STEP * sum(sizes)).astype(np.float32)
    return script.kept[str(audio)]


def test_the_prompt_of_the_streaming_ear_is_the_model_cards():
    script = pytest.importorskip("train_thinker")
    assert script.ASR == [
        "<|im_start|>user\n<|audio_start|>",
        "<|audio_end|>Transcribe the Japanese audio into text.<|im_end|>\n<|im_start|>assistant\n",
    ]
    assert script.FRESH == pytest.importorskip("fresh_questions").AUDIO  # where the fresh questions keep their audio
    live = (ROOT / "configs" / "serve" / "profile_ja_live.yaml").read_text(encoding="utf-8")
    assert f"floor_bands: [[{script.LIVE[0]}, {script.LIVE[1]}, 1.0]]" in live


def test_the_pack_of_step_0_is_one_job(monkeypatch, capsys):
    script = pytest.importorskip("train_thinker")
    from test_tts_bakeoff import Job

    job = Job({"run": "r", "keys": 5})
    monkeypatch.setattr(script, "student_job", job)
    script.student.info.raw_f()
    assert job.asked[0] == {"timeout": 1200} and len(job.asked) == 2 and len(job.asked[1]) == 1  # the run id
    assert "'keys': 5" in capsys.readouterr().out


def test_window_i_is_its_samples_of_the_audio_of_its_folder(script, tmp_path, monkeypatch):
    first = windows(script, tmp_path / "a", ["6\n7", "", "8"], [4, 2, 5])
    second = windows(script, tmp_path / "b", ["9"], [3], seed=1)
    windows(script, tmp_path / "none", [], [])  # a part may have no window
    texts, clips = script.audible([tmp_path / "a", tmp_path / "none", tmp_path / "b"], "train")
    assert texts == ["6\n7", "", "8", "9"]
    assert clips == [
        (str(tmp_path / "a/audio.flac"), 0, 4 * STEP),
        (str(tmp_path / "a/audio.flac"), 4 * STEP, 6 * STEP),
        (str(tmp_path / "a/audio.flac"), 6 * STEP, 11 * STEP),
        (str(tmp_path / "b/audio.flac"), 0, 3 * STEP),
    ]
    assert np.array_equal(script.clip(clips[2]), first[6 * STEP :]) and np.array_equal(script.clip(clips[3]), second)
    kept = script.audible([tmp_path / "a"], "train", script.wanted(longest=4, filled=True))
    assert kept == (["6\n7"], clips[:1])  # as stage 1a drops windows: too long, or without a sentence
    made = script.listened(texts, clips, Tok())
    one = made(2)
    assert one["ids"].tolist() == [1, 2, 3, *[0] * 5, 4, 5, 8] and one["targets"][-2:].tolist() == [8, END]
    assert np.array_equal(one["wave"], first[6 * STEP :]) and made(2, written=False)["ids"].tolist()[-2:] == [4, 5]
    # The fresh questions of stage 1b keep their audio below FRESH, in the folder of the same name.
    monkeypatch.setattr(script, "FRESH", str(tmp_path / "fresh"))
    fresh = windows(
        script, tmp_path / "runs/M7-B4/run/part-00", ["5"], [2], tmp_path / "fresh/M7-B4/run/part-00/audio.flac"
    )
    texts, clips = script.audible([tmp_path / "runs/M7-B4/run/part-00"], "train")
    assert np.array_equal(script.clip(clips[0]), fresh) and clips[0][0].startswith(str(tmp_path / "fresh"))
    # Windows of codes alone, and audio of another length than its windows, are no data for the streaming ear.
    (tmp_path / "codes").mkdir()
    np.savez(tmp_path / "codes/train.npz", codes=np.zeros((3, 8), np.int16), ends=np.array([3]))
    (tmp_path / "codes/train.json").write_text(json.dumps(["5"]), encoding="utf-8")
    script.kept[str(tmp_path / "b/audio.flac")] = second[:-1]
    for folder in ("codes", "b"):
        with pytest.raises(ValueError, match="no audio of their length"):
            script.audible([tmp_path / folder], "train")


def test_stage_1a_of_the_streaming_ear_reads_the_audio_and_names_its_longest_micro_batch(script, tmp_path):
    first = windows(script, tmp_path / "a", ["6\n7", "8", "", "9"], [4, 9, 3, 7])
    windows(script, tmp_path / "b", ["6", "7\n8"], [8, 2], seed=1)
    settings = {"batch": 2}
    texts, made, update = script.staged("1a", [], [tmp_path / "a", tmp_path / "b"], Tok(), "p", settings, student=True)
    assert texts == ["6\n7", "8", "9", "6", "7\n8"]  # the window without a sentence is left out
    assert settings["worst"] == [1, 3]  # of 9 and of 8 frames
    assert np.array_equal(made(2)["wave"], first[16 * STEP :]) and made(2)["ids"].tolist()[:3] == [1, 2, 3]
    tiny = student()
    thinker.set_stage(tiny, "1a")
    assert update(tiny, [thinker_data.batch([made(0), made(4)], PAD)]) > 0
    assert tiny.ear.conv_out.weight.grad.any() and tiny.pin.grad is None
    groups = {"x": [tmp_path / "a"], "y": [tmp_path / "b"]}  # by source, with shares
    settings = {"batch": 1, "shares": {"x": 0.5}, "longest": 8}
    texts, made, _ = script.staged("1a", [], groups, Tok(), "p", settings, student=True)
    assert texts == ["6\n7", "9", "6", "7\n8"] and settings["worst"] == [2] and settings["pools"][0][:2] == [0, 2]
    assert len(made(2)["wave"]) == 8 * STEP
    # The longest for the decoder: the frames and the sentence, not the audio alone.
    windows(script, tmp_path / "c", ["8", "6\n7\n8\n9\n6\n7"], [9, 8])
    settings = {"batch": 1}
    _, made, _ = script.staged("1a", [], [tmp_path / "c"], Tok(), "p", settings, student=True)
    assert settings["worst"] == [1] and len(made(1)["ids"]) > len(made(0)["ids"])
    # The audio adapter reads the codes as before, and names no micro-batch.
    np.savez(tmp_path / "a/train.npz", codes=np.zeros((23, 8), np.int16), ends=np.cumsum([4, 9, 3, 7]))
    settings = {"batch": 2}
    _, made, _ = script.staged("1a", [], [tmp_path / "a"], Tok(), "p", settings)
    assert "wave" not in made(0) and "worst" not in settings


def test_stage_1b_of_the_streaming_ear_hears_the_utterance_and_its_teacher_keeps_the_ear(script, tmp_path, monkeypatch):
    audio = windows(script, tmp_path, ["6\n7", "8"], [4, 5])
    (tmp_path / "answers.json").write_text(json.dumps([[7, 8, END], [9, END]]), encoding="utf-8")
    tiny = student()
    for name, parameter in tiny.named_parameters():
        if ".B." in name:
            torch.nn.init.ones_(parameter)  # LoRA that earlier stages trained, of the thinker and of the ear
    state = {key: value.detach().clone() for key, value in thinker.trainable_state(tiny).items()}
    texts, made, update = script.staged("1b", [], [tmp_path], Tok(), "p", state=state, taught=[tmp_path], student=True)
    assert texts == ["6\n7", "8"] and made(1)["targets"][-2:].tolist() == [9, END]
    assert np.array_equal(made(1)["wave"], audio[4 * STEP :]) and made(1)["ids"].tolist()[:3] == HEAD
    assert np.array_equal(made(0)["heard"]["wave"], audio[: 4 * STEP])  # a window of 1a with the card's prompt
    assert made(0)["heard"]["ids"].tolist()[:3] == [1, 2, 3] and made(0)["heard"]["targets"][-3:].tolist() == [
        6,
        7,
        END,
    ]
    seen = []

    def teacher(lm, prompts, written):
        of_lm = [p for name, p in tiny.named_parameters() if ".B." in name and thinker.is_lora(name)]
        of_ear = [p for name, p in tiny.named_parameters() if ".B." in name and name.startswith("ear.")]
        seen.append((all(not p.any() for p in of_lm), all(bool(p.all()) for p in of_ear), tiny.training))
        return torch.zeros(sum(map(len, written)), VOCAB)

    monkeypatch.setattr(script.japanese, "written_logits", teacher)
    thinker.set_stage(tiny, "1b")
    assert update(tiny, [thinker_data.batch([made(0), made(1)], PAD)]) > 0
    assert seen == [(True, True, False)] and tiny.training  # the LoRA of the thinker is off for the teacher alone
    assert all(p.all() for name, p in tiny.named_parameters() if ".B." in name)  # and back
    assert tiny.ear.conv_out.weight.grad.any()


def test_the_keys_of_the_pack_say_which_ear_the_thinker_is_built_with(script, tmp_path, monkeypatch):
    def load(stand_in):
        torch.manual_seed(0)
        lm = LM()
        lm.audio_tower = encoder()
        return lm, Tok(), extractor()

    monkeypatch.setattr(script.japanese, "verify", lambda lock, weights: None)
    monkeypatch.setattr(script.japanese, "load", load)
    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(tmp_path))
    mimi, _, _ = script.loaded(True)
    assert mimi.ear is None and hasattr(mimi, "user_in_proj")
    heard, tok, _ = script.loaded(True, student=True)
    assert isinstance(tok, Tok) and heard.ear is not heard.lm.audio_tower  # a copy beside the LLM, whose own stays
    assert not any(isinstance(module, lora.LoRALinear) for module in heard.lm.audio_tower.modules())
    assert torch.equal(heard.filters, torch.from_numpy(extractor().mel_filters)) and heard.first == CONTROL[0]
    for name, model in (("mimi", mimi), ("student", heard)):
        (tmp_path / "M" / name).mkdir(parents=True)
        with torch.no_grad():
            model.pin.fill_(3.0)
        thinker.save_trainable(model, tmp_path / "M" / name / "model.pt")
    thinker.save_trainable(heard, tmp_path / "M/student/model-000250.pt")
    assert script.loaded(True, "M/mimi")[0].ear is None and script.loaded(True, "M/mimi", student=True)[0].ear is None
    for start in ("M/student", "M/student/model-000250.pt"):
        again = script.loaded(True, start)[0]
        assert again.ear is not None and again.pin.eq(3).all() and set(again.heard) == set(heard.heard)
    # The real thinker's ear is the student of BASE, whose attention as trained is the frozen base of its LoRA.
    base = encoder()
    named = ear_train.student(base)
    with torch.no_grad():
        for parameter in named.values():
            parameter.add_(1.0)
    (tmp_path / ear_train.BASE).parent.mkdir(parents=True)
    ear_train.save(base, tmp_path / ear_train.BASE)
    real = script.loaded(False, student=True)[0].ear
    assert torch.equal(real.layers[0].self_attn.q_proj.base.weight, base.layers[0].self_attn.q_proj.weight)
    assert torch.equal(real.conv2d1.weight, base.conv2d1.weight)
    assert torch.equal(real.layers[1].fc1.B.weight, base.layers[1].fc1.B.weight)  # its LoRA of the MLP goes on
    assert not real.layers[0].self_attn.q_proj.B.weight.any()  # that of the attention is new


def test_the_longest_micro_batch_is_tried_before_any_update(script, tmp_path, monkeypatch):
    windows(script, tmp_path, ["6", "7", "8"], [3, 9, 6])
    settings = {"batch": 2}
    made = script.staged("1a", [], [tmp_path], Tok(), "p", settings, student=True)
    tiny, asked = student(), []
    read = thinker_train.one_stream()

    def update(model, window):
        asked.append([len(wave) // STEP for wave in window[0]["wave"]])
        return read(model, window)

    peak = {"bytes": 100 * 2**30}
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: peak["bytes"])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, 140 * 2**30))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: peak.update(reset=True))
    needed = script.fits(tiny, "1a", (*made[:2], update), settings["worst"])
    trained = sum(parameter.numel() for name, parameter in tiny.named_parameters() if name in tiny.heard)
    assert asked == [[9, 6]] and needed == 100 * 2**30 + 8 * trained and peak["reset"]
    assert all(parameter.grad is None for parameter in tiny.parameters())  # nothing is left for the first update
    assert all(parameter.requires_grad == (name in tiny.heard) for name, parameter in tiny.named_parameters())
    peak["bytes"] = 113 * 2**30  # more than MARGIN of the memory
    with pytest.raises(RuntimeError, match=r"the longest micro-batch needs 113.\d GiB of 140.0"):
        script.fits(tiny, "1a", (*made[:2], update), settings["worst"])


def test_a_stream_ends_with_its_clip_behind_room_tone_and_another_clip(script):
    wave, other = (
        np.random.default_rng(seed).standard_normal(size).astype(np.float32) for seed, size in ((0, 3000), (1, 5000))
    )
    heard, lead = script.stream(wave, 2, 7)
    assert lead == 23 and len(heard) == 23 * STEP + 3000 and heard.dtype == np.float32  # 2 s, to a whole frame
    assert np.array_equal(heard[-3000:], wave)
    level = 20 * np.log10(np.sqrt(np.mean(heard[: lead * STEP] ** 2)))
    assert script.LIVE[0] - 1 < level < script.LIVE[1] + 1  # the room tone of the live profile
    assert np.array_equal(script.stream(wave, 2, 7)[0], heard) and not np.array_equal(
        script.stream(wave, 2, 8)[0], heard
    )
    assert script.stream(wave, 0, 0)[1] == 0 and np.array_equal(script.stream(wave, 0, 0)[0], wave)
    heard, lead = script.stream(wave, 2, 7, other)  # the other clip, then GAP seconds of the tone: longer than 2 s
    assert lead == 129 and len(heard) == 129 * STEP + 3000 and np.array_equal(heard[-3000:], wave)
    assert np.array_equal(heard[120:5120], other) and np.abs(heard[5120 : 5120 + 16000 * script.GAP]).max() < 0.01
    long, lead = script.stream(wave, 120, 7, other)
    assert lead == 1498 and np.array_equal(long[-3000 - 160000 - 5000 : -3000 - 160000], other)
    assert sorted(script.STREAMS.values()) == [(20, False), (20, True), (120, False), (120, True)]


def test_the_decoder_reads_the_frames_of_the_clip_alone_and_the_ear_the_whole_stream(script):
    tiny = student().eval()
    clip = (0.1 * np.random.default_rng(0).standard_normal(3 * STEP)).astype(np.float32)
    heard, lead = script.stream(clip, 1, 0)
    one = thinker_data.heard(HEAD, heard, TAIL, [END]) | {"lead": lead}
    batch = thinker_data.batch([one], PAD)
    whole, read = thinker_loss.inputs(tiny, batch), script.last(tiny, batch)
    assert lead == 10 and whole.shape[1] == 3 + 13 + 2 and read.shape == (1, 3 + 3 + 2, whole.shape[2])
    assert torch.equal(read[0, :3], whole[0, :3]) and torch.equal(read[0, 3:], whole[0, 13:])
    alone = thinker_data.batch([thinker_data.heard(HEAD, clip, TAIL, [END]) | {"lead": 0}], PAD)
    assert torch.equal(script.last(tiny, alone), thinker_loss.inputs(tiny, alone))
    assert not torch.allclose(script.last(tiny, alone)[0, 3:6], read[0, 3:6], atol=1e-4)  # the ear heard the tone
    asked = []
    tiny.lm.generate = lambda **given: (asked.append(given), torch.tensor([[7, END]] * 2))[1]
    monkeypatch_text = script.japanese.text
    script.japanese.text = lambda tokens, ids: "".join(map(str, ids))
    try:
        assert script.listen(tiny, Tok(), {}, [(clip, 0), (heard, lead)]) == ["79", "79"]
    finally:
        script.japanese.text = monkeypatch_text
    assert asked[0]["inputs_embeds"].shape[1] == 8 and asked[0]["attention_mask"].all()
    assert torch.equal(asked[0]["inputs_embeds"][1], read[0])


def test_hear_keeps_every_row_of_a_set_and_pairs_the_streams_with_the_clips_alone(script, tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    items = [
        {
            "id": f"c{n}",
            "clips": [
                {
                    "file": f"clips/c{n}.wav",
                    "text": "あいうえお",
                    "pcm": rng.standard_normal(4801 + 300 * n).astype(np.float32),
                }
            ],
        }
        for n in range(3)
    ]
    monkeypatch.setattr(script.eval_sets, "load", lambda folder: {"kind": "cer", "items": items})
    monkeypatch.setattr(script, "set_folder", lambda name: name)
    monkeypatch.setattr(script, "runs", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(tmp_path))
    calls, failing = [], {"call": 4}  # the streams of 120 s of room tone alone

    def listen(model, tok, tokens, clips):
        calls.append([(len(wave), lead) for wave, lead in clips])
        if len(calls) == failing["call"]:
            raise torch.OutOfMemoryError("out of memory\nmore")
        return ["あいうえお" if lead == 0 else "あいう" for _, lead in clips]

    monkeypatch.setattr(script, "listen", listen)
    later, out = time.time() + 600, tmp_path / "M7-B6" / "run"
    found = script.heard_sets("model", "tok", {}, ["cer-a", "cer-b"], out, later, ["cer-a"])
    assert list(found["cer-b"]) == ["clip"] and found["cer-b"]["clip"] == {"cer": 0.0}
    assert list(found["cer-a"]) == ["clip", "down", *script.STREAMS]
    assert found["cer-a"]["tone-120"] == {"error": "out of memory"} and not (out / "tone-120").exists()
    assert found["cer-a"]["down"]["shift"]["diff"] == 0.0  # the clip through `ear.down`: two samples for three
    assert calls[1] == [(3202, 0), (3402, 0), (3602, 0)] and calls[0] == [(3200, 0), (3400, 0), (3600, 0)]
    shift = found["cer-a"]["talk-20"]["shift"]
    assert found["cer-a"]["talk-20"]["cer"] == pytest.approx(0.4) and shift["diff"] == pytest.approx(0.4)
    assert shift["low"] <= 0.4 <= shift["high"] and shift["first"] == 0.0
    kept = json.loads((out / "talk-20" / "cer-a.json").read_text(encoding="utf-8"))
    assert [row["id"] for row in kept["rows"]] == ["c0", "c1", "c2"] and kept["rows"][0]["heard"] == "あいう"
    assert sorted(file.parent.name for file in out.glob("*/cer-a.json")) == [
        "clip",
        "down",
        "talk-120",
        "talk-20",
        "tone-20",
    ]
    # The same run again makes the row that failed and no other; with `against`, the clips alone are paired.
    calls.clear()
    failing["call"] = None
    (tmp_path / "M7-B5/run/after").mkdir(parents=True)
    theirs = {"rows": [{"id": f"c{n}", "heard": "あいうえ"} for n in range(3)]}
    for name in ("cer-a", "cer-b"):
        (tmp_path / "M7-B5/run/after" / f"{name}.json").write_text(json.dumps(theirs), encoding="utf-8")
    found = script.heard_sets("model", "tok", {}, ["cer-a", "cer-b"], out, later, ["cer-a"], "M7-B5/run/after")
    assert calls == [[(1498 * STEP + size, 1498) for size in (3200, 3400, 3600)]]
    assert found["cer-a"]["tone-120"]["cer"] == pytest.approx(0.4) and "shift" in found["cer-a"]["tone-120"]
    assert found["cer-b"]["clip"]["shift"]["diff"] == pytest.approx(-0.2)  # ours less theirs
    theirs["rows"].reverse()
    (tmp_path / "M7-B5/run/after/cer-b.json").write_text(json.dumps(theirs), encoding="utf-8")
    with pytest.raises(ValueError, match="in their order"):
        script.heard_sets("model", "tok", {}, ["cer-b"], out, later, (), "M7-B5/run/after")
    # A kept row is scored again against the references of the set as they are now; other items raise.
    items[0]["clips"][0]["text"] = "あいうえおかきくけこ"
    calls.clear()
    found = script.heard_sets("model", "tok", {}, ["cer-b"], out, later)
    assert found["cer-b"]["clip"]["cer"] == pytest.approx(0.25) and not calls  # 5 errors in 20 characters
    assert json.loads((out / "clip" / "cer-b.json").read_text(encoding="utf-8"))["cer"] == 0.0  # as it was heard
    items.pop(1)
    with pytest.raises(ValueError, match="clip/cer-b.json are not of the items of the set"):
        script.heard_sets("model", "tok", {}, ["cer-b"], out, later)
    assert not calls
    monkeypatch.setattr(script.eval_sets, "load", lambda folder: {"kind": "facts", "items": items})
    with pytest.raises(ValueError, match="not of the kind cer"):
        script.heard_sets("model", "tok", {}, ["facts-a"], out, later)


def test_hear_pairs_the_kept_rows_of_a_set_whose_texts_were_written_again_and_hears_nothing(
    script, tmp_path, monkeypatch
):
    """As `cer-jchat-dev` is stored: both runs kept a row of each of six windows, and the index now has other
    texts, the dialogue of each item, and two of the windows as `unscored`, no items any more."""

    def kept(folder, texts):  # a row file as `native.heard` wrote it against the old texts
        rows = [{"id": f"jc-{n}", "reference_chars": 4, "errors": 9, "heard": text} for n, text in enumerate(texts)]
        folder.mkdir(parents=True)
        (folder / "cer-jchat-dev.json").write_text(json.dumps({"cer": 0.9, "rows": rows}), encoding="utf-8")
        return rows

    right, on = "あいうえお", "あいうえお" + "ん" * 20  # heard right, and with 20 characters written beyond it
    out = tmp_path / "M7-B11/run/hear/model-000750"
    ours = kept(out / "clip", [on, right, "ん", right, "ん", on])
    theirs = kept(tmp_path / "M7-B6/run/clip", [right, right, "んん", right, "", right])
    items = [
        {
            "id": f"jc-{n}",
            "dialogue": f"podcast/{n // 3}",
            "clips": [{"file": f"clips/jc-{n}.wav", "text": right, "pcm": np.zeros(4800, np.float32)}],
        }
        for n in (0, 1, 3, 5)
    ]
    index = {"kind": "cer", "items": items, "unscored": ["jc-2", "jc-4"]}
    monkeypatch.setattr(script.eval_sets, "load", lambda folder: index)
    monkeypatch.setattr(script, "set_folder", lambda name: name)
    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(script, "listen", lambda *given: pytest.fail("a kept row was heard again"))
    found = script.heard_sets(None, "tok", {}, ["cer-jchat-dev"], out, time.time() + 60, (), "M7-B6/run/clip")
    row = found["cer-jchat-dev"]["clip"]
    assert row["shift"] == script.gap(index, ours, theirs)  # as `streaming_ear.py::shift` pairs the same rows
    assert row["cer"] == row["shift"]["second"] == pytest.approx(2.0)  # 40 errors in the 20 characters of 4 items
    # Each dialogue has one clip written on and on: drawn together, every draw has the same gap, capped too.
    assert row["shift"]["low"] == row["shift"]["high"] == pytest.approx(2.0)
    capped = row["shift"]["capped"]
    assert capped["diff"] == capped["low"] == capped["high"] == pytest.approx(0.5)
    alone = {"kind": "cer", "unscored": index["unscored"], "items": [dict(item, dialogue=item["id"]) for item in items]}
    assert script.gap(alone, ours, theirs)["low"] < 2.0  # clips drawn alone would not agree
    index["unscored"].pop()  # a window that was heard and is neither an item nor left out
    with pytest.raises(ValueError, match="clip/cer-jchat-dev.json are not of the items of the set"):
        script.heard_sets(None, "tok", {}, ["cer-jchat-dev"], out, time.time() + 60)


def test_every_job_builds_the_thinker_that_its_pack_is_of(script, monkeypatch):
    asked = []
    monkeypatch.setattr(script, "loaded", lambda *given, **named: asked.append((given, named)) or 1 / 0)
    for job, given in (
        (script.hear_job, ("run", 0.0, "M/s", "w", [])),
        (script.pauses_job, ("run", 0.0, "M/s", "w", "p", 8, "2", False)),
        (script.train_job, ("run", 0.0, "3b", {}, "w", "M/s", "p", 0, 0, "")),
        (script.answer_job, ("run", 0.0, "M/s", "w", "p", 8, "dev")),
    ):
        with pytest.raises(ZeroDivisionError):
            job.local(*given)
    assert asked == [((False, "M/s"), {})] * 4  # no job refuses a pack of the streaming ear


def test_the_rows_of_a_run_of_hear_are_those_of_one_pack(script, tmp_path, monkeypatch):
    items = [{"id": "c0", "clips": [{"file": "c0.wav", "text": "あい", "pcm": np.zeros(4800, np.float32)}]}]
    monkeypatch.setattr(script.eval_sets, "load", lambda folder: {"kind": "cer", "items": items})
    monkeypatch.setattr(script, "set_folder", lambda name: name)
    monkeypatch.setattr(script, "runs", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(script, "TASK", "M7-B6")
    monkeypatch.setattr(script.japanese, "vocabulary", lambda: {})
    loads = []
    monkeypatch.setattr(
        script, "loaded", lambda stand_in, start: (loads.append(start), (SimpleNamespace(ear=start), "tok", None))[1]
    )

    def listen(model, tok, tokens, clips):
        if model.ear == "M/fails":
            raise torch.OutOfMemoryError("out of memory")
        return [model.ear for _ in clips]

    monkeypatch.setattr(script, "listen", listen)
    later = time.time() + 60
    # Every row failed: the errors are kept, in a folder that no row made.
    assert script.hear_sets_job.local("none", later, "M/fails", ["cer-a"], [], "")["sets"] == {
        "cer-a": {"clip": {"error": "out of memory"}}
    }
    kept = json.loads((tmp_path / "M7-B6/none/hear.json").read_text(encoding="utf-8"))
    assert kept["sets"]["cer-a"]["clip"] == {"error": "out of memory"}
    # A kept row is of the pack that the run began with: the same run id with another pack is refused, unloaded.
    script.hear_sets_job.local("run", later, "M/あい", ["cer-a"], [], "")
    with pytest.raises(ValueError, match="the run run has the rows of M/あい"):
        script.hear_sets_job.local("run", later, "M/うえ", ["cer-a"], ["cer-a"], "")
    assert loads == ["M/fails", "M/あい"] and not (tmp_path / "M7-B6/run/down").exists()
    found = script.hear_sets_job.local("run", later, "M/あい", ["cer-a"], ["cer-a"], "")  # the same pack goes on
    assert found["start"] == "M/あい" and "shift" in found["sets"]["cer-a"]["down"]


def test_the_windows_of_read_speech_are_checked_for_held_clips_and_recorded(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script.read_windows, "ROOT", str(tmp_path / "read"))
    monkeypatch.setattr(script, "runs", SimpleNamespace(commit=lambda: None))
    root = tmp_path / "read" / "reazonspeech"
    for name, clips in (("archive-001", [["a"], ["b"]]), ("archive-002", [["c"]])):
        windows(script, root / name, ["6"] * len(clips), [2] * len(clips))
        (root / name / "meta.json").write_text(json.dumps({"clips": clips}), encoding="utf-8")
    (root / "archive-003").mkdir()  # not finished: no meta.json
    with pytest.raises(FileNotFoundError, match="held.json"):  # the check could not be complete
        script.window_groups("read:reazonspeech")
    (root / "held.json").write_text(json.dumps(["x"]), encoding="utf-8")
    found = script.window_groups("read:reazonspeech")
    assert found == {"read:reazonspeech": [root / "archive-001", root / "archive-002"]}
    assert script.audible(found["read:reazonspeech"], "train")[0] == ["6", "6", "6"]
    recorded = script.recorded_parts(tmp_path / "out", "read:reazonspeech")
    assert recorded == {"read:reazonspeech": ["archive-001", "archive-002"]}
    windows(script, root / "archive-004", ["6"], [2])  # a part that the build adds later
    (root / "archive-004" / "meta.json").write_text(json.dumps({"clips": [["d"]]}), encoding="utf-8")
    assert len(script.window_groups("read:reazonspeech")["read:reazonspeech"]) == 3
    again = script.window_groups("read:reazonspeech", script.recorded_parts(tmp_path / "out", "read:reazonspeech"))
    assert again == found
    (root / "held.json").write_text(json.dumps(["c"]), encoding="utf-8")
    with pytest.raises(ValueError, match="1 held-out clips"):
        script.window_groups("read:reazonspeech", recorded)


FRAMES = [40, 90, 30, 250, 60, 20, 10]  # of the windows of the stream batches below


def digits(text):
    """In the place of the tokenizer for sentences that are joined: every digit of a text is that id."""
    return SimpleNamespace(input_ids=[int(one) for one in text if one.isdecimal()])


def test_a_stream_batch_is_windows_behind_room_tone_with_their_sentences_joined(script, tmp_path):
    for index in range(7):
        found = script.chain(FRAMES, index, 400)
        assert found == script.chain(FRAMES, index, 400) and len(found) > 1
        assert [at for _, at in found] == [(index + k) % 7 for k in range(len(found))]  # those that follow it
        assert all(0 <= quiet <= script.QUIET for quiet, _ in found)
        assert sum(quiet + FRAMES[at] for quiet, at in found) <= 400
        assert 2 <= len(script.chain(FRAMES, index, 10**6)) <= 6
    assert script.chain(FRAMES, 3, 250) == [(0, 3)] == script.chain(FRAMES, 3, 100)  # no room for tone; too long
    assert script.chain(FRAMES, 0, 100) == [(60, 0)]  # less tone before the first window, and no second one
    audio = windows(script, tmp_path, ["6", "7", "8", "9", "7", "8", "9"], FRAMES)
    starts = np.cumsum([0, *FRAMES]) * STEP
    texts, clips = script.audible([tmp_path], "train")
    made = script.listened(texts, clips, digits, 400)
    (lead, _), (gap, _), (last, _) = script.chain(FRAMES, 4, 400)
    one = made(4, stream=True)
    assert len(one["wave"]) == STEP * (lead + 60 + gap + 20 + last + 10) and one["wave"].dtype == np.float32
    assert one["audio"].sum() == len(one["wave"]) // STEP  # every frame of the stream is read
    quiet, first, between, second = np.split(one["wave"], np.cumsum([lead, 60, gap, 20]) * STEP)[:4]
    assert np.array_equal(first, audio[starts[4] : starts[5]]) and np.array_equal(second, audio[starts[5] : starts[6]])
    level = 20 * np.log10(np.sqrt(np.mean(np.concatenate([quiet, between]) ** 2)))
    assert script.LIVE[0] - 1 < level < script.LIVE[1] + 1  # the room tone of the live profile, before and between
    assert one["targets"][-5:].tolist() == [script.IGNORE, 7, 8, 9, END]  # the three sentences as one
    assert np.array_equal(made(4, stream=True)["wave"], one["wave"])
    assert np.array_equal(made(4)["wave"], first) and made(4)["targets"][-2:].tolist() == [7, END]  # as before
    assert made(4, written=False, stream=True)["targets"][-2:].tolist() == [script.IGNORE, END]


def test_stage_1a_tries_its_longest_stream_batch_and_every_second_micro_batch_is_of_streams(
    script, tmp_path, monkeypatch
):
    windows(script, tmp_path / "a", ["6", "7\n8", "9", "6\n6"], FRAMES[:4])
    windows(script, tmp_path / "b", ["7", "8", "9"], FRAMES[4:], seed=1)
    groups = {"x": [tmp_path / "a"], "y": [tmp_path / "b"]}
    settings = {"batch": 2, "accumulate": 4, "steps": 1, "rates": {"adapter": 1e-3}, "streams": 32}  # 400 frames
    texts, made, update = script.staged("1a", [], groups, digits, "p", settings, student=True)
    # The longest streams start with the last two windows of the second source and stay in it, around its end.
    assert settings["worst"] == [3, 1] and settings["worst_stream"] == [6, 5]
    chosen = script.chain(FRAMES[4:], 2, 400)
    long = made(6, stream=True)
    assert [at for _, at in chosen] == [2, 0, 1, 2, 0] and long["targets"][-6:].tolist() == [9, 7, 8, 9, 7, END]
    assert len(long["wave"]) == STEP * sum(quiet + FRAMES[4 + at] for quiet, at in chosen) == STEP * 396
    tiny, asked = student(), []

    def tried(model, window):
        asked.append([len(wave) for wave in window[0]["wave"]])
        return update(model, window)

    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2**30)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, 140 * 2**30))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    script.fits(tiny, "1a", (texts, made, tried), settings["worst_stream"], True)
    assert asked == [[396 * STEP, 392 * STEP]]
    seen = []

    def example(index, **how):
        seen.append(how)
        return made(index, **how)

    late = time.time() + 600
    result = script.run(tmp_path / "run", tiny, "1a", settings, (texts, example, update), 0, 0, late, lambda: None)
    assert result["reached"] == 1 and result["skipped"] == 0
    assert seen[-8:] == [*[{}] * 2, *[{"stream": True}] * 2] * 2  # of the update; the check before it reads the same
    with pytest.raises(ValueError, match="is of the run"):  # a run with other streams is another run
        script.run(
            tmp_path / "run", tiny, "1a", settings | {"streams": 30}, (texts, example, update), 0, 0, late, print
        )
    plain = {"batch": 2}
    script.staged("1a", [], groups, digits, "p", plain, student=True)
    assert plain["worst"] == [3, 1] and "worst_stream" not in plain


def test_an_update_that_the_memory_fails_is_left_out_and_counted(script, tmp_path):
    windows(script, tmp_path / "w", ["6", "7", "8", "9"], [4, 5, 3, 6])
    settings = {"batch": 2, "accumulate": 2, "steps": 3, "rates": {"adapter": 1e-3}}
    texts, made, update = script.staged("1a", [], [tmp_path / "w"], Tok(), "p", settings, student=True)
    tiny, calls = student(), []

    def failing(model, window):
        calls.append(len(window))
        if len(calls) in (2, 3):
            update(model, window)  # the gradients of a window that then fails
            raise torch.OutOfMemoryError("out of memory")
        return update(model, window)

    before = tiny.ear.conv_out.weight.detach().clone()
    late, steps = time.time() + 600, []
    result = script.run(
        tmp_path / "run", tiny, "1a", settings, (texts, made, failing), 0, 0, late, lambda: steps.append(1)
    )
    # The second window fails, and fails again as four micro-batches of one example: it is left out.
    assert result["reached"] == 3 and result["skipped"] == 1 and calls == [2, 2, 4, 2]
    assert (tmp_path / "run/skipped.txt").read_text(encoding="utf-8") == "out of memory\n"
    assert not torch.equal(tiny.ear.conv_out.weight, before)  # the other two updates were made
    spared = script.spared(failing, tmp_path / "run")
    calls[:] = [1]
    assert spared(tiny, [thinker_data.batch([made(0), made(1)], PAD)]) is None
    assert all(parameter.grad is None for parameter in tiny.parameters())  # nothing of it reaches the next update
    # A window that fits as micro-batches of one example makes its update, the one it would have made whole.
    whole, grads = [thinker_data.batch([made(0), made(1)], PAD), thinker_data.batch([made(2), made(3)], PAD)], []
    tiny.eval()  # without the dropout of the ear's LoRA, which another split draws anew
    for fails in (False, True):
        tiny.zero_grad(set_to_none=True)
        calls[:] = [1, 1] if fails else [0] * 5  # the next call is the third, which fails, or the sixth
        value = script.spared(failing, tmp_path / "split")(tiny, whole)
        grads.append((value, tiny.ear.conv_out.weight.grad.clone()))
    assert calls[-2:] == [2, 4] and not (tmp_path / "split").exists()  # nothing was left out
    assert grads[1][0] == pytest.approx(grads[0][0]) and torch.allclose(grads[1][1], grads[0][1], atol=1e-6)
    assert [len(one["ids"]) for one in thinker_data.split(whole[0])] == [1, 1]

    # Updates that the memory fails one after the other end the run: the last of them raises.
    def never(model, window):
        raise torch.OutOfMemoryError("out of memory")

    (tmp_path / "run/skipped.txt").unlink()
    spared, window = script.spared(lambda model, window: calls.pop() and never(model, window), tmp_path / "run"), []
    calls[:] = [1, 1, 0, *[1] * 8]  # four windows that fail twice, an update, one that fails: none the ROW-th in a row
    assert script.ROW == 5 and [spared(tiny, window) for _ in range(6)] == [None, None, None, None, 0, None]
    with pytest.raises(torch.OutOfMemoryError):
        script.run(tmp_path / "all", tiny, "1a", settings | {"steps": 9}, (texts, made, never), 0, 0, late, print)
    assert (tmp_path / "all/skipped.txt").read_text(encoding="utf-8") == "out of memory\n" * script.ROW


def test_stage_1a_hears_its_packs_and_names_the_one_that_1b_starts_from(script, tmp_path, monkeypatch):
    def heard(cv, diff, plain, capped):  # the first set: CER and its shift; the second: the low ends of both intervals
        other = {"low": plain, "capped": {"low": capped}}
        return {
            script.DEV[0]: {"clip": {"cer": cv, "shift": {"diff": diff}}},
            script.DEV[1]: {"clip": {"shift": other}},
        }

    found = {
        "model-000250": heard(0.15, -0.05, 0.01, 0.02),  # the lowest, but worse on the second set: both above 0
        "model-000500": heard(0.17, -0.03, 0.01, -0.02),  # written beyond the references, heard no worse
        "model-000750": heard(0.18, -0.02, -0.01, 0.01),
    }
    assert script.pick(found, *script.DEV) == "model-000500"
    assert script.pick(found | {"model-000500": heard(0.21, 0.01, 0.01, -0.02)}, *script.DEV) == "model-000750"
    # No pack that is not worse has a lower CER than step 0: step 0 is kept.
    assert script.pick(found | {name: heard(0.2, 0.0, -0.01, -0.02) for name in list(found)[1:]}, *script.DEV) is None
    assert script.pick({"model-000250": found["model-000250"]}, *script.DEV) is None
    for name in script.DEV:  # a pack with a row that failed on the GPU is not kept, and the others are picked from
        failed = heard(0.10, -0.10, -0.01, -0.01) | {name: {"clip": {"error": "out of memory"}}}
        assert script.pick(found | {"model-000250": failed, "model-000500": found["model-000750"]}, *script.DEV) == (
            "model-000500"
        )
        assert script.pick({"model-000250": failed}, *script.DEV) is None
    # The packs of the run M7-B11/20261209T181846Z, scored again (docs/reports/M7-B11-1a-student.md): none is worse.
    stored = {
        "model-000250": heard(0.1875, -0.0120, -0.0003, -0.0242),
        "model-000500": heard(0.1834, -0.0161, 0.0016, -0.0282),
        "model-000750": heard(0.1806, -0.0188, -0.0029, -0.0128),
        "model-001000": heard(0.1882, -0.0113, 0.0091, -0.0157),
    }
    assert script.pick(stored, *script.DEV) == "model-000750"
    out, loads, asked = tmp_path / "run", [], []
    out.mkdir()
    for name in found:
        (out / f"{name}.pt").write_bytes(b"")
    (out / "model.pt").write_bytes(b"")  # the last pack once more: not heard twice
    monkeypatch.setattr(script.japanese, "vocabulary", lambda: {})
    monkeypatch.setattr(thinker, "load_trainable", lambda model, file: loads.append(file.name))

    def sets(model, tok, tokens, names, folder, deadline, more, against):
        asked.append((names, folder.relative_to(out).as_posix(), deadline, list(more), against))
        return found[folder.name] | ({"streams": True} if more else {})

    monkeypatch.setattr(script, "heard_sets", sets)
    result = script.heard_packs(out, "model", "tok", 9.0, "M7-B6/run/clip")
    assert result["kept"] == "model-000500" and result["heard"]["model-000500"]["streams"]
    assert list(result["heard"]) == sorted(found) and "streams" not in result["heard"]["model-000250"]
    assert loads == ["model-000250.pt", "model-000500.pt", "model-000750.pt", "model-000500.pt"]
    assert asked[:3] == [(script.DEV, f"hear/{name}", 9.0, [], "M7-B6/run/clip") for name in sorted(found)]
    assert asked[3] == (script.DEV, "hear/model-000500", 9.0, script.DEV[:1], "M7-B6/run/clip")  # its streams
    found["model-000500"], found["model-000750"] = found["model-000250"], found["model-000250"]
    asked.clear()
    assert script.heard_packs(out, "model", "tok", 9.0, "M7-B6/run/clip")["kept"] is None and len(asked) == 3
    # Only stage 1a of a pack of the streaming ear hears its packs.
    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(tmp_path))
    for ear_, stage in ((None, "1a"), (object(), "1b")):
        monkeypatch.setattr(script, "loaded", lambda *given, ear_=ear_, **named: (SimpleNamespace(ear=ear_), "tok", 0))
        with pytest.raises(ValueError, match="--against is for stage 1a of a pack of the streaming ear"):
            script.train_job.local("run", 0.0, stage, {}, "w", "M/s", "p", 0, 0, "", "M7-B6/run/clip")
    from test_tts_bakeoff import Job

    job = Job(
        {"reached": 1, "steps": 1, "seconds": {"load": 1.0}, "log": None, "allocated": 0, "heard": {}, "kept": None}
    )
    monkeypatch.setattr(script, "train_job", job)
    script.train.info.raw_f(stage="1a", data="w", start="M7-B6/s", against="M7-B6/run/clip")
    assert job.asked[1][-2:] == ("", "M7-B6/run/clip") and job.asked[1][3]["student"]["streams"] == 60


def test_the_read_out_of_stage_1b_has_stream_batches_too(script, tmp_path):
    windows(script, tmp_path, ["6", "7"], [4, 5])
    (tmp_path / "answers.json").write_text(json.dumps([[7, END], [9, END]]), encoding="utf-8")
    settings = {"streams": 16}  # 200 frames
    _, made, _ = script.staged("1b", [], [tmp_path], digits, "p", settings, state={}, taught=[tmp_path], student=True)
    (lead, _), (gap, _) = script.chain([4, 5], 1, 200)
    one = made(1, stream=True)
    assert len(one["heard"]["wave"]) == STEP * (lead + 5 + gap + 4) and len(one["wave"]) == 5 * STEP  # the read-out
    assert one["heard"]["targets"][-3:].tolist() == [7, 6, END] and len(made(1)["heard"]["wave"]) == 5 * STEP
