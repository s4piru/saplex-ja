"""`floor`: dialogues of one voice out of J-CHAT, with the voice's own acknowledgements."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_tts_bakeoff import Job

user_side = pytest.importorskip("user_side")  # needs the extra `cloud`

RATE = 24000
# A dialogue c1 in two windows. A says a sentence with a pause behind えっと; B answers そうですね; A acknowledges with
# うん between quiet; B says それで; A says a second sentence. In the second window A says a third one, which the
# recognizer does not hear. A dialogue c2 is one that a held-out part has too.
FIRST = [("今日", 0.0, 0.4), ("は", 0.4, 0.6), ("えっと", 0.6, 0.9), ("雨", 1.9, 2.2), ("です", 2.2, 2.5)]
FIRST += [("そう", 3.0, 3.3), ("です", 3.3, 3.6), ("ね", 3.6, 3.8), ("うん", 4.2, 4.4), ("それ", 4.9, 5.2)]
FIRST += [("で", 5.2, 5.4), ("次", 6.0, 6.4), ("も", 6.4, 6.6), ("雨", 6.6, 7.0), ("です", 7.0, 7.4), ("よ", 7.4, 7.6)]
SECOND = [("明日", 0.0, 0.5), ("も", 0.5, 0.7), ("晴れ", 0.7, 1.2), ("です", 1.2, 1.5), ("ね", 1.5, 1.7)]
TEXTS = ["今日はえっと、雨です。そうですね。うん。それで。次も雨ですよ。", "明日も晴れですね。", "雨。"]
DIARIZED = {
    "c1": [(0.0, 2.6, "A"), (2.9, 3.9, "B"), (4.1, 4.5, "A"), (4.8, 5.5, "B"), (5.9, 7.7, "A"), (19.9, 24.5, "A")],
    "c2": [(0.0, 5.0, "A")],
}
DIARIZED["c3"] = DIARIZED["c1"]  # a dialogue of a dev part
SPOKEN = [start for _, start, _ in FIRST] + [20.0 + start for _, start, _ in SECOND] + [26.0]  # words and turns
MANIFEST = {cut: (turns, SPOKEN if cut != "c2" else []) for cut, turns in DIARIZED.items()}


def wave(words, seconds):
    import numpy as np

    made = np.random.default_rng(0).normal(0, 1e-4, round(seconds * RATE)).astype(np.float32)
    for _, start, end in words:
        made[round(start * RATE) : round(end * RATE)] += 0.3
    return made


@pytest.fixture
def jchat_root(tmp_path, monkeypatch):
    import numpy as np

    from saplex.cloud import jchat

    windows = [[list(one) for one in FIRST], [list(one) for one in SECOND], []]  # the aligner's, stored by `words`
    for folder, cuts in (("windows/podcast-00002", "c1"), ("heldout/dev/podcast-00018", "c3")):
        meta = {"shows": ["s1"] * 3, "cuts": [cuts, cuts, "c2"], "starts": [0.0, 20.0, 0.0]}
        (tmp_path / "jchat" / folder).mkdir(parents=True)
        (tmp_path / "jchat" / folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        split = "train" if folder.startswith("windows") else "dev"
        (tmp_path / "words" / split).mkdir(parents=True)
        words = {"aligner": "Qwen/Qwen3-ForcedAligner-0.6B", "windows": windows}
        (tmp_path / "words" / split / f"{Path(folder).name}.json").write_text(json.dumps(words), encoding="utf-8")
    monkeypatch.setattr(user_side, "WORDS", str(tmp_path / "words"))
    part = tmp_path / "jchat" / "windows" / "podcast-00002"
    monkeypatch.setattr(jchat, "ROOT", str(tmp_path / "jchat"))
    monkeypatch.setattr(jchat, "parts", lambda root, names: [part] if names == ["podcast-00002"] else [])
    monkeypatch.setattr(jchat, "talks", lambda one: (TEXTS, ["x/0", "x/0", "x/1"]))
    monkeypatch.setattr(jchat, "stored", lambda one: [(0, 160000), (160000, 240000), (240000, 320000)])
    monkeypatch.setattr(jchat, "manifest", lambda one, token, folder, listings: MANIFEST)
    audio = np.concatenate([wave(FIRST, 10.0), wave(SECOND, 5.0), wave([], 5.0)])
    monkeypatch.setattr(user_side.augment, "ffmpeg", lambda arguments, given: audio.tobytes())
    monkeypatch.setenv("HF_TOKEN", "token")

    def recognize(out, deadline, asr, model, asked, batch, read):  # the third sentence of A is not heard
        lengths = [len(read(out / one["file"])) / RATE for one in asked]
        return [
            {"heard": "" if "明日" in one["text"] else one["text"], "words": [[one["text"], 0.1, length - 0.1]]}
            for one, length in zip(asked, lengths, strict=True)
        ]

    for name, value in (("verify", lambda *a: None), ("load_ears", lambda: (None, None, {})), ("recognize", recognize)):
        monkeypatch.setattr(user_side.tts_bakeoff, name, value)
    for name, value in (("RUNS_MOUNT", str(tmp_path / "runs")), ("claim", lambda *a: None)):
        monkeypatch.setattr(user_side.volume, name, value)
    (tmp_path / "runs" / "M7-C8" / "new").mkdir(parents=True)
    (tmp_path / "runs" / "M7-C8" / "dev").mkdir(parents=True)
    monkeypatch.setattr(user_side.volume, "check_deadline", lambda deadline: None)
    monkeypatch.setattr(user_side.builds, "ROOT", str(tmp_path / "user-side"))
    monkeypatch.setattr(user_side.commonvoice, "MOUNT", str(tmp_path))
    monkeypatch.setattr(user_side, "data", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(user_side, "runs", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(user_side, "TASK", "M7-C8")
    cutter = user_side.floor_cut_job
    monkeypatch.setattr(
        user_side, "floor_cut_job", SimpleNamespace(starmap=lambda calls: [cutter.local(*c) for c in calls])
    )
    return tmp_path


def test_floor_takes_one_voice_of_a_dialogue_its_own_acknowledgement_and_no_held_dialogue(jchat_root):
    items = ["うん", "そうですね"]
    result = user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], items)
    voice = user_side.rules.talker("c1", "A")
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    assert [(row["voice"], row["part"], row["text"]) for row in made] == [
        (voice, "podcast-00002", "今日はえっと、雨です。"),
        (voice, "podcast-00002", "次も雨ですよ。"),
    ]
    assert made[0]["file"] == "clips/000000.wav" and "pause" not in made[0]  # the recognizer's one word: no pause
    assert [row["end"] for row in made] == ["floor", "manifest"]  # B speaks next; the manifest has 12.4 s of nobody
    bank = json.loads((jchat_root / "user-side" / "new" / "backchannels.json").read_text(encoding="utf-8"))
    assert bank == {voice: [["うん", "clips/bc/000000.wav"]]}  # B's そうですね is no voice that is taken
    assert (jchat_root / "user-side" / "new" / "clips" / "bc" / "000000.wav").exists()
    ruler = json.loads((jchat_root / "runs" / "M7-C8" / "new" / "ruler.json").read_text(encoding="utf-8"))
    assert [sorted(one) for one in ruler] == [["clip", "part"], ["clip", "control", "part"]]  # B's, then A's
    clip, own, other = ruler[1]["clip"]
    assert clip == [[round(4.2 * 16000), round(4.4 * 16000)]] and own and other and ruler[1]["part"] == "podcast-00002"
    assert ruler[1]["control"][0][0][0] >= 160000  # a word of A's long turn of the second window
    counts = result["counts"]
    assert (counts["held cuts"], counts["cuts"], counts["cuts eligible"], counts["windows"]) == (1, 2, 1, 2)
    assert (counts["turns taken"], counts["turns not heard"], counts["turns kept"]) == (3, 1, 2)
    nods = (counts["acknowledgement candidates"], counts["acknowledgements kept"], counts["voices covered"])
    assert nods == (2, 1, 1)
    assert '"A"' not in json.dumps([made, bank, ruler, result])  # the diarizer's labels are never written


def test_floor_dev_keeps_every_acknowledgement_of_the_dev_parts_as_a_set_once(jchat_root):
    user_side.floor_job.local("dev", 1e12, "dev", ["podcast-00018"], ["うん", "そうですね"])
    found = json.loads((jchat_root / "sets" / "e5-jchat-dev" / "backchannels.json").read_text(encoding="utf-8"))
    assert sorted(found.values()) == [[["うん", "clips/bc/000001.wav"]], [["そうですね", "clips/bc/000000.wav"]]]
    assert not (jchat_root / "sets" / "e5-jchat-dev" / "clips.json").exists()
    with pytest.raises(FileExistsError):
        user_side.floor_job.local("dev", 1e12, "dev", ["podcast-00018"], ["うん"])


def test_without_the_manifest_a_windows_last_word_ends_no_turn_and_the_pilot_keeps_no_wave(jchat_root):
    (cut,) = user_side.floor_cut_job.starmap([("train", "podcast-00002", ["うん"], False, False)])  # on the CPU
    assert cut["turns"] == cut["nods"] == [] and cut["counts"]["turns taken"] == 0  # A has one turn left
    assert (cut["counts"]["turns, floor"], cut["counts"].get("turns, manifest")) == (1, None)
    assert not any(key.startswith("manifest check") for key in cut["counts"])  # no sentence end with a short gap


def test_the_check_of_the_manifest_counts_short_silences_and_quiet_ends_that_it_would_pass():
    from collections import Counter

    counts, text = Counter(), "雨です。次。"
    short = [("雨", 0.0, 0.5), ("です", 0.5, 1.0), ("次", 1.2, 1.5)]
    user_side.manifest_checked(
        short, text, user_side.rules.loudness(wave(short, 1.6), RATE), [10.0, 11.2], 10.0, counts
    )
    quiet = [("雨", 0.0, 0.5), ("です", 0.5, 1.0), ("次", 2.0, 2.3)]
    user_side.manifest_checked(
        quiet, text, user_side.rules.loudness(wave(quiet, 2.4), RATE), [10.0, 12.0], 10.0, counts
    )
    assert counts == {"manifest check, short silences": 1, "manifest check, quiet ends": 1} | {
        "manifest check, short silences passed": 0,
        "manifest check, quiet ends passed": 1,
    }


def test_floor_passes_the_stored_parts_and_the_users_items_or_cuts_alone(monkeypatch, capsys):
    job = Job({"run": "r", "split": "train", "counts": {}, "seconds": {"job": 60.0}})
    stored = [SimpleNamespace(path=f"jchat/words/train/{name}.json") for name in ("podcast-00398", "youtube-00996")]
    monkeypatch.setattr(user_side, "data", SimpleNamespace(listdir=lambda path: stored))
    monkeypatch.setattr(user_side, "TASK", "M7-C8")
    monkeypatch.setattr(user_side, "floor_job", job)
    user_side.floor.info.raw_f(minutes=90)
    options, (run, deadline, split, names, items, manifest) = job.asked
    assert options["gpu"] == "L4" and options["timeout"] == 5400 and deadline > time.time()
    assert (split, names, manifest) == ("train", ["podcast-00398", "youtube-00996"], True)
    assert "うん" in items and "はい" in items and '"usd"' in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no stored words for podcast-00002"):
        user_side.floor.info.raw_f(names="podcast-00002")
    asked = []
    cutter = SimpleNamespace(starmap=lambda calls: asked.extend(calls) or [{"counts": {"windows": 3}}] * len(calls))
    monkeypatch.setattr(user_side, "floor_cut_job", cutter)
    user_side.floor.info.raw_f(names="youtube-00996", cut_only=True, manifest=False)
    assert asked == [("train", "youtube-00996", items, False, False)]
    assert json.loads(capsys.readouterr().out) == {"parts": 1, "windows": 3}


def test_the_ruler_hears_stretches_of_a_voice_apart_from_the_clip_the_longest_first():
    spans = [(0, 1600), (2000, 4000), (16000, 16800), (17000, 17500), (40000, 100000)]
    assert user_side.apart(spans, (16000, 16800)) == [[0, 4000], [17000, 17500], [40000, 100000]]  # 400 joined
    assert user_side.apart(spans, (0, 1)) == [[2000, 4000], [16000, 17500], [40000, 100000]]
    assert user_side.apart([(0, 192000), (300000, 316000)], (400000, 401000)) == [[0, 192000]]  # 10 s are enough
