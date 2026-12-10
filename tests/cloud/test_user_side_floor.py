"""`natural --floor`: dialogues of one voice out of J-CHAT, with the voice's own acknowledgements."""

import json
import time
from types import SimpleNamespace

import pytest
from test_tts_bakeoff import Job

user_side = pytest.importorskip("user_side")  # needs the extra `cloud`

RATE = 24000
# A dialogue c1 in two windows. A says a sentence with a pause behind えっと; B answers そうですね; A acknowledges with
# うん between quiet; B says それで; A says a second sentence. In the second window A says a third one, which the
# recognizer does not hear, and a fourth. A dialogue c2 is one that a held-out part has too.
FIRST = [("今日", 0.0, 0.4), ("は", 0.4, 0.6), ("えっと", 0.6, 0.9), ("雨", 1.9, 2.2), ("です", 2.2, 2.5)]
FIRST += [("そう", 3.0, 3.3), ("です", 3.3, 3.6), ("ね", 3.6, 3.8), ("うん", 4.2, 4.4), ("それ", 4.9, 5.2)]
FIRST += [("で", 5.2, 5.4), ("次", 6.0, 6.4), ("も", 6.4, 6.6), ("雨", 6.6, 7.0), ("です", 7.0, 7.4), ("よ", 7.4, 7.6)]
SECOND = [("明日", 0.0, 0.5), ("も", 0.5, 0.7), ("晴れ", 0.7, 1.2), ("です", 1.2, 1.5), ("ね", 1.5, 1.7)]
SECOND += [("週末", 2.5, 3.0), ("も", 3.0, 3.2), ("晴れ", 3.2, 3.7), ("です", 3.7, 4.0), ("よ", 4.0, 4.2)]
TEXTS = ["今日はえっと、雨です。そうですね。うん。それで。次も雨ですよ。", "明日も晴れですね。週末も晴れですよ。"]
TEXTS += ["雨。"]
DIARIZED = {
    "c1": [(0.0, 2.6, "A"), (2.9, 3.9, "B"), (4.1, 4.5, "A"), (4.8, 5.5, "B"), (5.9, 7.7, "A"), (19.9, 24.5, "A")],
    "c2": [(0.0, 5.0, "A")],
}
DIARIZED["c3"] = DIARIZED["c1"]  # a dialogue of a dev part
STARTS = [start for _, start, _ in FIRST] + [20.0 + start for _, start, _ in SECOND] + [26.0]  # of the corpus's words
MANIFEST = {cut: (turns, STARTS if cut != "c2" else []) for cut, turns in DIARIZED.items()}


def wave(words, seconds):
    import numpy as np

    made = np.random.default_rng(0).normal(0, 1e-4, round(seconds * RATE)).astype(np.float32)
    for _, start, end in words:
        made[round(start * RATE) : round(end * RATE)] += 0.3
    return made


@pytest.fixture
def jchat_root(tmp_path, monkeypatch):
    import numpy as np

    from saplex.align import aligner
    from saplex.cloud import jchat

    for folder, cuts in (("windows/podcast-00002", "c1"), ("heldout/dev/podcast-00018", "c3")):
        meta = {"shows": ["s1"] * 3, "cuts": [cuts, cuts, "c2"], "starts": [0.0, 20.0, 0.0]}
        (tmp_path / "jchat" / folder).mkdir(parents=True)
        (tmp_path / "jchat" / folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    part = tmp_path / "jchat" / "windows" / "podcast-00002"
    monkeypatch.setattr(jchat, "ROOT", str(tmp_path / "jchat"))
    monkeypatch.setattr(jchat, "parts", lambda root, names: [part] if names == ["podcast-00002"] else [])
    monkeypatch.setattr(jchat, "talks", lambda one: (TEXTS, ["x/0", "x/0", "x/1"]))
    monkeypatch.setattr(jchat, "stored", lambda one: [(0, 160000), (160000, 240000), (240000, 320000)])
    monkeypatch.setattr(jchat, "manifest", lambda one, token, folder, listings, read: MANIFEST)
    audio = np.concatenate([wave(FIRST, 10.0), wave(SECOND, 5.0), wave([], 5.0)])
    monkeypatch.setattr(user_side.augment, "ffmpeg", lambda arguments, given: audio.tobytes())
    monkeypatch.setattr(aligner, "align", lambda model, clips, texts: [{TEXTS[0]: FIRST}.get(t, SECOND) for t in texts])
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
    return tmp_path


def test_natural_floor_takes_one_voice_of_a_dialogue_its_own_acknowledgement_and_no_held_dialogue(jchat_root):
    items = ["うん", "そうですね"]
    result = user_side.natural_job.local("new", 1e12, "train", [], 0, 0, "", True, ["podcast-00002"], items)
    voice = user_side.rules.talker("c1", "A")
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    assert [(row["voice"], row["part"], row["text"]) for row in made] == [
        (voice, "podcast-00002", "今日はえっと、雨です。"),
        (voice, "podcast-00002", "次も雨ですよ。"),
        (voice, "podcast-00002", "週末も晴れですよ。"),
    ]
    assert made[0]["file"] == "clips/000000.wav" and "pause" not in made[0]  # the recognizer's one word: no pause
    assert [row["end"] for row in made] == ["floor", "manifest", "manifest"]  # B speaks next; 12.4 s of nobody
    bank = json.loads((jchat_root / "user-side" / "new" / "backchannels.json").read_text(encoding="utf-8"))
    assert bank == {voice: [["うん", "clips/bc/000000.wav"]]}  # B's そうですね is no voice that is taken
    assert (jchat_root / "user-side" / "new" / "clips" / "bc" / "000000.wav").exists()
    ruler = json.loads((jchat_root / "runs" / "M7-C8" / "new" / "ruler.json").read_text(encoding="utf-8"))
    assert [sorted(one) for one in ruler] == [["clip", "part"], ["clip", "control", "part"]]  # B's, then A's
    clip, own, other = ruler[1]["clip"]
    assert clip == [[round(4.2 * 16000), round(4.4 * 16000)]] and own and other
    assert ruler[1]["part"] == "windows/podcast-00002"  # the part's folder below the J-CHAT root
    assert ruler[1]["control"][0][0][0] >= 160000  # a word of A's long turn of the second window
    counts = result["counts"]
    assert (counts["held cuts"], counts["cuts"], counts["cuts eligible"], counts["windows"]) == (1, 2, 1, 2)
    assert (counts["turns taken"], counts["turns not heard"], counts["turns kept"]) == (4, 1, 3)
    assert counts["turns per show"] == [3]  # the show counts the turns that Qwen3-ASR hears
    nods = (counts["acknowledgement candidates"], counts["acknowledgements kept"], counts["voices covered"])
    assert nods == (2, 1, 1)
    assert '"A"' not in json.dumps([made, bank, ruler, result])  # the diarizer's labels are never written


def heard_all(out, deadline, asr, model, asked, batch, read):
    """`tts_bakeoff.recognize` that hears every clip as its text."""
    lengths = [len(read(out / one["file"])) / RATE for one in asked]
    return [
        {"heard": one["text"], "words": [[one["text"], 0.1, n - 0.1]]} for one, n in zip(asked, lengths, strict=True)
    ]


def test_natural_floor_drops_a_voice_left_under_three_heard_turns_and_its_acknowledgement(jchat_root, monkeypatch):
    recognize = user_side.tts_bakeoff.recognize

    def deaf(out, deadline, asr, model, asked, batch, read):  # A's fourth sentence is not heard either
        rows = recognize(out, deadline, asr, model, asked, batch, read)
        return [row | {"heard": ""} if "週末" in one["text"] else row for one, row in zip(asked, rows, strict=True)]

    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", deaf)
    result = user_side.natural_job.local("new", 1e12, "train", [], 0, 0, "", True, ["podcast-00002"], ["うん"])
    assert json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8")) == []
    assert json.loads((jchat_root / "user-side" / "new" / "backchannels.json").read_text(encoding="utf-8")) == {}
    counts = result["counts"]
    assert (counts["turns taken"], counts["turns not heard"], counts["turns of voices under 3 heard"]) == (4, 2, 2)
    assert counts["turns per show"] == []  # nothing counted against the show


def test_natural_floor_keeps_no_turn_with_another_voices_diarizer_turn_inside(jchat_root, monkeypatch):
    from saplex.cloud import jchat

    crossed = MANIFEST | {"c1": ([*DIARIZED["c1"], (1.2, 1.6, "B")], STARTS)}  # B in A's pause behind えっと
    monkeypatch.setattr(jchat, "manifest", lambda one, token, folder, listings, read: crossed)
    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", heard_all)
    result = user_side.natural_job.local("new", 1e12, "train", [], 0, 0, "", True, ["podcast-00002"], ["うん"])
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    assert [row["text"] for row in made] == ["次も雨ですよ。", "明日も晴れですね。", "週末も晴れですよ。"]
    assert result["counts"]["turns not one speaker"] == 1


def test_natural_floor_passes_over_a_dialogue_id_that_two_parts_of_the_run_have(jchat_root, monkeypatch):
    from saplex.cloud import jchat

    parts = [jchat_root / "jchat" / "windows" / name for name in ("podcast-00002", "youtube-00002")]
    parts[1].mkdir()
    (parts[1] / "meta.json").write_text((parts[0] / "meta.json").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(jchat, "parts", lambda root, names: parts)
    names = ["podcast-00002", "youtube-00002"]
    result = user_side.natural_job.local("new", 1e12, "train", [], 0, 0, "", True, names, ["うん"])
    assert json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8")) == []
    assert json.loads((jchat_root / "user-side" / "new" / "backchannels.json").read_text(encoding="utf-8")) == {}
    assert (result["counts"]["cuts in two parts"], result["counts"]["cuts eligible"]) == (4, 0)  # c1 and c2, twice


def test_natural_floor_dev_keeps_every_acknowledgement_of_the_dev_parts_as_a_set_once(jchat_root):
    user_side.natural_job.local("dev", 1e12, "dev", [], 0, 0, "", True, None, ["うん", "そうですね"])
    folder = jchat_root / "backchannels" / "e5-jchat-dev"  # not below sets/, where every folder has an index.json
    found = json.loads((folder / "backchannels.json").read_text(encoding="utf-8"))
    assert sorted(found.values()) == [[["うん", "clips/bc/000001.wav"]], [["そうですね", "clips/bc/000000.wav"]]]
    assert not (folder / "clips.json").exists() and not (jchat_root / "sets").exists()
    with pytest.raises(FileExistsError):
        user_side.natural_job.local("dev", 1e12, "dev", [], 0, 0, "", True, None, ["うん"])


def test_the_ruler_of_a_dev_run_reads_the_audio_of_the_dev_part(jchat_root, monkeypatch):
    import numpy as np

    user_side.natural_job.local("dev", 1e12, "dev", [], 0, 0, "", True, None, ["うん", "そうですね"])
    asked, audio = [], np.ones(24000 * 20, dtype=np.float32)

    def ffmpeg(arguments, given):
        asked.append(arguments[1])
        return audio.tobytes()

    monkeypatch.setattr(user_side.augment, "ffmpeg", ffmpeg)
    monkeypatch.setattr(user_side.tts, "load", lambda path: None)
    monkeypatch.setattr(user_side.tts, "embedding", lambda model, wave: np.array([1.0, len(wave)]))
    monkeypatch.setattr(user_side.volume, "snapshot", lambda repo: None)
    found = user_side.ruler_job.local(1e12, ["dev"])
    assert asked == [str(jchat_root / "jchat" / "heldout" / "dev" / "podcast-00018" / "audio.flac")]
    assert found["clips"] == 2


def test_natural_floor_passes_its_parts_and_the_users_items_and_needs_parts(monkeypatch, capsys):
    job = Job({"run": "r", "split": "train", "floor": True, "counts": {}, "seconds": {"job": 60.0}})
    monkeypatch.setattr(user_side, "TASK", "M7-C8")
    monkeypatch.setattr(user_side, "natural_job", job)
    user_side.natural.info.raw_f(minutes=90, floor=True, names="podcast-00398,youtube-00996")
    options, (run, deadline, split, clips, *_, floor, names, items) = job.asked
    assert options["gpu"] == "L4" and options["timeout"] == 5400 and deadline > time.time()
    assert (split, clips, floor, names) == ("train", [], True, ["podcast-00398", "youtube-00996"])
    assert "うん" in items and "はい" in items and '"usd"' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        user_side.natural.info.raw_f(floor=True)


def test_the_ruler_hears_stretches_of_a_voice_apart_from_the_clip_the_longest_first():
    spans = [(0, 1600), (2000, 4000), (16000, 16800), (17000, 17500), (40000, 100000)]
    assert user_side.apart(spans, (16000, 16800)) == [[0, 4000], [17000, 17500], [40000, 100000]]  # 400 joined
    assert user_side.apart(spans, (0, 1)) == [[2000, 4000], [16000, 17500], [40000, 100000]]
    assert user_side.apart([(0, 192000), (300000, 316000)], (400000, 401000)) == [[0, 192000]]  # 10 s are enough
