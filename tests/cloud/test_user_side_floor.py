"""`floor`: dialogues of one voice each out of J-CHAT, with the voice's own acknowledgements."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_tts_bakeoff import Job

user_side = pytest.importorskip("user_side")  # needs the extra `cloud`

RATE = 24000
# A dialogue c1 in two windows. A says a sentence with a pause behind えっと; B answers そうですね; A acknowledges with
# うん between quiet; B says それで; A says a second sentence; B says はい. In the second window A says a third one,
# which the recognizer does not hear, and a fourth; B says へえ. A dialogue c2 is one that a held-out part has too.
FIRST = [("今日", 0.0, 0.4), ("は", 0.4, 0.6), ("えっと", 0.6, 0.9), ("雨", 1.9, 2.2), ("です", 2.2, 2.5)]
FIRST += [("そう", 3.0, 3.3), ("です", 3.3, 3.6), ("ね", 3.6, 3.8), ("うん", 4.2, 4.4), ("それ", 4.9, 5.2)]
FIRST += [("で", 5.2, 5.4), ("次", 6.0, 6.4), ("も", 6.4, 6.6), ("雨", 6.6, 7.0), ("です", 7.0, 7.4), ("よ", 7.4, 7.6)]
FIRST += [("はい", 8.2, 8.5)]
SECOND = [("明日", 0.0, 0.5), ("も", 0.5, 0.7), ("晴れ", 0.7, 1.2), ("です", 1.2, 1.5), ("ね", 1.5, 1.7)]
SECOND += [("週末", 2.5, 3.0), ("も", 3.0, 3.2), ("晴れ", 3.2, 3.7), ("です", 3.7, 4.0), ("よ", 4.0, 4.2)]
SECOND += [("へえ", 4.5, 4.8)]
TEXTS = [
    "今日はえっと、雨です。そうですね。うん。それで。次も雨ですよ。はい。",
    "明日も晴れですね。週末も晴れですよ。へえ。",
]
TEXTS += ["雨。"]
AT = 12.0  # s of c1 at which the second window begins: 2 s behind the first (10 s), no window between them
DIARIZED = {
    "c1": [(0.0, 2.6, "A"), (2.9, 3.9, "B"), (4.1, 4.5, "A"), (4.8, 5.5, "B"), (5.9, 7.7, "A"), (8.1, 8.6, "B")]
    + [(AT - 0.1, AT + 4.3, "A"), (AT + 4.4, AT + 4.9, "B")],
    "c2": [(0.0, 5.0, "A")],
}
DIARIZED["c3"] = DIARIZED["c1"]  # a dialogue of a dev part
SPOKEN = [start for _, start, _ in FIRST] + [AT + start for _, start, _ in SECOND] + [AT + 6.0]  # words and turns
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
        meta = {"shows": ["s1"] * 3, "cuts": [cuts, cuts, "c2"], "starts": [0.0, AT, 0.0]}
        (tmp_path / "jchat" / folder).mkdir(parents=True)
        (tmp_path / "jchat" / folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        split = "train" if folder.startswith("windows") else "dev"
        (tmp_path / "words" / split).mkdir(parents=True)
        words = {"aligner": "Qwen/Qwen3-ForcedAligner-0.6B", "windows": windows}
        (tmp_path / "words" / split / f"{Path(folder).name}.json").write_text(json.dumps(words), encoding="utf-8")
    monkeypatch.setattr(user_side, "WORDS", str(tmp_path / "words"))
    part = tmp_path / "jchat" / "windows" / "podcast-00002"
    monkeypatch.setattr(jchat, "ROOT", str(tmp_path / "jchat"))
    monkeypatch.setattr(jchat, "parts", lambda root, names=None: [part] if names in (None, ["podcast-00002"]) else [])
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
        (voice, "podcast-00002", "週末も晴れですよ。"),
    ]
    assert made[0]["file"] == "clips/000000.wav" and "pause" not in made[0]  # the recognizer's one word: no pause
    assert [row["end"] for row in made] == ["floor", "floor", "floor"]  # B speaks next each time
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


def test_floor_drops_a_voice_left_under_two_heard_turns_and_its_acknowledgement(jchat_root, monkeypatch):
    recognize = user_side.tts_bakeoff.recognize

    def deaf(out, deadline, asr, model, asked, batch, read):  # A's second and fourth sentences are not heard either
        rows = recognize(out, deadline, asr, model, asked, batch, read)
        lost = ("週末", "次も")
        return [
            row | {"heard": ""} if one["text"].startswith(lost) else row for one, row in zip(asked, rows, strict=True)
        ]

    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", deaf)
    result = user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], ["うん"])
    assert json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8")) == []
    assert json.loads((jchat_root / "user-side" / "new" / "backchannels.json").read_text(encoding="utf-8")) == {}
    counts = result["counts"]
    assert (counts["turns taken"], counts["turns not heard"], counts["turns of voices under 2 heard"]) == (4, 3, 1)
    assert counts["turns per show"] == [0]  # nothing counted against the show


def test_floor_hears_batches_until_the_show_is_full_and_never_past_it(jchat_root, monkeypatch):
    monkeypatch.setattr(user_side.rules, "SHOW_TURNS", 3)
    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", heard_all)
    result = user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], ["うん"])
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    assert [row["text"] for row in made] == ["今日はえっと、雨です。", "次も雨ですよ。", "明日も晴れですね。"]
    assert (result["counts"]["turns taken"], result["counts"]["turns per show"]) == (3, [3])


@pytest.mark.parametrize("before", ["mid-sentence", "a window away"])
def test_floor_begins_no_turn_at_a_window_whose_text_before_may_go_on_into_it(jchat_root, monkeypatch, before):
    from saplex.cloud import jchat

    if before == "mid-sentence":  # the first window ends without a mark: 明日 may end B's sentence
        monkeypatch.setattr(jchat, "talks", lambda one: ([TEXTS[0][:-1] + "、", *TEXTS[1:]], ["x/0", "x/0", "x/1"]))
    else:  # 10 s between the two windows: a window that a filter dropped may lie between them
        later = [(a + 8.0, b + 8.0, voice) if a >= AT - 0.1 else (a, b, voice) for a, b, voice in DIARIZED["c1"]]
        monkeypatch.setattr(jchat, "manifest", lambda one, token, folder, listings: MANIFEST | {"c1": (later, [])})
        meta = jchat_root / "jchat" / "windows" / "podcast-00002" / "meta.json"
        meta.write_text(json.dumps(json.loads(meta.read_text("utf-8")) | {"starts": [0.0, AT + 8.0, 0.0]}), "utf-8")
    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", heard_all)
    user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], ["うん"])
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    assert [row["text"] for row in made] == ["今日はえっと、雨です。", "次も雨ですよ。", "週末も晴れですよ。"]


def test_floor_keeps_a_voice_with_two_heard_turns(jchat_root, monkeypatch):
    recognize = user_side.tts_bakeoff.recognize

    def deaf(out, deadline, asr, model, asked, batch, read):  # A's fourth sentence is not heard either
        rows = recognize(out, deadline, asr, model, asked, batch, read)
        return [
            row | {"heard": ""} if one["text"].startswith("週末") else row for one, row in zip(asked, rows, strict=True)
        ]

    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", deaf)
    result = user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], ["うん"])
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    assert [row["text"] for row in made] == ["今日はえっと、雨です。", "次も雨ですよ。"]
    assert result["counts"]["turns per show"] == [2]


def test_floor_hears_a_show_with_room_for_two_turns(jchat_root, monkeypatch):
    monkeypatch.setattr(user_side.rules, "SHOW_TURNS", 2)
    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", heard_all)
    result = user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], ["うん"])
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    assert [row["text"] for row in made] == ["今日はえっと、雨です。", "次も雨ですよ。"]
    assert result["counts"]["turns per show"] == [2]


def test_floor_draws_a_dialogue_of_a_voice_with_two_long_diarizer_turns_and_two_turns(jchat_root, monkeypatch):
    from saplex.cloud import jchat

    words = jchat_root / "words" / "train" / "podcast-00002.json"
    words.write_text(json.dumps({"aligner": "x", "windows": [[list(one) for one in FIRST], [], []]}), "utf-8")
    two = MANIFEST | {"c1": ([turn for turn in DIARIZED["c1"] if turn[0] != AT - 0.1], SPOKEN)}  # A's long ones: 2
    monkeypatch.setattr(jchat, "manifest", lambda one, token, folder, listings: two)
    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", heard_all)
    result = user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], ["うん"])
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    assert [row["text"] for row in made] == ["今日はえっと、雨です。", "次も雨ですよ。"]
    assert (result["counts"]["cuts eligible"], result["counts"]["turns drawn"]) == (1, 2)


def test_floor_takes_each_voice_of_a_dialogue_with_its_own_turns_and_counts_cuts_apart_from_dialogues(
    jchat_root, monkeypatch
):
    import numpy as np

    from saplex.cloud import jchat

    said = [("今日", 0.0, 0.4), ("は", 0.4, 0.6), ("雨", 0.6, 1.0), ("です", 1.0, 1.6), ("そう", 2.0, 2.4)]
    said += [("です", 2.4, 2.8), ("ね", 2.8, 3.0), ("明日", 3.0, 3.4), ("も", 3.4, 3.6), ("雨", 3.6, 4.0)]
    said += [("です", 4.0, 4.4), ("うん", 4.8, 5.0), ("週末", 5.5, 6.0), ("も", 6.0, 6.2), ("晴れ", 6.2, 6.7)]
    said += [("です", 6.7, 7.1), ("よ", 7.1, 7.3), ("次", 7.8, 8.2), ("も", 8.2, 8.4), ("雨", 8.4, 8.8)]
    said += [("です", 8.8, 9.2), ("よ", 9.2, 9.4), ("はい", 9.7, 9.9)]
    text = "今日は雨です。そうですね、明日も雨です。うん。週末も晴れですよ。次も雨ですよ。はい。"
    turns = [(0.0, 1.7, "A"), (1.9, 4.5, "B"), (4.7, 5.1, "A"), (5.4, 7.4, "B"), (7.7, 9.5, "A"), (9.6, 10.0, "B")]
    words = jchat_root / "words" / "train" / "podcast-00002.json"
    words.write_text(json.dumps({"aligner": "x", "windows": [[list(one) for one in said], [], []]}), "utf-8")
    manifest = MANIFEST | {"c1": (turns, [start for _, start, _ in said])}
    monkeypatch.setattr(jchat, "manifest", lambda one, token, folder, listings: manifest)
    monkeypatch.setattr(jchat, "talks", lambda one: ([text, "", "雨。"], ["x/0", "x/0", "x/1"]))
    audio = np.concatenate([wave(said, 10.0), wave([], 10.0)])
    monkeypatch.setattr(user_side.augment, "ffmpeg", lambda arguments, given: audio.tobytes())
    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", heard_all)
    result = user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], ["うん"])
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    a, b = (user_side.rules.talker("c1", one) for one in "AB")  # A owns the うん: first
    assert [(row["voice"], row["text"]) for row in made] == [
        (a, "今日は雨です。"),
        (a, "次も雨ですよ。"),
        (b, "そうですね、明日も雨です。"),
        (b, "週末も晴れですよ。"),
    ]
    counts = result["counts"]
    assert (counts["cuts eligible"], counts["cuts drawn"]) == (1, 1)  # one dialogue of the corpus
    assert (counts["dialogues drawn"], counts["dialogues taken"], counts["turns per show"]) == (2, 2, [4])


def test_floor_begins_no_part_that_cannot_end_before_the_deadline_and_writes_its_results(jchat_root):
    result = user_side.floor_job.local("new", time.time() + 100, "train", ["podcast-00002"], ["うん"])
    assert result["counts"]["parts left for the time"] == 1 and result["counts"]["turns per show"] == []
    assert json.loads((jchat_root / "runs" / "M7-C8" / "new" / "ruler.json").read_text(encoding="utf-8")) == []
    assert (jchat_root / "runs" / "M7-C8" / "new" / "result.json").exists()


def test_floor_keeps_no_turn_with_another_voices_diarizer_turn_inside(jchat_root, monkeypatch):
    from saplex.cloud import jchat

    crossed = MANIFEST | {"c1": ([*DIARIZED["c1"], (1.2, 1.6, "B")], SPOKEN)}  # B in A's pause behind えっと
    monkeypatch.setattr(jchat, "manifest", lambda one, token, folder, listings: crossed)
    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", heard_all)
    result = user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], ["うん"])
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    assert [row["text"] for row in made] == ["次も雨ですよ。", "明日も晴れですね。", "週末も晴れですよ。"]
    assert result["counts"]["turns not one speaker"] == 1


def test_floor_passes_over_a_dialogue_id_that_two_parts_of_the_split_have(jchat_root, monkeypatch):
    from saplex.cloud import jchat

    names = ["podcast-00002", "youtube-00002"]
    parts = [jchat_root / "jchat" / "windows" / name for name in names]
    parts[1].mkdir()
    (parts[1] / "meta.json").write_text((parts[0] / "meta.json").read_text(encoding="utf-8"), encoding="utf-8")
    words = jchat_root / "words" / "train"
    (words / "youtube-00002.json").write_text((words / "podcast-00002.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(jchat, "parts", lambda root, names=None: parts if names is None else [parts[0]])
    result = user_side.floor_job.local("new", 1e12, "train", names[:1], ["うん"])  # the other part: another run
    assert json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8")) == []
    assert json.loads((jchat_root / "user-side" / "new" / "backchannels.json").read_text(encoding="utf-8")) == {}
    assert (result["counts"]["cuts in two parts"], result["counts"]["cuts eligible"]) == (2, 0)  # c1 and c2


def test_floor_dev_keeps_every_acknowledgement_of_the_dev_parts_once(jchat_root):
    user_side.floor_job.local("dev", 1e12, "dev", ["podcast-00018"], ["うん", "そうですね"])
    folder = jchat_root / "backchannels" / "e5-jchat-dev"  # not below sets/, where every folder has an index.json
    found = json.loads((folder / "backchannels.json").read_text(encoding="utf-8"))
    assert sorted(found.values()) == [[["うん", "clips/bc/000001.wav"]], [["そうですね", "clips/bc/000000.wav"]]]
    assert not (folder / "clips.json").exists() and not (jchat_root / "sets").exists()
    with pytest.raises(FileExistsError):
        user_side.floor_job.local("dev", 1e12, "dev", ["podcast-00018"], ["うん"])


def test_the_ruler_of_a_dev_run_reads_the_audio_of_the_dev_part(jchat_root, monkeypatch):
    import numpy as np

    user_side.floor_job.local("dev", 1e12, "dev", ["podcast-00018"], ["うん", "そうですね"])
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


def test_the_ruler_counts_a_stretch_too_short_to_hear_and_hears_the_rest(jchat_root, monkeypatch):
    import numpy as np

    good = {"part": "windows/podcast-00002", "clip": [[[0, 3200]], [[4000, 8000]], [[9000, 12000]]]}
    short = good | {"clip": [[[16000, 16000]], [[4000, 8000]], [[9000, 12000]]]}  # a word of no length
    (jchat_root / "runs" / "M7-C8" / "new" / "ruler.json").write_text(json.dumps([good, short]), encoding="utf-8")
    monkeypatch.setattr(user_side.augment, "ffmpeg", lambda arguments, given: np.ones(48000, np.float32).tobytes())
    monkeypatch.setattr(user_side.tts, "load", lambda path: None)
    monkeypatch.setattr(user_side.tts, "embedding", lambda model, wave: np.array([1.0, len(wave)]))
    monkeypatch.setattr(user_side.volume, "snapshot", lambda repo: None)
    found = user_side.ruler_job.local(1e12, ["new"])
    assert (found["clips"], found["clips too short"]) == (1, 1)


def test_the_pilot_cuts_on_the_cpu_and_keeps_no_wave(jchat_root):
    (cut,) = user_side.floor_cut_job.starmap([("train", "podcast-00002", ["うん"], False)])
    assert cut["dialogues"] == cut["nods"] == [] and cut["counts"]["turns drawn"] == 4
    assert (cut["counts"]["turns, floor"], cut["counts"]["turns, quiet"]) == (3, 1)  # B's are under 1.5 s


def test_floor_passes_the_stored_parts_and_the_users_items_or_cuts_alone(monkeypatch, capsys):
    job = Job({"run": "r", "split": "train", "counts": {}, "seconds": {"job": 60.0}})
    stored = [SimpleNamespace(path=f"jchat/words/train/{name}.json") for name in ("podcast-00398", "youtube-00996")]
    monkeypatch.setattr(user_side, "data", SimpleNamespace(listdir=lambda path: stored))
    monkeypatch.setattr(user_side, "TASK", "M7-C8")
    monkeypatch.setattr(user_side, "floor_job", job)
    user_side.floor.info.raw_f(minutes=90)
    options, (run, deadline, split, names, items, taken) = job.asked
    assert options["gpu"] == "L4" and options["timeout"] == 5400 and deadline > time.time() and taken is None
    assert (split, names) == ("train", ["podcast-00398", "youtube-00996"])
    assert "うん" in items and "はい" in items and '"usd"' in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no stored words for podcast-00002"):
        user_side.floor.info.raw_f(names="podcast-00002")
    asked = []
    counted = [{"counts": {"windows": 3, "turns drawn": 7}}]
    cutter = SimpleNamespace(starmap=lambda calls: asked.extend(calls) or counted * len(calls))
    monkeypatch.setattr(user_side, "floor_cut_job", cutter)
    user_side.floor.info.raw_f(names="youtube-00996", cut_only=True)
    assert asked == [("train", "youtube-00996", items, False, None)]
    assert json.loads(capsys.readouterr().out) == {"parts": 1, "turns drawn": 7, "windows": 3} | {
        "turns drawn per part": [7]
    }
    clips = {
        "user-side/p1/clips.json": [{"voice": "v", "text": "a"}, {"voice": "v", "text": "c"}],
        "user-side/p2/clips.json": [{"voice": "v", "text": "b"}],
    }
    read = lambda path: [json.dumps(clips[path]).encode()]  # noqa: E731
    monkeypatch.setattr(user_side, "data", SimpleNamespace(listdir=lambda path: stored, read_file=read))
    asked.clear()
    user_side.floor.info.raw_f(names="youtube-00996", cut_only=True, paused="p1,p2")
    assert asked == [("train", "youtube-00996", items, False, {"v": ["a", "c", "b"]})]  # every clip's text, left out
    user_side.floor.info.raw_f(names="youtube-00996", paused="p1,p2")
    assert job.asked[-1][5] == {"v": ["a", "c", "b"]}  # the run on the GPU leaves them out too
    clips |= {"user-side/p1/clips.json": [{"voice": "v", "text": "え、あ。"}, {"voice": "w", "text": "。"}]}
    clips["user-side/p1/clips.json"].append({"voice": "v", "text": "い_う"})  # `_`, which an aligner drops
    clips |= {"user-side/p2/clips.json": []}
    asked.clear()
    user_side.floor.info.raw_f(names="youtube-00996", cut_only=True, paused="p1,p2")
    assert asked[0][4] == {"v": ["えあ", "いう"]}  # punctuation, spaces and `_` aside; an empty text takes nothing
    asked.clear()
    user_side.floor.info.raw_f(names="youtube-00996", cut_only=True, paused="p2")
    assert asked[0][4] == {}  # named runs with no clip: still only turns with a pause


def test_floor_hears_a_part_once_and_not_the_parts_of_an_earlier_run(monkeypatch):
    job = Job({"run": "r", "split": "train", "counts": {}, "seconds": {"job": 60.0}})
    stored = [SimpleNamespace(path=f"jchat/words/train/{name}.json") for name in ("podcast-00398", "youtube-00996")]
    asked = []

    def read_file(path):
        asked.append(path)
        return [json.dumps([{"part": "podcast-00398"}, {"part": "podcast-00398"}]).encode()]

    monkeypatch.setattr(user_side, "data", SimpleNamespace(listdir=lambda path: stored, read_file=read_file))
    monkeypatch.setattr(user_side, "TASK", "M7-C8")
    monkeypatch.setattr(user_side, "floor_job", job)
    with pytest.raises(SystemExit, match="named twice"):
        user_side.floor.info.raw_f(names="youtube-00996,youtube-00996")
    user_side.floor.info.raw_f(after="old")
    assert asked == ["user-side/old/clips.json"] and job.asked[1][3] == ["youtube-00996"]


def test_the_ruler_hears_stretches_of_a_voice_apart_from_the_clip_the_longest_first():
    spans = [(0, 1600), (2000, 4000), (16000, 16800), (17000, 17500), (40000, 100000)]
    assert user_side.apart(spans, (16000, 16800)) == [[0, 4000], [17000, 17500], [40000, 100000]]  # 400 joined
    assert user_side.apart(spans, (0, 1)) == [[2000, 4000], [16000, 17500], [40000, 100000]]
    assert user_side.apart([(0, 192000), (300000, 316000)], (400000, 401000)) == [[0, 192000]]  # 10 s are enough


PAUSED = [["今日", 0.0, 0.4], ["は", 0.4, 0.6], ["えっと", 0.6, 0.9], ["雨", 1.9, 2.2], ["です", 2.2, 2.5]]


def hearing(words):
    """`tts_bakeoff.recognize` that hears every clip as its text, A's first sentence as the words `words` (its
    clip begins with the window)."""

    def recognize(out, deadline, asr, model, asked, batch, read):
        rows = heard_all(out, deadline, asr, model, asked, batch, read)
        return [
            row | {"words": words} if "えっと" in one["text"] else row for one, row in zip(asked, rows, strict=True)
        ]

    return recognize


@pytest.mark.parametrize("taken", [[], ["雨です"], ["今日はえっと雨です"], ["今日はえっと雨ですそれで"]])
def test_floor_paused_takes_the_turns_with_a_pause_of_their_own_that_no_earlier_run_took(
    jchat_root, monkeypatch, taken
):
    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", hearing(PAUSED))
    voice, other = user_side.rules.talker("c1", "A"), user_side.rules.talker("c1", "B")
    given = {voice: taken, other: ["今日はえっと雨です"]}  # another voice's text takes nothing of A's
    result = user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], ["うん"], given)
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    counts = result["counts"]
    if taken:  # in the turn's text or holding it, punctuation aside: natural's `joined` text too
        before = 2 if taken == ["雨です"] else 1  # "雨です" is in a second turn of the voice too
        assert made == [] and counts["turns taken before"] == before
        assert counts["turns without a pause"] == 4 - before
    else:
        assert [(row["voice"], row["text"], row["pause"]) for row in made] == [
            (voice, "今日はえっと、雨です。", [0.9, 1.9])
        ]
        assert "turns taken before" not in counts and "turns heard without a pause" not in counts
        assert counts["turns without a pause"] == 3 and counts["turns per show"] == [1]  # one voice, one turn


@pytest.mark.parametrize(
    "words",
    [
        [["今日は", 0.0, 0.6], ["えっと", 0.6, 0.9], ["雨です", 1.9, 2.5]],
        [
            ["今日", 0.0, 0.4],
            ["は", 0.4, 0.6],
            ["あの", 0.6, 0.9],
            ["雨", 1.9, 2.2],
            ["です", 2.2, 2.5],
        ],  # not its text's
        [["今日", 0.0, 0.4], ["えっと", 0.6, 0.9], ["雨", 1.9, 2.2], ["です", 5.2, 5.5]],  # a gap over 2.5 s
        [["えっと", 0.9, 0.9], ["雨", 1.9, 2.2], ["です", 2.2, 2.5]],  # a word of no length: the pause at an edge
    ],
)
def test_floor_paused_keeps_a_turn_only_with_a_pause_that_the_recognizer_hears_as_natural_would(
    jchat_root, monkeypatch, words
):
    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", hearing(words))
    result = user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], ["うん"], {})
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    kept = words[1][0] == "えっと" and words[0][0] == "今日は"  # behind a filler, inside, no gap over 2.5 s
    assert (len(made), result["counts"].get("turns heard without a pause", 0)) == ((1, 0) if kept else (0, 1))
    assert result["counts"]["turns per show"] == [len(made)]  # the show counts the turns kept
    bank = json.loads((jchat_root / "user-side" / "new" / "backchannels.json").read_text(encoding="utf-8"))
    assert kept or bank == {}  # a voice with no turn kept leaves no acknowledgement


def test_unused_pause_wants_a_pause_behind_a_filler_or_a_particle_and_a_text_no_earlier_run_took():

    said = [("雨", 0.0, 0.4), ("です", 0.4, 0.8), ("晴れ", 1.8, 2.2), ("です", 2.2, 2.6)]
    loud = user_side.rules.loudness(wave(said, 3.0), RATE)
    assert user_side.unused_pause(said, loud, "雨です。晴れです。", 0, 3, []) == "turns without a pause"  # behind 。
    said[0:2] = [("えっと", 0.0, 0.8)]
    assert user_side.unused_pause(said, loud, "えっと、晴れです。", 0, 2, []) is None
    assert user_side.unused_pause(said, loud, "えっと、晴れです。", 0, 2, ["えっと晴れです"]) == "turns taken before"
    assert user_side.unused_pause(said, loud, "えっと、晴れです。", 0, 2, ["晴れですよね"]) is None
    assert user_side.unused_pause(said, loud, "えっと_晴れです。", 0, 2, ["えっと晴れです"]) == "turns taken before"
    said = [("今日", 0.0, 0.4), ("は", 0.4, 0.6), ("雨", 1.6, 2.0), ("です", 2.0, 2.4)]
    loud = user_side.rules.loudness(wave(said, 3.0), RATE)
    assert user_side.unused_pause(said, loud, "今日は、雨です。", 0, 3, []) is None  # behind a particle
    said = [("雨", 0.0, 0.4), ("です", 0.4, 0.8), ("けど", 0.8, 1.1), ("晴れ", 2.1, 2.5)]
    loud = user_side.rules.loudness(wave(said, 3.0), RATE)
    assert user_side.unused_pause(said, loud, "雨ですけど、晴れ。", 0, 3, []) is None  # before the turn's last word
    said = [("雨", 0.0, 0.4), ("だ", 0.4, 0.6), ("けど", 0.6, 0.9), ("晴れ", 1.9, 2.2), ("です", 2.2, 2.5)]
    loud = user_side.rules.loudness(wave(said, 3.0), RATE)
    assert user_side.unused_pause(said, loud, "雨だけど。晴れです。", 0, 4, []) == "turns without a pause"  # behind 。
    for gap in (0.4, 3.0):  # shorter or longer than PAUSE_S
        said = [("今日", 0.0, 0.4), ("は", 0.4, 0.6), ("雨", 0.6 + gap, 1.0 + gap), ("です", 1.0 + gap, 1.4 + gap)]
        loud = user_side.rules.loudness(wave(said, 5.0), RATE)
        assert user_side.unused_pause(said, loud, "今日は、雨です。", 0, 3, []) == "turns without a pause"
    said = [("えっと", 0.0, 0.3), ("雨", 1.3, 1.6), ("です", 1.6, 1.9), ("えっと", 2.0, 2.3), ("晴れ", 2.3, 2.6)]
    said += [("です", 2.6, 2.9)]  # the turn is the second sentence; the pause behind the first えっと is outside it
    loud = user_side.rules.loudness(wave(said, 3.5), RATE)
    assert user_side.unused_pause(said, loud, "えっと、雨です。えっと晴れです。", 3, 5, []) == "turns without a pause"


def one_window(root, monkeypatch, said, text, turns):
    """The first window of the part as the words `said` with the text `text` and the diarizer turns `turns` of c1,
    sounding where its words are; its second window empty."""
    import numpy as np

    from saplex.cloud import jchat

    words = root / "words" / "train" / "podcast-00002.json"
    words.write_text(json.dumps({"aligner": "x", "windows": [[list(one) for one in said], [], []]}), "utf-8")
    manifest = MANIFEST | {"c1": (turns, [start for _, start, _ in said])}
    monkeypatch.setattr(jchat, "manifest", lambda one, token, folder, listings: manifest)
    monkeypatch.setattr(jchat, "talks", lambda one: ([text, "", "雨。"], ["x/0", "x/0", "x/1"]))
    audio = np.concatenate([wave(said, 10.0), wave([], 10.0)])
    monkeypatch.setattr(user_side.augment, "ffmpeg", lambda arguments, given: audio.tobytes())


def test_floor_paused_banks_no_acknowledgement_that_opens_a_turn_it_leaves_out(jchat_root, monkeypatch):
    said = [tuple(one) for one in PAUSED] + [("そう", 3.0, 3.3), ("です", 3.3, 3.6), ("ね", 3.6, 3.8)]
    said += [("うん", 4.2, 4.4), ("次", 4.8, 5.2), ("も", 5.2, 5.4), ("雨", 5.4, 5.8), ("です", 5.8, 6.2)]
    said += [("よ", 6.2, 6.4), ("はい", 7.0, 7.3)]  # A's うん opens a turn of A without a pause
    turns = [(0.0, 2.6, "A"), (2.9, 3.9, "B"), (4.1, 6.5, "A"), (6.9, 7.4, "B")]
    one_window(jchat_root, monkeypatch, said, "今日はえっと、雨です。そうですね。うん、次も雨ですよ。はい。", turns)
    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", hearing(PAUSED))
    result = user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], ["うん"], {})
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    assert [row["text"] for row in made] == ["今日はえっと、雨です。"]  # A is kept
    counts = result["counts"]
    assert (counts["turns without a pause"], counts["acknowledgements inside a turn"]) == (1, 1)
    assert json.loads((jchat_root / "user-side" / "new" / "backchannels.json").read_text(encoding="utf-8")) == {}


def test_floor_paused_draws_a_voice_of_one_long_diarizer_turn(jchat_root, monkeypatch):
    said = [tuple(one) for one in PAUSED] + [("はい", 3.0, 3.3)]
    one_window(jchat_root, monkeypatch, said, "今日はえっと、雨です。はい。", [(0.0, 2.7, "A"), (2.9, 3.4, "B")])
    (cut,) = user_side.floor_cut_job.starmap([("train", "podcast-00002", ["うん"], False)])
    assert cut["counts"]["cuts eligible"] == 0  # two long diarizer turns of a voice without `--paused`
    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", hearing(PAUSED))
    result = user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], ["うん"], {})
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    assert [row["text"] for row in made] == ["今日はえっと、雨です。"] and result["counts"]["cuts eligible"] == 1


def test_floor_paused_draws_two_paused_turns_of_a_voice_into_one_dialogue(jchat_root, monkeypatch):
    said = [one for one in FIRST if one[1] < 5.9] + [("次", 5.9, 6.1), ("は", 6.1, 6.2), ("えっと", 6.2, 6.5)]
    said += [("雨", 7.3, 7.4), ("です", 7.4, 7.5), ("よ", 7.5, 7.6), ("はい", 8.2, 8.5)]  # 0.8 s behind えっと
    text = "今日はえっと、雨です。そうですね。うん。それで。次はえっと、雨ですよ。はい。"
    one_window(jchat_root, monkeypatch, said, text, DIARIZED["c1"][:6])
    (cut,) = user_side.floor_cut_job.starmap([("train", "podcast-00002", ["うん"], False, {})])
    assert (cut["counts"]["turns drawn"], cut["counts"]["dialogues drawn"]) == (2, 1)


def test_floor_paused_hears_a_show_with_room_for_one_turn(jchat_root, monkeypatch):
    monkeypatch.setattr(user_side.rules, "SHOW_TURNS", 1)
    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", hearing(PAUSED))
    result = user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], ["うん"], {})
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    assert [row["text"] for row in made] == ["今日はえっと、雨です。"] and result["counts"]["turns per show"] == [1]


def test_floor_paused_takes_a_recognized_pause_behind_a_particle(jchat_root, monkeypatch):
    words = [["今日", 0.0, 0.4], ["は", 0.4, 0.9], ["えっと雨", 1.9, 2.2], ["です", 2.2, 2.5]]  # behind は alone
    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", hearing(words))
    user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], ["うん"], {})
    made = json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8"))
    assert [(row["place"], row["pause"]) for row in made] == [("particle", [0.9, 1.9])]


def test_floor_paused_judges_the_edge_on_the_longest_recognized_pause(jchat_root, monkeypatch):
    import numpy as np

    sounding = [("今日", 0.0, 0.4), ("は", 0.4, 0.6), ("x", 1.3, 1.6), *(one for one in FIRST if one[1] >= 3.0)]
    audio = np.concatenate([wave(sounding, 10.0), wave(SECOND, 5.0), wave([], 5.0)])
    monkeypatch.setattr(user_side.augment, "ffmpeg", lambda arguments, given: audio.tobytes())
    words = [["今日は", 0.0, 0.6], ["えっと", 1.3, 1.6], ["雨です", 2.6, 2.6]]  # 0.7 s inside, 1.0 s at the end
    monkeypatch.setattr(user_side.tts_bakeoff, "recognize", hearing(words))
    result = user_side.floor_job.local("new", 1e12, "train", ["podcast-00002"], ["うん"], {})
    assert json.loads((jchat_root / "user-side" / "new" / "clips.json").read_text(encoding="utf-8")) == []
    assert result["counts"]["turns heard without a pause"] == 1  # as `natural`: its longest pause is not inside
