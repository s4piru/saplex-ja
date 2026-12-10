import gzip
import io
import json
import tarfile

import numpy as np
import pytest

from saplex.cloud import jchat

R = jchat.RATE
TALK = [(n / 2, n / 2 + 0.3, "あ") for n in range(400)]  # a word every half second
ROOM = np.random.default_rng(0)


def word(seconds=1.0, f0=120, seed=0):
    """A made-up word: a voice whose pitch and vowel move."""
    n = int(seconds * R)
    t = np.arange(n) / R
    f = f0 * (1 + 0.04 * np.sin(2 * np.pi * 2 * t + seed))
    phase = 2 * np.pi * np.cumsum(f) / R
    centre = 800 + 700 * np.sin(2 * np.pi * (3 + seed % 3) * t + seed * 1.7)
    x = sum(np.sin(k * phase) * (np.exp(-(((k * f - centre) / 350) ** 2)) + 0.03 / k) for k in range(1, 30))
    return 0.1 * x / np.abs(x).max() * np.hanning(n) ** 0.3


def speech(words=6, pause=0.5, seed=0):
    parts = [part for i in range(words) for part in (word(1.0, 120, seed + i), np.zeros(int(pause * R)))]
    x = np.concatenate(parts)
    return (x + ROOM.normal(0, 1e-4, len(x))).astype(np.float32)


def shows(split, count=1):
    found = [name for name in map(str, range(10**5)) if jchat.held(name) == split]
    return found[:count]


def test_a_hash_holds_out_one_show_in_a_hundred_for_each_split():
    names = [f"video-{n}" for n in range(20000)]
    kept = [jchat.held(name) for name in names]
    assert all(kept[n] == jchat.held(names[n]) for n in range(50))  # the same answer every time
    for split in jchat.SPLITS:
        assert 0.007 < kept.count(split) / len(names) < 0.013
    assert set(kept) == {None, *jchat.SPLITS}


def test_windows_are_whole_frames_of_5_to_30_seconds_that_start_and_end_in_pauses():
    wave = np.concatenate([speech(seed=n) for n in range(0, 60, 6)])  # 90 s of words, each 1.5 s
    found = jchat.windows(wave)
    assert len(found) >= 3
    for (start, stop), (after, _) in zip(found, [*found[1:], (len(wave), 0)], strict=True):
        assert jchat.SHORT * R <= stop - start <= jchat.LONG * R and (stop - start) % jchat.FRAME == 0
        assert stop <= after
    assert all(np.abs(wave[start : start + 800]).max() < 0.01 for start, _ in found[1:])  # a pause, then the word
    assert sum(stop - start for start, stop in found) > 0.8 * len(wave)


def test_windows_leave_out_what_has_no_pause_and_what_is_too_short():
    assert jchat.windows(np.concatenate([word(2.0), np.zeros(R)]).astype(np.float32)) == []  # 3 s
    assert jchat.windows(np.zeros(0, np.float32)) == []
    run = word(40.0).astype(np.float32)  # 40 s, no pause at all
    assert jchat.windows(run) == []


def test_each_filter_drops_what_it_is_for_and_none_drops_speech():
    wave = speech()
    noisy = wave + ROOM.normal(0, 0.05, len(wave)).astype(np.float32)
    notes = [
        part
        for n in range(3)
        for part in (
            sum(
                a * np.sin(2 * np.pi * (220, 277, 330, 440)[n % 4] * m * np.arange(2 * R) / R)
                for m, a in ((1, 0.1), (1.5, 0.05))
            ),
            np.zeros(R // 2),
        )
    ]
    music = np.concatenate(notes)
    music = (music + ROOM.normal(0, 1e-4, len(music))).astype(np.float32)
    bursts = (ROOM.normal(0, 0.05, len(wave)) * np.convolve(np.abs(wave) > 0.002, np.ones(400) / 400, "same")).astype(
        np.float32
    )
    assert [jchat.dropped(x) for x in (wave, noisy, music, bursts)] == [None, "noise", "music", "voices"]


def test_the_archive_gives_each_dialogue_with_its_audio_in_order(tmp_path):
    cuts = [{"id": name, "custom": {"shard_origin": f"origin-{name}"}} for name in ("a", "b", "c")]
    with gzip.open(tmp_path / "cuts.jsonl.gz", "wt", encoding="utf-8") as out:
        out.writelines(json.dumps(cut) + "\n" for cut in cuts)
    with tarfile.open(tmp_path / "recording.tar", "w") as tar:
        for name, kind, content in (
            ("a", "flac", b"1"),
            ("a", "json", b"{}"),
            ("b", "nodata", b""),
            ("c", "flac", b"3"),
        ):
            member = tarfile.TarInfo(f"./{name}.{kind}")
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))
    found = [
        (cut["id"], blob)
        for cut, blob in jchat.dialogues(tmp_path / "cuts.jsonl.gz", (tmp_path / "recording.tar").open("rb"))
    ]
    assert found == [("a", b"1"), ("c", b"3")] and jchat.show(cuts[0]) == "origin-a"
    with tarfile.open(tmp_path / "wrong.tar", "w") as tar:
        member = tarfile.TarInfo("z.flac")
        member.size = 1
        tar.addfile(member, io.BytesIO(b"1"))
    with pytest.raises(ValueError, match="z where its list has a"):
        list(jchat.dialogues(tmp_path / "cuts.jsonl.gz", (tmp_path / "wrong.tar").open("rb")))


def test_the_listing_names_the_pinned_files_of_every_archive():
    fields = {"cuts": ["shar/cuts.000000.jsonl.gz"], "recording": ["shar/recording.000000.tar"]}
    assert jchat.shards(fields) == [
        (jchat.BASE + "shar/cuts.000000.jsonl.gz", jchat.BASE + "shar/recording.000000.tar")
    ]
    assert jchat.REVISION in jchat.BASE and jchat.listing("podcast") == "transcribed_jchat/podcast_train.json"


class Sink:
    """The audio file of a part, as a list of the samples written."""

    def __init__(self, written, path):
        written[str(path)] = self.samples = []

    def write(self, wave):
        self.samples.append(len(wave))

    def close(self):
        pass


def ramp(wave, short=0):
    """The dialogue `wave` at 24 kHz as the corpus gives it: sample n is n, `short` samples are missing at its end."""
    return np.arange(len(wave) * 3 // 2 - short, dtype=np.float32)


def cut_part(root, found, written, encoded=None):
    def encode(waves):
        (encoded if encoded is not None else []).extend(waves)
        return [np.full((len(wave) // 1920, 8), len(wave) // 1920, np.int16) for wave in waves]

    return jchat.part(root, "podcast-00000", found, encode, lambda path: Sink(written, path), batch=2)


def test_a_held_out_show_goes_to_its_own_folder_and_never_into_the_training_windows(tmp_path):
    dev, sealed, train = shows("dev")[0], shows("sealed")[0], shows(None, 2)
    wave = np.concatenate([speech(seed=n) for n in range(0, 48, 6)])  # 72 s, 2 to 4 windows
    written = {}
    stats = cut_part(
        tmp_path,
        lambda: iter(
            [
                (train[0], "d1", wave, ramp(wave), TALK),
                (dev, "d2", wave, ramp(wave), TALK),
                (train[1], "d3", wave, ramp(wave), TALK),
                (sealed, "d4", wave, ramp(wave), TALK),
            ]
        ),
        written,
    )
    assert set(stats["windows"]) == {"train", "dev", "sealed"} and stats["seconds"]["heard"] == 4 * len(wave) / R
    for folder, expected in (
        (tmp_path / "windows", set(train)),
        (tmp_path / "heldout/dev", {dev}),
        (tmp_path / "heldout/sealed", {sealed}),
    ):
        meta = json.loads((folder / "podcast-00000/meta.json").read_text(encoding="utf-8"))
        assert set(meta["shows"]) == expected and meta["revision"] == jchat.REVISION
        codes = np.load(folder / "podcast-00000/train.npz")
        assert codes["codes"].shape == (codes["ends"][-1], 8) and len(meta["shows"]) == len(codes["ends"])
        assert len(json.loads((folder / "podcast-00000/train.json").read_text(encoding="utf-8"))) == len(codes["ends"])
        assert sum(written[str(folder / "podcast-00000/audio.flac")]) == codes["ends"][-1] * jchat.FRAME


def test_a_stored_window_keeps_its_last_word_although_the_corpus_lets_it_last_through_the_pause(tmp_path):
    wave = np.concatenate([speech(seed=n) for n in range(0, 48, 6)])
    spans = [(start / R, stop / R) for start, stop in jchat.windows(wave)]
    heard = [one for a, b in spans for one in ((a + 0.5, a + 0.6, "あ"), (b - 0.3, b + 29.7, "。"))]
    cut_part(tmp_path, lambda: iter([(shows(None)[0], "d1", wave, ramp(wave), heard)]), {})
    texts = json.loads((tmp_path / "windows/podcast-00000/train.json").read_text(encoding="utf-8"))
    assert len(texts) == len(spans) >= 2 and set(texts) == {"あ。"}
    assert json.loads((tmp_path / "windows/podcast-00000/meta.json").read_text(encoding="utf-8"))["sentences_rule"] == 2


def test_the_codes_are_made_from_the_audio_of_the_corpus_at_24_khz_and_the_kept_audio_is_at_16_khz(tmp_path):
    wave = np.concatenate([speech(seed=n) for n in range(0, 48, 6)])
    spans = jchat.windows(wave)
    full = ramp(wave, len(wave) * 3 // 2 - spans[-1][1] * 3 // 2 + 1)  # one sample short of the last window
    written, encoded = {}, []
    cut_part(tmp_path, lambda: iter([(shows(None)[0], "d1", wave, full, TALK)]), written, encoded)
    meta = json.loads((tmp_path / "windows/podcast-00000/meta.json").read_text(encoding="utf-8"))
    frames = np.diff(np.load(tmp_path / "windows/podcast-00000/train.npz")["ends"], prepend=0)
    assert meta["codes_rule"] == 2 and len(encoded) == len(spans) == len(frames) >= 2
    for (start, stop), length in zip(spans, frames, strict=True):
        got = next(one for one in encoded if one[0] == start * 3 // 2)
        assert len(got) == length * 1920 == (stop - start) * 3 // 2
        expected = np.arange(start * 3 // 2, stop * 3 // 2)
        assert np.array_equal(got, np.where(expected < len(full), expected, 0))  # the missing sample is a zero
    assert written[str(tmp_path / "windows/podcast-00000/audio.flac")] == [length * jchat.FRAME for length in frames]


def test_a_finished_part_is_not_cut_again_and_a_started_one_is_cut_from_its_start(tmp_path):
    wave = np.concatenate([speech(seed=n) for n in range(0, 48, 6)])
    train = shows(None)[0]
    started = tmp_path / "windows/podcast-00000"
    started.mkdir(parents=True)
    (started / "audio.flac").write_bytes(b"half")  # of a start that the provider took away: no `meta.json` yet
    first = cut_part(tmp_path, lambda: iter([(train, "d1", wave, ramp(wave), TALK)]), {})

    def never():
        raise AssertionError("the archive was read again")

    assert cut_part(tmp_path, never, {}) == first and first["windows"]["train"] >= 2


def test_storing_a_show_in_the_wrong_split_fails(tmp_path):
    codes = [np.zeros((4, 8), np.int16)]
    with pytest.raises(ValueError, match="belong to another split"):
        jchat.store(tmp_path, None, codes, shows("dev"), ["d"], [0.0], [""])
    with pytest.raises(ValueError, match="belong to another split"):
        jchat.store(tmp_path, "dev", codes, shows(None), ["d"], [0.0], [""])


def test_the_token_goes_to_hugging_face_only(monkeypatch):
    asked = []
    monkeypatch.setattr(jchat.reazon, "download", lambda url, dest, token: asked.append((url, token)))
    jchat.fetch("https://huggingface.co/datasets/x/resolve/r/a.tar", "a", "secret")
    jchat.fetch("https://cdn.example.org/a.tar", "a", "secret")
    assert asked == [
        ("https://huggingface.co/datasets/x/resolve/r/a.tar", "secret"),
        ("https://cdn.example.org/a.tar", None),
    ]


def test_a_window_has_the_words_of_the_recognizer_that_lie_in_it():
    cut = {
        "supervisions": [
            {"start": 1.0, "duration": 0.5, "speaker": "S0"},
            {"start": 1.0, "duration": 0.5, "text": "あ"},
        ]
    }
    assert jchat.words(cut) == [(1.0, 1.5, "あ")]
    heard = [
        (0.9, 1.0, "え"),  # starts in the LEAD before the first window: its first word
        (1.0, 1.2, "あ"),
        (4.8, 9.0, "。"),  # lasts through the pause, as the corpus gives the time to the next word
        (5.5, 8.7, "ね"),  # in the pause: in no window
        (8.7, 8.75, "ん"),
        (9.0, 9.3, "い"),
        (10.0, 10.2, "う"),
        (14.5, 40.0, "か"),
    ]
    assert jchat.sentences(heard, [(1.0, 5.0), (9.1, 15.0)]) == ["えあ。", "いうか"]
    assert jchat.sentences(TALK, [(0, 2), (300, 400)]) == ["ああああ", ""]


def test_an_archive_of_held_out_shows_only_has_an_empty_training_part(tmp_path):
    wave = np.concatenate([speech(seed=n) for n in range(0, 48, 6)])
    stats = cut_part(tmp_path, lambda: iter([(shows("dev")[0], "d1", wave, ramp(wave), TALK)]), {})
    assert set(stats["windows"]) == {"dev"}
    assert json.loads((tmp_path / "windows/podcast-00000/meta.json").read_text(encoding="utf-8"))["shows"] == []
    assert len(np.load(tmp_path / "windows/podcast-00000/train.npz")["ends"]) == 0
    assert (tmp_path / "heldout/dev/podcast-00000/meta.json").exists()


def test_a_window_without_a_word_of_the_recognizer_is_dropped(tmp_path):
    wave = np.concatenate([speech(seed=n) for n in range(0, 48, 6)])
    stats = cut_part(tmp_path, lambda: iter([(shows(None)[0], "d1", wave, ramp(wave), [])]), {})
    assert set(stats["windows"]) == {"empty"} and stats["chars"] == {"empty": 0}


def test_the_dev_set_spreads_windows_over_the_held_out_parts_with_the_texts_of_the_corpus(tmp_path):
    soundfile = pytest.importorskip("soundfile")
    for name, texts in (("podcast-00018", ["あ", " ", "い", "う"]), ("youtube-00341", ["え", "お"])):
        folder = tmp_path / "heldout/dev" / name
        folder.mkdir(parents=True)
        frames = np.arange(1, len(texts) + 1)  # a window of one, two, ... frames
        np.savez(folder / "train.npz", codes=np.zeros((frames.sum(), 8), np.int16), ends=np.cumsum(frames))
        (folder / "train.json").write_text(json.dumps(texts), encoding="utf-8")
        meta = {"sentences_rule": 2, "cuts": ["d1", "d1", "d2", "d1"][: len(texts)]}
        (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        wave = (np.arange(frames.sum() * jchat.FRAME) / 10**6).astype(np.float32)
        soundfile.write(folder / "audio.flac", wave, R, format="FLAC", subtype="PCM_24")
    index, clips = jchat.dev_set(tmp_path, 3, lambda wave: wave[::2])  # a stand-in for the resampling
    from saplex.eval import sets

    sets.check(index)
    assert (index["name"], index["kind"], index["group"], index["split"]) == ("cer-jchat-dev", "cer", "jchat", "dev")
    assert [item["clips"][0]["text"] for item in index["items"]] == ["あ", "う", "お"] and "relative" in index["note"]
    assert [len(clips[f"clips/jc-00{n}-0.wav"]) for n in range(3)] == [
        jchat.FRAME // 2,
        2 * jchat.FRAME,
        jchat.FRAME,
    ]
    assert [item["dialogue"] for item in index["items"]] == ["podcast-00018/0", "podcast-00018/0", "youtube-00341/0"]
    assert index["sentences_rule"] == 2
    assert jchat.dev_set(tmp_path, 100, lambda wave: wave)[0]["items"][-1]["clips"][0]["text"] == "お"
    whole = jchat.dev_set(tmp_path, 100, lambda wave: wave)[0]["items"]
    assert [item["dialogue"][-7:] for item in whole] == ["00018/0", "00018/1", "00018/0", "00341/0", "00341/0"]
    folder = tmp_path / "heldout/dev/youtube-00999"  # audio of another run: one frame short of its codes
    folder.mkdir()
    np.savez(folder / "train.npz", codes=np.zeros((2, 8), np.int16), ends=np.array([2]))
    (folder / "train.json").write_text(json.dumps(["か"]), encoding="utf-8")
    (folder / "meta.json").write_text(json.dumps({"sentences_rule": 2, "cuts": ["d1"]}), encoding="utf-8")
    soundfile.write(folder / "audio.flac", np.zeros(jchat.FRAME, np.float32), R, format="FLAC", subtype="PCM_24")
    with pytest.raises(ValueError, match="youtube-00999.*not as long"):
        jchat.dev_set(tmp_path, 100, lambda wave: wave)


def test_the_stored_dev_set_gets_the_texts_of_the_second_rule_for_the_windows_it_has(tmp_path):
    folder = tmp_path / "heldout/dev/podcast-00018"
    folder.mkdir(parents=True)
    (folder / "train.json").write_text(json.dumps(["あ", "い", "", "。", "え"]), encoding="utf-8")
    # As `retext` leaves a part: the first window had no text, the third and the fourth have no character now.
    (folder / "train.v1.json").write_text(json.dumps(["", "い、", "う", "え", "え"]), encoding="utf-8")
    meta = {"cuts": ["d1", "d1", "d2", "d2", "d3"]}
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    items = [
        {"id": f"jc-00{k}", "voice": f"jc-00{k}", "clips": [{"file": f"clips/jc-00{k}-0.wav", "text": text}]}
        for k, text in enumerate(["い、", "う", "え", "え"])
    ]
    index = {"name": "cer-jchat-dev", "note": "relative", "items": items}
    with pytest.raises(ValueError, match="podcast-00018.*first rule"):
        jchat.dev_texts(tmp_path, index)
    (folder / "meta.json").write_text(json.dumps(meta | {"sentences_rule": 2}), encoding="utf-8")
    found = jchat.dev_texts(tmp_path, index)
    assert [(item["id"], item["clips"][0]["text"], item["dialogue"]) for item in found["items"]] == [
        ("jc-000", "い", "podcast-00018/0"),
        ("jc-003", "え", "podcast-00018/2"),
    ]
    assert found["items"][0]["clips"][0]["file"] == "clips/jc-000-0.wav" and found["items"][0]["voice"] == "jc-000"
    assert found["unscored"] == ["jc-001", "jc-002"] and found["sentences_rule"] == 2
    assert (found["name"], found["note"]) == ("cer-jchat-dev", "relative") and len(index["items"]) == 4
    for other in (found, index | {"items": items[:3]}, index | {"items": items[::-1]}):  # done before; other windows
        with pytest.raises(ValueError, match="windows with a text under the first rule"):
            jchat.dev_texts(tmp_path, other)


def test_retext_gives_a_stored_part_the_sentences_by_the_start_of_each_word_and_keeps_the_old_ones(tmp_path):
    frames = [100, 125]  # windows of 8 s and 10 s, 2 s apart
    np.savez(tmp_path / "train.npz", codes=np.zeros((sum(frames), 8), np.int16), ends=np.cumsum(frames))
    old = ["あ", "いうえ"]  # by the middle: the last word of the first window lasts through the pause
    (tmp_path / "train.json").write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    meta = {"shows": ["s", "s"], "cuts": ["d1", "d1"], "starts": [1.0, 11.0], "stats": None}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    said = [(2.0, 0.5, "あ"), (8.0, 6.5, "い"), (10.9, 0.5, "う"), (12.0, 0.5, "え")]  # う: 0.1 s before
    cut = {"supervisions": [{"start": a, "duration": d, "text": t} for a, d, t in said] + [{"speaker": "x"}]}

    assert jchat.retext(tmp_path, {"d1": cut}, write=False) == (2, ["あい", "うえ"])
    assert json.loads((tmp_path / "train.json").read_text(encoding="utf-8")) == old  # a dry call writes nothing
    assert not (tmp_path / "train.v1.json").exists()
    with pytest.raises(ValueError, match=f"1 J-CHAT parts have the sentences of the old rule: {tmp_path.name}"):
        jchat.check_sentences([tmp_path])  # what a trainer asks of its parts
    assert jchat.retext(tmp_path, {"d1": cut}) == (2, ["あい", "うえ"])
    jchat.check_sentences([tmp_path])
    assert json.loads((tmp_path / "train.json").read_text(encoding="utf-8")) == ["あい", "うえ"]
    assert json.loads((tmp_path / "train.v1.json").read_text(encoding="utf-8")) == old
    assert json.loads((tmp_path / "meta.json").read_text(encoding="utf-8")) == meta | {"sentences_rule": 2}
    assert jchat.retext(tmp_path, {}) == (0, ["あい", "うえ"])


def test_the_diarizer_turns_of_a_part_are_read_again_from_its_manifest_and_say_who_speaks_when(tmp_path, monkeypatch):
    cut = {
        "id": "c1",
        "supervisions": [
            {"start": 0.0, "duration": 4.0, "speaker": "A"},
            {"start": 0.5, "duration": 0.3, "text": "あ"},  # a word: no turn of the diarizer
            {"start": 4.5, "duration": 2.0, "speaker": "B"},
            {"start": 7.0, "duration": 3.0, "speaker": "A"},
        ],
    }
    assert jchat.speakers(cut) == [(0.0, 4.0, "A"), (4.5, 6.5, "B"), (7.0, 10.0, "A")]
    turns = jchat.speakers(cut)
    assert jchat.alone(turns, 0.5, 3.9) == jchat.alone(turns, 7.5, 9.0) == jchat.alone(turns, 3.5, 4.4) == "A"
    assert jchat.alone(turns, 4.6, 6.0) == "B"
    assert jchat.alone(turns, 3.0, 5.0) is None  # A, then B in the silence behind A's words
    assert jchat.alone(turns, 6.6, 6.9) is None  # nobody: no turn to say who
    part = tmp_path / "podcast-00002"
    part.mkdir()
    (part / "meta.json").write_text(json.dumps({"cuts": ["c1", "c1"]}), encoding="utf-8")
    lines = [json.dumps(one) for one in ({"id": "c0", "supervisions": []}, cut)]
    archives = [("cuts-0", "audio-0"), ("cuts-1", "audio-1"), ("cuts-2", "audio-2")]
    asked = []

    def fetch(url, dest, token):
        asked.append(url)
        if url.endswith("podcast_train.json"):
            dest.write_text(json.dumps({"cuts": [a for a, _ in archives], "recording": [b for _, b in archives]}))
        else:
            with gzip.open(dest, "wt", encoding="utf-8") as out:
                out.write("\n".join(lines) + "\n")

    monkeypatch.setattr(jchat, "fetch", fetch)
    listings = {}
    assert jchat.spoken(cut) == [0.0, 0.5, 4.5, 7.0]  # words and turns of anyone
    assert jchat.manifest(part, "token", tmp_path, listings) == {"c1": (turns, [0.0, 0.5, 4.5, 7.0])}
    assert asked == [jchat.BASE + jchat.listing("podcast"), jchat.BASE + "cuts-2"]
    jchat.manifest(part, "token", tmp_path, listings)  # the listing of a subset is read once
    assert asked[2:] == [jchat.BASE + "cuts-2"]
    assert jchat.manifest(part, "token", tmp_path, listings, jchat.words) == {"c1": [(0.5, 0.8, "あ")]}  # or the words
