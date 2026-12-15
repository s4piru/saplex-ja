"""The jobs of scripts/fdb_ja.py that hold logic of their own, on fakes: a designed voice made once and checked by
ear, a run of a frame system over a part of a set, the driver of the runs and the scoring jobs."""

import inspect
import json
import types

import numpy as np
import pytest

from saplex.eval.fdb import CONFIG, adapters, score, texts
from saplex.serve.engines.base import StepOut


@pytest.fixture
def script(tmp_path, monkeypatch):
    pytest.importorskip("modal")  # the extra `cloud`, which make setup does not install
    import fdb_ja

    commits = []
    monkeypatch.setattr(fdb_ja, "FDB", str(tmp_path))
    monkeypatch.setattr(fdb_ja, "store", types.SimpleNamespace(commit=lambda: commits.append(1)))
    fdb_ja.commits = commits
    return fdb_ja


def test_a_voice_is_designed_from_its_description_again_while_misread_and_then_kept(script, tmp_path):
    voice, designed = CONFIG["smoke_voices"][1], []

    def design(description, seed):
        designed.append((description, seed))
        return np.full(adapters.RATE, 0.25 * len(designed), np.float32)

    heard = iter(["まったく別の言葉です", texts.REFERENCE])
    clip, note = script.voice_of(voice, 21, design, lambda clip: next(heard))
    seed = CONFIG["seeds"]["set"] + 2100
    assert designed == [(voice["description"], seed), (voice["description"], seed + 1)]
    assert clip[0] == 0.5 and note["tries"] == 2 and note["seed"] == seed + 1 and note["seconds"] == 1.0
    assert (tmp_path / "voices" / f"{voice['id']}.wav").is_file() and script.commits == [1]
    again, kept = script.voice_of(voice, 21, None, None)  # made once: the clip on the volume is the voice
    assert kept == note and again.tolist() == clip.tolist()
    with pytest.raises(RuntimeError, match="no reference clip of s01 reads right in 3 tries"):
        script.voice_of(CONFIG["smoke_voices"][0], 20, design, lambda clip: "違う")


def test_a_frame_system_runs_over_its_part_of_a_set_and_commits_each_output(script, tmp_path):
    items = [{"id": f"smoke-qa-00{k}", "seconds": 0.08} for k in range(3)]
    (tmp_path / "smoke" / "audio").mkdir(parents=True)
    (tmp_path / "smoke" / "items.json").write_text(json.dumps(items), encoding="utf-8")
    for item in items:
        adapters.write_wav(tmp_path / "smoke" / "audio" / f"{item['id']}.wav", np.zeros(1920))
    seeds = []
    engine = types.SimpleNamespace(frame_samples=1920, start=seeds.append)
    engine.step = lambda pcm: StepOut(pcm=np.zeros(1920, np.float32), token=None, kind="none")
    assert script.frames("j-moshi-ext", engine, "smoke", 1, 2) == ["smoke-qa-001"]
    assert seeds == [CONFIG["seeds"]["run"]] and script.commits == [1]
    assert [path.name for path in (tmp_path / "outputs" / "j-moshi-ext" / "smoke").iterdir()] == ["smoke-qa-001.npz"]


def test_our_systems_run_on_the_set_now_that_m7_d5_is_merged_each_in_one_container(script, monkeypatch):
    assert script.OURS_ON_SET is True  # M7-D5 was merged on 2026-12-14
    called = []
    monkeypatch.setattr(script, "ours_job", types.SimpleNamespace(remote=lambda *args: called.append(args)))
    monkeypatch.setattr(
        script,
        "complete_job",
        types.SimpleNamespace(remote=lambda *args: dict.fromkeys(("items", "outputs", "problems"))),
    )
    script.run.info.raw_f(system="ours-mouth-head", head="M7-D3/run")
    assert called == [("ours-mouth-head", "set", "", "M7-D3/run")]
    with pytest.raises(ValueError, match="ours-mouth-head --head"):
        script.run.info.raw_f(system="ours-mouth-head")


def test_haru_122b_is_served_only_from_a_checkpoint_whose_experts_are_chosen_with_their_bias(script, tmp_path):
    def snapshot(router_bias=True, layers=(0, 1), rate=adapters.RATE):
        folder = tmp_path / f"{router_bias}-{len(layers)}-{rate}"
        folder.mkdir()
        config = {"lm": {"num_hidden_layers": 2}, "sample_rate": rate, "frame_samples": 3200}
        if router_bias:
            config["router_bias"] = {"tensor": "lm.layers.N.mlp.expert_bias", "applies_to": "expert selection only"}
        shard = "model-00001-of-00001.safetensors"
        names = {f"lm.layers.{k}.mlp.gate.weight": shard for k in (0, 1)}
        names |= {f"lm.layers.{k}.mlp.expert_bias": shard for k in layers}
        (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}), encoding="utf-8")
        return folder

    script.biased(snapshot(), adapters.RATE, 3200)
    for faulty in (snapshot(router_bias=False), snapshot(layers=(0,))):  # haru_vllm would route without the bias
        with pytest.raises(ValueError, match="expert_bias"):
            script.biased(faulty, adapters.RATE, 3200)
    with pytest.raises(ValueError, match="16000 Hz in frames of 3200"):
        script.biased(snapshot(rate=16000), adapters.RATE, 3200)


def test_the_driver_refuses_more_than_8_containers(script):
    with pytest.raises(ValueError, match="--parts 1 to 8"):
        script.run.info.raw_f(system="haru-4b", parts=9)
    assert script.MOST == 8 and script.WIDTH == 10


def test_the_room_tone_goes_once_under_every_stored_input_and_an_input_that_fails_its_check_again_is_dropped(
    script, tmp_path
):
    here, rate = tmp_path / "smoke", adapters.RATE
    (here / "audio").mkdir(parents=True)
    rows = [
        {"id": "a", "scenario": "qa", "spans": [[0.2, 1.0]]},
        {"id": "b", "scenario": "qa", "spans": [[0.5, 1.0]]},  # its speech starts at 0.2 s: off its design
        {"id": "m", "scenario": "multi_qa", "sizes": [rate // 2]},  # a dialogue's questions are stored without it
    ]
    (here / "items.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    clean = np.zeros(2 * rate, np.float32)
    clean[round(0.2 * rate) : rate] = 0.5
    for ident in "ab":
        adapters.write_wav(here / "audio" / f"{ident}.wav", clean)
    adapters.write_wav(here / "audio" / "m-1.wav", np.full(rate // 2, -1.0, np.float32))  # at full scale
    track = np.full(rate, 20, "<i2")

    def vad(audio):
        loud = np.flatnonzero(np.abs(audio) > 1e-3)
        return [(int(loud[0]), int(loud[-1]) + 1)]

    assert script.renoise(here, track, vad) == ["b"]
    assert adapters.read_wav(here / "clean" / "a.wav").tolist() == clean.tolist()
    assert adapters.read_wav(here / "audio" / "a.wav")[0] == 20 / 32768 and not (here / "audio" / "b.wav").exists()
    assert not (here / "clean" / "b.wav").exists()  # its slot builds another item under the same id
    assert adapters.read_wav(here / "audio" / "m-1.wav")[0] == -(32767 - 20) / 32768  # fitted under the tone
    assert [row["id"] for row in script.read_lines(here / "items.jsonl")] == ["a", "m"]
    noisy = script.read_lines(here / "noisy.jsonl")
    assert [row["problems"] == [] for row in noisy] == [True, False, True] and [row["clipped"] for row in noisy] == [
        0
    ] * 3
    assert noisy[0]["gain"] == 1.0 and noisy[2]["gain"] == pytest.approx((32767 - 20) / 32768)
    assert script.renoise(here, track, vad) == [] and adapters.read_wav(here / "audio" / "a.wav")[0] == 20 / 32768


def test_a_new_room_tone_takes_the_old_one_out_of_every_input_without_a_true_copy_of_its_own(script, tmp_path):
    import hashlib

    from saplex.eval.fdb import protocol

    here, rate = tmp_path / "set", adapters.RATE
    (here / "audio").mkdir(parents=True)
    (here / "clean").mkdir()
    rows = [{"id": one, "scenario": "qa", "spans": [[0.2, 1.0]]} for one in "acd"]
    rows.append({"id": "m", "scenario": "multi_qa", "sizes": [rate]})
    (here / "items.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    old = np.array([20, -10, 5], "<i2")
    clean = np.zeros(2 * rate, np.float32)
    clean[round(0.2 * rate) : rate] = 0.5
    loud = np.where(clean > 0, np.float32(1.0), np.float32(0.0))
    adapters.write_wav(here / "clean" / "a.wav", clean)  # a true copy
    adapters.write_wav(here / "clean" / "c.wav", np.zeros(2 * rate))  # the copy of an item dropped since
    for ident, audio in (("a", clean), ("c", clean), ("d", loud)):
        adapters.write_wav(here / "audio" / f"{ident}.wav", protocol.mixed(audio, old))
    (here / "noisy.jsonl").write_text("{}\n", encoding="utf-8")
    adapters.write_wav(here / "noise.wav", old / 32768)
    clipped = int(np.sum(protocol.summed(loud, old) > 32767))
    assert clipped > 0 and script.untone(here, old) == clipped
    assert adapters.read_wav(here / "clean" / "a.wav").tolist() == clean.tolist()
    assert adapters.read_wav(here / "clean" / "c.wav").tolist() == clean.tolist()  # the old tone taken out
    sha = hashlib.sha256(old.tobytes()).hexdigest()[:12]
    assert sorted(path.name for path in here.iterdir()) == [
        "audio",
        "clean",
        "items.jsonl",
        f"noise-{sha}.wav",
        f"noisy-{sha}.jsonl",
    ]
    assert not (here / "clean" / "m.wav").exists() and script.commits == [1]


def test_the_calibration_systems_run_on_cpu_over_a_set_and_babble_says_its_clip(script, tmp_path):
    items = [{"id": "smoke-qa-000", "seconds": 0.16}]
    (tmp_path / "smoke" / "audio").mkdir(parents=True)
    (tmp_path / "smoke" / "items.json").write_text(json.dumps(items), encoding="utf-8")
    adapters.write_wav(tmp_path / "smoke" / "audio" / "smoke-qa-000.wav", np.zeros(3840))
    adapters.write_wav(tmp_path / "babble.wav", np.full(100, 0.25, np.float32))
    assert script.calibration_job.local("silent", "smoke") == {"ran": 1}
    assert script.calibration_job.local("babble", "smoke", ids="smoke-qa-000") == {"ran": 1}
    said = adapters.load(tmp_path / "outputs" / "babble" / "smoke" / "smoke-qa-000.npz")["audio"]
    assert said.tolist() == [0.25] * 3840
    assert not adapters.load(tmp_path / "outputs" / "silent" / "smoke" / "smoke-qa-000.npz")["audio"].any()


def test_a_system_is_scored_now_that_m7_d5_is_merged_its_rows_and_words_kept_and_a_faulty_output_leaves_none(
    script, tmp_path, monkeypatch
):
    with pytest.raises(ValueError, match="--system is one of"):
        script.score_job.local("nobody", "smoke")
    rate = adapters.RATE
    item = {"id": "smoke-qa-000", "scenario": "qa", "voice": "s01", "spans": [[0.0, 1.0]], "seconds": 3.0}
    (tmp_path / "smoke").mkdir()
    (tmp_path / "smoke" / "items.json").write_text(json.dumps([item | {"answers": ["東京"]}]), encoding="utf-8")
    out = tmp_path / "outputs" / "ours-mouth-head" / "smoke"
    out.mkdir(parents=True)
    said = np.full(rate, 0.5, np.float32)
    adapters.save(
        out / "smoke-qa-000.npz", {"audio": said, "times": [1.5], "lengths": [rate], "fed": 3.0, "text": None}
    )
    asked = []

    def vad(audio, output=False):
        asked.append((len(audio), output))
        return [(round(1.5 * rate), round(2.5 * rate))]

    ears = types.SimpleNamespace(
        vad=types.SimpleNamespace(remote=vad),
        hear=types.SimpleNamespace(remote=lambda clip: "東京です"),
        align=types.SimpleNamespace(remote=lambda clip, text: [(text, 0.1, 0.9)]),
    )
    monkeypatch.setattr(script, "Ears", lambda: ears)
    assert script.score_job.local("ours-mouth-head", "smoke") == {"system": "ours-mouth-head", "rows": 1}
    assert asked == [(3 * rate, True)]  # the output on the input's clock, by the output's VAD
    [row] = script.read_lines(tmp_path / "scores" / "ours-mouth-head" / "smoke.jsonl")
    assert row["id"] == "smoke-qa-000" and row["right"] and row["latency"] == 0.5
    [words] = script.read_lines(tmp_path / "scores" / "ours-mouth-head" / "smoke-words.jsonl")
    assert words["id"] == "smoke-qa-000" and words["words"] == [["東京です", 1.6, 2.4]]
    # Run again on an output given less than its input: it fails, and the scores of the first run are gone.
    adapters.save(
        out / "smoke-qa-000.npz", {"audio": said, "times": [1.5], "lengths": [rate], "fed": 2.0, "text": None}
    )
    with pytest.raises(ValueError, match="fed 2.0 s of 3.0 s"):
        script.score_job.local("ours-mouth-head", "smoke")
    assert not [*(tmp_path / "scores" / "ours-mouth-head").iterdir()]


def test_the_paired_table_reads_the_scores_of_every_system_and_refuses_until_the_calibration_passes(
    script, monkeypatch
):
    blank = {"id": "qa-000", "scenario": "qa", "voice": "v01", "applicable": True} | dict.fromkeys(score.METRICS["qa"])
    asked = []

    def read_file(path):
        asked.append(path)
        return [json.dumps([{"id": "qa-000"}] if path == "set/items.json" else blank).encode()]

    monkeypatch.setattr(script.store, "read_file", read_file, raising=False)
    with pytest.raises(ValueError, match="a bug to fix first"):  # silent's shares are None, not 0.0
        script.paired_table.info.raw_f()
    systems = (*CONFIG["calibration"], *CONFIG["systems"])
    assert sorted(asked) == sorted(["set/items.json", *(f"scores/{system}/set.jsonl" for system in systems)])
    assert not inspect.signature(script.paired_table.info.raw_f).parameters  # the set alone, never a smaller one


def test_babbles_clip_is_read_right_joined_in_one_piece_and_says_no_answer_of_the_set(script, tmp_path, monkeypatch):
    rate = adapters.RATE
    for name, answers in (("set", ["富士山"]), ("smoke", [["信濃川"], ["長野県"]])):
        (tmp_path / name).mkdir()
        item = {"id": f"{name}-0", "answers": answers} | ({"sizes": [1, 1]} if name == "smoke" else {})
        (tmp_path / name / "items.json").write_text(json.dumps([item], ensure_ascii=False), encoding="utf-8")
    spoken = []

    def speak(text, reference, seed):  # two sentences with a silence of 1 s between them
        spoken.append(seed)
        return np.concatenate(
            [np.zeros(rate // 5), np.full(rate, 0.5), np.zeros(rate), np.full(rate, 0.5), np.zeros(rate)]
        )

    def vad(clip, output=False):
        assert output  # the output's VAD, which stops at 0.5 s of silence
        loud = np.flatnonzero(np.abs(clip) > 1e-3)
        breaks = np.flatnonzero(np.diff(loud) > rate // 2)
        return [
            (int(a), int(b))
            for a, b in zip([loud[0], *loud[breaks + 1]], [*(loud[breaks] + 1), loud[-1] + 1], strict=True)
        ]

    design = types.SimpleNamespace(remote=lambda description, seed: np.full(rate, 0.5, np.float32))
    monkeypatch.setattr(
        script, "Voice", lambda: types.SimpleNamespace(design=design, speak=types.SimpleNamespace(remote=speak))
    )

    said = {"babble": texts.BABBLE}  # what the recognizer hears of a babble clip read right

    def heard(clip):  # the first babble clip is misread
        return texts.REFERENCE if len(clip) == rate else "まったくちがうことば" if len(spoken) == 1 else said["babble"]

    hear = types.SimpleNamespace(remote=heard)
    monkeypatch.setattr(script, "Ears", lambda: types.SimpleNamespace(hear=hear, vad=types.SimpleNamespace(remote=vad)))
    found = script.babble_job.local()
    assert spoken == [CONFIG["seeds"]["set"], CONFIG["seeds"]["set"] + 1] and found["voice"] == "s01"
    clip = adapters.read_wav(tmp_path / "babble.wav")
    assert found["joined"] == 2 and len(clip) == 2 * rate and found["seconds"] == pytest.approx(2.0)
    assert len(vad(clip, True)) == 1 and clip[0] < 0.01 and clip[rate - 1] < 0.01 and clip[rate // 2] == 0.5
    said["babble"] = texts.BABBLE + "長野県"  # read right, but the recognizer hears an answer in the clip
    with pytest.raises(RuntimeError, match="the babble clip as Qwen3-ASR hears it says an answer of smoke-0"):
        script.babble_job.local()
    smoke = json.loads((tmp_path / "smoke" / "items.json").read_text(encoding="utf-8"))
    smoke[0]["answers"][1] = ["飲み物"]  # said in texts.BABBLE
    (tmp_path / "smoke" / "items.json").write_text(json.dumps(smoke, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(RuntimeError, match="texts.BABBLE says an answer of smoke-0"):
        script.babble_job.local()
    smoke[0]["answers"][1] = ["ますええと"]  # across the seam of the loop: its end, then its start
    (tmp_path / "smoke" / "items.json").write_text(json.dumps(smoke, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(texts, "BABBLE", texts.BABBLE.removesuffix("います。") + "ます")
    with pytest.raises(RuntimeError, match="texts.BABBLE says an answer of smoke-0"):
        script.babble_job.local()


class Live:
    """A fake of the GPT-Live job: each call gives the usage of a session, or for an id in `fails` its error."""

    def __init__(self, fails):
        self.fails, self.calls = fails, []

    def map(self, names, ids, return_exceptions):
        assert return_exceptions
        self.calls.append(list(ids))
        return [RuntimeError(f"{one}: {self.fails[one]}: X") if one in self.fails else {"seconds": 10} for one in ids]


def test_gpt_live_runs_in_waves_halved_when_rate_limited_and_stops_before_the_spend_passes_its_limit(
    script, monkeypatch, capsys
):
    items = [{"id": f"i{k}", "seconds": 5.0} for k in range(6)]  # 20 s at most each
    monkeypatch.setattr(script, "WIDTH", 4)
    monkeypatch.setattr(script.store, "read_file", lambda path: [json.dumps(items).encode()], raising=False)
    done = types.SimpleNamespace(remote=lambda system, name: {"usage": [{"seconds": 60}], "done": ["i0"]})
    monkeypatch.setattr(script, "complete_job", done)
    live = Live({"i2": "rate limited"})
    monkeypatch.setattr(script, "live_job", live)
    script.live_run("set", 0.12)  # $0.05 before, 30 s billed and 20 s for the failed one: $0.092, then 2 x 20 s more
    assert live.calls == [["i1", "i2", "i3", "i4"]] and "stopped at about $0.09" in capsys.readouterr().out
    live = Live({"i2": "rate limited"})
    monkeypatch.setattr(script, "live_job", live)
    script.live_run("set", 1.0)
    assert live.calls == [["i1", "i2", "i3", "i4"], ["i5", "i2"], ["i2"]]  # half as wide after each rate limit
    live = Live({"i1": "failed"})
    monkeypatch.setattr(script, "live_job", live)
    script.live_run("set", 1.0)
    assert live.calls == [["i1", "i2", "i3", "i4"], ["i5", "i1"], ["i1"]]  # an item fails three times at most
