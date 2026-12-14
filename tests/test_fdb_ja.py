"""The jobs of scripts/fdb_ja.py that hold logic of their own, on fakes: a designed voice made once and checked by
ear, a run of a frame system over a part of a set, and the firewall that keeps our systems off the set."""

import json
import types

import numpy as np
import pytest

from saplex.eval.fdb import CONFIG, adapters, texts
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


def test_our_systems_never_run_on_the_set_before_the_owners_word(script):
    assert script.OURS_ON_SET is False
    with pytest.raises(PermissionError, match="fdb-ja: run ours"):
        script.ours_job.local("ours-mouth", "set", "M7-C2/run", "")
