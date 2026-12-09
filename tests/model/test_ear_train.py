"""Training the streaming ear on a tiny random encoder (docs/spec/04-thinker-training.md, "Streaming ear")."""

import copy
import hashlib
import json
import sys
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from test_ear import OUT, Encoder, mel_frames  # noqa: E402
from test_ear import extractor as whisper  # noqa: E402

from saplex.cloud.japanese import audio_tokens  # noqa: E402
from saplex.model import ear, lora  # noqa: E402
from saplex.train import ear_train  # noqa: E402

pytestmark = pytest.mark.torch
LATER = time.time() + 3600


def made():
    torch.manual_seed(0)
    return Encoder()


def teacher(seed=5):
    """In the place of the offline encoder: fixed random vectors, as many as it gives for each clip."""

    def call(flat, feature_lens):
        count = sum(audio_tokens(length) for length in feature_lens.tolist())
        assert flat.shape[1] == feature_lens.sum()
        return SimpleNamespace(last_hidden_state=torch.randn(count, OUT, generator=torch.Generator().manual_seed(seed)))

    return call


def batch(step):
    return step, mel_frames(30, batch=2, seed=step % 3), [240, 96]


def test_the_groups_of_the_trained_parameters():
    encoder = made()
    before = ear.hear(encoder, mel_frames(6)).detach()
    named = ear_train.student(encoder)
    groups = {name: ear_train.kind(name) for name, _ in encoder.named_parameters()}
    assert groups["conv2d2.bias"] == groups["conv_out.weight"] == "front"
    assert groups["layers.1.self_attn.out_proj.bias"] == groups["layers.0.self_attn.q_proj.weight"] == "attention"
    assert groups["layers.0.fc1.A.weight"] == groups["proj2.B.weight"] == "lora"
    assert groups["layers.0.fc1.base.weight"] is None and groups["ln_post.weight"] is None
    assert groups["layers.0.self_attn_layer_norm.weight"] is None and groups["proj1.base.bias"] is None
    assert set(named) == {name for name, group in groups.items() if group}
    assert {name for name, p in encoder.named_parameters() if p.requires_grad} == set(named)
    assert isinstance(encoder.layers[0].fc2, lora.LoRALinear) and encoder.proj1.A.weight.shape[0] == ear_train.RANK
    assert torch.allclose(ear.hear(encoder.eval(), mel_frames(6)), before, atol=1e-6)  # a new student is the teacher


def test_the_distance_is_that_of_d2():
    heard = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    assert ear_train.distance(heard, heard).item() == pytest.approx(0.3133, abs=1e-4)  # -log sigmoid(1)
    wanted = torch.tensor([[0.0, 1.0], [0.0, -2.0]])  # cosines 0 and -1; differences 1, 1, 0, 4
    assert ear_train.distance(heard, wanted).item() == pytest.approx(1.5 + (0.6931 + 1.3133) / 2, abs=1e-4)


def test_every_frame_is_compared_with_its_position_of_the_teacher():
    encoder, lengths = made().eval(), [240, 96]  # 30 frames against 31 positions, 12 against 12
    mel = mel_frames(30, batch=2)
    wanted = teacher()(torch.zeros(1, 336), torch.tensor(lengths)).last_hidden_state
    heard = ear.hear(encoder, mel)
    rows = [*range(25), 26, 27, 28, 29, 30, *range(31, 43)]  # the second second of the first clip loses a position
    frames = torch.cat((heard[0], heard[1, :12]))
    expected = ear_train.distance(frames, wanted[rows])
    assert ear_train.compare(encoder, teacher(), mel, lengths).item() == pytest.approx(expected.item(), abs=1e-6)


def test_a_run_learns_and_goes_on_from_its_checkpoint_with_the_optimizer(tmp_path):
    def trained(folder, stop=None):
        encoder = made()
        ear_train.student(encoder)
        encoder.train()  # with the dropout of the LoRA, as the job trains

        def stopping(step):
            if step == stop:
                raise KeyboardInterrupt
            return batch(step)

        reached = ear_train.run(folder, encoder, teacher(), stopping, 6, 0, "data", LATER, 2)
        return encoder, reached

    start = ear_train.compare(made().eval(), teacher(), *batch(0)[1:]).item()
    whole, reached = trained(tmp_path / "whole")
    assert reached == 6 and whole.training and ear_train.compare(whole.eval(), teacher(), *batch(0)[1:]).item() < start
    with pytest.raises(KeyboardInterrupt):
        trained(tmp_path / "parts", stop=5)  # the checkpoint of step 4 is there
    again, reached = trained(tmp_path / "parts")  # the steps 4 and 5 again, with the dropout they had
    assert reached == 6 and (tmp_path / "parts" / "model.pt").exists()
    for (name, one), (_, other) in zip(whole.named_parameters(), again.named_parameters(), strict=True):
        assert torch.equal(one, other), name
    fresh = made()
    ear_train.load(fresh, tmp_path / "parts" / "model.pt")
    assert torch.equal(ear.hear(fresh.eval(), mel_frames(6)), ear.hear(whole, mel_frames(6)))
    with pytest.raises(ValueError, match="parameters"):
        torch.save({"conv2d1.weight": torch.zeros(1)}, tmp_path / "other.pt")
        ear_train.load(made(), tmp_path / "other.pt")


def test_a_batch_that_the_memory_does_not_hold_is_left_out_and_noted(tmp_path):
    encoder = made()
    ear_train.student(encoder)
    calls = []

    def short(flat, feature_lens):
        calls.append(len(calls))
        if calls[-1] == 1:
            raise torch.OutOfMemoryError("out of memory")
        return teacher()(flat, feature_lens)

    before = copy.deepcopy(encoder.state_dict())
    assert ear_train.run(tmp_path, encoder, short, batch, 3, 0, "data", LATER, 10) == 3
    assert (tmp_path / "skipped.txt").read_text() == "1\n" and len(calls) == 3
    assert not torch.equal(encoder.state_dict()["conv2d1.weight"], before["conv2d1.weight"])


def test_the_measure_is_the_mean_distance_and_leaves_the_student_training():
    encoder = made()
    ear_train.student(encoder)
    encoder.train()
    batches = [batch(0)[1:], batch(1)[1:]]
    found = ear_train.measure(encoder, teacher(), batches)
    assert encoder.training
    encoder.eval()
    each = [ear_train.compare(encoder, teacher(), *one).item() for one in batches]
    assert found == pytest.approx(sum(each) / 2, abs=1e-6)


def test_the_job_trains_on_the_longest_windows_first_and_keeps_its_measures(tmp_path, monkeypatch):
    from test_ear import noise

    from saplex.cloud import ear as jobs
    from saplex.cloud import japanese
    from saplex.train import thinker_train

    class Still(Encoder):  # the job moves its towers to the GPU
        def to(self, *_):
            return self

    class Teacher:
        calls, short = 0, None  # the call that the memory does not hold

        def to(self, *_):
            return self

        def __call__(self, flat, feature_lens):
            Teacher.calls += 1
            if Teacher.calls - 1 == Teacher.short:
                raise torch.OutOfMemoryError("out of memory")
            return teacher()(flat, feature_lens)

    torch.manual_seed(0)
    start, heard, commits, memory = Still(), [], [], [2**30]
    found = [(f"/data/part-{k % 3}/audio.flac", 100 * k, 100 * k + 1280 * (k + 2)) for k in range(12)]
    held = [(f"/data/heldout/dev/part-{k}/audio.flac", 0, 1280 * (k + 3)) for k in range(4)]
    mels = jobs.mels

    def spy(extractor, waves, device):
        heard.append([len(wave) for wave in waves])
        return mels(extractor, waves, device)

    def job(out, steps=4, file=None):
        (tmp_path / out).mkdir()
        (tmp_path / out / "skipped.txt").write_text("1\n")  # of the run before it was broken behind the step 1
        towers = iter([Teacher(), copy.deepcopy(start)])
        monkeypatch.setattr(jobs, "tower", lambda: next(towers))
        Teacher.calls, heard[:] = 0, []
        return jobs.train(tmp_path / out, lambda: commits.append(out), LATER, found, steps, 0, 2, 2, file)

    whisper_class = SimpleNamespace(from_pretrained=lambda repo, revision: whisper())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(WhisperFeatureExtractor=whisper_class))
    monkeypatch.setattr(japanese, "verify", lambda lock, weights: None)
    monkeypatch.setattr(jobs, "watched", lambda: held)
    monkeypatch.setattr(jobs, "WATCHED", 4)
    monkeypatch.setattr(jobs, "clip", lambda window: noise(window[2] - window[1], 0.1, window[1]))
    monkeypatch.setattr(jobs, "mels", spy)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2**20)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, memory[0]))

    Teacher.short = 2  # the check of the memory, the step 0, then the step 1
    result = job("first")
    longest = [1280 * 13, 1280 * 12, 1280 * 11, 1280 * 10]
    assert heard[0] == longest and heard[3] == longest  # behind the check and the two groups that are watched
    assert heard[1] == [found[at][2] - found[at][1] for at in thinker_train.order(12, 0, 0, 1)[:4]]  # watched
    assert heard[2] == [1280 * 3, 1280 * 4, 1280 * 5, 1280 * 6]  # the held-out windows of dev
    assert heard[4] == [found[at][2] - found[at][1] for at in thinker_train.picks(12, 4, 0, 1)] and len(heard) == 7
    rows = [json.loads(line) for line in (tmp_path / "first" / "dev.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [2, 4] and all(row["train"] > 0.3 < row["dev"] for row in rows)
    assert rows[0]["peak"] == 2**20 and commits == ["first"] * 3
    assert {file.name for file in (tmp_path / "first").glob("model*")} == {
        "model-000002.pt",
        "model-000004.pt",
        "model.pt",
    }
    assert (tmp_path / "first" / "skipped.txt").read_text() == "1\n1\n" and result["skipped"] == 1  # one batch
    trained = sum(4 * p.numel() for name, p in ear_train.student(copy.deepcopy(start)).items())
    assert result == json.loads((tmp_path / "first" / "result.json").read_text()) and result | {"seconds": 0} == {
        "reached": 4,
        "windows": 12,
        "hours": sum(1280 * (k + 2) for k in range(12)) / 16000 / 3600,
        "parts": 3,
        "manifest": hashlib.sha256(json.dumps(found).encode()).hexdigest(),
        "worst": 2**20 + 2 * trained,
        "peak": 2**20,
        "memory": 2**30,
        "skipped": 1,
        "seconds": 0,
    }
    job("second")  # the same seed: the same LoRA at the start and the same dropout
    one, other = (torch.load(tmp_path / out / "model.pt") for out in ("first", "second"))
    assert all(torch.equal(one[name], other[name]) for name in one) and one["proj1.A.weight"].abs().sum() > 0
    load, began = ear_train.load, []

    def spied(encoder, file):
        named = load(encoder, file)
        began.append({name: parameter.detach().clone() for name, parameter in named.items()})
        return named

    monkeypatch.setattr(ear_train, "load", spied)
    job("fourth", 2, tmp_path / "first" / "model.pt")  # from the student that the first run wrote
    assert len(began) == 1 and began[0].keys() == one.keys()
    assert all(torch.equal(began[0][name], one[name]) for name in one)
    memory[0] = 2**20  # the longest batch needs more than MARGIN of it: no update
    with pytest.raises(RuntimeError, match="the longest batch needs"):
        job("third")
    assert heard == [longest] and Teacher.calls == 1 and not (tmp_path / "third" / "checkpoint.pt").exists()


def test_the_thinker_hears_through_an_ear_inside_the_block_only(tmp_path):
    from torch import nn

    from saplex.cloud import ear as jobs

    thinker = nn.Module()
    thinker.audio_tower = made()
    student = made()
    ear_train.student(student)
    ear_train.save(student, tmp_path / "model.pt")
    found = jobs.ears(thinker, tmp_path / "model.pt")
    assert list(found) == ["offline", "before", "after"] and found["offline"] is None
    assert found["before"].encoder is not thinker.audio_tower and not found["after"].encoder.training
    assert isinstance(found["after"].encoder.proj1, lora.LoRALinear) and list(jobs.ears(thinker)) == [
        "offline",
        "before",
    ]
    own, wave, extractor = thinker.audio_tower, torch.ones(100).numpy(), whisper()
    with jobs.through(thinker, None, extractor) as (prepare, mel):
        assert thinker.audio_tower is own and prepare(wave) is wave and mel is extractor  # the clip's own floor
    with pytest.raises(KeyError), jobs.through(thinker, found["before"], extractor) as (prepare, mel):
        assert thinker.audio_tower is found["before"] and len(prepare(wave)) == ear.STEP
        late = torch.cat((torch.zeros(4000), torch.ones(1000))).numpy()  # no later sound lifts the silence
        assert mel([prepare(late)])["input_features"][0, :, :20].eq(-1.5).all()
        raise KeyError
    assert thinker.audio_tower is own


def test_the_mel_frames_of_a_batch_are_those_of_the_clips_as_the_student_hears_them():
    from saplex.cloud import ear as jobs
    from saplex.cloud import japanese

    def extractor(waves, **settings):
        assert settings["device"] == "cpu" and settings["padding"] is True and settings["sampling_rate"] == 16000
        frames = [len(wave) // 160 for wave in waves]
        mask = torch.tensor([[1] * count + [0] * (max(frames) - count) for count in frames])
        return {"input_features": torch.zeros(len(waves), 16, max(frames)), "attention_mask": mask}

    waves = [torch.ones(16640).numpy(), torch.ones(1000).numpy()]
    mel, lengths = jobs.mels(extractor, waves, "cpu")
    assert mel.shape == (2, 16, 112) and lengths == [112, 8]  # 14 frames of the stream and one
    thinker = SimpleNamespace(audio_tower=ear.Tower(made()), device="cpu", dtype=torch.float32)
    thinker.get_audio_features = lambda **audio: SimpleNamespace(last_hidden_state=torch.zeros(15, OUT))
    streamed = [ear.stream(wave) for wave in waves]

    def features(waves, **settings):
        return extractor(waves, device="cpu", **settings)

    assert japanese.features(thinker, features, streamed)[0] == [14, 1]  # the vectors of the student
    thinker.audio_tower = made()  # the offline encoder gives 15 for the first clip
    with pytest.raises(RuntimeError, match=r"15 vectors for the placeholders \[15, 1\]"):
        japanese.features(thinker, features, streamed)


def test_the_layers_are_checked_against_the_forward_pass_of_the_library():
    from test_ear import offline

    from saplex.cloud import ear as jobs

    class Library(Encoder):  # called as the measure job calls the encoder of transformers: one chunk, one block
        scale = 1.0

        def forward(self, padded_feature, chunk_lengths, valid_indices, cu_seqlens):
            assert chunk_lengths.tolist() == [104] and cu_seqlens.tolist() == [0, 13] and len(valid_indices) == 13
            return SimpleNamespace(last_hidden_state=self.scale * offline(self, padded_feature[0], 104))

    torch.manual_seed(0)
    thinker = SimpleNamespace(audio_tower=Library(), device="cpu", dtype=torch.float32)
    assert jobs.same(thinker) < 1e-5 and jobs.same(thinker) == jobs.same(thinker)  # the same frames at every call
    thinker.audio_tower.scale = 1.2
    with pytest.raises(RuntimeError, match="differ from the library's by 0.167 of the mean value"):
        jobs.same(thinker)
