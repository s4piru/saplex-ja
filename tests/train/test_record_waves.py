"""The records of the stages 2 to 4b for the streaming ear (docs/spec/04-thinker-training.md, "Layouts of one
stream" and "Trainer"): the user's wave of a record, cut and made quiet as its codes are, and every record stage
on a tiny student."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).parents[1] / "model")]
from test_duplex_loss import W, record, state_of  # noqa: E402
from test_thinker_ear import student  # noqa: E402
from test_thinker_train import END, HEAD, PAD, SPEC, TAIL, Tok, model, script  # noqa: E402, F401

from saplex.model import ear, thinker  # noqa: E402
from saplex.train import duplex_data, duplex_loss, thinker_data  # noqa: E402

pytestmark = pytest.mark.torch
STEP = thinker_data.STEP
FLAC = {}  # the audio of a record by its bytes: (samples [n, channels], rate)


@pytest.fixture
def sounds(monkeypatch):
    """soundfile reads the audio of a record from FLAC, and its rate and length from the header."""
    read = lambda blob, dtype, always_2d: FLAC[blob.getvalue()]  # noqa: E731
    info = lambda blob: SimpleNamespace(samplerate=FLAC[blob.getvalue()][1], frames=len(FLAC[blob.getvalue()][0]))  # noqa: E731
    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=read, info=info))


def voiced(index):
    """A record of `record` with two channels of noise as its audio, and a turn of the user and of the agent."""
    one = record(index)
    frames, se = len(one["fed"]), one["fed"].index(SPEC.se)
    noise = np.random.default_rng(index).standard_normal((1920 * frames, 2))
    one["audio"] = f"{index}".encode()
    FLAC[one["audio"]] = (noise.astype(np.float32), 24000)
    one["meta"].events = [{"type": "user_turn", "start_f": 1, "end_f": se - 1}, {"type": "agent_turn", "se_f": se}]
    one["agent_codes"] = np.zeros_like(one["user_codes"])
    return one


def test_the_wave_of_a_record_is_its_channel_0_at_16_khz_with_1280_samples_a_frame(sounds):
    one = voiced(3)
    wave, frames = duplex_data.user_wave(one), len(one["user_codes"])
    samples = torch.from_numpy(FLAC[one["audio"]][0][:, 0].copy())[None]
    assert len(wave) == STEP * frames and wave.dtype == np.float32
    assert np.array_equal(wave, ear.down(samples, samples.new_zeros(1, ear.KEEP))[0].numpy())
    FLAC[b"long"] = (np.ones((1920 * frames + 960, 2), np.float32), 24000)
    assert len(duplex_data.user_wave(one | {"audio": b"long"})) == STEP * frames
    FLAC[b"short"], FLAC[b"less"] = ((np.ones((1920 * frames - cut, 2), np.float32), 24000) for cut in (3, 1))
    FLAC[b"48"], FLAC[b"16"] = ((np.ones((2 * rate, 2), np.float32), rate) for rate in (48000, 16000))
    refused = ((None, "no audio"), (b"short", "samples at 24 kHz for"), (b"less", "samples at 24 kHz for"))
    for audio, said in (*refused, (b"48", "48000 Hz"), (b"16", "16000 Hz")):
        with pytest.raises(ValueError, match=f"t3: .*{said}"):
            duplex_data.user_wave(one | {"audio": audio})
        with pytest.raises(ValueError, match=f"t3: .*{said}"):
            duplex_data.audio_checked(one | {"audio": audio})  # by the header alone
    duplex_data.audio_checked(one)


def test_two_channels_carry_the_wave_and_a_cut_keeps_the_samples_of_the_frames_kept(sounds):
    one = voiced(4)
    one["wave"] = duplex_data.user_wave(one)
    whole = duplex_data.two_channel(one, HEAD, SPEC)
    assert whole["wave"] is one["wave"] and len(whole["wave"]) == STEP * whole["audio"].sum()
    cut = duplex_data.cropped(whole, len(HEAD) + 5)
    assert np.array_equal(cut["wave"], one["wave"][: 5 * STEP]) and cut["audio"].sum() == 5
    assert len(duplex_data.cropped(whole, 10**9)["wave"]) == len(one["wave"])
    # The examples of the Mimi ear are what they were: nothing but the wave differs.
    for mine, plain in ((whole, duplex_data.two_channel(record(4), HEAD, SPEC)), (cut, None)):
        plain = plain if plain is not None else duplex_data.cropped(duplex_data.two_channel(record(4), HEAD, SPEC), 8)
        assert set(plain) == set(mine) - {"wave"}
        assert all(np.array_equal(plain[name], mine[name]) for name in plain)


def test_quiet_outside_makes_the_wave_silent_where_the_codes_are_made_quiet(sounds):
    one = voiced(2)
    one["wave"] = duplex_data.user_wave(one)
    se = one["fed"].index(SPEC.se)
    quiet = duplex_data.quiet_outside(one)
    plain = duplex_data.quiet_outside({name: value for name, value in one.items() if name != "wave"})
    assert set(plain) == {"user_codes"} and np.array_equal(plain["user_codes"], quiet["user_codes"])
    wave = quiet["wave"]
    assert len(wave) == len(one["wave"]) and not wave[:STEP].any() and not wave[STEP * (se - 1) :].any()
    assert np.array_equal(wave[STEP : STEP * (se - 1)], one["wave"][STEP : STEP * (se - 1)])
    assert one["wave"][:STEP].any()  # the record is not changed


def test_one_stream_hears_the_wave_up_to_the_se_frame(script, sounds):  # noqa: F811
    one = voiced(5)
    one["wave"] = duplex_data.user_wave(one)
    se = one["fed"].index(SPEC.se)
    made = thinker_data.single_turn(one, HEAD, TAIL, SPEC, END)
    assert np.array_equal(made["wave"], one["wave"][: STEP * se]) and made["audio"].sum() == se
    plain = thinker_data.single_turn(record(5), HEAD, TAIL, SPEC, END)
    assert set(plain) == set(made) - {"wave"} and all(np.array_equal(plain[k], made[k]) for k in plain)
    one["fed"], one["label"] = np.array(one["fed"]), np.array(one["label"])
    asked = script.question(one, HEAD, TAIL, answer=False, student=True)  # `answer` on a student
    assert np.array_equal(asked["wave"], made["wave"]) and asked["ids"].tolist() == [*HEAD, *[0] * se, *TAIL]


def test_the_longest_micro_batch_is_of_the_longest_examples_of_the_stage(script):  # noqa: F811
    records = [record(index) for index in range(3)]
    first = int(np.argmin([one["label"].index(SPEC.ss) for one in records]))
    for name in ("fed", "label"):  # the turn that ends first gets the most frames, all behind its SS
        records[first][name] += [SPEC.pad] * 30
    records[first]["meta"].frames += 30
    assert script.longest("3a", records)[0] == first and script.longest("3b", records)[0] == first
    sizes = [len(thinker_data.single_turn(one, HEAD, TAIL, SPEC, END)["ids"]) for one in records]
    assert script.longest("2", records) == sorted(range(3), key=lambda at: -sizes[at])
    assert script.longest("2", records)[-1] == first and len(set(sizes)) == 3


def test_the_mimi_ear_reads_two_channels_as_before():
    tiny, batch = model(), thinker_data.batch([duplex_data.two_channel(record(i), HEAD, SPEC) for i in (0, 1)], PAD)
    tokens = tiny.embed(torch.as_tensor(batch["ids"])).float()
    before = tiny.fuse(tiny.hear(torch.as_tensor(batch["codes"])).float(), tokens)
    assert torch.equal(
        duplex_loss.inputs(tiny, batch), torch.where(torch.as_tensor(batch["audio"])[..., None], before, tokens)
    )


@pytest.mark.parametrize("stage, quiet", [("2", False), ("3a", False), ("3a", True), ("3b", False), ("4b", False)])
def test_every_record_stage_trains_a_student_with_its_ear_frozen(script, sounds, monkeypatch, stage, quiet):  # noqa: F811
    monkeypatch.setattr(thinker_data, "PERSONA", "1\n2")
    records, tiny = [voiced(index) for index in range(3)], student()
    settings = {"weights": list(W), "beta": 0.4, "frames": 12, "quiet": quiet}
    _, made, update = script.staged(stage, records, None, Tok(), "p", settings, state_of(tiny), student=True)
    assert all(len(made(i)["wave"]) == STEP * made(i)["audio"].sum() for i in range(3))
    named = thinker.set_stage(tiny, stage)
    assert math.isfinite(update(tiny, [thinker_data.batch([made(0), made(2)], PAD)]))
    assert all(parameter.grad is not None for parameter in named.values())
    assert all(parameter.grad is None for name, parameter in tiny.named_parameters() if name not in named)
    assert not any(name.startswith("ear.") for name in named)
    measured = script.timed(tiny, made, 3, 2, read=script.reader(stage))  # what `pauses` gives
    assert measured["piece"]["count"] > 0
    # A record without audio stops the stage before any example: never silence in the place of the user.
    with pytest.raises(ValueError, match="t1: the record has no audio"):
        script.staged(stage, [records[0], record(1)], None, Tok(), "p", settings, student=True)
    # Nor does a record with less audio than its frames, wherever it is: no example is made before it is found.
    FLAC[b"cut"] = (FLAC[records[2]["audio"]][0][:-1], 24000)
    monkeypatch.setattr(duplex_data, "user_wave", None)
    with pytest.raises(ValueError, match="t2: .* samples at 24 kHz for"):
        script.staged(stage, [*records[:2], records[2] | {"audio": b"cut"}], None, Tok(), "p", settings, student=True)
