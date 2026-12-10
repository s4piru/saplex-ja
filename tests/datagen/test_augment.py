import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import tomllib

from saplex.datagen import augment
from saplex.datagen.augment import RATE

CFG = tomllib.loads((Path(__file__).parents[2] / "configs" / "data" / "user_side.toml").read_text(encoding="utf-8"))
BURSTS = (0.5, 1.4, 2.3)  # s at which the test signal starts to sound, 0.2 s each time


def has_opus() -> bool:
    if not shutil.which("ffmpeg"):
        return False
    return "libopus" in subprocess.run(["ffmpeg", "-v", "error", "-encoders"], capture_output=True, text=True).stdout


opus = pytest.mark.skipif(not has_opus(), reason="needs ffmpeg with libopus")


def vowel(pitch, formant, seconds) -> np.ndarray:
    """A voice-like sound: the harmonics of `pitch` Hz under one formant at `formant` Hz."""
    time, harmonics = np.arange(round(seconds * RATE)) / RATE, np.arange(1, int(10000 / pitch))
    gains = np.exp(-0.5 * ((harmonics * pitch - formant) / 300.0) ** 2) + 0.02
    return (0.1 * (gains[:, None] * np.sin(2 * np.pi * pitch * harmonics[:, None] * time)).sum(0)).astype(np.float32)


def bursts() -> np.ndarray:
    """Three seconds with noise at BURSTS over a quiet hiss, and the samples of the bursts."""
    rng = np.random.default_rng(0)
    wave = 0.001 * rng.standard_normal(3 * RATE)
    for start in BURSTS:
        at = round(start * RATE)
        wave[at : at + RATE // 5] += 0.1 * rng.standard_normal(RATE // 5) + vowel(140, 900, 0.2)
    return wave.astype(np.float32)


def starts(wave) -> list[float]:
    """The seconds at which `wave` gets loud: its level over 10 ms passes a third of its peak."""
    level = np.convolve(np.abs(wave), np.ones(240) / 240, "same")
    loud = level > level.max() / 3
    rising = np.flatnonzero(loud[1:] & ~loud[:-1]) / RATE
    return [float(at) for k, at in enumerate(rising) if not k or at - rising[k - 1] > 0.3]


def spectrum(wave) -> tuple[np.ndarray, np.ndarray]:
    return np.abs(np.fft.rfft(wave * np.hanning(len(wave)))) ** 2, np.fft.rfftfreq(len(wave), 1 / RATE)


def lowest(wave) -> float:
    """The frequency of the strongest harmonic below 250 Hz."""
    power, freqs = spectrum(wave)
    low = freqs < 250
    return float(freqs[low][power[low].argmax()])


def centre(wave) -> float:
    power, freqs = spectrum(wave)
    return float((power * freqs).sum() / power.sum())


def db(wave) -> float:
    return float(10 * np.log10(np.mean(np.square(wave, dtype=np.float64)) + 1e-20))


STEPS = {
    "voice": lambda wave: augment.voice(wave, 1.1, 0.95),
    "level": lambda wave: augment.levelled(wave, -30.0),
    "silence": lambda wave: augment.silenced(wave, [(round(s * RATE), round((s + 0.2) * RATE)) for s in BURSTS]),
    "gate": lambda wave: augment.gated(wave, -25.0),
    "band": lambda wave: augment.band(wave, 300, 3400),
    "opus": pytest.param(lambda wave: augment.opus(wave, 12), marks=opus),
}


@pytest.mark.parametrize("step", STEPS.values(), ids=STEPS.keys())
def test_a_step_keeps_the_length_and_the_place_of_a_sound(step):
    wave = bursts()[: 3 * RATE - 77]  # no whole number of windows
    out = step(wave)
    assert len(out) == len(wave)
    assert starts(out) == pytest.approx(list(BURSTS), abs=0.012)  # far below a frame of 80 ms


def test_voice_moves_the_pitch_and_the_formants_apart():
    wave = vowel(150, 1200, 1.0)
    inner = slice(RATE // 5, -RATE // 5)
    higher, shorter = augment.voice(wave, 1.12, 1.0)[inner], augment.voice(wave, 1.0, 1.1)[inner]
    assert lowest(wave[inner]) == pytest.approx(150, abs=2)
    assert lowest(higher) == pytest.approx(168, abs=3)
    assert centre(higher) == pytest.approx(centre(wave[inner]), rel=0.1)  # the formant stays
    assert lowest(shorter) == pytest.approx(150, abs=2)  # the pitch stays
    assert 1.05 < centre(shorter) / centre(wave[inner]) < 1.2
    assert centre(augment.voice(wave, 1.0, 0.9)[inner]) < 0.95 * centre(wave[inner])


def test_speed_changes_the_length_and_not_the_pitch():
    fast = augment.speed(bursts(), 1.1)
    assert len(fast) == round(3 * RATE / 1.1)
    assert starts(fast) == pytest.approx([at / 1.1 for at in BURSTS], abs=0.012)
    wave = vowel(150, 1200, 1.0)
    assert lowest(augment.speed(wave, 0.9)[RATE // 5 : -RATE // 5]) == pytest.approx(150, abs=2)


def test_speed_takes_a_length_whose_steps_end_on_the_last_spectrum():
    # 262 spectra at 1.16: 225 x 1.16 is 261 in floats, and `np.arange` then gives a step on the last spectrum
    wave = vowel(150, 1200, 65792 / RATE)[:65792]
    assert len(augment.speed(wave, 1.16)) == round(65792 / 1.16)


def test_levelled_sets_the_level_of_the_speech_and_clips_at_full_scale():
    wave = bursts()
    assert augment.speech_dbfs(augment.levelled(wave, -30.0)) == pytest.approx(-30.0, abs=0.01)
    assert augment.speech_dbfs(augment.levelled(wave, -35.0)) == pytest.approx(-35.0, abs=0.01)
    loud = augment.levelled(wave, -10.0)  # some of its peaks are above full scale
    assert np.abs(loud).max() == 1.0 and augment.speech_dbfs(loud) == pytest.approx(-10.0, abs=0.5)
    silence = np.zeros(RATE, np.float32)
    assert augment.speech_dbfs(silence) is None and augment.levelled(silence, -20.0) is silence


def test_silenced_leaves_digital_silence_outside_the_speech():
    wave = bursts()
    out = STEPS["silence"](wave)
    assert not out[: round(0.35 * RATE)].any() and not out[round(0.85 * RATE) : round(1.25 * RATE)].any()
    inside = slice(round(0.5 * RATE), round(0.7 * RATE))
    assert np.array_equal(out[inside], wave[inside])


def test_silenced_silences_a_quiet_pause_inside_its_margins_and_never_the_speech_around_it():
    wave, at = bursts(), lambda second: round(second * RATE)
    turn = [(at(0.5), at(1.6))]  # one turn: the first two bursts, with a pause from 0.7 to 1.4 s between them
    out, plain = augment.silenced(wave, turn, [(at(0.7), at(1.4))]), augment.silenced(wave, turn)
    assert not out[at(0.81) : at(1.29)].any() and plain[at(0.81) : at(1.29)].all()  # the margins of 0.1 s stay
    assert np.array_equal(out[: at(0.79)], plain[: at(0.79)]) and np.array_equal(out[at(1.31) :], plain[at(1.31) :])
    for speech in (slice(at(0.5), at(0.7)), slice(at(1.4), at(1.6))):
        assert np.array_equal(out[speech], wave[speech])
    short = augment.silenced(wave, turn, [(at(0.7), at(0.7) + 2 * round(augment.MARGIN * RATE))])
    assert np.array_equal(short, plain)  # a pause of two margins or less stays whole


def test_gated_lowers_the_noise_and_keeps_the_speech():
    wave = bursts()
    out = augment.gated(wave, -25.0)
    quiet, loud = slice(RATE, round(1.3 * RATE)), slice(round(0.5 * RATE), round(0.7 * RATE))
    assert db(out[quiet]) < db(wave[quiet]) - 10
    assert db(out[loud]) == pytest.approx(db(wave[loud]), abs=0.5)
    assert db(augment.gated(wave, -6.0)[quiet]) > db(out[quiet]) + 6  # the depth bounds what it takes
    silence = np.zeros(RATE, np.float32)
    assert augment.gated(silence, -25.0) is silence


def test_band_keeps_the_telephone_band_and_nothing_else():
    wave = np.random.default_rng(1).standard_normal(RATE).astype(np.float32)
    power, freqs = spectrum(augment.band(wave, 300, 3400))
    before, _ = spectrum(wave)

    def share(low, high):
        inside = (freqs >= low) & (freqs < high)
        return 10 * np.log10(power[inside].sum() / before[inside].sum())

    assert share(400, 3300) == pytest.approx(0.0, abs=0.1)
    assert share(0, 200) < -40 and share(4000, 12000) < -40


def test_echo_is_the_agent_behind_its_delay_below_its_level_and_drawn_within_the_table():
    table = tomllib.loads((Path(__file__).parents[2] / "configs" / "data" / "timeline.toml").read_text())["echo"]
    agent = np.zeros(3 * RATE, np.float32)
    agent[RATE // 2 : 3 * RATE // 2] = augment.band(np.random.default_rng(2).standard_normal(RATE), 300, 6000)
    for seed in range(20):
        leak, drawn = augment.echo(agent, np.random.default_rng(seed), table)
        again, _ = augment.echo(agent, np.random.default_rng(seed), table)
        np.testing.assert_array_equal(leak, again)
        assert leak.dtype == np.float32 and len(leak) == len(agent)
        assert all(low <= drawn[name] <= high for name, (low, high) in table.items() if name in drawn)
        start = RATE // 2 + round(drawn["delay_s"] * RATE)
        assert np.abs(leak[:start]).max() < 1e-6 < np.abs(leak[start : start + RATE // 10]).max()
        level = 10 * np.log10(np.sum(leak**2) / np.sum(agent**2))
        assert level == pytest.approx(drawn["db"], abs=0.1)


@opus
def test_opus_spends_the_bits_it_is_given():
    wave = bursts()
    low, high = len(augment.coded(wave, 12)), len(augment.coded(wave, 32))
    assert 0.6 * 12000 * 3 / 8 < low < 1.4 * 12000 * 3 / 8
    assert high > 1.8 * low
    heard = {kbps: augment.opus(wave, kbps) for kbps in (12, 32)}
    loud = slice(round(0.5 * RATE), round(0.7 * RATE))
    assert not np.array_equal(heard[12], heard[32])
    assert all(db(one[loud]) == pytest.approx(db(wave[loud]), abs=3) for one in heard.values())
    # A burst lies where it lay, to the sample: the decoder drops what the encoder put before the wave.
    lags = np.correlate(heard[32][loud], wave[loud.start - 240 : loud.stop + 240], "valid")
    assert abs(int(lags.argmax()) - 240) <= 24


def test_draw_gives_every_step_at_its_probability_and_within_its_range():
    table = CFG["processed"]
    chains = [augment.draw(seed, table) for seed in range(2000)]
    assert chains[:50] == [augment.draw(seed, table) for seed in range(50)]
    assert len({str(chain) for chain in chains}) > 1900
    for chain in chains:
        names = [step["step"] for step in chain]
        assert names == [name for name in augment.STEPS if name in names] and "level" in names
    for name in ("voice", "silence", "tone", "gate", "band", "opus"):
        count = sum(any(step["step"] == name for step in chain) for chain in chains)
        assert count == pytest.approx(2000 * table[name], abs=80)
    steps = [step for chain in chains for step in chain]
    low, high = (2 ** (semitones / 12) for semitones in table["pitch_semitones"])
    assert all(low - 1e-4 <= step["pitch"] <= high + 1e-4 for step in steps if step["step"] == "voice")
    assert all(table["tract"][0] <= step["tract"] <= table["tract"][1] for step in steps if step["step"] == "voice")
    assert all(-35 <= step["dbfs"] <= -10 for step in steps if step["step"] == "level")
    assert all(step["dbfs"] <= -55 for step in steps if step["step"] == "tone")
    assert {tuple(step["hz"]) for step in steps if step["step"] == "band"} == {tuple(b) for b in table["bands_hz"]}
    assert {step["kbps"] for step in steps if step["step"] == "opus"} == set(range(12, 33))
    assert not any(step["step"] == "voice" for seed in range(200) for step in augment.draw(seed, CFG["real"]))


def test_process_is_a_function_of_its_seed():
    wave, spans = bursts(), [(round(s * RATE), round((s + 0.2) * RATE)) for s in BURSTS]
    table = CFG["processed"] | {"opus": 0.0, "tone": 1.0}  # the tone is drawn with the seed too
    one, chain = augment.process(wave, spans, 7, table)
    two, same = augment.process(wave, spans, 7, table)
    other, _ = augment.process(wave, spans, 8, table)
    assert chain == same and np.array_equal(one, two) and not np.array_equal(one, other)
    assert one.dtype == np.float32 and len(one) == len(wave) and np.abs(one).max() <= 1.0
    assert chain == augment.draw(7, table)
    assert starts(one) == pytest.approx(list(BURSTS), abs=0.012)


def test_pauses_change_neither_the_chain_nor_a_channel_whose_chain_has_no_step_silence():
    wave, at = bursts(), lambda second: round(second * RATE)
    turn, pause, table, silenced = [(at(0.5), at(1.6))], [(at(0.7), at(1.4))], CFG["processed"] | {"opus": 0.0}, 0
    wave[at(0.75) : at(1.35)] += 0.01 * np.random.default_rng(1).standard_normal(at(1.35) - at(0.75))  # hushed
    for seed in range(40):
        out, chain = augment.process(wave, turn, seed, table, seed % 2 == 1, pause)
        before, drawn = augment.process(wave, turn, seed, table, seed % 2 == 1)  # the path without pauses
        assert (
            chain == drawn == [step for step in augment.draw(seed, table) if seed % 2 == 0 or step["step"] != "voice"]
        )
        has = any(step["step"] == "silence" for step in chain)
        assert np.array_equal(out, before) != has
        silenced += has
    assert 3 <= silenced <= 20


def test_a_record_with_a_pause_that_sounds_has_no_step_silence_and_its_other_steps_stay():
    wave, turn, table, left = bursts(), [(round(0.5 * RATE), round(1.6 * RATE))], CFG["processed"] | {"opus": 0.0}, 0
    for seed in range(40):
        drawn = augment.process(wave, turn, seed, table, seed % 2 == 1)[1]  # the chain of a record without pauses
        out, chain = augment.process(wave, turn, seed, table, seed % 2 == 1, None)  # `quiet_pauses`: one sounds
        assert chain == [step for step in drawn if step["step"] != "silence"]
        assert np.array_equal(out, augment.apply(wave, chain, turn, seed, seed % 2 == 1))
        left += len(drawn) - len(chain)
    assert 3 <= left <= 20


def test_a_tone_lies_at_its_level_under_the_whole_channel():
    wave, spans = bursts(), [(round(s * RATE), round((s + 0.2) * RATE)) for s in BURSTS]
    out = augment.apply(wave, [{"step": "silence"}, {"step": "tone", "dbfs": -60.0}], spans, 3)
    assert db(out[: round(0.35 * RATE)]) == pytest.approx(-60.0, abs=1.5)


def test_apply_refuses_a_step_it_does_not_know():
    with pytest.raises(ValueError, match="no step 'reverb'"):
        augment.apply(bursts(), [{"step": "reverb"}], [], 0)


def test_a_channel_with_the_agents_echo_keeps_the_echo_unshifted_and_is_levelled_on_the_users_speech():
    noise = np.random.default_rng(0).standard_normal(9 * RATE).astype(np.float32)
    channel = np.zeros(9 * RATE, np.float32)
    channel[RATE : 2 * RATE] = 0.1 * noise[RATE : 2 * RATE]  # the user, 1 s at -20 dBFS
    channel[3 * RATE :] = 0.01 * noise[3 * RATE :]  # the echo of a long answer, 6 s at -40 dBFS
    spans = [(RATE, 2 * RATE)]
    table = CFG["processed"] | {"voice": 1.0, "silence": 0.0, "tone": 0.0, "gate": 0.0, "band": 0.0, "opus": 0.0}
    for seed in range(5):
        wave, chain = augment.process(channel, spans, seed, table, True)
        assert chain == [step for step in augment.draw(seed, table) if step["step"] != "voice"]
        target = chain[0]["dbfs"]
        assert augment.speech_dbfs(wave[RATE : 2 * RATE]) == pytest.approx(target, abs=0.3)
        plain, drawn = augment.process(channel, spans, seed, table)  # a channel without the echo: as before
        assert drawn == augment.draw(seed, table) and drawn[0]["step"] == "voice"
    measured = augment.levelled(channel, -30.0)  # on the whole channel the echo counts as speech
    assert augment.speech_dbfs(measured[RATE : 2 * RATE]) > -30.0 + 6.0
