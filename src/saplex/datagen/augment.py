"""Processing of a user's channel (docs/spec/03-data-pipeline.md, "User side"): other voices and other lines than
the one generator and the clean line of the synthetic records.

Every step takes a wave (float, mono, 24 kHz) and returns one of the same length in which a sound stays where it
was, so the frames of a record keep their labels: `voice` (pitch and vocal tract), `levelled`, `silenced` and the
room tone (the background), `gated` (what a noise suppressor leaves), `band` and `opus`. `draw` draws a chain of
them from a seed and a table of `configs/data/user_side.toml`, `process` applies it and returns the chain, which a
record keeps in `meta.gen`. `speed` alone changes the length: it is for a clip before a timeline is composed.
`echo` is the agent's voice from a loudspeaker as the user's microphone hears it (M7-C8).
"""

import random
import subprocess

import numpy as np

from saplex.datagen.timeline import RATE, room_tone

WINDOW, HOP = 1024, 256  # samples of a window of the spectra, and from one window to the next
HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WINDOW) / WINDOW)).astype(np.float32)
LIFTER = 30  # quefrencies of a spectral envelope: 1.25 ms, below the period of a voice
LIMIT = 10.0  # the most by which a bin is raised or lowered to move the envelope
FRAME = 480  # samples over which a level is measured: 20 ms
RANGE = 30.0  # dB below its loudest frame down to which a frame of a wave is speech
OVER = 3.0  # times the noise floor of a bin below which the gate closes
MARGIN, RAMP = 0.1, 0.01  # s around a span of speech that `silenced` keeps, and s of its fade
STEPS = ("voice", "level", "silence", "tone", "gate", "band", "opus")  # the order of a chain


def spectra(wave) -> np.ndarray:
    """The short-time spectra of `wave`, [windows, WINDOW / 2 + 1]: a window of silence stands before the wave."""
    padded = np.pad(np.asarray(wave, np.float32), (WINDOW, WINDOW + -len(wave) % HOP))
    return np.fft.rfft(np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP] * HANN, axis=1)


def sounded(spec, start, length) -> np.ndarray:
    """The wave of the spectra `spec` (as `spectra` gives them), `length` samples from the sample `start` on."""
    frames = np.fft.irfft(spec, WINDOW, axis=1) * HANN
    out = np.zeros((len(frames) + WINDOW // HOP) * HOP + length)
    for k in range(WINDOW // HOP):  # the windows of every fourth step do not overlap
        part = frames[k :: WINDOW // HOP]
        out[k * HOP : k * HOP + part.size] += part.ravel()
    return (out[start : start + length] / 1.5).astype(np.float32)  # the squared windows of four steps sum to 1.5


def stretched(wave, rate) -> np.ndarray:
    """`wave` said `rate` times as fast at the same pitch (a phase vocoder), round(len(wave) / rate) samples."""
    spec = spectra(wave)
    steps = np.arange(0, len(spec) - 1, rate)
    steps = steps[steps < len(spec) - 1]  # rounding can give `np.arange` one step more, on the last spectrum
    index, part = steps.astype(int), (steps % 1)[:, None]
    size = (1 - part) * np.abs(spec[index]) + part * np.abs(spec[index + 1])
    turn = 2 * np.pi * HOP * np.arange(spec.shape[1]) / WINDOW  # of the phase of a bin over one step
    more = np.angle(spec[index + 1]) - np.angle(spec[index]) - turn
    more -= 2 * np.pi * np.round(more / (2 * np.pi))
    phase = np.angle(spec[0]) + np.cumsum(np.vstack([np.zeros_like(turn), (turn + more)[:-1]]), axis=0)
    return sounded(size * np.exp(1j * phase), round(WINDOW / rate), round(len(wave) / rate))


def speed(clip, rate) -> np.ndarray:
    """The clip said `rate` times as fast. Its length changes: a time t of the clip becomes t / rate, so this is
    for a clip before a timeline is composed and never for a channel of a record."""
    return stretched(clip, rate)


def resampled(wave, length) -> np.ndarray:
    """`wave` played in `length` samples: faster and higher if that is fewer."""
    spec, bins = np.fft.rfft(wave), length // 2 + 1
    kept = np.zeros(bins, complex)
    kept[: min(bins, len(spec))] = spec[:bins]
    return np.fft.irfft(kept, length) * (length / len(wave))


def envelope(size) -> np.ndarray:
    """The spectral envelope of the magnitudes `size` [windows, bins]: what the first LIFTER quefrencies say."""
    cepstrum = np.fft.irfft(np.log(size + 1e-8), axis=1)
    cepstrum[:, LIFTER:-LIFTER] = 0
    return np.exp(np.fft.rfft(cepstrum, axis=1).real)


def voice(wave, pitch, tract) -> np.ndarray:
    """`wave` with its pitch `pitch` times as high and its formants `tract` times as high (a vocal tract that
    much shorter), each without the other: the pitch moves with a stretch and a resampling, and the envelope
    of every window is then laid where `tract` puts that of `wave`."""
    moved = wave if pitch == 1 else resampled(stretched(wave, 1 / pitch), len(wave))
    spec = spectra(moved)
    old = envelope(np.abs(spectra(wave)))
    at = np.minimum(np.arange(old.shape[1]) / tract, old.shape[1] - 1)
    low, part = at.astype(int), at % 1
    wanted = (1 - part) * old[:, low] + part * old[:, np.minimum(low + 1, old.shape[1] - 1)]
    change = np.clip(wanted / envelope(np.abs(spec)), 1 / LIMIT, LIMIT)
    return sounded(spec * change, WINDOW, len(wave))


def speech_dbfs(wave) -> float | None:
    """The level of the speech in `wave` in dBFS: of its frames within RANGE dB of the loudest. None if nothing
    sounds."""
    power = np.mean(np.square(wave[: len(wave) // FRAME * FRAME].reshape(-1, FRAME), dtype=np.float64), axis=1)
    if not power.size or power.max() <= 0:
        return None
    return float(10 * np.log10(power[power > power.max() * 10 ** (-RANGE / 10)].mean()))


def levelled(wave, dbfs, spans=None) -> np.ndarray:
    """`wave` with its speech at `dbfs` dBFS, measured on the samples of `spans` (first, behind the last) where
    they are given. A peak above full scale is clipped, as a microphone set too loud clips it."""
    level = speech_dbfs(np.concatenate([wave[start:end] for start, end in spans]) if spans else wave)
    if level is None:
        return wave
    return np.clip(wave * 10 ** ((dbfs - level) / 20), -1.0, 1.0)


def silenced(wave, spans, pauses=()) -> np.ndarray:
    """`wave` with digital silence outside `spans`, the (first, behind the last) samples of what the user says,
    and inside `pauses`, the quiet pauses within them (`user_side.quiet_pauses`: from behind the frame in which the
    speech before a pause ends): what a line gives that sends nothing while nobody speaks. MARGIN s around a span
    and inside either edge of a pause stay, with a fade: a pause of 2 MARGIN s or less stays whole."""
    keep, edge = np.zeros(len(wave), np.float32), round(MARGIN * RATE)
    for start, end in spans:
        keep[max(0, start - edge) : end + edge] = 1.0
    for start, end in pauses:
        keep[start + edge : max(0, end - edge)] = 0.0
    fade = np.hanning(round(RAMP * RATE) + 2)[1:-1]
    return wave * np.convolve(keep, fade / fade.sum(), "same").astype(np.float32)


def gated(wave, depth) -> np.ndarray:
    """`wave` as a noise suppressor leaves it: every bin of every window is lowered, by `depth` dB at the most,
    the nearer it is to the noise floor of its frequency (the fifth of the windows that sound least)."""
    spec = spectra(wave)
    size = np.abs(spec)
    sounding = size.sum(axis=1) > 1e-6
    if not sounding.any():
        return wave
    noise = np.percentile(size[sounding], 20, axis=0)
    gain = np.maximum(1 - (OVER * noise / np.maximum(size, 1e-12)) ** 2, 10 ** (depth / 20))
    gain[1:-1] = (gain[:-2] + gain[1:-1] + gain[2:]) / 3  # over three windows: no bin opens for one alone
    return sounded(spec * gain, WINDOW, len(wave))


def band(wave, low, high) -> np.ndarray:
    """`wave` between `low` and `high` Hz (300 to 3,400: the telephone), without a shift in time."""
    spec, freqs = np.fft.rfft(wave), np.fft.rfftfreq(len(wave), 1 / RATE)
    rise = np.clip((freqs - 0.8 * low) / (0.2 * low), 0, 1) if low else np.ones(len(freqs))
    fall = np.clip((1.1 * high - freqs) / (0.1 * high), 0, 1)
    return np.fft.irfft(spec * np.sin(0.5 * np.pi * rise) ** 2 * np.sin(0.5 * np.pi * fall) ** 2, len(wave))


def echo(agent, rng, cfg) -> tuple[np.ndarray, dict]:
    """The agent's channel `agent` as the user's microphone hears it from a loudspeaker, and what was drawn for it
    with the numpy Generator `rng` from `cfg` (`[echo]` of the timeline table): through a room whose reverberation
    falls by 60 dB in `room_s` (white noise that decays, between `hz` by `band`), with `db` dB less energy than the
    agent and `delay_s` behind it (the round trip and the buffer of a call). Nothing before the agent sounds."""
    drawn = {name: round(rng.uniform(*cfg[name]), 3) for name in ("delay_s", "room_s", "db")}
    time = np.arange(round(drawn["room_s"] * RATE)) / RATE
    response = band(rng.standard_normal(len(time)) * np.exp(-6.9 * time / drawn["room_s"]), *cfg["hz"])
    size = len(agent) + len(response)  # no wrap of the reverberation
    wet = np.fft.irfft(np.fft.rfft(agent, size) * np.fft.rfft(response, size), size)
    gain = np.sqrt(np.sum(agent**2) / (np.sum(wet**2) or 1.0)) * 10 ** (drawn["db"] / 20)
    shift = round(drawn["delay_s"] * RATE)
    leak = np.zeros(len(agent), np.float32)
    leak[shift:] = gain * wet[: len(agent) - shift]
    return leak, drawn


def ffmpeg(arguments, data) -> bytes:
    command = ["ffmpeg", "-v", "error", *arguments, "-"]
    return subprocess.run(command, input=data, check=True, capture_output=True).stdout


def coded(wave, kbps) -> bytes:
    """`wave` as an Ogg stream of Opus at `kbps` kbit/s (ffmpeg with libopus)."""
    raw = ["-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", "-"]
    how = ["-c:a", "libopus", "-b:a", f"{kbps}k", "-application", "voip", "-f", "ogg"]
    return ffmpeg(raw + how, np.asarray(wave, "<f4").tobytes())


def opus(wave, kbps) -> np.ndarray:
    """`wave` after a round trip through Opus at `kbps` kbit/s. The decoder drops what the encoder put before
    the first sample; the last packet may give some samples more, which are cut."""
    heard = ffmpeg(["-i", "-", "-f", "f32le", "-ar", str(RATE), "-ac", "1"], coded(wave, kbps))
    out = np.zeros(len(wave), np.float32)
    samples = np.frombuffer(heard, "<f4")[: len(wave)]
    out[: len(samples)] = samples
    return out


def draw(seed, cfg) -> list[dict]:
    """A chain for one channel, drawn with `seed` from a table of `configs/data/user_side.toml`: its steps in the
    order of STEPS, each with its numbers. A step is in the chain with the probability that the table gives its
    name (`level`: always), and its numbers lie in the range of the table."""
    rng, chain = random.Random(f"user-side:{seed}"), []
    for step in STEPS:
        if step != "level" and rng.random() >= cfg.get(step, 0.0):
            continue
        if step == "voice":
            pitch, tract = 2 ** (rng.uniform(*cfg["pitch_semitones"]) / 12), rng.uniform(*cfg["tract"])
            chain.append({"step": step, "pitch": round(pitch, 4), "tract": round(tract, 4)})
        elif step == "level":
            chain.append({"step": step, "dbfs": round(rng.uniform(*cfg["level_dbfs"]), 1)})
        elif step == "tone":
            chain.append({"step": step, "dbfs": round(rng.uniform(*cfg["tone_dbfs"]), 1)})
        elif step == "gate":
            chain.append({"step": step, "depth": round(rng.uniform(*cfg["gate_db"]), 1)})
        elif step == "band":
            chain.append({"step": step, "hz": list(rng.choice(cfg["bands_hz"]))})
        elif step == "opus":
            chain.append({"step": step, "kbps": rng.randint(*cfg["opus_kbps"])})
        else:
            chain.append({"step": step})
    return chain


def apply(wave, chain, spans, seed, echoed=False, pauses=()) -> np.ndarray:
    """`wave` after the steps of `chain` (see `draw`), float32 of the same length and within full scale. `spans`
    are the samples of what the user says and `pauses` the quiet pauses within them (see `silenced`); the room
    tone of a step `tone` is drawn with `seed` and added at the level of the step. A channel with the agent's echo
    (`echoed`) is levelled on `spans`."""
    rng, length = np.random.default_rng(seed), len(wave)
    for step in chain:
        name = step["step"]
        if name == "voice":
            wave = voice(wave, step["pitch"], step["tract"])
        elif name == "level":
            wave = levelled(wave, step["dbfs"], spans if echoed else None)
        elif name == "silence":
            wave = silenced(wave, spans, pauses)
        elif name == "tone":
            wave = wave + room_tone(length, rng, step["dbfs"], step["dbfs"])[0]
        elif name == "gate":
            wave = gated(wave, step["depth"])
        elif name == "band":
            wave = band(wave, *step["hz"])
        elif name == "opus":
            wave = opus(wave, step["kbps"])
        else:
            raise ValueError(f"no step {name!r}: a chain has the steps {STEPS}")
    if len(wave) != length:
        raise ValueError(f"the chain turned {length} samples into {len(wave)}")
    return np.clip(wave, -1.0, 1.0).astype(np.float32)


def process(wave, spans, seed, cfg, echoed=False, pauses=()) -> tuple[np.ndarray, list[dict]]:
    """`wave` after the chain that `draw` gives for `seed` and `cfg`, and that chain. A channel that holds the
    agent's echo (`echoed`, `echo`) has no step `voice`, which would move the echo off the agent's voice, and its
    level is that of the user's own speech (`apply`), not of the echo too. `pauses` as for `apply`; None (a pause
    of the record sounds, `user_side.quiet_pauses`) leaves the step `silence` out, which would mark a turn's end."""
    out = {name for name, left in (("voice", echoed), ("silence", pauses is None)) if left}
    chain = [step for step in draw(seed, cfg) if step["step"] not in out]
    return apply(wave, chain, spans, seed, echoed, pauses or ()), chain
