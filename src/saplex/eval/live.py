"""E11 on the stack that is served (docs/spec/06-evaluation.md): what a visitor's microphone sends in a
conversation of several questions, and the score of such a conversation from its debug recording
(`saplex.serve.recordings`), which has what the engine heard and said.

`scripts/check_live.py` holds the conversations: a client of the worker (level 2) and the page in a browser
(level 3). Nothing here needs a GPU, a network or a browser.
"""

import json
import wave
from pathlib import Path

import numpy as np

from saplex.eval import scoring
from saplex.serve.relay import MIC_PEAK, SPEECH_PEAK, TURN

RATE = 24000
PACKET, FRAME = 480, 1920  # samples of a mic packet (20 ms) and of a frame of the engine (80 ms)
LEAD_S = 1.0  # silence before the first question
QUIET_S = 1.5  # closed loop: the next question starts this long behind the last sound of the agent
WAIT_S = 7.0  # or this long behind a question that the agent said nothing to
LONG_S = 20.0  # and at the latest this long behind a question whose answer does not end
PAUSE = 25  # frames: quiet of the user that is shorter, 2 s, is inside a turn of a recording
NOISE_DBFS = -68.0  # RMS of the noise of a room under a microphone


def noise(seconds: float, seed: int, dbfs: float = NOISE_DBFS) -> np.ndarray:
    """Pink noise of `seconds` at the RMS `dbfs`, as float samples at 24 kHz."""
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(round(seconds * RATE)))
    spectrum[1:] /= np.sqrt(np.arange(1, spectrum.size))
    pink = np.fft.irfft(spectrum)
    return (pink / np.sqrt((pink**2).mean()) * 10 ** (dbfs / 20)).astype(np.float32)


class Visitor:
    """The microphone of a visitor who asks the `clips`, float samples at 24 kHz, one after the other, in the
    closed loop of E11: `packet` gives the next 20 ms, and `hears` is told of every packet of the agent. `room`,
    float samples that repeat, lies under everything; without it there is digital silence around the questions,
    as behind a noise suppression. `turns` has the first and the last sample of every question so far."""

    def __init__(self, clips, room=None):
        self.clips, self.room = list(clips), room
        self.sent = self.asked = 0  # packets, questions
        self.speaking, self.at, self.ended, self.spoke = None, 0, None, None
        self.turns = []

    def hears(self, loud: bool) -> None:
        """A packet of the agent has come; `loud` says whether it is audible."""
        if loud and self.speaking is None:
            self.spoke = self.sent

    def due(self) -> bool:
        """Whether the next question starts now (or, behind the last one, the conversation ends)."""
        if self.ended is None:
            return self.sent * PACKET >= LEAD_S * RATE
        since, quiet = ((self.sent - last) * PACKET / RATE for last in (self.ended, self.spoke or self.ended))
        return since > LONG_S or (quiet > QUIET_S if self.spoke else since > WAIT_S)

    def packet(self) -> np.ndarray | None:
        """The next mic packet as int16 samples; None when the conversation is over."""
        first = self.sent * PACKET
        if self.speaking is None and self.due():
            if self.asked == len(self.clips):
                return None
            self.speaking, self.at, self.spoke = self.clips[self.asked], 0, None
            self.asked += 1
            self.turns.append([first, None])
        out = np.zeros(PACKET, np.float32)
        if self.room is not None:
            out += self.room[np.arange(first, first + PACKET) % self.room.size]
        if self.speaking is not None:
            part = self.speaking[self.at : self.at + PACKET]
            out[: part.size] += part
            self.at += PACKET
            if self.at >= self.speaking.size:
                self.speaking, self.ended, self.turns[-1][1] = None, self.sent, first + part.size - 1
        self.sent += 1
        return np.clip(np.rint(out * 32768), -32768, 32767).astype(np.int16)


def recorded(folder) -> dict:
    """The conversation of the debug recording in `folder` as a trace of E11 (`saplex.eval.chain.e11`): `turns`,
    the first and the last frame of every turn of the user as the engine heard it (speech of TURN frames or more;
    quiet of less than PAUSE frames is inside a turn), and `loud`, whether the agent's frame was audible. Also
    `quiet_dbfs`, the RMS of the user's channel outside the turns (-120: digital silence), and `peak_dbfs`, its
    peak."""
    with wave.open(str(Path(folder, "stereo.wav"))) as file:
        raw = np.frombuffer(file.readframes(file.getnframes()), np.int16).astype(np.float32) / 32768
    frames = raw.reshape(-1, 2)[: raw.size // 2 // FRAME * FRAME].reshape(-1, FRAME, 2)
    peaks = np.abs(frames).max(axis=1)
    turns = []
    for frame in np.flatnonzero(peaks[:, 0] > MIC_PEAK).tolist():
        if turns and frame - turns[-1][1] <= PAUSE:
            turns[-1][1] = frame
        else:
            turns.append([frame, frame])
    turns = [turn for turn in turns if turn[1] - turn[0] + 1 >= TURN]
    inside = np.zeros(len(frames), bool)
    for first, last in turns:
        inside[first : last + 1] = True
    rest = frames[~inside, :, 0]
    quiet = float(np.sqrt((rest**2).mean())) if rest.size else 0.0
    levels = [quiet, float(peaks[:, 0].max(initial=0.0))]
    quiet, peak = (round(20 * float(np.log10(max(level, 1e-6))), 1) for level in levels)
    loud = (peaks[:, 1] > SPEECH_PEAK).astype(int).tolist()
    return {"turns": turns, "loud": loud, "quiet_dbfs": quiet, "peak_dbfs": peak}


def said(turns, tokens) -> list[str]:
    """The text of the agent by the turn of the user it came behind (the first entry: before the first turn).
    `tokens` are the `token` messages of the relay, each with its `frame` and its `text`."""
    out = [""] * (len(turns) + 1)
    for token in tokens:
        out[sum(first <= token["frame"] for first, _ in turns)] += token["text"]
    return out


def capture(check, clips, gap_s: float, wait_s: float) -> np.ndarray:
    """What a fake microphone plays to the page, as int16 samples at 24 kHz: `check`, a clip for the microphone
    check of the page, `wait_s` of silence in which the visitor starts the session, then the `clips` with `gap_s`
    of silence behind each."""
    gaps = [np.zeros(round(seconds * RATE), np.float32) for seconds in (wait_s, gap_s)]
    track = np.concatenate([check, gaps[0]] + [part for clip in clips for part in (clip, gaps[1])])
    return np.clip(np.rint(track * 32768), -32768, 32767).astype(np.int16)


def tokens(messages) -> list[dict]:
    """The `token` messages among the text messages of a relay."""
    told = (json.loads(message) for message in messages if isinstance(message, str))
    return [one for one in told if one.get("type") == "token"]


def answered(trace) -> list:
    """For every turn of the trace: the audible delay of its answer in seconds, or None."""
    found = scoring.answers(trace["turns"], trace["loud"])
    return [None if at is None else round(scoring.SECONDS * (at - end - 1), 2) for end, at, _ in found]
