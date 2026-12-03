"""Token spec of the agent stream: the 17 tokens added to the Qwen tokenizer (docs/spec/02-stream-format.md)."""

from dataclasses import dataclass

IGNORE = -100  # label value that carries no loss
PMAX = 12  # the largest m of pause_m


@dataclass(frozen=True)
class Spec:
    pad: int
    epad: int
    ss: int
    se: int
    pause: tuple[int, ...]  # pause[m] is the id of pause_m, m = 0..12

    @classmethod
    def from_first_id(cls, first=151676):
        """The 17 consecutive IDs in the order the tokens were added: PAD, EPAD, pause_0..pause_12, SS, SE."""
        pad, epad, *pause, ss, se = range(first, first + PMAX + 5)
        return cls(pad=pad, epad=epad, ss=ss, se=se, pause=tuple(pause))
