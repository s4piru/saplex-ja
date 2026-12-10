"""Barge-in on the data side (docs/spec/03-data-pipeline.md, "Barge-in on the data side"): where the user speaks
over an agent turn, where the turn yields, and what of it was heard."""

import numpy as np

from saplex.datagen.encode import RATE, SAMPLES
from saplex.datagen.streams import LEAD, Rejection
from saplex.stream import cut_for_barge_in

FADE = 0.03  # s of the fade that ends the clip of every turn
UNHEARD = 2  # tokens fed and not fully voiced that an example may have
LEFT = 3  # tokens of an answer that stay unsaid at least: nobody speaks over its last word


def place(onsets, starts, heard, clip, overlap, rng=None, share=None, lead=0.0) -> tuple[int, tuple[int, int]] | None:
    """The audio facts of a barge-in on a turn of which the user is to hear `heard` tokens: the sample of the
    timeline at which the user starts to speak, and `(u0_f, c_f)` for `cut_for_barge_in`. None if no group starts
    at or behind those tokens.

    The cut time is the sound of the first token of that group, a group boundary: the tokens fed are the tokens
    heard. `onsets` are the seconds of the tokens in the clip, which starts at the sample `clip`; `starts` are the
    first tokens of the groups (`build_stream`), `overlap` the seconds for which both speak.

    A barge-in that the text did not plan (`heard` None) is drawn in the audio (design-plan App. C.3): the group
    is drawn with the numpy Generator `rng` among those at which the user starts, `overlap` + `lead` s before
    it, when the share `share` (lowest, highest) of the tokens has sounded, and which leave LEFT tokens unsaid.
    `lead` is what the user says before the words the agent yields to (an opening); None if no group fits.
    """
    if heard is None:
        said = [sum(onset < onsets[g] - overlap - lead for onset in onsets) / len(onsets) for g in starts]
        fits = [
            g
            for g, part in zip(starts, said, strict=True)
            if 1 <= g <= len(onsets) - LEFT and share[0] <= part <= share[1]
        ]
        if not fits:
            return None
        first = fits[rng.integers(len(fits))]
    else:
        first = next((start for start in starts if start >= max(heard, 1)), None)
        if first is None:
            return None
    c = clip + round(onsets[first] * RATE)
    u0 = c - round((overlap + lead) * RATE)
    return u0, (u0 // SAMPLES, round(c / SAMPLES) - LEAD)


def cut(rows, pcm, clip, onsets, end, spec, over=None):
    """An agent turn as it goes on the timeline: its rows, its clip and `[tokens fed, tokens heard]`; a Rejection
    if it cannot be cut.

    `rows` are the (frame, label, fed) of the turn and `pcm` its clip, which starts at the sample `clip` of the
    timeline; `onsets` are the seconds of its tokens in the clip and `end` those of the end of its speech. With
    `over`, the `(u0_f, c_f)` of `place`, the turn ends where `cut_for_barge_in` says and its clip LEAD frames
    behind that SS. A token is heard if the sound behind it starts no later than the clip ends; more than UNHEARD
    tokens that are fed and not heard reject the turn. With and without `over` the clip ends in a fade of FADE s,
    so the audio does not tell which turns were cut.
    """
    kept, stop = len(onsets), len(pcm)
    if over is not None:
        rows, kept, last = cut_for_barge_in(rows, *over, spec)
        if last is None:
            return Rejection("the user starts before the turn" if rows is None else "the turn ends before the cut")
        stop = min(len(pcm), max(0, (last + LEAD) * SAMPLES - clip)) if kept else 0
    fade = min(stop, round(FADE * RATE))
    pcm = pcm[:stop].copy()
    pcm[stop - fade :] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    ends = [next((later for later in onsets[k + 1 :] if later > onset), end) for k, onset in enumerate(onsets[:kept])]
    heard = sum(round(second * RATE) <= stop + SAMPLES // 2 for second in ends)  # the cut is on a frame
    if kept - heard > UNHEARD:
        return Rejection(f"{kept - heard} tokens fed and not heard")
    return rows, pcm, [kept, heard]
