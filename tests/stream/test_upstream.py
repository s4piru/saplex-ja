"""Cross-check of the grammar against the state machine of the authors' code (docs/spec/02-stream-format.md, I12).

Run with `pytest -m upstream`: it needs the submodule `third_party/awaken` and torch (README, "Quick start").
Two modules of the submodule are imported from its checkout; nothing is installed from it and no script of it runs.
Deterministic, CPU only.
"""

import random
from collections import Counter
from pathlib import Path

import pytest

from saplex.stream import IGNORE, Feed, Spec, build_agent_turn, replay, to_arrays

pytestmark = pytest.mark.upstream

SPEC = Spec.from_first_id()  # the ids of the released tokenizer, 151676 to 151692
W = list(range(100, 112))  # word pieces
EVERY = [SPEC.pad, SPEC.epad, SPEC.ss, SPEC.se, *SPEC.pause, *W[:3]]  # the 17 tokens and three words
# How often a legal sample is drawn. A silent frame takes the floor 3 times in 10. A speaking frame says a word 90
# times in 113, declares each of the 13 pauses once and yields 10 times, so that forced frames do not fill the run.
WEIGHT = {SPEC.pad: 7, SPEC.se: 3, SPEC.ss: 10} | dict.fromkeys(W[:3], 30) | dict.fromkeys(SPEC.pause, 1)


@pytest.fixture
def thinker(monkeypatch):
    """The modules `engine` and `state_machine` of the authors' package (they import torch and each other only)."""
    monkeypatch.syspath_prepend(Path(__file__).parents[2] / "third_party" / "awaken" / "src")
    from duplexaudio.inference.thinker import engine, state_machine

    return engine, state_machine


def event_feed(state_machine):
    """An `EventFeed` as the released engine holds it before frame 1: built with the settings it ships
    (`events_in_input` feeds SS and SE back as themselves) and then set silent. The forced SS of frame 0 never
    passes through the feed."""
    pause = {p: m for m, p in enumerate(SPEC.pause)}
    feed = state_machine.EventFeed(SPEC.pad, SPEC.epad, pause, SPEC.ss, SPEC.se, events_in_input=True, free_turn=True)
    feed.silent = True
    return feed


def legal_upstream(feed, a):
    """Whether `EventFeed.legal_ids` allows the sample `a`: it names either the legal ids or the illegal ones."""
    mode, ids = feed.legal_ids()
    return a in ids if mode == "restrict" else a not in ids


def test_i12_feed_and_event_feed_give_the_same_frames_for_10000_frames_of_legal_random_samples(thinker):
    _, state_machine = thinker
    rng = random.Random(0)
    ours, theirs = Feed(SPEC), event_feed(state_machine)
    label, fed, kinds = [IGNORE], [SPEC.ss], Counter()  # frame 0
    while len(fed) < 10_000 or ours.pending:  # the run does not stop inside a forced run
        assert (theirs.silent, theirs.pending) == (ours.silent, ours.pending), len(fed)
        if theirs.sampling_now():
            legal = [a for a in EVERY if ours.legal(a)]
            assert legal == [a for a in EVERY if legal_upstream(theirs, a)], len(fed)
            y = rng.choices(legal, [WEIGHT[a] for a in legal])[0]
            x, kind = theirs.commit(y)
            assert x == ours.commit(y), (len(fed), y)
        else:  # a forced frame: the authors' feed pops its queue, ours leaves that to its caller
            y, x, kind = IGNORE, theirs.next_pending(), "pend"
            assert x == ours.pending.pop(0), len(fed)
        label.append(y), fed.append(x)
        kinds[kind] += 1
    assert (theirs.silent, theirs.pending) == (ours.silent, ours.pending)
    assert replay(label, fed, SPEC) == []  # the frames of the authors' machine are legal for our replay
    assert all(p in label for p in SPEC.pause)  # every pause length was declared
    # The frames after frame 0 by the kind the authors' feed gives them; the counts depend on the seed only.
    assert kinds == {"content": 3951, "pause": 538, "pend": 3635, "pad": 995, "se": 443, "ss": 442}


def test_i12_built_timelines_have_no_violation_in_validate_stream(thinker):
    engine, state_machine = thinker
    spec = engine.ThinkerSpec(  # `hidden` and `vocab` are required and not read by `validate_stream`
        pad_id=SPEC.pad,
        epad_id=SPEC.epad,
        sil_start_id=SPEC.ss,
        sil_end_id=SPEC.se,
        pause_ids=SPEC.pause,
        hidden=8,
        vocab=SPEC.se + 1,
    )

    def violations(fed):
        """The call the authors' session makes on the fed stream it recorded."""
        return state_machine.validate_stream(fed, spec, start_silent=False, require_frame0_ss=True)

    assert violations([SPEC.ss, W[0]]) == [(1, W[0], "content token inside a silence (speaking while yielded)")]
    rng = random.Random(1)
    frames = silences = 0
    for _ in range(1000):
        rows, lo = [], 1
        for _ in range(rng.randint(1, 4)):  # a turn may start on the frame after the SS of the turn before it
            n = rng.randint(1, 12)
            real = [lo + rng.randint(2, 20)]
            for _ in range(n - 1):
                real.append(real[-1] + rng.choice([1, 1, 2, 3, 5, 9, 14, 15, 20, 30]))
            cand = {i: rng.choice([1, 2]) for i in range(1, n)}  # with every boundary a candidate, every turn is built
            silence = [rng.random() < 0.5 for _ in range(n)]
            turn, _ = build_agent_turn(W[:n], real, cand, silence, SPEC, lo=lo, long_gap=rng.choice(["ss_se", "chain"]))
            rows += turn
            lo = turn[-1][0] + 1
            silences += [y for _, y, _ in turn].count(SPEC.se) - 1  # the SS ... SE events inside the turn
        _, fed = to_arrays(rows, lo + rng.randint(0, 3), SPEC)
        assert violations(fed) == []
        frames += len(fed)
    assert frames > 100_000 and silences > 500
