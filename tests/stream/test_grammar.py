"""Tests of the token spec and the grammar (docs/spec/02-stream-format.md). Deterministic, CPU only."""

from saplex.stream import PMAX, Spec


def test_from_first_id_yields_17_distinct_consecutive_ids():
    spec = Spec.from_first_id()
    ids = [spec.pad, spec.epad, *spec.pause, spec.ss, spec.se]  # the order in which the tokens were added
    assert len(ids) == 17 and ids == list(range(151676, 151693))
    assert len(spec.pause) == PMAX + 1
    assert Spec.from_first_id(first=1) == Spec(pad=1, epad=2, pause=tuple(range(3, 16)), ss=16, se=17)
