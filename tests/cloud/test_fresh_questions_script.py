"""Tests of `scripts/fresh_questions.py` that need no provider."""

import json

import pytest

fresh_questions = pytest.importorskip("fresh_questions")  # needs the extra `cloud`


def test_the_statistics_of_the_texts_run_without_the_check(capsys):
    fresh_questions.texts.info.raw_f(count=60, seed=0, check=False)
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["texts"] == 60
