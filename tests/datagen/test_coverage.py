"""Tests of the coverage sentences without a model: typed texts stand for what the generator writes."""

import json
import sys
import time
from collections import Counter
from types import SimpleNamespace

import pytest
from test_textgen import READINGS, TOKENS, Gemma, Models, Thinker, written

from saplex.cloud import japanese, records, voice_bank
from saplex.datagen import coverage, textgen, voices
from saplex.datagen.filters import ReplySpec

WANTED = {ord(kanji): kanji for kanji in "送届荷品"}
WORDS = {"送": "送ります", "届": "届きます", "荷": "荷物です", "品": "品物です"}


def said(pair, tail="。") -> str:
    """A sentence with the two targets `pair` (ids of WANTED)."""
    return "。".join(WORDS[WANTED[token]] for token in pair) + tail


def test_targets_are_the_kanji_of_the_first_level_and_the_words_of_the_dictionary():
    texts = ["送", "成功", "数据", "个", "人々", "は", "ます", "、送", "成"]
    tokens = dict(enumerate((text.encode() for text in texts), 1)) | {10: "功".encode()[:2], 11: b"abc"}
    # 数据 is Chinese (two words for the dictionary), 个 a kanji of the second level; kana alone is no target.
    assert coverage.targets(tokens) == {1: "送", 2: "成功", 5: "人々", 9: "成"}
    assert coverage.japanese_tokens(tokens) == [1, 2, 3, 4, 5, 6, 7, 8, 9]


def test_assign_asks_first_for_what_is_seen_least_and_for_everything_once_before_twice():
    seen = Counter({ord("送"): 2, ord("届"): 1})
    asked = coverage.assign(WANTED, seen, 4, 7)
    assert asked == coverage.assign(WANTED, seen, 4, 7) and all(len(one) == coverage.EACH for one in asked)
    assert set(asked[0]) == {ord("荷"), ord("品")} and asked[1] == [ord("届"), ord("送")] and asked[2:] == asked[:2]
    assert asked != coverage.assign(WANTED, seen, 4, 8) and coverage.assign(WANTED, seen, 0, 7) == []


def test_ask_names_a_word_and_a_kanji_each_in_its_way():
    content = coverage.ask(["成功", "送"])[0]["content"]
    assert "・「成功」という言葉\n・漢字の「送」が入った言葉\n" in content and content.startswith("音声で話す")


def test_reason_names_why_a_sentence_is_not_kept():
    spec, pair = ReplySpec(TOKENS), [ord("送"), ord("届")]
    ids = Thinker()
    cases = {
        "荷物を送ります。": "",
        "荷物です。": "target",
        "(荷物)を送ります。": "list_or_bracket",
        "送ABC。": "characters",
    }
    assert {text: coverage.reason(text, ids(text)["input_ids"], pair, spec) for text in cases} == cases
    assert coverage.reason(None, None, pair, spec) == "cut"
    assert coverage.reason("送ります。", [1, 2], pair, spec) == "token_ids"


def test_manifest_gives_every_target_its_word_and_its_reading_in_the_sentence():
    text = "明日、荷物を送りますね。"
    rows = coverage.manifest("0003-05", text, Thinker()(text)["input_ids"], WANTED, TOKENS)
    assert rows == [
        {"id": "0003-05", "token": ord("荷"), "target": "荷", "word": "荷物", "reading": "ニモツ", "context": text},
        {"id": "0003-05", "token": ord("送"), "target": "送", "word": "送り", "reading": "オクリ", "context": text},
    ]
    ids = [1, 2, *map(ord, "を送る")]  # あ in two tokens: the target still starts at its character
    assert coverage.manifest("x", "あを送る", ids, WANTED, TOKENS)[0]["word"] == "送る"


def test_coverage_counts_the_wanted_ids_that_occur_often_enough():
    assert coverage.coverage([1, 2, 3], [[1, 1, 2, 9], [1, 9]]) == {"tokens": 3, 1: 2, 3: 1}
    assert coverage.coverage([1, 2, 2], [], least=(1,)) == {"tokens": 2, 1: 0}


def write(count, sentences):
    models = Models([], [])
    models.rows["sentence"] = sentences
    made = coverage.write(Thinker(), Gemma(), TOKENS, WANTED, count, 3, models)
    return *made, models


def test_write_asks_in_rounds_until_it_has_its_sentences(monkeypatch):
    monkeypatch.setitem(READINGS, "三日後", "ミッカゴ")
    first = coverage.assign(WANTED, Counter(), 3, 3000)
    rows = [written(said(first[0])), written("ABCです。"), written(said(first[2]), end=False)]
    seen = Counter(first[0])
    second = coverage.assign(WANTED, seen, 2, 3001)
    assert set(second[0]).isdisjoint(first[0])  # the round asks for the two that no kept sentence holds
    rows += [written("三日後に" + said(second[0])), written(said(first[0]))]  # the second is a twin of the first
    rows += [written("今日は晴れです。"), written(said(second[0], "ね。"))]  # rounds three and four: one each
    kept, fixed, rejects, counts, models = write(3, rows)
    assert [one.display for one, _ in kept] == [said(first[0]), "三日後に" + said(second[0]), said(second[0], "ね。")]
    assert [asked for _, asked in kept][:2] == [first[0], second[0]] and kept[0][0].role == "agent"
    assert kept[1][0].reading.startswith("ミッカゴニ") and kept[1][0].token_ids == [*map(ord, kept[1][0].display)]
    assert fixed == [{"sentence": 1, "span": "三日後", "reading": "ミッカゴ"}]
    assert counts == {"kept": 3, "characters": 1, "cut": 1, "duplicate": 1, "target": 1}
    assert [reject["reason"] for reject in rejects] == ["characters", "cut", "duplicate", "target"]
    assert [len(asked) for step, asked in models.asked if step == "sentence"] == [3, 2, 1, 1]
    assert not models.rows["sentence"]


def test_write_keeps_what_it_has_when_the_deadline_passes():
    first = coverage.assign(WANTED, Counter(), 2, 3000)

    def generate(step, rows, calls=[]):  # noqa: B006 counts the rounds
        calls.append(step)
        if calls.count("sentence") == 2:
            raise TimeoutError
        return [written(said(first[0])), written("ABC")][: len(rows)]

    kept, _, _, counts = coverage.write(Thinker(), Gemma(), TOKENS, WANTED, 2, 3, generate)
    assert len(kept) == 1 and counts == {"kept": 1, "characters": 1}


def test_save_writes_scripts_that_the_records_read(tmp_path, monkeypatch):
    monkeypatch.setattr(coverage, "SENTENCES", 2)
    texts = ["荷物を送ります。", "三日後に届きます。", "品物です。"]
    kept = [(textgen.Utterance("agent", text, "カナ", [*map(ord, text)], "statement", ""), []) for text in texts]
    out = tmp_path / "run7"
    out.mkdir()
    fixed = [{"sentence": 1, "span": "三日後", "reading": "ミッカゴ"}]
    coverage.save(out, kept, fixed, WANTED, TOKENS, {"run": "run7"}, [{"reason": "cut"}])
    assert sorted(path.name for path in (out / "scripts").iterdir()) == ["run7-0000.jsonl", "run7-0001.jsonl"]
    rows = voice_bank.lines(out, 10**9)
    assert [(row["id"], row["role"], row["display"]) for row in rows] == [
        ("0000-00", "agent", texts[0]),
        ("0000-01", "agent", texts[1]),
        ("0001-00", "agent", texts[2]),
    ]
    assert rows[1]["text"].startswith("みっかご") and rows[1]["ids"] == [*map(ord, texts[1])]
    listed = [json.loads(line) for line in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(row["id"], row["target"], row["word"]) for row in listed] == [
        ("0000-00", "荷", "荷物"),
        ("0000-00", "送", "送り"),
        ("0000-01", "届", "届き"),
        ("0001-00", "品", "品物"),
    ]
    assert json.loads((out / "result.json").read_text(encoding="utf-8")) == {"run": "run7"}
    listed = json.loads((out / "targets.json").read_text(encoding="utf-8"))
    assert listed["targets"] == {str(token): text for token, text in WANTED.items()} and 12354 in listed["vocabulary"]
    listed = {"targets": listed["targets"] | {"7": "荷物"}, "vocabulary": [*map(ord, "荷物を送届品あ")]}
    (out / "targets.json").write_text(json.dumps(listed), "utf-8")
    assert coverage.render(out).splitlines() == [
        "| Tokens of the thinker in 3 sentences | Tokens | In a sentence | In three |",
        "| --- | --- | --- | --- |",
        "| Kanji of the first level | 4 | 4 (100.0%) | 0 (0.0%) |",
        "| Words with a kanji | 1 | 0 (0.0%) | 0 (0.0%) |",
        "| All | 7 | 6 (85.7%) | 0 (0.0%) |",
        "",
        "0 (0.0%) of the kanji are heard in words with two readings or more.",
    ]
    assert "| Kanji of the first level | 4 | 2 (50.0%) | 0 (0.0%) |" in coverage.render(out, {"0000-00"})
    registry = {name: voices.Voice(name, "声。", int(name[1:]), "参照。", "ref.wav") for name in ("a000", "u000")}
    made, cells, dialogues = records.plan(rows, registry, 9)
    assert [who["id"] for who in made] == ["a000"] and list(dialogues) == ["0000", "0001"]


def test_run_writes_with_the_generator_alone_and_reports_what_is_covered(tmp_path, monkeypatch):
    seeded, asked, commits = [], [], []
    torch = SimpleNamespace(manual_seed=seeded.append, cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(textgen, "verify", lambda lock: asked.append(lock))
    monkeypatch.setattr(japanese, "vocabulary", lambda: TOKENS)
    monkeypatch.setattr(japanese, "tokenizer", lambda: Thinker())
    monkeypatch.setattr(textgen, "load_simulator", lambda stand_in: ("gemma", Gemma()))
    monkeypatch.setattr(coverage, "targets", lambda tokens: WANTED)
    first = coverage.assign(WANTED, Counter(), 2, 5000)

    def generate(model, tok, rows, **settings):
        asked.append((model, settings["max_new_tokens"], settings["do_sample"], len(rows)))
        return [written(said(pair)) for pair in first][: len(rows)]

    monkeypatch.setattr(japanese, "generate", generate)
    out = tmp_path / "run1"
    out.mkdir()
    result = coverage.run(out, lambda: commits.append(1), time.time() + 60, "lock", 2, 5, False)
    assert asked == ["lock", ("gemma", 72, True, 2)] and commits == [1] and seeded == [5_000_001]
    assert result["sentences"] == 2 and result["counts"] == {"kept": 2}
    assert result["coverage"]["kanji"] == {"tokens": 4, 1: 4, 3: 0} and result["coverage"]["words"]["tokens"] == 0
    assert result["coverage"]["vocabulary"][1] == len({c for pair in first for c in said(pair)})
    assert result["steps"]["sentence"]["rows"] == 2 and len(list((out / "scripts").iterdir())) == 1
    assert json.loads((out / "result.json").read_text(encoding="utf-8"))["coverage"]["kanji"] == {
        "tokens": 4,
        "1": 4,
        "3": 0,
    }


def test_the_text_job_takes_its_attempt_and_the_entry_bounds_it(tmp_path, monkeypatch, capsys):
    script = pytest.importorskip("make_coverage")  # needs the extra `cloud`, which make setup does not install
    calls = []
    monkeypatch.setattr(script.volume, "RUNS_MOUNT", str(tmp_path))
    monkeypatch.setattr(script, "runs", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(script.coverage, "run", lambda *args: calls.append(args) or {"run": "run2"})
    with pytest.raises(TimeoutError):
        script.text_job.local("run1", time.time() - 1, 64, 0)
    assert calls == [] and (tmp_path / "M1-10" / "run1" / "attempt").exists()
    deadline = time.time() + 60
    assert script.text_job.local("run2", deadline, 64, 3) == {"run": "run2"}
    assert calls[0][0] == tmp_path / "M1-10" / "run2" and calls[0][2:] == (
        deadline,
        "/root/locks/models.json",
        64,
        3,
        False,
    )
    with pytest.raises(RuntimeError, match="attempted before"):
        script.text_job.local("run2", deadline, 64, 3)

    class Job:
        object_id = "fc-1"

        def with_options(self, timeout):
            self.timeout = timeout
            return self

        def spawn(self, *arguments):
            self.arguments = arguments
            return self

        def get(self):
            return {"sentences": 2, "counts": {"kept": 2}, "coverage": {}, "steps": {}, "seconds": {"job": 1800.0}}

    job = Job()
    monkeypatch.setattr(script, "text_job", job)
    script.text.info.raw_f(count=15000, minutes=90)
    assert job.timeout == 6000 and job.arguments[2:] == (15000, 0)
    assert time.time() + 5390 < job.arguments[1] < time.time() + 5401
    out = capsys.readouterr().out.splitlines()
    assert out[0].endswith("function call fc-1, at most $10.23") and out[1].startswith('{"sentences": 2, "counts"')
    assert out[2] == "1800 s, $3.07 at list price"
