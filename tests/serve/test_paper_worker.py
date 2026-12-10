"""The process that serves the paper engine (`saplex.serve.paper_worker`), with stand-ins for the engine and the
server: neither the authors' environment nor a GPU is here."""

import logging
import re
import sys
import types
from pathlib import Path

import pytest
import tomllib

from saplex.serve import paper_worker

ROOT = Path(__file__).resolve().parents[2]


def test_the_process_opens_the_engine_of_the_profile_and_then_serves_it_with_the_run_of_the_pack_as_revision(
    tmp_path, monkeypatch, capsys
):
    events = []

    heads = []  # the head pack of every engine, when it is opened

    class Engine:
        def open(self):
            heads.append(self.head_pack)
            events.append("open")

        def token_text(self, token):
            return f"<{token}>"

    def served(profile, watch, record, head):
        events.append(("engine", profile, watch, record, head))
        return Engine()

    def run(app, **how):
        events.append(("serve", app, how))

    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=run))
    monkeypatch.setattr(paper_worker.paper_ja, "served", served)
    monkeypatch.setattr(paper_worker, "worker_app", lambda engine, revision, token_text: (revision, token_text(7)))
    profile = tmp_path / "serve" / "profile.yaml"  # as in configs/serve, with configs/persona_ja.txt beside
    profile.parent.mkdir()
    profile.write_text("thinker:\n  ckpt: /runs/M4-03/20261208T000000Z/checkpoints/thinker/model.pt\n")
    for name in ("SAPLEX_RECORD", "SAPLEX_OPEN", "SAPLEX_HEAD"):
        monkeypatch.delenv(name, raising=False)
    try:
        paper_worker.main(str(profile), "8000")
        # The owner's sessions in a closed deployment are kept, with the frame log; an open one does not start.
        monkeypatch.setenv("SAPLEX_RECORD", "1")
        paper_worker.main(str(profile), "8000")
        monkeypatch.setenv("SAPLEX_OPEN", "1")
        with pytest.raises(ValueError, match="records nobody"):
            paper_worker.main(str(profile), "8000")
        # With a head pack the engine has its head, with the persona beside the profile, and offers the choice.
        monkeypatch.setenv("SAPLEX_RECORD", "0")
        monkeypatch.setenv("SAPLEX_HEAD", str(tmp_path / "pack.pt"))
        (tmp_path / "persona_ja.txt").write_text("話し相手です。\n", encoding="utf-8")
        # An open deployment does not start with a head LoRA that is provisional, or of a run that does not say.
        for result in (None, '{"provisional": true}', '{"reached": 1000}'):
            if result:
                (tmp_path / "result.json").write_text(result, encoding="utf-8")
            with pytest.raises(ValueError, match="a provisional head LoRA is never served by an open deployment"):
                paper_worker.main(str(profile), "8000")
        (tmp_path / "result.json").write_text('{"provisional": false}', encoding="utf-8")
        paper_worker.main(str(profile), "8000")
        (tmp_path / "result.json").unlink()
        monkeypatch.setenv("SAPLEX_OPEN", "0")  # a closed one serves it: the owner's tests
        paper_worker.main(str(profile), "8000")
    finally:
        logging.getLogger("saplex").handlers.clear()
        for name in ("saplex.serve.gateway", "saplex.serve.relay"):
            logging.getLogger(name).setLevel(logging.NOTSET)

    how = {"host": "0.0.0.0", "port": 8000, "access_log": False, "log_level": "warning", "lifespan": "off"}
    served = ["open", ("serve", ("M4-03/20261208T000000Z", "<7>"), how | {"ws_max_size": 1024})]
    assert events == [
        ("engine", str(profile), False, None, None),
        *served,
        ("engine", str(profile), True, "/recordings", None),
        *served,
        *[("engine", str(profile), False, None, "話し相手です。"), *served] * 2,
    ]
    assert heads == [None, None, str(tmp_path / "pack.pt"), str(tmp_path / "pack.pt")]
    assert capsys.readouterr().out.startswith("cold start: the engine is open at ")


@pytest.mark.parametrize("name", ["profile_ja.yaml", "profile_ja_live.yaml"])
def test_the_profiles_of_the_repository_name_a_run_of_the_pack(name):
    text = (ROOT / "configs" / "serve" / name).read_text(encoding="utf-8")
    found = re.search(paper_worker.PACK, text)
    assert re.fullmatch(r"M\d\w*-\d+/\d{8}T\d{6}Z", found.group(1))
    assert text.count(f"/runs/{found.group(1)}/") == text.count("/runs/")  # every file of the profile is of that run


def test_the_served_profile_is_that_of_the_evaluations_with_the_room_tone_of_stage_4():
    yaml = pytest.importorskip("yaml")
    measured, served = (
        yaml.safe_load((ROOT / "configs" / "serve" / name).read_text(encoding="utf-8"))
        for name in ("profile_ja.yaml", "profile_ja_live.yaml")
    )
    assert measured.pop("description") != served.pop("description")
    assert measured["frontend"].pop("floor_bands") == []  # the records of an evaluation have their own room tone
    timeline = tomllib.loads((ROOT / "configs" / "data" / "timeline.toml").read_text(encoding="utf-8"))
    assert served["frontend"].pop("floor_bands") == [[*timeline["room_tone_dbfs"]["stage4b"], 1.0]]
    assert measured == served
