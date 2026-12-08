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

    class Engine:
        def open(self):
            events.append("open")

        def token_text(self, token):
            return f"<{token}>"

    def served(profile):
        events.append(("engine", profile))
        return Engine()

    def run(app, **how):
        events.append(("serve", app, how))

    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=run))
    monkeypatch.setattr(paper_worker.paper_ja, "served", served)
    monkeypatch.setattr(paper_worker, "worker_app", lambda engine, revision, token_text: (revision, token_text(7)))
    profile = tmp_path / "profile.yaml"
    profile.write_text("thinker:\n  ckpt: /runs/M4-03/20261208T000000Z/checkpoints/thinker/model.pt\n")
    try:
        paper_worker.main(str(profile), "8000")
    finally:
        logging.getLogger("saplex").handlers.clear()
        for name in ("saplex.serve.gateway", "saplex.serve.relay"):
            logging.getLogger(name).setLevel(logging.NOTSET)

    how = {"host": "0.0.0.0", "port": 8000, "access_log": False, "log_level": "warning", "lifespan": "off"}
    assert events == [
        ("engine", str(profile)),
        "open",
        ("serve", ("M4-03/20261208T000000Z", "<7>"), how | {"ws_max_size": 1024}),
    ]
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
