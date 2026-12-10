"""Tests of what each stage of C2 reads from 3b on (`saplex.datagen.user_side.stages`): every pool once, the real
share of 4a and 4b, and 4b's barge-in records out of 4a's."""

from pathlib import Path

import pytest
import tomllib

from saplex.datagen import user_side

MIX = tomllib.loads((Path(__file__).parents[2] / "configs" / "data" / "user_side.toml").read_text("utf-8"))["mix"]
EARLY = {pool: MIX[pool] for pool in user_side.POOLS}


def pool(name, folders, records) -> dict:
    return {f"{name}/{n:02d}": (records, records / 50) for n in range(folders)}  # 72 s a record


KINDS = {
    "single": {"real": pool("rs", 4, 900), "processed": pool("ps", 6, 400), "plain": pool("ss", 8, 300)},
    "dialogues": {"real": pool("rd", 10, 600), "processed": pool("pd", 20, 300), "plain": pool("sd", 20, 300)},
    "bargein": {"real": pool("rb", 10, 500), "processed": pool("pb", 30, 300), "plain": pool("sb", 30, 300)},
    "backchannel": {"processed": pool("pc", 10, 200), "plain": pool("sc", 10, 200)},
}
LAST = 12_000  # the records of 4b: 1,000 updates of 12


def listed(made, stage) -> list[str]:
    return made[stage]["data"].split(",")


def share(made, stage, pool) -> float:
    read = made[stage]["read"]
    return sum(one["records"] for name, one in read.items() if name.startswith(pool)) / sum(
        one["records"] for one in read.values()
    )


def test_stages_2_and_3a_read_the_single_turns_as_c2_read_them():
    made = user_side.stages(KINDS, MIX, 0, LAST)
    counts = {name: {f: n for f, (n, _) in one.items()} for name, one in KINDS["single"].items()}
    before, _ = user_side.mix(counts, EARLY, 0, sum(counts["plain"].values()))  # the size of the plain pool
    assert listed(made, "2") == listed(made, "3a") == before


def test_3b_reads_every_real_dialogue_once_at_the_share_of_the_mix():
    made = user_side.stages(KINDS, MIX, 0, LAST)
    folders = listed(made, "3b")
    assert len(folders) == len(set(folders)) and set(folders) <= {f for one in KINDS["dialogues"].values() for f in one}
    assert {f for f in folders if f.startswith("rd/")} == set(KINDS["dialogues"]["real"])  # the scarce pool, whole
    assert share(made, "3b", "real") == pytest.approx(0.45, abs=0.01)
    assert share(made, "3b", "processed") == pytest.approx(0.30, abs=0.02)


def test_4a_reads_the_barge_in_kind_alone_with_the_late_real_share():
    made = user_side.stages(KINDS, MIX, 0, LAST)
    folders = listed(made, "4a")
    assert len(folders) == len(set(folders)) and {f.split("/")[0] for f in folders} == {"rb", "pb", "sb"}
    assert {f for f in folders if f.startswith("rb/")} == set(KINDS["bargein"]["real"])
    assert share(made, "4a", "real") == pytest.approx(MIX["late_real"], abs=0.01)
    ratio = share(made, "4a", "processed") / share(made, "4a", "plain")
    assert ratio == pytest.approx(MIX["processed"] / MIX["plain"], rel=0.05)


def test_4b_reads_its_records_with_the_backchannel_kind_once_and_4a_s_first_folders():
    made = user_side.stages(KINDS, MIX, 0, LAST)
    folders = listed(made, "4b")
    assert len(folders) == len(set(folders))
    records = sum(one["records"] for one in made["4b"]["read"].values())
    assert records == pytest.approx(LAST, abs=300)  # whole folders
    assert share(made, "4b", "real") == pytest.approx(MIX["late_real"], abs=0.02)  # measured, with the monologues
    assert set(KINDS["backchannel"]["processed"]) <= set(folders)  # the scarce pool of the kind, whole
    for name in ("rb", "pb", "sb"):  # of each pool of the barge-in kind, the folders that 4a reads first
        first = [f for f in listed(made, "4a") if f.startswith(name + "/")]
        taken = [f for f in folders if f.startswith(name + "/")]
        assert taken == first[: len(taken)] and taken
    assert user_side.stages(KINDS, MIX, 1, LAST)["4b"] != made["4b"]  # another seed, other folders


def test_a_stage_without_real_barge_ins_reads_none_and_too_many_monologues_fail():
    kinds = KINDS | {"bargein": {name: one for name, one in KINDS["bargein"].items() if name != "real"}}
    made = user_side.stages(kinds, MIX, 0, LAST)
    assert share(made, "4a", "real") == share(made, "4b", "real") == 0
    with pytest.raises(ValueError, match="must be above 0"):  # no room left for the real share of 4b
        user_side.stages(KINDS, MIX, 0, 5_000)
