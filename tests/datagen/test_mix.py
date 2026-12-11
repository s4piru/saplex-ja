"""Tests of what each stage of C2 reads from 3b on (`saplex.datagen.user_side.stages`): every pool once, the real
share of 4a and 4b, 4b's backchannel share and its barge-in records out of 4a's, and the mixes that are refused."""

import re
from pathlib import Path

import pytest
import tomllib

from saplex.datagen import user_side

MIX = tomllib.loads((Path(__file__).parents[2] / "configs" / "data" / "user_side.toml").read_text("utf-8"))["mix"]
MIX |= {"late_real": 0.30}  # a fixed share, as 3b's below: the pools of KINDS are sized for it, not for 0145's 0.50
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
    made = user_side.stages(KINDS, MIX | {"real_3b": 0.45}, 0, LAST)  # a fixed share: whole folders reach it here
    folders = listed(made, "3b")
    assert len(folders) == len(set(folders)) and set(folders) <= {f for one in KINDS["dialogues"].values() for f in one}
    assert {f for f in folders if f.startswith("rd/")} == set(KINDS["dialogues"]["real"])  # the scarce pool, whole
    assert share(made, "3b", "real") == pytest.approx(0.45, abs=0.01)
    rest = (1 - 0.45) / (1 - MIX["real"])  # processed and plain keep their ratio
    assert share(made, "3b", "processed") == pytest.approx(MIX["processed"] * rest, abs=0.02)


def test_3b_alone_reads_real_3b_real_and_stages_2_and_3a_keep_the_real_share_of_the_mix():
    shares = MIX | {"real_3b": 0.60}
    made, before = user_side.stages(KINDS, shares, 0, LAST), user_side.stages(KINDS, MIX | {"real_3b": 0.45}, 0, LAST)
    folders = listed(made, "3b")
    assert {f for f in folders if f.startswith("rd/")} == set(KINDS["dialogues"]["real"])  # every real dialogue once
    assert share(made, "3b", "real") == pytest.approx(0.60, abs=0.01)
    assert share(made, "3b", "processed") / share(made, "3b", "plain") == pytest.approx(0.30 / 0.25, abs=0.1)
    assert len(folders) < len(listed(before, "3b"))  # the same real records, fewer synthetic ones
    assert all(listed(made, stage) == listed(before, stage) for stage in ("2", "3a", "4a", "4b"))


def test_4a_reads_the_barge_in_kind_alone_with_the_late_real_share():
    made = user_side.stages(KINDS, MIX, 0, LAST)
    folders = listed(made, "4a")
    assert len(folders) == len(set(folders)) and {f.split("/")[0] for f in folders} == {"rb", "pb", "sb"}
    assert {f for f in folders if f.startswith("rb/")} == set(KINDS["bargein"]["real"])
    assert share(made, "4a", "real") == pytest.approx(MIX["late_real"], abs=0.01)
    ratio = share(made, "4a", "processed") / share(made, "4a", "plain")
    assert ratio == pytest.approx(MIX["processed"] / MIX["plain"], rel=0.05)


def test_4b_reads_its_records_with_today_s_share_of_backchannels_and_4a_s_first_folders():
    made = user_side.stages(KINDS, MIX, 0, LAST)
    folders = listed(made, "4b")
    assert len(folders) == len(set(folders))
    records = sum(one["records"] for one in made["4b"]["read"].values())
    assert records == pytest.approx(LAST, abs=300)  # whole folders
    assert share(made, "4b", "real") == pytest.approx(MIX["late_real"], abs=0.02)  # measured, with the monologues
    backs = sum(one["records"] for name, one in made["4b"]["read"].items() if name.endswith(" backchannel"))
    assert backs / records == pytest.approx(MIX["late_backchannel"], abs=0.02)  # not the kind whole (0.31)
    for name in ("rb", "pb", "sb"):  # of each pool of the barge-in kind, the folders that 4a reads first
        first = [f for f in listed(made, "4a") if f.startswith(name + "/")]
        taken = [f for f in folders if f.startswith(name + "/")]
        assert taken == first[: len(taken)] and taken
    assert user_side.stages(KINDS, MIX, 1, LAST)["4b"] != made["4b"]  # another seed, other folders


def test_4b_refuses_a_barge_in_pool_too_small_for_its_share_rather_than_read_a_folder_twice():
    kinds = KINDS | {"bargein": KINDS["bargein"] | {"real": pool("rb", 6, 500)}}  # 3,000 real records for 3,600
    with pytest.raises(ValueError, match="stage 4b would read the compositions of .* twice"):
        user_side.stages(kinds, MIX, 0, LAST)


@pytest.mark.parametrize(
    "kinds",
    [
        KINDS | {"bargein": {name: one for name, one in KINDS["bargein"].items() if name != "real"}},  # none real
        KINDS | {"bargein": KINDS["bargein"] | {"real": pool("rb", 2, 2_600)}},  # 4b: 2,600 real of 3,600, 0.24
        KINDS | {"bargein": KINDS["bargein"] | {"real": pool("rb", 1, 5_200)}},  # 4b: 13,400 records for 12,000
        KINDS | {"backchannel": {"processed": pool("pc", 1, 2_000), "plain": pool("sc", 1, 2_000)}},  # 4b: 0.33 back
    ],
)
def test_4a_and_4b_refuse_too_little_real_and_4b_records_or_backchannels_far_from_their_share(kinds):
    with pytest.raises(ValueError, match="would read .* records"):
        user_side.stages(kinds, MIX, 0, LAST)


def test_too_many_monologues_fail():
    kinds = KINDS | {"backchannel": {"processed": pool("pc", 2, 5_000), "plain": pool("sc", 2, 5_000)}}
    with pytest.raises(ValueError, match="must be above 0"):  # no room left for the real share of 4b
        user_side.stages(kinds, MIX, 0, LAST)


def test_3b_4a_and_4b_refuse_a_processed_part_beside_the_folder_it_was_made_from():
    made = user_side.stages(KINDS, MIX, 0, LAST)
    for stage, kind in (("3b", "d"), ("4a", "b"), ("4b", "c")):
        plain = next(f for f in listed(made, stage) if f.startswith(f"s{kind}/"))
        part = next(f for f in listed(made, stage) if f.startswith(f"p{kind}/"))
        with pytest.raises(ValueError, match=re.escape(f"stage {stage} would read the compositions of ['{plain}']")):
            user_side.stages(KINDS, MIX, 0, LAST, {part: plain})  # the same compositions, of the same draw
    part = next(f for f in listed(made, "3b") if f.startswith("pd/"))
    other = next(f for f in KINDS["dialogues"]["plain"] if f not in listed(made, "3b"))
    assert user_side.stages(KINDS, MIX, 0, LAST, {part: other}) == made  # made from compositions that 3b does not list


def test_a_stage_is_made_alone_from_the_kinds_it_needs():
    made = user_side.stages(KINDS, MIX, 0, LAST)
    for stage, kinds in user_side.NEEDS.items():
        alone = user_side.stages({kind: KINDS[kind] for kind in kinds}, MIX, 0, LAST, only=(stage,))
        assert alone == {stage: made[stage]}  # what the whole mix has for it, without the sets of the others
    for stage in ("4a", "4b"):  # made alone, it still reads at least `least_real` real, measured
        kinds = {kind: KINDS[kind] for kind in user_side.NEEDS[stage]}
        kinds["bargein"] = {pool: one for pool, one in KINDS["bargein"].items() if pool != "real"}
        with pytest.raises(ValueError, match=f"{stage} would read"):
            user_side.stages(kinds, MIX, 0, LAST, only=(stage,))


def test_3b_4a_and_4b_refuse_two_compositions_of_a_dialogue_at_one_draw_in_two_folders():
    found = {"text": "T1", "draw": 0, "manifest": [["d3b-000001", "train", "u0"], ["d3b-000002", "dev", "u185"]]}
    assert user_side.compositions(found, "M/a") == {("T1", "000001", 0)}  # training records alone
    again = found | {"manifest": [["d4a-000001", "train", "u0"], ["d4a-000001-v1", "train", "u0"]]}
    assert user_side.compositions(again, "M/b") == {("T1", "000001", 0), ("T1", "000001-v1", 0)}
    real = {"said": {"clips": "C1", "first": 0}, "draw": "1", "manifest": [["d3-000007", "train", "cv-1"]]}
    assert user_side.compositions(real, "/r") == {("C1:0", "000007", 1)}
    window = real | {"said": {"clips": "C1", "first": 1500}}  # another window of the replies of one fetch
    assert user_side.compositions(window, "/s") == {("C1:1500", "000007", 1)}
    assert user_side.compositions({"manifest": [["d3b-000003", "train", "u0"]]}, "M/c") == {("M/c", "000003", 0)}
    made = user_side.stages(KINDS, MIX, 0, LAST)
    for stage, kind in (("3b", "d"), ("4a", "b"), ("4b", "b")):
        one, two = [f for f in listed(made, stage) if f.startswith(f"s{kind}/")][:2]
        drawn = {one: {("T1", "000001", 0), ("T1", "000002", 0)}, two: {("T1", "000002", 0)}}
        with pytest.raises(ValueError, match=f"stage {stage} would read 1 compositions of a draw twice"):
            user_side.stages(KINDS, MIX, 0, LAST, only=(stage,), drawn=drawn)
        drawn[two] = {("T1", "000002", 2)}  # the same dialogue at another draw: another composition
        assert user_side.stages(KINDS, MIX, 0, LAST, only=(stage,), drawn=drawn) == {stage: made[stage]}


def test_a_synthetic_set_is_known_by_its_synthesis_run_too():
    rows = [["d3b-000001", "train", "u0"], ["d3b-000002", "train", "u0"]]
    bare = {"run": "R1", "manifest": rows}  # composed before `text` and `draw` were written
    assert user_side.compositions(bare, "M/a") == {(one, n, 0) for one in ("M/a", "R1") for n in ("000001", "000002")}
    again = bare | {"text": "T1"}  # the clips of R1 composed again, with their text run now, at draw 0 too
    made = user_side.stages(KINDS, MIX, 0, LAST)
    for stage, kind in (("3b", "d"), ("4a", "b"), ("4b", "b")):
        one, two = [f for f in listed(made, stage) if f.startswith(f"s{kind}/")][:2]
        drawn = {one: user_side.compositions(bare, one), two: user_side.compositions(again, two)}
        with pytest.raises(ValueError, match=f"stage {stage} would read 2 compositions of a draw twice"):
            user_side.stages(KINDS, MIX, 0, LAST, only=(stage,), drawn=drawn)
        drawn[two] = user_side.compositions(again | {"draw": 2}, two)  # the same clips at another draw
        assert user_side.stages(KINDS, MIX, 0, LAST, only=(stage,), drawn=drawn) == {stage: made[stage]}
