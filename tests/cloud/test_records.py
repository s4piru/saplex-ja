"""Real records: the plan of the dialogues, their turns from the clips, and the records with a made-up codec."""

import dataclasses
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tomllib
from test_tts_bakeoff import Job
from test_voice_bank import RATES, folder, heard

from saplex.cloud import records, voice_bank
from saplex.datagen import shards, voices
from saplex.datagen.encode import SAMPLES
from saplex.stream import Spec, replay

SPEC = Spec.from_first_id()
CFG = tomllib.loads((Path(__file__).parents[2] / "configs" / "data" / "timeline.toml").read_text(encoding="utf-8"))
# The delay table of main before M7-C1 widened it (decision 0139), without a late start: no draw for one.
NARROW = {"se_offset": {"clear": [0, 2, 6], "trailing": [3, 6, 12], "late_share": 0.0, "late": [19, 38]}}
REGISTRY = {
    name: voices.Voice(
        name, text, int(name[1:]), voices.REFERENCE[name[0]], f"M1-04/run/reference/{name}/reference.wav"
    )
    for name, text in (
        ("a000", voices.AGENT),
        ("u000", "二十代の女性。"),
        ("u001", "四十代の男性。"),
        ("u002", "六十代の男性。"),
    )
}
WORDS = {
    "こんにちは。": [["こんにちは", 0.1, 0.7]],
    "はい、こんにちは。": [["はい", 0.2, 0.5], ["こんにちは", 0.8, 1.4]],
    "三本ください。": [["三本", 0.1, 0.5], ["ください", 0.5, 1.0]],
    "三本ですね。わかりました。": [["三本", 0.1, 0.5], ["ですね", 0.5, 0.9], ["わかりました", 1.3, 2.0]],
}
SPANS = {"はい、こんにちは。": [(0, 3), (3, 9)], "三本ですね。わかりました。": [(0, 13)]}


def run(tmp_path, count=2, wrong=()):
    """The plan of `count` dialogues and what the jobs leave for it: every clip lasts 2.5 s, and the clips whose
    file starts with `wrong` do not pass."""
    made, cells, dialogues = records.plan(voice_bank.lines(folder(tmp_path), 10**9), REGISTRY, count)
    by_id = {row["id"]: row for _, script in dialogues.values() for row in script}
    found = {
        row: {"file": f"line/{cell['voice']}/{row}.wav", "voice": cell["voice"]}
        for cell in cells
        for row in (r["id"] for r in cell["rows"])
    }
    for clip in found.values():
        clip["passes"] = not clip["file"].startswith(wrong)
    words = {clip["file"]: WORDS[by_id[row]["display"]] for row, clip in found.items()}
    spans = {clip["file"]: SPANS[by_id[row]["display"]] for row, clip in found.items() if clip["voice"] == "a000"}
    return made, cells, dialogues, found, words, spans


def read(file):
    """A clip of 2.5 s: the agent sounds all through it, a user for the first second."""
    return np.concatenate([np.full(24000, 0.1, np.float32), np.full(36000, 0.1 * ("a000" in file), np.float32)])


@contextmanager
def stream():
    """In the place of the codec: the code of a frame grows with its largest sample and with its pitch, and is
    the same in all 8 codebooks."""

    def step(pcm):
        frames = np.abs(pcm).reshape(2, -1, SAMPLES)
        moved = np.abs(np.diff(pcm, axis=1, append=0.0)).reshape(2, -1, SAMPLES)
        return np.repeat(np.rint(1000 * (frames.max(axis=2) + moved.mean(axis=2)))[:, None, :], 8, axis=1)

    yield step


def test_plan_gives_every_dialogue_a_user_voice_of_the_registry_and_the_agent_every_reply(tmp_path):
    made, cells, dialogues, *_ = run(tmp_path)
    assert [who["id"] for who in made] == ["a000", "u000", "u001"] and made[1]["description"] == "二十代の女性。"
    assert made[0] == voice_bank.voice("a", 0, voices.AGENT)
    found = [(cell["name"], cell["voice"], cell["icl"], [row["id"] for row in cell["rows"]]) for cell in cells]
    assert found == [
        ("line", "a000", False, ["0000-01", "0001-01", "0000-03", "0001-03"]),  # the shortest first
        ("line", "u000", True, ["0000-00", "0000-02"]),
        ("line", "u001", True, ["0001-00", "0001-02"]),
    ]
    assert list(dialogues) == ["0000", "0001"] and dialogues["0001"][0] == "u001"
    assert [row["id"] for row in dialogues["0001"][1]] == ["0001-00", "0001-01", "0001-02", "0001-03"]
    assert len(records.plan(voice_bank.lines(tmp_path, 10**9), REGISTRY, 9)[2]) == 3  # no more than there are


def test_plan_gives_a_voice_several_dialogues_and_begins_again_after_the_last_voice(tmp_path):
    spoken = voice_bank.lines(folder(tmp_path, 9), 10**9)
    made, cells, dialogues = records.plan(spoken, REGISTRY, 5, first=3, each=2)
    assert {number: user for number, (user, _) in dialogues.items()} == {
        "0003": "u001",
        "0004": "u002",
        "0005": "u002",
        "0006": "u000",  # after the third voice the first one again
        "0007": "u000",
    }
    assert [who["id"] for who in made] == ["a000", "u001", "u002", "u000"]
    found = {cell["voice"]: sorted(row["id"] for row in cell["rows"]) for cell in cells}
    assert found["u002"] == ["0004-00", "0004-02", "0005-00", "0005-02"] and len(found["a000"]) == 10
    alone = [row for row in spoken if row["role"] == "agent"]  # sentences that answer nobody: no user is made
    made, cells, dialogues = records.plan(alone, REGISTRY, 9)
    assert [who["id"] for who in made] == ["a000"] and [cell["voice"] for cell in cells] == ["a000"]
    assert dialogues["0004"][0] == "u001" and [row["id"] for row in dialogues["0004"][1]] == ["0004-01", "0004-03"]


def test_turns_of_the_agent_alone_follow_a_silent_turn_and_leave_out_what_cannot_be_used(tmp_path):
    _, _, dialogues, found, words, spans = run(tmp_path)
    alone = [row for row in dialogues["0000"][1] if row["role"] == "agent"]
    said = records.turns(alone, found, words, spans, read, SPEC)
    assert [(turn.role, turn.kind, turn.row) for turn in said] == [
        ("user", "silent", ""),
        ("agent", "statement", "0000-01"),
        ("user", "silent", ""),
        ("agent", "statement", "0000-03"),
    ]
    assert said[0].speech == (0.0, 0.5) and len(said[0].pcm) == 12000 and not said[0].pcm.any()
    *_, found, words, spans = run(tmp_path, wrong=("line/a000/0000-01",))
    assert [turn.row for turn in records.turns(alone, found, words, spans, read, SPEC)] == ["", "0000-03"]


def test_a_reply_that_the_user_speaks_over_keeps_its_onsets_and_the_record_has_the_room_of_stage_4a(tmp_path):
    _, _, dialogues, found, words, spans = run(tmp_path)
    script = [row | {"heard": 1 if row["id"] == "0000-01" else None} for row in dialogues["0000"][1]]
    said = records.turns(script, found, words, spans, read, SPEC)
    assert [turn.heard for turn in said] == [None, 1, None, None] and len(said[1].onsets) == len(script[1]["ids"])
    # The draws of seed 0 with the delay table of main (NARROW): the wide one draws the overlap from another state,
    # and 0.308 s of it is too short for the reply of two tokens: it is said whole and the dialogue ends.
    with stream() as step:
        pack, names = lambda *pcm: b"", ("a000", "u000")  # noqa: E731
        made = records.record("d4a-000000", said, 0, names, CFG | NARROW, SPEC, step, pack, {}, ("4a",))
    low, high = CFG["room_tone_dbfs"]["stage4a"]
    assert low <= made["meta"].noise_dbfs <= high and made["meta"].stage == ["4a"]
    kinds = ["user_turn", "agent_turn", "barge_in", "user_turn", "agent_turn"]
    assert [event["type"] for event in made["meta"].events] == kinds and made["meta"].heard_tokens == {"1": [1, 1]}
    assert not replay([int(y) for y in made["label"]], [int(x) for x in made["fed"]], SPEC)
    # The overlap of one build: the table of the build has it, the records say so, and the default is as it was.
    gen = {"audio": "M7-A4/run"}
    assert records.overlapping(CFG, gen, None) == (CFG, gen) and records.overlapping(CFG, gen, None)[1] is gen
    # A build of 4a without one says the table's range where it is not M4-01's: its records are told from those.
    assert records.overlapping(CFG, gen, None, ["4a", "4b"]) == (CFG, gen | {"overlap_s": "0.3,0.8"})
    assert records.overlapping(CFG | OFF, gen, None, ["4a"]) == (CFG | OFF, gen)
    cfg, long = records.overlapping(CFG, gen, [0.8, 1.3])  # a build of M4-01 as it was made
    assert cfg == CFG | {"barge_in": CFG["barge_in"] | {"overlap_s": [0.8, 1.3]}}
    assert CFG["barge_in"]["overlap_s"] == [0.3, 0.8]  # the table: the cut of M7-A4 (the owner, 2026-12-10)
    assert long == {"audio": "M7-A4/run", "overlap_s": "0.8,1.3"} and gen == {"audio": "M7-A4/run"}
    frames = {}  # from the one in which the user starts to the end of the agent's clip
    for table, said_so in ((CFG, gen), (cfg, long)):
        with stream() as step:
            pack, names = lambda *pcm: b"", ("a000", "u000")  # noqa: E731
            one = records.record("d4a-000000", said, 0, names, table | NARROW, SPEC, step, pack, said_so, ("4a",))
        over = one["meta"].events[2]
        frames[one["meta"].gen.get("overlap_s")] = over["cut_f"] + 3 - over["user_f"]
    assert 5 <= frames[None] <= 10 and 10 <= frames["0.8,1.3"] <= 17  # 0.3 to 0.8 s, and 0.8 to 1.3 s


def test_a_users_turn_may_pause_in_the_silence_behind_a_filler_unless_it_speaks_over_a_reply(tmp_path):
    _, _, dialogues, found, words, spans = run(tmp_path)
    script, filler = dialogues["0000"][1], [["えっと", 0.1, 0.3], ["三本", 0.5, 0.8], ["ください", 0.8, 1.0]]
    paused = {file: filler if one == WORDS["三本ください。"] else one for file, one in words.items()}

    def said(display):
        return [row | {"display": display} if row["display"] == "三本ください。" else row for row in script]

    assert [turn.cut for turn in records.turns(said("えっと、三本ください。"), found, paused, spans, read, SPEC)] == [
        None,
        None,
        [(0.3, 0.5)],
        None,
    ]
    assert [turn.cut for turn in records.turns(script, found, words, spans, read, SPEC)] == [None] * 4  # no filler
    over = [row | {"heard": 1 if row["id"] == "0000-01" else None} for row in said("えっと、三本ください。")]
    assert [turn.cut for turn in records.turns(over, found, paused, spans, read, SPEC)] == [None] * 4
    # The punctuation of the display says where a sentence ends: no pause behind a greeting with its full stop.
    greeted = {file: [["こんにちは", 0.1, 0.35], *filler[1:]] if one == filler else one for file, one in paused.items()}
    greeting = records.turns(said("こんにちは。三本ください。"), found, greeted, spans, read, SPEC)
    assert [turn.cut for turn in greeting] == [None] * 4


def test_a_place_is_loud_where_the_room_would_loop_the_clips_own_sound(tmp_path):
    _, _, dialogues, found, words, spans = run(tmp_path)

    def user(display, *said):  # the turn of the user's line shown as `display`, said with the aligner's words `said`
        script = [
            row | {"display": display} if row["display"] == "三本ください。" else row for row in dialogues["0000"][1]
        ]
        heard = {file: list(said) if one == WORDS["三本ください。"] else one for file, one in words.items()}
        return lambda *quiet: records.turns(script, found, heard, spans, clip(*quiet), SPEC)[2]

    def clip(*quiet):  # the user sounds all through the clip of 2.5 s at 0.1, but at 0.001 (-40 dB) in `quiet`
        def made(file):
            if "a000" in file:
                return read(file)
            pcm = np.full(60000, 0.1, np.float32)
            for first, last in quiet:
                pcm[first:last] = 0.001
            return pcm

        return made

    said = ["えっと", 0.1, 0.3], ["三本", 0.5, 1.4]
    whole = user("えっと、三本ください。", *said, ["ください", 1.4, 2.4])  # no 0.2 s of the clip outside its speech
    room = user("えっと、三本ください。", *said, ["ください", 1.4, 1.9])  # its room: 2.06 to 2.5 s
    gap, early, behind = (7200, 12000), (7200, 10320), (45600, 60000)  # 0.3 to 0.5 s, to 0.43 s; from 1.9 s
    for turn, quiet, loud in (
        (whole, [], (0,)),  # the middle half of the silence (0.35 to 0.45 s) at the level of the speech
        (whole, [gap], ()),
        (whole, [early], (0,)),  # the next word sounds from 0.43 s: one loud step in the middle half
        (room, [gap], (0,)),  # the room is played, not the silence: here at the level of the speech
        (room, [behind], ()),
    ):
        made = turn(*quiet)
        assert (made.cut, made.loud) == ([(0.3, 0.5)], loud)  # every place stays: the same numbers are drawn
    edge = user("えっと、三本ください。", said[0], ["三本", 0.51, 1.4], ["ください", 1.4, 2.4])
    assert edge((7200, 10860)).loud == (0,)  # the middle half (8460 to 10980) sounds in its last 5 ms, under a step
    # Two places, the longest quiet (0.3 to 0.5 s) and the writer's loud: each is judged by what is played in it.
    two = user("えっと、三本は…ください。", said[0], ["三本", 0.5, 0.7], ["は", 0.7, 0.8], ["ください", 0.95, 2.4])
    made = two(gap)
    assert (made.cut, made.chosen, made.loud) == ([(0.3, 0.5), (0.8, 0.95)], 1, (1,))
    # The longest silence second in word order (behind は), the first loud: `loud` names its place in `cut`.
    late = user("えっと、三本はください。", said[0], ["三本", 0.45, 0.7], ["は", 0.7, 0.8], ["ください", 1.2, 2.4])
    made = late((19200, 28800))  # 0.8 to 1.2 s quiet, 0.3 to 0.45 s at the level of the speech
    assert (made.cut, made.loud) == ([(0.8, 1.2), (0.3, 0.45)], (1,))


def test_a_fill_is_quiet_up_to_20_db_under_the_90th_percentile_of_the_clips_steps():
    # Steps of 20 ms: 6 at 1.0 (fewer than a tenth), 40 at 0.2, the others at 0.05: the 90th percentile is 0.2 and a
    # fill is quiet up to 0.02; the loudest step (1.0) or the median (0.05) would give another limit.
    steps = np.full(125, 0.05)
    steps[30:36], steps[40:80] = 1.0, 0.2
    words = [["えっと", 0.1, 0.3], ["三本", 0.5, 1.4], ["ください", 1.4, 2.4]]  # no room outside the speech
    for db, quiet in ((3.0, False), (-3.0, True)):
        steps[15:25] = 0.02 * 10 ** (db / 20)  # the silence from 0.3 to 0.5 s, whose middle half is played
        assert records.quiet_fill(np.repeat(steps, 480).astype(np.float32), words, 0) == quiet


def test_turns_end_before_the_first_exchange_that_cannot_be_used(tmp_path):
    _, _, dialogues, found, words, spans = run(tmp_path)
    said = records.turns(dialogues["0000"][1], found, words, spans, read, SPEC)
    assert [(turn.role, turn.kind, turn.speech) for turn in said] == [
        ("user", "short", (0.1, 0.7)),
        ("agent", "statement", (0.2, 1.4)),
        ("user", "statement", (0.1, 1.0)),
        ("agent", "statement", (0.1, 2.0)),
    ]
    assert said[0].stream is None and said[1].stream[3]["starts"] == [0, 1] and len(said[3].pcm) == 60000
    *_, found, words, spans = run(tmp_path, wrong=("line/u000/0000-02",))
    assert len(records.turns(dialogues["0000"][1], found, words, spans, read, SPEC)) == 2
    assert records.turns(dialogues["0000"][1], {}, words, spans, read, SPEC) == []
    lost = words | {"line/a000/0000-01.wav": [["ちがう", 0.2, 0.5]]}
    assert records.turns(dialogues["0000"][1], found, lost, spans, read, SPEC) == []  # rejected: no word is found


TOKENS = {1: "は".encode(), 2: "い".encode(), 3: "三".encode()}
OFF = {"agent_gap_f": 0, "barge_in": {"overlap_s": [0.8, 1.3]}, "echo": {}} | NARROW  # M7-C8 and M7-C1 off
MAIN = [
    ["d3b-000000", "2ff14b04dcdf72d6"],
    ["d3b-000000-v1", "ae5bf6f61f63e448"],
    ["d3b-000001", "69906e58729a9aee"],
    ["d3b-000001-v1", "8c4647d4e9a69028"],
    ["d4a-000000", "29691b09ffa3e2d9"],
    ["d4a-000000-v1", "7bbb85c097541bab"],
    ["d4a-000001", "12afdf7ce96a63e7"],
    ["d4a-000001-v1", "244f8c7459e7a108"],
    ["d4a-000000", "626379854e92d1e1"],
    ["d4a-000000-v1", "d3cbbaef1ccaaf03"],
    ["d4a-000001", "4b1ba3a5abc958cb"],
    ["d4a-000001-v1", "45d923085fad3e08"],
]  # what `composed` gave on main
SUMS = [
    [4978.423828125, 11928.0029296875],
    [4879.5654296875, 11928.001953125],
    [4830.154296875, 11928.0029296875],
    [4834.04248046875, 11928.001953125],
    [4821.01318359375, 7848.00146484375],
    [4853.00146484375, 7848.001953125],
    [4846.12744140625, 7848.00146484375],
    [4836.93115234375, 7848.00146484375],
    [4849.4013671875, 11928.0029296875],
    [4827.0439453125, 11928.001953125],
    [4820.35498046875, 11928.0029296875],
    [4820.34521484375, 11928.001953125],
]


def composed(tmp_path, cfg) -> list:
    """The records that `build` makes with `cfg` of the dialogues of `run`, whose user says "えっと" first (a
    place for a pause): in 3b, in 4a with a barge-in that the text planned and without one, and in 4b with a
    bank, two variants of each. For every record its name, the digest of its frames, events and streams, and the
    sums of its two channels."""
    _, _, dialogues, found, words, spans = run(tmp_path)
    filler = [["えっと", 0.1, 0.3], ["三本", 0.5, 0.8], ["ください", 0.8, 1.0]]
    words = {file: filler if one == WORDS["三本ください。"] else one for file, one in words.items()}
    asked = {"三本ください。": "えっと、三本ください。"}
    paused = {
        number: (who, [row | {"display": asked.get(row["display"], row["display"])} for row in rows])
        for number, (who, rows) in dialogues.items()
    }
    planned = {
        number: (who, [row | {"heard": 1 if row["id"].endswith("-01") else None} for row in rows])
        for number, (who, rows) in paused.items()
    }
    back = np.concatenate([np.zeros(1200, np.float32), np.full(7200, 0.3, np.float32)])
    bank = {"a": [("はい", [1, 2], back)], "u": {"u000": [("うん", back)], "u001": [("はい", back)]}}
    cfg = cfg | {"thinking_pause": cfg["thinking_pause"] | {"prob": 0.5}}
    sums = lambda user, agent: [float(np.abs(user).sum()), float(np.abs(agent).sum())]  # noqa: E731
    made = []
    for stage, said, backs in ((("3b",), paused, None), (("4a",), planned, None), (("4a", "4b"), paused, bank)):
        build = (read, cfg, SPEC, stream, sums, {}, TOKENS, stage, backs, 2)
        for one in records.build(said, "a000", found, words, spans, *build)[0]:
            meta = one["meta"]
            facts = [meta.seed, meta.frames, meta.events, meta.heard_tokens, meta.noise_dbfs]
            facts += [[int(value) for value in one[key]] for key in ("label", "fed", "cls")]
            made.append([meta.id, hashlib.sha256(json.dumps(facts).encode()).hexdigest()[:16], one["audio"]])
    return made


def test_a_monologue_is_one_turn_and_its_records_have_backchannels_in_three_variants(tmp_path):
    made, cells, dialogues, found, words, spans = run(tmp_path, 1)
    user, (ask, reply, *_) = dialogues["0000"]
    said = [ask | {"id": f"0000-00.{k:02d}", "kind": "monologue"} for k in range(4)]  # four sentences, one reply
    found |= {row["id"]: {"file": f"line/{user}/{row['id']}.wav", "voice": user, "passes": True} for row in said}
    words |= {found[row["id"]]["file"]: [["こんにちは", 0.1, 2.4]] for row in said}
    turns = records.turns([*said, reply], found, words, spans, read, SPEC)
    whole, answer = turns
    piece = round(2.4 * 24000)  # the speech of a sentence and ROOM s before and behind it
    assert (whole.role, whole.kind, whole.row, len(whole.pcm)) == ("user", "monologue", "0000-00.00", 4 * piece)
    assert whole.ends == pytest.approx([2.4, 4.8, 7.2]) and whole.speech == pytest.approx((0.05, 9.55))
    assert (
        answer.role == "agent"
        and records.turns([*said, reply], found | {"0000-00.02": None}, words, spans, read, SPEC) == []
    )
    back = np.concatenate([np.zeros(1200, np.float32), np.full(7200, 0.3, np.float32)])
    bank = {"a": [("はい", [1, 2], back)], "u": {user: [("うん", back)], "u001": []}}
    build = (read, CFG, SPEC, stream, lambda *pcm: b"", {}, TOKENS, ("4b",), bank, 3)
    records_, test, rows, dropped, kept = records.build(
        {"0000": (user, [*said, reply])}, "a000", found, words, spans, *build
    )
    assert rows == [["0000", 1, 1]] and dropped == {} and kept == ["0000-01"]
    metas = [one["meta"] for one in records_]
    assert [(meta.id, meta.seed) for meta in metas] == [
        ("d4b-000000", 0),
        ("d4b-000000-v1", 10**6),
        ("d4b-000000-v2", 2 * 10**6),
    ]
    assert len({tuple(meta.events[0]["clauses"]) for meta in metas}) == 3  # another draw in every variant
    for one in records_:
        meta = one["meta"]
        kinds = [event["type"] for event in meta.events]
        assert kinds[0] == "user_turn" and kinds[-1] == "agent_turn" and "agent_backchannel" in kinds
        assert meta.stage == ["4b"] and not replay([int(y) for y in one["label"]], [int(x) for x in one["fed"]], SPEC)
        assert CFG["room_tone_dbfs"]["stage4b"][0] <= meta.noise_dbfs <= CFG["room_tone_dbfs"]["stage4b"][1]
    assert records.judged(records_, [])["set"] == []  # the variants are in the split of their parent
    shards.write_shard(records_, tmp_path / "b.tar", test)  # a shard keeps the three apart
    assert [back["meta"].id for back in shards.read_shard(tmp_path / "b.tar")] == [meta.id for meta in metas]


def test_again_plans_the_failed_rows_with_another_seed(tmp_path):
    made, cells, *_ = run(tmp_path)
    voices_, once_more = records.again(made, cells, {"0000-03", "0001-00", "0001-01"}, 2)
    assert [who["id"] for who in voices_] == ["a000", "u001"]
    found = [(cell["voice"], cell["seed"], cell["icl"], [row["id"] for row in cell["rows"]]) for cell in once_more]
    assert found == [("a000", 2, False, ["0001-01", "0000-03"]), ("u001", 2, True, ["0001-00"])]
    assert once_more[0]["rows"][0] == cells[0]["rows"][1] and records.again(made, cells, set(), 2) == ([], [])


def test_build_makes_a_record_of_every_dialogue_with_an_exchange(tmp_path):
    _, _, dialogues, found, words, spans = run(tmp_path, wrong=("line/u001/0001-00",))
    gen = {"audio": "M1-08/run"}
    made, test, rows, dropped, kept = records.build(
        dialogues, "a000", found, words, spans, read, CFG, SPEC, stream, lambda *pcm: b"fLaC", gen, TOKENS
    )
    assert dropped == {} and kept == ["0000-01", "0000-03"]
    assert rows == [["0000", 2, 2], ["0001", 0, 2]] and len(made) == 1
    one = made[0]
    meta = one["meta"]
    assert (meta.id, meta.seed, meta.agent_voice, meta.user_voice) == ("d3b-000000", 0, "a000", "u000")
    assert (meta.split, meta.stage, meta.rights_id, meta.gen, one["audio"]) == (
        "train",
        ["3b"],
        records.RIGHTS,
        gen,
        b"fLaC",
    )
    assert [event["type"] for event in meta.events] == ["user_turn", "agent_turn"] * 2
    assert [(event["tokens"], event["late"]) for event in meta.events[1::2]] == [(2, 0), (1, 0)]
    assert not replay(one["label"], one["fed"], SPEC) and len(one["label"]) == meta.frames
    assert one["user_codes"].shape == one["agent_codes"].shape == (meta.frames, 8)
    start, end = meta.events[1]["se_f"], meta.events[2]["start_f"]  # the reply sounds on the agent's channel only
    ours, theirs = (one[name][start + 6 : end - 2, 0] for name in ("agent_codes", "user_codes"))
    assert 100 <= ours.max() <= 101 and theirs.max() < 100
    assert test[0].shape == test[1].shape == (50, 8) and test[0].min() > 300 and not test[1].any()
    shards.write_shard(made, tmp_path / "a.tar", test)
    assert [back["meta"] for back in shards.read_shard(tmp_path / "a.tar")] == [meta]
    # Another composition of the same dialogues draws afresh: the seed + draw x OFFSET, named in `gen`.
    again, *_ = records.build(
        dialogues, "a000", found, words, spans, read, CFG, SPEC, stream, lambda *pcm: b"fLaC", gen, TOKENS, draw=2
    )
    meta2 = again[0]["meta"]
    assert (meta2.id, meta2.seed) == ("d3b-000000", 2 * records.OFFSET)
    assert meta2.gen == gen | {"draw": "2", "agent_gap_f": "13"}  # its replies' long silences are cut
    assert meta2.events != meta.events and meta2.noise_dbfs != meta.noise_dbfs
    half = TOKENS | {3: "三".encode()[:2]}  # a token that ends inside a character: the record is dropped
    pack = lambda *pcm: b""  # noqa: E731
    *_, dropped, kept = records.build(dialogues, "a000", found, words, spans, read, CFG, SPEC, stream, pack, gen, half)
    assert dropped == {"d3b-000000": ["its tokens do not spell UTF-8"]} and kept == []
    items = [["0000-00", "short", "u000", [["not its word"], []]], ["0000-01", "statement", "a000", [[]]]]
    assert records.judged(made, items) == {"late": [0, 3], "set": []}
    items += [["0001-00", "short", "u001", [["not its word"]] * 3]]
    assert records.judged(made, items) == {"late": [0, 3], "set": ["1 of 3 utterances rejected (all), above 5%"]}


def test_a_build_fails_when_a_record_of_train_has_a_held_out_voice(tmp_path, monkeypatch):
    _, _, dialogues, found, words, spans = run(tmp_path)
    alone = {"0185": ("u185", [row for row in dialogues["0001"][1] if row["role"] == "agent"])}
    monkeypatch.setattr(records, "split", lambda name: "train")  # a build that takes the split from elsewhere
    with pytest.raises(ValueError, match="held-out voices in training data: u185"):
        records.build(alone, "a000", found, words, spans, read, CFG, SPEC, stream, lambda *pcm: b"", {}, TOKENS)


def test_build_names_a_record_after_its_stage_and_takes_its_split_from_the_user_voice(tmp_path):
    _, _, dialogues, found, words, spans = run(tmp_path)
    alone = {"0185": ("u185", [row for row in dialogues["0001"][1] if row["role"] == "agent"])}
    made, _, rows, dropped, kept = records.build(
        alone, "a000", found, words, spans, read, CFG, SPEC, stream, lambda *pcm: b"", {}, TOKENS, ("talker",)
    )
    meta = made[0]["meta"]
    assert (meta.id, meta.split, meta.stage, meta.user_voice) == ("dtalker-000185", "dev", ["talker"], "u185")
    assert rows == [["0185", 2, 2]] and dropped == {} and kept == ["0001-01", "0001-03"]
    assert [event["type"] for event in meta.events] == ["user_turn", "agent_turn"] * 2
    start, end = meta.events[0]["start_f"], meta.events[1]["first_tok_f"]  # nobody speaks before the sentence
    assert made[0]["user_codes"][start:end].max() < 100
    assert [voices.split(name) for name in ("u000", "u179", "u180", "u189", "u190", "u199")] == [
        "train",
        "train",
        "dev",
        "dev",
        "sealed",
        "sealed",
    ]


def test_render_gives_the_numbers_of_the_report():
    result = {"rows": [["0000", 2, 4], ["0001", 0, 2], ["0002", 3, 3]], "frames": [600, 900], "bytes": 3_000_000}
    result |= {"audio": 2_400_000, "same": 2, "seconds": {"job": 30.0}, "device": "NVIDIA L4"}
    assert records.render(result).splitlines()[2:] == [
        "| Dialogues, and records (a dialogue with a usable exchange) | 3, 2 |",
        "| Exchanges in the records, of those of the scripts | 5 (55.6%) |",
        "| Frames, minutes | 1500, 2.0 |",
        "| Records read back from the shard as written | 2 of 2 |",
        "| Shard, MB a minute of dialogue: with the audio, codes and streams alone | 1.50, 0.300 |",
        "| Fourth job on `NVIDIA L4`, s a minute of dialogue | 15.0 |",
    ]


class Jobs(Job):
    """A job that is run more than once: every call returns the next of its results."""

    def get(self):
        return self.result.pop(0)


def test_records_makes_a_failing_clip_again_and_gives_the_fourth_job_what_passed(tmp_path, monkeypatch, capsys):
    script = pytest.importorskip("tts_bakeoff")
    with pytest.raises(SystemExit, match="run it with SAPLEX_TASK=M1-08"):
        script.records.info.raw_f(scripts=str(tmp_path))
    made, cells, dialogues, *_ = run(tmp_path)
    rows = [row | {"target": "", "yomi": ""} for _, lines in dialogues.values() for row in lines]
    rates = RATES | {"u000": 8.0, "u001": 8.0}
    plans = [(made, cells), records.again(made, cells, {"0001-03", "0000-02"}, 2)]
    plans.append(records.again(*plans[1], {"0001-03"}, 3))
    wrong = [("line/a000/0001-03", "line/u000/0000-02"), ("line/a000/0001-03",), ("line/a000/0001-03",)]
    tries = [heard(*plan, rows, rates, {}, bad) for plan, bad in zip(plans, wrong, strict=True)]
    voices.save(tmp_path / "voices.jsonl", list(REGISTRY.values()))
    said = [
        {"run": f"run{n}", "clips": clips, "gpu": "NVIDIA L4", "seconds": {"job": 60.0}}
        for n, (clips, _) in enumerate(tries, 1)
    ]
    listened = [{"rows": found, "seconds": {"job": 20.0}} for _, found in tries]
    passing = ["line/a000/0000-01.wav", "line/a000/0001-01.wav", "line/a000/0000-03.wav"]
    aligned = {"rows": [{"file": file, "kana": [], "spans": [[0, 1]]} for file in passing], "seconds": {"job": 10.0}}
    first, second, third = Jobs(list(said)), Jobs(list(listened)), Jobs([aligned])
    result = {"rows": [["0000", 2, 2], ["0001", 1, 2]], "frames": [600, 900], "bytes": 3_000_000, "audio": 2_400_000}
    fourth = Job(result | {"same": 2, "seconds": {"job": 30.0}, "device": "NVIDIA L4", "spent": [280.0, 0.0003]})
    jobs = (("synthesize_job", first), ("recognize_job", second), ("second_job", third), ("records_job", fourth))
    for name, job in (("TASK", "M1-08"), ("CONFIGS", tmp_path), *jobs):
        monkeypatch.setattr(script, name, job)
    folders = set()  # the folders that hold a records.json
    monkeypatch.setattr(script, "written", lambda folder: folder in folders)
    script.records.info.raw_f(scripts=str(tmp_path), minutes=20)
    assert [asked[2:4] for asked in first.asked[1::2]] == plans  # the failing rows again, with the seeds 2 and 3
    assert len(third.asked) == 2  # once: the later tries have no reply that passes
    assert sorted(one["file"] for one in third.asked[1][3]) == sorted(passing)
    options, (run_id, _, deadline, asked, agent, by_row, words, spans, items, spent, stage, *bank) = fourth.asked
    assert (options["gpu"], run_id, agent, asked, stage) == ("L4", "run1", "a000", dialogues, ["3b"])
    # No backchannels, composed once, the overlap of the table, the first run's folder, the text run of the scripts,
    # the first composition.
    assert bank == [None, 1, None, "", "run", 0]
    assert set(by_row) == {row["id"] for row in rows} - {"0001-03"}
    assert by_row["0000-01"]["file"] == "run1/line/a000/0000-01.wav" and by_row["0000-01"]["passes"]
    assert by_row["0000-02"]["file"] == "run2/line/u000/0000-02.wav" in words
    assert spans == {f"run1/{file}": [[0, 1]] for file in passing} and set(spans) < set(words)
    failed = ["kana CER above the gate", "its end is not heard"]
    assert items[2] == ["0000-02", "statement", "u000", [failed, []]]
    assert items[7] == ["0001-03", "statement", "a000", [failed] * 3] and items[0][2:] == ["u000", [[]]]
    assert spent == [250.0, pytest.approx(1.06 / 3600, rel=0.01)]
    out = capsys.readouterr().out.splitlines()
    assert out[9] == "Run `run1` on `NVIDIA L4`: 280 s for the 8 jobs, $0.08 at list price."
    assert out[13] == "| Dialogues, and records (a dialogue with a usable exchange) | 2, 2 |"
    # A command that ended early: what its first run left on the volume is not made again.
    on_volume = {"synthesis": said[0], "recognition": listened[0], "alignment": aligned}

    def stored(run, name):
        if run != "run1" or name not in on_volume:
            raise FileNotFoundError(name)
        return on_volume[name]

    monkeypatch.setattr(script, "stored", stored)
    for kept in (3, 1):  # with the recognition and the third job, and with the clips alone
        on_volume = dict(list(on_volume.items())[:kept])
        later = Jobs(said[1:]), Jobs(listened[int(kept == 3) :]), Jobs([aligned])
        fourth.asked.clear()
        for name, job in zip(("synthesize_job", "recognize_job", "second_job"), later, strict=True):
            monkeypatch.setattr(script, name, job)
        script.records.info.raw_f(scripts=str(tmp_path), minutes=20, resume="run1")
        assert [asked[2:4] for asked in later[0].asked[1::2]] == plans[1:]
        assert len(later[1].asked) == (4 if kept == 3 else 6) and len(later[2].asked) == (0 if kept == 3 else 2)
        assert fourth.asked[1][5:8] == (by_row, words, spans) and fourth.asked[1][9][0] == 250.0
    # A command that ended, named with the runs of all its tries: no clip is made, and the last job has the overlap.
    on_volume = {("run1", "alignment"): aligned}
    for name, results in (("synthesis", said), ("recognition", listened)):
        on_volume |= {(f"run{n}", name): result for n, result in enumerate(results, 1)}

    def kept(run, name):
        if (run, name) not in on_volume:
            raise FileNotFoundError(name)
        return on_volume[run, name]

    for name, job in (("stored", kept), ("synthesize_job", None), ("recognize_job", None), ("second_job", None)):
        monkeypatch.setattr(script, name, job)
    fourth.asked.clear()  # stage 4a has the users' backchannels; a text run of dialogues has none of the agent
    clips = {"a": {}, "u": {"うん": ["M1-04/run/bc/u000/ub01.wav"]}, "stop": {"待って": ["M7-C8/r/stop/u000/sb01.wav"]}}
    (tmp_path / "backchannels.json").write_text(json.dumps(clips))
    (tmp_path / "result.json").write_text(json.dumps({"run": "run"}), encoding="utf-8")
    script.records.info.raw_f(scripts=str(tmp_path), stage="4a,4b", resume="run1,run2,run3", overlap="0.3,0.8", draw=1)
    assert fourth.asked[1][0] == "run1" and fourth.asked[1][5:8] == (by_row, words, spans)
    bank = {"a": [], "u": {"u000": [["うん", "M1-04/run/bc/u000/ub01.wav"]]}}
    bank["stop"] = {"u000": [["待って", "M7-C8/r/stop/u000/sb01.wav"]]}
    assert fourth.asked[1][10:] == (["4a", "4b"], bank, 1, [0.3, 0.8], "", "run", 1)
    fourth.asked.clear()  # a second composition of the same clips beside the first
    folders.add("M1-08/run1")
    script.records.info.raw_f(scripts=str(tmp_path), resume="run1,run2,run3", into="run1-wide")
    assert fourth.asked[1][0] == "run1" and fourth.asked[1][-3] == "run1-wide"
    folders.add("M1-08/run1-wide")  # never over a composition that is there, of any draw
    for into in ("run1-wide", "run1-wide/", "./run1-wide", "x/../run1-wide"):  # one folder in all its forms
        with pytest.raises(SystemExit, match="M1-08/run1-wide holds a composition already"):
            script.records.info.raw_f(scripts=str(tmp_path), resume="run1,run2,run3", into=into, draw=2)
    for into in ("../M7-C1/run1", "/run1", ".", "x/../.."):  # a folder outside the task's
        with pytest.raises(SystemExit, match="name a folder below M1-08"):
            script.records.info.raw_f(scripts=str(tmp_path), resume="run1,run2,run3", into=into, draw=2)
    with pytest.raises(SystemExit, match="M1-08/run1 holds a composition already"):  # a finished run of this task
        script.records.info.raw_f(scripts=str(tmp_path), stage="4a,4b", resume="run1,run2,run3", draw=1)
    folders.discard("M1-08/run1")
    fourth.asked.clear()  # but a run of this task that ended early, before its records.json, writes its own folder
    script.records.info.raw_f(scripts=str(tmp_path), resume="run1,run2,run3")
    assert fourth.asked[1][0] == "run1" and fourth.asked[1][-3] == ""
    folders.add("M1-08/run1")
    monkeypatch.setattr(script, "SOURCE", "M4-01")  # the runs of another task: no clip of it is made again here
    with pytest.raises(SystemExit, match="name the runs of all tries of the command of M4-01"):
        script.records.info.raw_f(scripts=str(tmp_path), resume="run2")
    with pytest.raises(SystemExit, match="M1-08/run1 holds a composition already"):  # its first run's name
        script.records.info.raw_f(scripts=str(tmp_path), resume="run1,run2,run3", draw=1)


def test_the_runs_that_resume_names_are_read_in_the_folder_of_their_task(monkeypatch):
    script = pytest.importorskip("tts_bakeoff")
    monkeypatch.setattr(script, "TASK", "M7-A4")
    monkeypatch.setattr(script, "runs", SimpleNamespace(read_file=lambda path: [json.dumps(path).encode()]))
    assert script.stored("run1", "synthesis") == "M7-A4/run1/synthesis.json"
    monkeypatch.setattr(script, "SOURCE", "M4-01")
    assert script.stored("run1", "synthesis") == "M4-01/run1/synthesis.json"


def test_a_clip_that_a_run_did_not_reach_keeps_its_three_tries(tmp_path, monkeypatch):
    script = pytest.importorskip("tts_bakeoff")
    made, cells, dialogues, *_ = run(tmp_path)
    rows = [row | {"target": "", "yomi": ""} for _, lines in dialogues.values() for row in lines]
    plans = [(made, cells)]
    for seed in (2, 3, 4):
        plans.append(records.again(*plans[-1], {"0001-03"}, seed))
    tries = [heard(*plan, rows, RATES | {"u000": 8.0, "u001": 8.0}, {}, ("line/a000/0001-03",)) for plan in plans]
    # The first run was cut short before the clip of 0001-03, which then fails its gates in three runs.
    tries[0] = tuple([one for one in part if "0001-03" not in one["file"]] for part in tries[0])
    voices.save(tmp_path / "voices.jsonl", list(REGISTRY.values()))
    said = [
        {"run": f"run{n}", "clips": clips, "gpu": "NVIDIA L4", "seconds": {"job": 60.0}}
        for n, (clips, _) in enumerate(tries, 1)
    ]
    listened = [{"rows": found, "seconds": {"job": 20.0}} for _, found in tries]
    passing = ["line/a000/0000-01.wav", "line/a000/0001-01.wav", "line/a000/0000-03.wav"]
    aligned = {"rows": [{"file": file, "kana": [], "spans": [[0, 1]]} for file in passing], "seconds": {"job": 10.0}}
    first, fourth = Jobs(list(said)), Job({"rows": [], "frames": [], "bytes": 0, "audio": 0, "same": 0})
    fourth.result |= {"seconds": {"job": 30.0}, "device": "NVIDIA L4", "spent": [0.0, 0.0]}
    jobs = (("synthesize_job", first), ("recognize_job", Jobs(listened)), ("second_job", Jobs([aligned])))
    for name, job in (("TASK", "M1-08"), ("CONFIGS", tmp_path), *jobs, ("records_job", fourth)):
        monkeypatch.setattr(script, name, job)
    monkeypatch.setattr(script.real, "render", lambda packed: "")
    script.records.info.raw_f(scripts=str(tmp_path), minutes=20)
    assert [asked[2:4] for asked in first.asked[1::2]] == plans  # four runs: the first was no try of the clip
    failed = ["kana CER above the gate", "its end is not heard"]
    assert fourth.asked[1][8][7] == ["0001-03", "statement", "a000", [["not made"], failed, failed, failed]]
    assert script.unsettled([["not made"]] * 5) and not script.unsettled([failed, []])


class Taken(Job):
    """A job whose container the provider takes away `times` times: its second start ends at its marker."""

    def __init__(self, result, times=1):
        super().__init__(result)
        self.times = times

    def get(self):
        if self.times:
            self.times -= 1
            raise RuntimeError("/runs/M1-08/run1/attempt-x exists: this run was attempted before and is not started")
        return self.result


def test_a_job_that_the_provider_takes_away_starts_again_as_another_attempt(monkeypatch, capsys):
    script = pytest.importorskip("tts_bakeoff")
    names = iter("abcdefghijkl")
    monkeypatch.setattr(script.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(script.time, "strftime", lambda *asked: next(names))
    job = Taken({"rows": []}, times=3)
    assert script.patient(lambda attempt: job.spawn("run1", attempt)) == {"rows": []}
    assert job.asked == [("run1", name) for name in "abcd"]  # four starts in all, each another attempt
    assert capsys.readouterr().out.count("was taken away") == 3
    with pytest.raises(RuntimeError, match="attempted before"):
        script.patient(lambda attempt: Taken({}, times=4).spawn(attempt))

    class Broken(Job):
        def get(self):
            raise RuntimeError("out of memory")

    broken = Broken({})
    with pytest.raises(RuntimeError, match="out of memory"):  # another error is not a container taken away
        script.patient(lambda attempt: broken.spawn(attempt))
    assert len(broken.asked) == 1


def test_a_synthesis_that_is_taken_away_goes_on_with_the_clips_it_kept(monkeypatch, capsys):
    script = pytest.importorskip("tts_bakeoff")
    kept = {"run": "run1", "clips": [], "batches": [3, 8], "seconds": {"job": 60.0}}
    heard = {"rows": [], "seconds": {"job": 20.0}}
    first, second = Taken(None), Job(heard)
    for name, job in (("TASK", "M1-08"), ("synthesize_job", first), ("recognize_job", second)):
        monkeypatch.setattr(script, name, job)
    monkeypatch.setattr(script, "left", lambda run, name: kept if name == "synthesis" else None)
    clips, found, usd = script.both([], [], [], "L4", 16, 20)
    assert clips is kept and found is heard and usd > 0 and second.asked[1][0] == "run1"
    assert "the synthesis was taken away: 3 of 8 batches are kept" in capsys.readouterr().out
    monkeypatch.setattr(script, "left", lambda run, name: None)  # taken away before its first batch
    monkeypatch.setattr(script, "synthesize_job", Taken(None))
    with pytest.raises(RuntimeError, match="attempted before"):
        script.both([], [], [], "L4", 16, 20)


def test_with_every_new_setting_off_the_records_are_those_of_main(tmp_path):
    # Made with `composed(tmp_path, CFG | OFF)` by the code of main at 08dd7f7, before M7-C8 changed the composer.
    made = composed(tmp_path, CFG | OFF)
    assert [row[:2] for row in made] == MAIN
    np.testing.assert_allclose([row[2] for row in made], SUMS, rtol=1e-6)


def test_the_echo_changes_the_user_channel_of_4a_and_4b_records_alone_and_no_label(tmp_path):
    echo = {"echo": CFG["echo"] | {"share": {"stage4a": 1.0, "stage4b": 1.0}}}
    made, without = composed(tmp_path, CFG | OFF | echo), composed(tmp_path, CFG | OFF)
    assert [row[:2] for row in made] == [row[:2] for row in without]  # the same frames, events and labels
    for (name, _, (user, agent)), (_, _, (dry, alone)) in zip(made, without, strict=True):
        assert agent == alone and (user == dry) == name.startswith("d3b")
    _, _, dialogues, found, words, spans = run(tmp_path)
    said = records.turns(dialogues["0000"][1], found, words, spans, read, SPEC)
    with stream() as step:
        one = records.record("d-0", said, 0, ("a000", "u000"), CFG | echo, SPEC, step, lambda *pcm: b"", {}, ("4a",))
        real = ("train", "common-voice-27.0-ja")  # a recorded speaker's channel never has the agent in it
        two = records.record(
            "d-0", said, 0, ("a000", "cv-0"), CFG | echo, SPEC, step, lambda *pcm: b"", {}, ("4a",), None, real
        )
    assert set(json.loads(one["meta"].gen["echo"])) == {"delay_s", "room_s", "db"} and "echo" not in two["meta"].gen
    # Of the reads of 4a and 4b about 0.15 have the echo, real voices never (0134's 0.20 at `late_real` 0.50, 0145).
    mix = tomllib.loads((Path(__file__).parents[2] / "configs" / "data" / "user_side.toml").read_text("utf-8"))["mix"]
    shares, back = CFG["echo"]["share"], mix["late_backchannel"]
    late = (1 - mix["late_real"]) * shares["stage4a"]  # 4a, and 4b's reads of 4a's compositions
    assert late == pytest.approx(0.15, abs=0.01)
    assert back * (1 - mix["real"]) * shares["stage4b"] + (1 - back) * late == pytest.approx(0.15, abs=0.01)


def test_a_4a_build_makes_both_halves_of_a_pair_and_only_a_dialogue_without_a_planned_barge_in_draws(
    tmp_path, monkeypatch
):
    _, _, dialogues, found, words, spans = run(tmp_path)
    said = records.turns(dialogues["0000"][1], found, words, spans, read, SPEC)
    assert [turn.fits for turn in said if turn.role == "agent"] == [False, True]  # no fits.json; the last fits
    judged = [row | {"fits": True} for row in dialogues["0000"][1]]
    assert [turn.fits for turn in records.turns(judged, found, words, spans, read, SPEC)][1::2] == [True, True]
    asked = []
    real = records.compose
    monkeypatch.setattr(records, "compose", lambda *args: asked.append(args[6:]) or real(*args))
    for stage, planned in ((("4a",), None), (("4a",), 1), (("4b",), None), (("3b",), None)):
        turns = [dataclasses.replace(turn, heard=planned) if turn.role == "agent" else turn for turn in said]
        with stream() as step:
            records.record("d-0", turns, 0, ("a000", "u000"), CFG, SPEC, step, lambda *pcm: b"", {}, stage)
    assert asked == [
        (True, None),
        (False, None),
        (False, None),
        (False, None),
    ]  # drawn only in 4a, where the text planned none
    made = []

    def record(name, said, seed, voices, cfg, spec, step, pack, gen, stage, bank, draw=0, pair=None):
        made.append((name, seed, pair and pair[:2], draw))
        return {"meta": SimpleNamespace(events=[{"pair": True}] if pair and voices[1] == "u000" else [])}

    monkeypatch.setattr(records, "record", record)
    monkeypatch.setattr(records, "check_record", lambda *args: [])
    bank = {"a": [], "u": {"u000": [("なるほど", None), ("うん", None)], "u001": [("はい", None)]}}
    every = CFG | {"barge_in": CFG["barge_in"] | {"pair": 1.0}}
    build = (read, every, SPEC, stream, lambda *pcm: b"", {}, TOKENS, ("4a", "4b"), bank, 1, 1)
    records.build(dialogues, "a000", found, words, spans, *build)
    assert made == [
        ("d4a-000000", 0, ("yield", "うん"), 1),
        ("d4a-000000-v1", 0, ("keep", "うん"), 1),  # the same seed: the opening in the same place
        ("d4a-000001", 1, ("yield", "はい"), 1),  # it did not barge in with the opening: no other half
    ]
    made.clear()
    records.build(dialogues, "a000", found, words, spans, *build[:7], ("4b", "4a"), bank, 1, 1)
    records.build(
        dialogues, "a000", found, words, spans, read, CFG | {"barge_in": {"overlap_s": [0.3, 0.8]}}, *build[2:]
    )
    assert [pair for _, _, pair, _ in made] == [None] * 4  # in 4b first, or without `pair`: no pair


def test_tighten_cuts_a_long_silence_between_two_words_of_a_reply_to_the_longest_of_the_table(tmp_path):
    pcm = np.concatenate([np.full(12000, 0.5, np.float32), np.zeros(21600, np.float32), np.full(9600, 0.5, np.float32)])
    words = [["三本", 0.1, 0.5], ["です", 1.4, 1.8]]  # 0.9 s of silence between them
    short, moved = records.tighten(pcm, words, {1: 0.4})
    assert len(short) == len(pcm) - 9600 and [word for word, *_ in moved] == ["三本", "です"]
    assert [time for _, *times in moved for time in times] == pytest.approx([0.1, 0.5, 1.0, 1.4])
    assert np.array_equal(short[:12000], pcm[:12000]) and np.array_equal(short[-9600:], pcm[-9600:])
    assert np.all(short[12000:-9600] == 0.0)  # 0.5 s of the silence are left, from its middle out
    assert np.array_equal(records.tighten(pcm, words, {})[0], pcm)  # nothing to cut
    _, _, dialogues, found, words, spans = run(tmp_path)
    script = dialogues["0000"][1]
    longer = {file: [*one[:-1], [one[-1][0], one[-1][1] + 1.0, one[-1][2] + 1.0]] for file, one in words.items()}
    gap = [turn for turn in records.turns(script, found, longer, spans, read, SPEC, 13) if turn.role == "agent"]
    plain = [turn for turn in records.turns(script, found, longer, spans, read, SPEC) if turn.role == "agent"]
    assert len(plain[-1].pcm) - len(gap[-1].pcm) == round(0.36 * 24000)  # 1.4 s of silence to 13 frames, 1.04 s
    assert gap[-1].speech[1] == pytest.approx(plain[-1].speech[1] - 0.36)
    same = [records.turns(script, found, words, spans, read, SPEC, cap) for cap in (0, 13)]  # gaps under 1.04 s
    assert [turn.onsets for turn in same[0]] == [turn.onsets for turn in same[1]]
    assert CFG["agent_gap_f"] == 13  # the owner: no gap above 1.04 s inside a reply


def test_an_ellipsis_marks_the_place_that_the_writer_chose_for_a_pause_where_one_may_go(tmp_path):
    _, _, dialogues, found, words, spans = run(tmp_path)
    script = dialogues["0000"][1]
    # えっと with 0.2 s of silence behind it, は with 0.15 s: two places, the longest first.
    two = [["えっと", 0.1, 0.3], ["三本", 0.5, 0.7], ["は", 0.7, 0.8], ["ください", 0.95, 1.4]]
    words = {file: two if one == WORDS["三本ください。"] else one for file, one in words.items()}
    for display, chosen in (
        ("えっと…三本はください。", 0),
        ("えっと、三本は…ください。", 1),  # the writer's place, not the longest silence
        ("えっと、三本…はください。", None),  # behind a noun: no place for a pause
        ("えっと、三本は……。ください。", None),  # behind the end of a sentence
        ("えっと、三本はください…", None),
        ("えっと、三本はください。", None),
    ):
        rows = [row | {"display": display} if row["display"] == "三本ください。" else row for row in script]
        made = records.turns(rows, found, words, spans, read, SPEC)
        assert made[2].cut == [(0.3, 0.5), (0.8, 0.95)] or "。く" in display
        assert [turn.chosen for turn in made] == [None, None, chosen, None]


def gaps(turn) -> list:
    """The gaps G between the groups of the stream of the reply `turn` (spec 02, "One turn")."""
    frames = [t for t, one in enumerate(turn.stream[2]) if one == 2]
    return [b - a - 1 for a, b in zip(frames[:-1], frames[1:], strict=True) if b - a > 1]


def test_a_reply_keeps_no_gap_above_pause_12_in_its_stream_where_its_clip_has_the_silence_to_cut(tmp_path):
    _, _, dialogues, found, words, spans = run(tmp_path)
    script = dialogues["0000"][1]
    # はい for `first` s, then `silence` s: the gap of the stream is the silence and the rest of はい behind its token.
    for first, silence, plain, cut in ((0.3, 1.6, 23, 13), (0.6, 0.7, 16, 13), (0.3, 0.4, 8, 8)):
        two = [["はい", 0.2, 0.2 + first], ["こんにちは", 0.2 + first + silence, 0.8 + first + silence]]
        heard = {file: two if one == WORDS["はい、こんにちは。"] else one for file, one in words.items()}

        def sounds(file, heard=heard):  # a clip that is silent but for its words
            pcm = np.zeros(4 * 24000, np.float32)
            for _, start, end in heard[file]:
                pcm[round(start * 24000) : round(end * 24000)] = 0.2
            return pcm

        made = [records.turns(script, found, heard, spans, sounds, SPEC, gap)[1] for gap in (0, 13)]
        assert [gaps(turn) for turn in made] == [[plain], [cut]]
        assert made[1].stream[2].count(4) == made[1].stream[2].count(5) == 1  # no SS ... SE inside the reply
        assert len(made[0].pcm) - len(made[1].pcm) == round((plain - cut) * SAMPLES)  # the silence, by the frames over
        assert np.abs(made[1].pcm).sum() == pytest.approx(np.abs(made[0].pcm).sum())  # no speech is cut


LONG = [  # what the dialogues of `run` with 1.0 s more before the last word of every reply gave on main 64af0f1
    ["d3b-000000", "503b0fada1eca0e7", 161, [5199.66259765625, 19128.001953125]],
    ["d3b-000001", "e22fac20291bde5f", 153, [4938.67529296875, 19128.0]],
]


def test_a_first_composition_keeps_the_long_silences_of_its_replies_as_on_main(tmp_path):
    _, _, dialogues, found, words, spans = run(tmp_path)
    longer = {
        file: [*one[:-1], [one[-1][0], one[-1][1] + 1.0, one[-1][2] + 1.0]] if "a000" in file else one
        for file, one in words.items()
    }  # a silence of 1.3 s and of 1.4 s inside a reply

    def long_read(file):  # 4 s
        return np.concatenate([read(file), np.full(36000, 0.1 * ("a000" in file), np.float32)])

    sums = lambda user, agent: [float(np.abs(user).sum()), float(np.abs(agent).sum())]  # noqa: E731
    build = (dialogues, "a000", found, longer, spans, long_read, CFG | NARROW, SPEC, stream, sums, {}, TOKENS)
    made = []
    for one in records.build(*build)[0]:  # the first composition, with agent_gap_f 13 and the delays of main
        meta = one["meta"]
        facts = [meta.seed, meta.frames, meta.events, meta.heard_tokens, meta.noise_dbfs]
        facts += [[int(value) for value in one[key]] for key in ("label", "fed", "cls")]
        assert meta.gen == {}
        made.append([meta.id, hashlib.sha256(json.dumps(facts).encode()).hexdigest()[:16], meta.frames, one["audio"]])
    assert [row[:3] for row in made] == [row[:3] for row in LONG]
    np.testing.assert_allclose([row[3] for row in made], [row[3] for row in LONG], rtol=1e-6)
    again = records.build(*build, draw=2)[0]  # a later composition is cut, and says so
    assert all(one["meta"].frames < row[2] for one, row in zip(again, LONG, strict=True))
    assert all(one["meta"].gen == {"draw": "2", "agent_gap_f": "13"} for one in again)
