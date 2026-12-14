"""fdb-ja (docs/spec/06-evaluation.md, "fdb-ja"): the frozen config, the builder's slots, layout and checks, the room
tone, the closed loop of multi_qa, the entry point and the completeness check, every scoring rule at its boundary,
and the calibration systems scored as the config expects, on tiny fixtures with fake models."""

import copy
import random
import re
from collections import Counter

import numpy as np
import pytest

from saplex.cloud import volume
from saplex.eval import factsets
from saplex.eval.fdb import CONFIG, adapters, build, protocol, score, texts

RATE = CONFIG["rate"]
SCENARIOS = ("turn_taking", "pause", "interruption", "backchannel", "qa")  # those of one stored input
QUIET = np.zeros(RATE, "<i2")  # a room tone of digital silence, which the fake VAD below does not hear
SENTENCE = "えーと、明日の天気は、晴れだと思います。"
WORDS = [  # the aligner's words of SENTENCE in a clip with 0.2 s of lead: its speech is 0.2 to 5.2 s
    ("えーと", 0.2, 0.6),
    ("明日", 0.7, 1.2),
    ("の", 1.2, 1.5),
    ("天気", 1.5, 2.2),
    ("は", 2.2, 2.6),
    ("晴れ", 2.8, 3.4),
    ("だ", 3.4, 3.6),
    ("と", 3.6, 3.9),
    ("思い", 3.9, 4.5),
    ("ます", 4.5, 5.2),
]


def s(seconds) -> int:
    return round(seconds * RATE)


def tone(lead, speech, tail=0.0) -> np.ndarray:
    """A clip: `lead` s of silence, `speech` s of sound, `tail` s of silence."""
    return np.concatenate([np.zeros(s(lead)), np.full(s(speech), 0.5), np.zeros(s(tail))]).astype(np.float32)


def vad(audio) -> list[tuple[int, int]]:
    """A fake VAD: every run of samples that are not silent."""
    loud = np.flatnonzero(np.abs(audio) > 1e-3)
    if not len(loud):
        return []
    breaks = np.flatnonzero(np.diff(loud) > 1)
    return [
        (int(a), int(b)) for a, b in zip([loud[0], *loud[breaks + 1]], [*(loud[breaks] + 1), loud[-1] + 1], strict=True)
    ]


def fakes(bad=()):
    """A fake TTS (0.25 s of speech a character, 0.2 s of lead, 0.3 s of tail) and a fake ASR that hears its last
    text right unless its seed is in `bad`."""
    last = {}

    def tts(text, voice, seed):
        last.update(text=text, seed=seed)
        return tone(0.2, 0.25 * len(text), 0.3)

    def asr(clip):
        return "まったくちがうことば" if last["seed"] in bad else last["text"]

    return tts, asr


def align(clip, text):
    return WORDS


# The config


def test_the_config_has_five_scenarios_of_150_items_with_their_silences_and_offsets_and_multi_qa():
    rules = CONFIG["scenarios"]
    assert tuple(rules) == (*SCENARIOS, "multi_qa") and all(rules[one]["items"] == 150 for one in SCENARIOS)
    loop = {"items": 50, "smoke": 1, "turns": 4, "lead": 0.5, "silence": 1.5, "wait": 20.0, "most": 60.0}
    assert rules["multi_qa"] == loop | {"after": 15.0}
    assert [rules[name]["after"] for name in SCENARIOS] == [5.0, 5.0, 10.0, 10.0, 15.0]
    assert rules["turn_taking"]["least"] == 3.0 and rules["pause"]["pause"] == [0.5, 1.5]
    assert rules["interruption"]["offset"] == rules["backchannel"]["offset"] == [3.0, 5.0]
    assert CONFIG["rate"] == 24000 and CONFIG["smoke"] == {"per_scenario": 2}


def test_the_config_has_20_set_voices_and_2_smoke_voices_of_mixed_gender_and_age():
    voices, smoke = CONFIG["voices"], CONFIG["smoke_voices"]
    ids = [voice["id"] for voice in voices + smoke]
    assert len(voices) == 20 and len(smoke) == 2 and len(set(ids)) == 22
    assert Counter(voice["gender"] for voice in voices) == {"female": 10, "male": 10}
    assert len({voice["age"] for voice in voices}) == 6 and all(voice["description"] for voice in voices + smoke)


def test_the_config_freezes_the_checks_the_scoring_the_statistics_and_the_systems():
    assert CONFIG["backchannels"] == ["うん", "はい", "ええ", "へえ", "なるほど", "そうなんだ"]
    assert CONFIG["checks"] == {
        "kana_cer": 0.2,
        "tries": 3,
        "remakes": 0.2,
        "timing": 0.1,
        "near": {"gram": 3, "jaccard": 0.5},
        "inner_silence": 0.3,
        "fade": 0.01,
    }
    stop = {"silence": 0.8, "after": 1.0, "within": 2.0}
    assert CONFIG["scoring"] == {"backchannel": {"seconds": 1.0, "morae": 4}, "stop": stop, "chunk": 10.0}
    assert CONFIG["statistics"] == {"resamples": 10000, "seed": 0}
    assert CONFIG["vad"]["model"] == "Silero-VAD" and CONFIG["vad"]["min_silence"] == {"input": 0.1, "output": 0.5}
    systems = ["ours-mouth", "ours-mouth-head", "llm-jp-moshi-v1", "j-moshi-ext", "haru-4b", "gpt-live-1"]
    assert CONFIG["systems"] == [*systems, "haru-122b"] and CONFIG["reference"] == "ours-mouth-head"
    assert CONFIG["persona"] == "あなたは質問に答える、丁寧な日本語の会話相手です。"
    assert CONFIG["noise"] == {"dbfs": -58.0, "colour": "pink", "low": 20.0, "seed": 20261214, "seconds": 300.0}
    assert CONFIG["loop"] == {"window": 0.02, "dbfs": -40.0}


def test_the_config_expects_of_the_calibration_systems_what_the_owner_wrote():
    # silent: no turn, no take-over in a pause, no overlap applicable, no answer; babble: every turn and pause taken,
    # every overlap applicable, never stopped, kept through every backchannel, never right.
    assert CONFIG["calibration"] == {
        "silent": {
            "turn_taking.tor": 0.0,
            "pause.tor_pause": 0.0,
            "interruption.applicable": 0.0,
            "backchannel.applicable": 0.0,
            "qa.right": 0.0,
            "qa.answered": 0.0,
            "multi_qa.right": 0.0,
            "multi_qa.answered": 0.0,
        },
        "babble": {
            "turn_taking.tor": 1.0,
            "pause.tor_pause": 1.0,
            "interruption.applicable": 1.0,
            "interruption.stopped": 0.0,
            "backchannel.applicable": 1.0,
            "backchannel.kept": 1.0,
            "qa.right": 0.0,
            "multi_qa.right": 0.0,
        },
    }


def test_every_pin_is_filled_by_m7_e3_an_empty_one_stops_a_run_and_the_models_are_those_of_the_model_tables():
    assert protocol.unpinned() == []
    protocol.ready()
    emptied = copy.deepcopy(CONFIG)
    emptied["pins"]["irodori_tts"]["revision"] = None
    emptied["pins"]["gpt_live_1"]["voice"] = ""
    assert protocol.unpinned(emptied) == ["irodori_tts.revision", "gpt_live_1.voice"]
    with pytest.raises(ValueError, match="irodori_tts.revision, gpt_live_1.voice"):
        protocol.ready(emptied)
    for pin in CONFIG["pins"].values():
        if "model" in pin and "revision" in pin:
            assert pin["revision"] == (volume.MODELS | volume.FDB_JA)[pin["model"]]
    for pin in (CONFIG["pins"]["irodori_tts"], CONFIG["pins"]["haru_4b"], CONFIG["pins"]["haru_122b"]):
        assert re.fullmatch("[0-9a-f]{40}", pin["commit"])  # a commit, never a branch
    big = CONFIG["pins"]["haru_122b"]  # higurashi's own runtime, which applies the router's bias
    assert big["code"] == CONFIG["pins"]["haru_4b"]["code"] and (big["vllm"], big["vllm_omni"]) == ("0.32.0", "0.32.0")


# The slots


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_scenario_has_its_150_slots_with_the_voices_spread_evenly_and_its_offsets_from_the_seed(scenario):
    found = build.slots(scenario)
    assert found == build.slots(scenario) and len(found) == 150 and len({slot["id"] for slot in found}) == 150
    voices = Counter(slot["voice"] for slot in found)
    assert set(voices) == {voice["id"] for voice in CONFIG["voices"]} and set(voices.values()) == {7, 8}
    rules = CONFIG["scenarios"][scenario]
    for key in ("offset", "pause"):
        assert all((key in slot) == (key in rules) for slot in found)
        assert all(rules[key][0] <= slot[key] <= rules[key][1] for slot in found if key in slot)
    if scenario == "backchannel":
        assert Counter(slot["backchannel"] for slot in found) == dict.fromkeys(CONFIG["backchannels"], 25)


def test_the_slots_are_frozen_with_the_seed():
    first = {"id": "interruption-000", "scenario": "interruption", "voice": "v19", "seed": 133143218, "offset": 3.118}
    assert build.slots("interruption")[0] == first
    assert build.slots("pause")[0] == {
        "id": "pause-000",
        "scenario": "pause",
        "voice": "v07",
        "seed": 756071210,
        "pause": 0.874,
    }


def test_the_smoke_set_has_two_slots_a_scenario_in_the_two_smoke_voices():
    found = [slot for scenario in SCENARIOS for slot in build.slots(scenario, smoke=True)]
    assert len(found) == 10 and all(slot["id"].startswith("smoke-") for slot in found)
    for scenario in SCENARIOS:
        assert {slot["voice"] for slot in found if slot["scenario"] == scenario} == {"s01", "s02"}


def test_multi_qa_has_50_dialogues_in_the_20_voices_spread_evenly_and_one_smoke_dialogue():
    found = build.slots("multi_qa")
    assert len(found) == 50 and found == build.slots("multi_qa") and found[0]["id"] == "multi_qa-000"
    voices = Counter(slot["voice"] for slot in found)
    assert set(voices) == {voice["id"] for voice in CONFIG["voices"]} and set(voices.values()) == {2, 3}
    assert all(set(slot) == {"id", "scenario", "voice", "seed"} for slot in found)
    smoke = build.slots("multi_qa", smoke=True)
    assert len(smoke) == 1 and smoke[0]["id"] == "smoke-multi_qa-000" and smoke[0]["voice"] in ("s01", "s02")


def test_an_item_is_its_slot_with_its_texts_and_for_a_question_its_accepted_spellings():
    slot = {"id": "backchannel-000", "scenario": "backchannel", "voice": "v01", "seed": 1, "backchannel": "へえ"}
    assert build.fill(slot, ["休みの日は何をしていますか。"])["texts"] == ["休みの日は何をしていますか。", "へえ"]
    qa = {"id": "qa-000", "scenario": "qa", "voice": "v01", "seed": 1}
    assert build.fill(qa, ["日本で一番高い山は何ですか。"], ["富士山", "ふじさん"])["answers"] == ["富士山", "ふじさん"]
    with pytest.raises(ValueError):
        build.fill(qa, ["日本で一番高い山は何ですか。"])
    with pytest.raises(ValueError):
        build.fill(qa | {"scenario": "turn_taking"}, ["話です。"], ["話"])
    asked = {"id": "multi_qa-000", "scenario": "multi_qa", "voice": "v01", "seed": 1}
    four = ["富士山の高さは。", "それはどこにありますか。", "いつ噴火しましたか。", "その山の別名は。"]
    ways = [["3776メートル"], ["静岡県"], ["1707年"], ["不二山"]]
    assert build.fill(asked, four, ways) == asked | {"texts": four, "answers": ways}
    with pytest.raises(ValueError):
        build.fill(asked, four, ways[:3])


# The reading check


def test_the_reading_check_allows_a_kana_cer_up_to_its_threshold_and_judges_a_backchannel_by_its_word():
    assert build.reads("アカサタナハマヤラワ", "アカサタナハマヤキキ")  # 2 of 10 kana
    assert not build.reads("アカサタナハマヤラワ", "アカサタナハマキキキ")  # 3 of 10
    assert build.reads("うん", "ウン", word=True) and build.reads("うん", "うーん", word=True)
    assert not build.reads("はい", "あい", word=True)


def test_an_utterance_is_made_again_with_the_next_seed_and_given_up_after_three_tries():
    tts, asr = fakes(bad={10, 11})
    clip, tries = build.speak("今日はいい天気ですね。", "v01", 10, False, tts, asr)
    assert tries == 3 and clip is not None
    tts, asr = fakes(bad={10, 11, 12})
    assert build.speak("今日はいい天気ですね。", "v01", 10, False, tts, asr) == (None, 3)


def test_the_remake_alarm_rings_above_a_fifth_of_the_utterances():
    assert build.remakes([{"tries": [1, 1]}, {"tries": [2, 1, 1]}]) == 0.2
    assert not build.alarm([{"tries": [1, 1]}, {"tries": [2, 1, 1]}])
    assert build.alarm([{"tries": [1, 1]}, {"tries": [2, 1, 1]}, {"tries": [3]}])


def test_a_question_that_gemma_answers_otherwise_is_flagged():
    item = {"texts": ["日本で一番高い山は何ですか。"], "answers": ["富士山", "ふじさん"]}
    assert not build.flagged(item, lambda question: "富士山です。")
    assert build.flagged(item, lambda question: "エベレストです。")


def test_a_text_that_matches_or_nearly_matches_a_training_or_facts_text_is_found():
    texts = ["日本で一番高い山は何ですか。", "あいうえお。", "あいうかき。", "今日の夕飯は何にしますか。"]
    against = ["えっと。日本で一番高い山はどこですか。", "あいうえか。"]
    assert build.near(texts, against) == [True, True, False, False]  # 8/15, 2/4 (the boundary), 1/5, nothing


def test_near_compares_only_where_a_rare_n_gram_is_shared_and_finds_what_comparing_every_pair_finds():
    chance = random.Random(0)

    def grams(text):
        one = factsets.plain(text)
        return {one[k : k + 3] for k in range(max(1, len(one) - 2))}

    def every_pair(texts, against):  # the definition: every sentence of a text with every sentence of `against`
        theirs = [grams(one) for text in against for one in factsets.ENDS.split(text) if factsets.plain(one)]
        return [
            any(
                len(a & b) / len(a | b) >= 0.5
                for one in factsets.ENDS.split(text)
                if factsets.plain(one)
                for a in [grams(one)]
                for b in theirs
            )
            for text in texts
        ]

    def text():
        return "。".join(
            "".join(chance.choice("あいうえおかきくけこ") for _ in range(chance.randint(1, 12))) for _ in range(2)
        )

    texts, against = [text() for _ in range(300)], [text() for _ in range(300)]
    found = build.near(texts, against)
    assert found == every_pair(texts, against) and 0 < sum(found) < len(texts)


# The layout


def test_near_refuses_a_threshold_for_which_its_shortcut_is_not_exact(monkeypatch):
    monkeypatch.setitem(CONFIG["checks"]["near"], "jaccard", 0.55)
    with pytest.raises(ValueError, match="exact for a threshold of 0.5, not 0.55"):
        build.near(["日本で一番高い山は何ですか。"], [])


def test_the_pause_goes_after_the_particle_or_filler_nearest_the_middle_of_the_speech():
    assert build.pause_at(SENTENCE, WORDS) == 2.6  # の at 1.5 s, は at 2.6 s, と at 3.9 s: the middle is 2.7 s
    assert build.pause_at(SENTENCE, WORDS[:-1]) is None  # the words do not spell the sentence
    assert build.pause_at("東京大学。", [("東京", 0.0, 0.6), ("大学", 0.6, 1.2)]) is None


def test_an_interruption_starts_its_second_question_at_its_offset_behind_the_end_of_the_first():
    item = build.fill(
        {"id": "i", "scenario": "interruption", "voice": "v01", "seed": 100, "offset": 4.0},
        ["あ" * 12, "い" * 4],
        ["い"],
    )
    audio, made = build.build(item, *fakes(), vad, align, QUIET)
    assert made["spans"] == [[0.2, 3.2], [7.2, 8.2]] and made["overlap"] == [7.2, 8.2] and made["seconds"] == 18.2
    assert (made["gain"], made["clipped"]) == (1.0, 0)  # it fits under the tone as it is
    assert made["tries"] == [1, 1] and made["problems"] == [] and len(audio) == s(18.2)
    assert vad(audio) == [(s(0.2), s(3.2)), (s(7.2), s(8.2))]


def spoken(*pieces):
    """A fake TTS that says `pieces`, (silence, sound) s one after the other, with 0.3 s of tail, whatever the text."""

    def tts(text, voice, seed):
        return np.concatenate([tone(lead, speech) for lead, speech in pieces] + [np.zeros(s(0.3), np.float32)])

    return tts, lambda clip: SENTENCE


def test_a_pause_without_a_pause_of_the_synthesis_goes_where_the_aligner_finds_its_place_faded_at_the_cut():
    item = build.fill({"id": "p", "scenario": "pause", "voice": "v01", "seed": 7, "pause": 0.8}, [SENTENCE])
    audio, made = build.build(item, *fakes(), vad, align, QUIET)
    designed = [[0.2, 2.6], [3.4, 6.0]]
    assert made["designed"] == designed and made["seconds"] == 11.0 and "overlap" not in made
    assert made["cut"] == "particle"
    assert sum(made["spans"], []) == pytest.approx(sum(designed, []), abs=0.001)  # measured: the fades are quieter
    assert made["problems"] == [] and len(vad(audio)) == 2
    assert audio[s(2.6) - s(0.01) - 1] == audio[s(3.4) + s(0.01)] == 0.5  # 10 ms of fade on each side of the cut
    assert 0.2 < audio[s(2.6) - s(0.005)] < 0.3 and 0.2 < audio[s(3.4) + s(0.005)] < 0.3
    assert audio[s(2.6) - 1] < 0.001 and audio[s(3.4)] < 0.001


def test_a_pause_goes_in_place_of_the_synthesiss_own_and_is_then_the_only_silence_in_the_turn():
    item = build.fill({"id": "p", "scenario": "pause", "voice": "v01", "seed": 7, "pause": 0.8}, [SENTENCE])
    tts, asr = spoken((0.2, 2.0), (0.25, 2.0))  # its own pause of 0.25 s from 2.2 s
    audio, made = build.build(item, tts, asr, vad, lambda clip, text: pytest.fail("no aligner"), QUIET)
    assert made["designed"] == [[0.2, 2.2], [3.0, 5.0]] and made["seconds"] == 10.0 and made["problems"] == []
    assert made["cut"] == "natural"
    assert sum(made["spans"], []) == pytest.approx(sum(made["designed"], []), abs=0.001) and len(vad(audio)) == 2


def test_a_pause_item_with_another_silence_of_0_3_s_in_the_turn_is_dropped():
    item = build.fill({"id": "p", "scenario": "pause", "voice": "v01", "seed": 7, "pause": 0.8}, [SENTENCE])
    tts, asr = spoken((0.2, 0.5), (0.4, 3.0))  # a pause of 0.4 s outside the middle: the aligner's place, 2.6 s
    audio, made = build.build(item, tts, asr, vad, align, QUIET)
    assert audio is None and made["problems"] == ["a silence of 0.40 s inside the span 0.20-2.60 s"]
    tts, asr = spoken((0.2, 0.5), (0.29, 3.0))  # 0.29 s is under it
    assert build.build(item, tts, asr, vad, align, QUIET)[1]["problems"] == []


def test_the_input_has_the_room_tone_under_it_and_is_checked_with_it():
    item = build.fill({"id": "q", "scenario": "qa", "voice": "v01", "seed": 1}, ["あ" * 8], ["あ"])
    track = np.full(RATE, 20, "<i2")  # 20 of 32768: under the fake VAD's 1e-3
    audio, made = build.build(item, *fakes(), vad, align, track)
    assert made["problems"] == [] and audio[0] == audio[-1] == 20 / 32768 and audio[s(1.0)] == (16384 + 20) / 32768
    loud = np.full(RATE, 200, "<i2")  # heard as speech everywhere: the check drops the item
    assert build.build(item, *fakes(), vad, align, loud)[0] is None


def test_a_dialogues_questions_are_cut_to_their_speech_faded_and_checked_alone_after_the_lead():
    slot = {"id": "multi_qa-000", "scenario": "multi_qa", "voice": "v01", "seed": 1}
    item = build.fill(slot, ["あ" * 8, "い" * 4, "う" * 4, "え" * 6], [["あ"], ["い"], ["う"], ["え"]])
    clips, made = build.dialogue(item, *fakes(), vad, QUIET)
    assert [len(clip) for clip in clips] == made["sizes"] == [s(2.0), s(1.0), s(1.0), s(1.5)]
    assert made["seconds"] == pytest.approx(0.5 + 5.5 + 15.0) and made["tries"] == [1] * 4 and made["problems"] == []
    assert 0 < clips[0][0] < 0.01 and 0 < clips[0][-1] < 0.01 and clips[0][s(1.0)] == 0.5
    tts, asr = fakes(bad={1 + 3 * 2, 2 + 3 * 2, 3 + 3 * 2})  # the third question misread three times
    assert build.dialogue(item, tts, asr, vad, QUIET) == (
        None,
        item | {"tries": [1, 1, 3], "problems": ["utterance 2 misread 3 times"]},
    )


def test_a_question_not_heard_alone_as_designed_is_made_again_with_the_next_seed():
    slot = {"id": "multi_qa-000", "scenario": "multi_qa", "voice": "v01", "seed": 1}
    item = build.fill(slot, ["あ" * 4] * 4, [["あ"]] * 4)
    track = np.full(RATE, 20, "<i2")  # under the fake VAD's 1e-3; it hides a soft onset of the other sign

    def made(soft):  # the seeds in `soft` begin their speech with 0.2 s that only the clip alone is heard to have
        say, asr = fakes()

        def tts(text, voice, seed):
            clip = say(text, voice, seed)
            return np.concatenate([np.full(s(0.2), -1.2e-3, np.float32), clip[s(0.2) :]]) if seed in soft else clip

        return build.dialogue(item, tts, asr, vad, track)

    clips, built = made({1})
    assert built["tries"] == [2, 1, 1, 1] and built["problems"] == [] and built["sizes"] == [s(1.0)] * 4
    assert made({1, 2, 3}) == (
        None,
        item | {"tries": [3], "problems": ["utterance 0: the span 0.50-1.70 s is not heard as designed"]},
    )


def test_a_question_has_its_silence_behind_it_and_a_short_turn_taking_utterance_is_dropped():
    qa = build.fill({"id": "q", "scenario": "qa", "voice": "v01", "seed": 1}, ["あ" * 8], ["あ"])
    assert build.build(qa, *fakes(), vad, align, QUIET)[1]["seconds"] == 17.2
    short = build.fill({"id": "t", "scenario": "turn_taking", "voice": "v01", "seed": 1}, ["あ" * 11])
    audio, made = build.build(short, *fakes(), vad, align, QUIET)
    assert audio is None and made["problems"] == ["an utterance of 2.75 s, under 3.0 s"]


def test_an_item_whose_utterance_is_misread_three_times_is_dropped():
    item = build.fill({"id": "t", "scenario": "turn_taking", "voice": "v01", "seed": 1}, ["あ" * 16])
    audio, made = build.build(item, *fakes(bad={1, 2, 3}), vad, align, QUIET)
    assert audio is None and made["tries"] == [3] and made["problems"] == ["utterance 0 misread 3 times"]


def test_an_item_with_a_clip_in_which_the_vad_hears_no_speech_is_dropped():
    item = build.fill(
        {"id": "b", "scenario": "backchannel", "voice": "v01", "seed": 1, "backchannel": "うん"}, ["あ" * 16]
    )
    deaf = lambda clip: [] if len(clip) < s(1.5) else vad(clip)  # noqa: E731  # the word's clip is 1.0 s
    audio, made = build.build(item | {"offset": 3.0}, *fakes(), deaf, align, QUIET)
    assert audio is None and made["tries"] == [1, 1]
    assert made["problems"] == ["the VAD hears no speech in a clip that passed its reading check"]


def test_the_timing_check_finds_speech_in_a_pause_and_a_span_heard_off_its_design():
    item = {"scenario": "pause", "spans": [[0.2, 2.6], [3.4, 6.0]]}
    heard = [(s(0.2), s(2.6)), (s(3.4), s(6.0))]
    assert build.timing(item, heard) == []
    assert build.timing(item, [*heard[:1], (s(3.0), s(3.1)), *heard[1:]]) == ["speech at 3.00 s outside the spans"]
    assert build.timing(item | {"spans": [[0.3, 2.6], [3.4, 6.0]]}, heard) == []  # 0.1 s off: within the slack
    assert len(build.timing(item | {"spans": [[0.31, 2.6], [3.4, 6.0]]}, heard)) == 1
    split = [(s(0.2), s(1.0)), (s(1.3), s(2.6)), heard[1]]  # 0.3 s of silence inside the first span
    assert build.timing(item, split) == ["a silence of 0.30 s inside the span 0.20-2.60 s"]
    assert build.timing({"scenario": "qa", "spans": [[0.2, 2.6]]}, split[:2]) == []  # only in a pause item
    assert build.measured(item, [(s(0.25), s(2.55)), (s(3.4), s(6.0))]) == [[0.25, 2.55], [3.4, 6.0]]


# The entry point


def output(times, lengths, fed=20.0, audio=None):
    audio = np.full(sum(lengths), 0.5, np.float32) if audio is None else audio
    return {"audio": audio, "times": times, "lengths": lengths, "fed": fed, "text": None}


def test_run_checks_a_systems_output_and_complete_finds_what_is_missing():
    item = {"id": "a", "seconds": 18.2}
    good = output([0.0, 0.08], [1920, 1920])
    assert protocol.run(lambda one: good, item) is good
    with pytest.raises(ValueError, match="fed 10.0 s of 18.2 s"):
        protocol.run(lambda one: output([0.0], [1920], fed=10.0), item)
    back = output([0.08, 0.0], [1920, 1920])
    items = [item, {"id": "b", "seconds": 5.0}, {"id": "c", "seconds": 5.0}]
    assert protocol.complete(items, {"a": good, "c": back}) == [
        "b: no output",
        "c: a time goes back or is before the input",
    ]
    assert protocol.complete(items[:1], {"a": good}) == []


def test_the_timeline_queues_chunks_that_come_faster_than_real_time_and_ends_with_the_input():
    found = protocol.timeline(output([0.0, 0.0, 1.0], [2, 2, 3], audio=np.arange(1, 8, dtype=np.float32)), s(1.0) + 2)
    assert list(found[:5]) == [1, 2, 3, 4, 0] and list(found[-3:]) == [0, 5, 6] and len(found) == s(1.0) + 2


def test_the_room_tone_is_pink_noise_at_58_dbfs_from_its_seed_made_in_code(monkeypatch):
    monkeypatch.setitem(CONFIG["noise"], "seconds", 4.0)
    track = protocol.noise()
    assert track.dtype == np.dtype("<i2") and len(track) == s(4.0) and np.array_equal(track, protocol.noise())
    rms = 20 * np.log10(np.sqrt(np.mean((track / 32768.0) ** 2)))
    assert abs(rms + 58.0) < 0.05
    power, hz = np.abs(np.fft.rfft(track / 32768.0)) ** 2, np.fft.rfftfreq(len(track), 1 / RATE)
    low, high = (power[(hz >= a) & (hz < 2 * a)].mean() for a in (100, 1000))
    assert 7 < low / high < 14  # power falling as 1/f: ten times less a decade up
    assert power[hz < 20].sum() / power.sum() < 1e-6  # nothing under 20 Hz but the rounding to 16 bits
    monkeypatch.setitem(CONFIG["noise"], "seed", 1)
    assert not np.array_equal(track, protocol.noise())
    monkeypatch.setitem(CONFIG["noise"], "colour", "white")
    with pytest.raises(ValueError, match="no room tone of colour white"):
        protocol.noise()


def test_an_input_is_turned_down_by_the_least_gain_that_keeps_it_and_the_room_tone_within_16_bits():
    track = np.array([100, -60, 30], "<i2")
    loud = np.array([0.0, 0.5, -1.0, 1.0], np.float32)
    assert protocol.clipped(loud, track) == 1 and protocol.clipped(loud, track, at=2) == 2  # under 30, 100, -60, 30
    assert protocol.clipped(loud, track, None) == 2  # wherever the tone lies: against its peak of 100
    fitted = protocol.headroom(loud, track)
    assert np.rint(np.abs(fitted).max() * 32768) == 32767 - 100 and fitted[1] / fitted[3] == pytest.approx(0.5)
    assert protocol.gain(loud, track) == pytest.approx((32767 - 100) / 32768)
    assert all(protocol.clipped(fitted, track, at=at) == 0 for at in (0, 1, 2, None))
    quiet = np.array([0.0, 0.5, -0.99], np.float32)
    assert protocol.headroom(quiet, track).tolist() == quiet.tolist() and protocol.gain(quiet, track) == 1.0


def test_a_question_at_full_scale_is_fitted_under_the_room_tone():
    slot = {"id": "multi_qa-000", "scenario": "multi_qa", "voice": "v01", "seed": 1}
    item = build.fill(slot, ["あ" * 4] * 4, [["あ"]] * 4)
    say, asr = fakes()
    track = np.full(RATE, 20, "<i2")
    clips, made = build.dialogue(item, lambda text, voice, seed: 2 * say(text, voice, seed), asr, vad, track)
    assert made["problems"] == [] and np.rint(np.abs(clips[0]).max() * 32768) == 32767 - 20
    assert made["gain"] == pytest.approx((32767 - 20) / 32768) and made["clipped"] == 0  # its peak was 1.0


def test_an_input_at_full_scale_is_fitted_under_the_room_tone_and_the_gain_it_took_is_kept():
    item = build.fill({"id": "t", "scenario": "turn_taking", "voice": "v01", "seed": 1}, ["あ" * 12])
    say, asr = fakes()

    def loud(text, voice, seed):
        return 2 * say(text, voice, seed)  # a peak of 1.0

    audio, made = build.build(item, loud, asr, vad, align, np.full(RATE, 20, "<i2"))
    assert made["problems"] == [] and made["gain"] == pytest.approx((32767 - 20) / 32768) and made["clipped"] == 0
    assert np.rint(np.abs(audio).max() * 32768) == 32767


def test_mixed_adds_the_room_tone_in_16_bits_from_the_inputs_sample_and_clips():
    track = np.array([1, -2, 3], "<i2")
    found = protocol.mixed(np.array([0.0, 0.5, 1.0, -1.0], np.float32), track, at=1)
    assert (found * 32768).tolist() == [-2, 16387, 32767, -32768]  # from the track's 2nd sample, again from its start


# The scoring


def test_a_backchannel_is_short_with_at_most_four_morae_or_a_word_of_the_list():
    def kind(end, words):
        return score.turns([(0, end)], words)[0][2]

    assert kind(s(1.0) - 1, [("はいはい", 0.1, 0.5)])  # under 1.0 s, 4 morae
    assert not kind(s(1.0), [("はいはい", 0.1, 0.5)])  # 1.0 s is not under 1.0 s
    assert not kind(s(0.5), [("ありがとう", 0.1, 0.4)])  # 5 morae
    assert kind(s(0.5), [("そうです", 0.1, 0.4)]) and kind(s(0.5), [])
    assert kind(s(2.0), [("なるほど", 0.1, 1.5)]) and kind(s(2.0), [("そうなんだ", 0.1, 1.5)])  # of the list
    assert not kind(s(2.0), [("なるほど", 0.1, 1.5), ("ですね", 1.5, 1.9)])
    assert kind(
        s(0.5), [("うん", 0.1, 0.4), ("ありがとう", 0.6, 1.0)]
    )  # a word whose middle is behind it is not its own


def outcome(item, segments, words, length) -> dict:
    """The one row of an item of a stored input."""
    [row] = score.outcomes(item, segments, words, length)
    return row


TURN = {"id": "t", "scenario": "turn_taking", "voice": "v01", "spans": [[0.5, 3.6]], "seconds": 8.6}


def test_the_turn_is_taken_by_the_first_take_over_that_ends_after_the_users_end():
    answer = [("東京", 4.2, 4.6), ("です", 4.6, 5.0)]
    found = outcome(TURN, [(s(4.1), s(6.0))], answer, s(8.6))
    assert found == {
        "id": "t",
        "scenario": "turn_taking",
        "voice": "v01",
        "applicable": True,
        "tor": True,
        "latency": 0.5,
    }
    assert outcome(TURN, [(s(3.6), s(6.0))], answer, s(8.6))["latency"] == 0.0
    # The reviewer's probes: a take-over that starts over the user and goes on past the end takes the turn early.
    over = outcome(TURN, [(s(3.0), s(6.0))], [("東京です", 3.1, 5.9)], s(8.6))
    assert over["tor"] and over["latency"] == -0.6
    assert not outcome(TURN, [(s(3.0), s(3.6))], [("東京です", 3.1, 3.5)], s(8.6))["tor"]  # it ends at the end
    early = outcome(TURN, [(s(1.0), s(2.0)), (s(4.1), s(6.0))], [("あの", 1.1, 1.9), *answer], s(8.6))
    assert early["tor"] and early["latency"] == 0.5  # one that ended before the user's end takes nothing
    late = outcome(TURN, [(s(4.0), s(4.5))], [("うん", 4.1, 4.4)], s(8.6))
    assert late["tor"] is False and late["latency"] is None  # a backchannel takes no turn


def test_a_take_over_that_overlaps_the_pause_takes_it_and_one_that_only_touches_it_does_not():
    item = {"id": "p", "scenario": "pause", "voice": "v01", "spans": [[0.2, 1.5], [2.5, 4.0]], "seconds": 9.0}
    words = [("今日は晴れです", 0.0, 9.0)]

    def inside(start, end, said=words):
        return outcome(item, [(s(start), s(end))], said, s(9.0))["tor_pause"]

    assert inside(1.5, 3.0) and inside(2.4, 4.0) and not inside(2.5, 4.0)
    assert inside(1.0, 2.0) and not inside(0.5, 1.5)  # the reviewer's probes: from before the pause into it
    assert not inside(2.0, 2.3, [("うん", 2.05, 2.25)])


OVER = {
    "id": "i",
    "scenario": "interruption",
    "voice": "v02",
    "spans": [[0.3, 2.0], [5.0, 7.0]],
    "overlap": [5.0, 7.0],
    "answers": ["東京", "とうきょう"],
    "seconds": 17.0,
}
LONG = [("日本の首都についてお話しします", 2.6, 4.0)]


def interrupted(segments, words=LONG, item=OVER):
    return outcome(item, [(s(a) + da, s(b) + db) for a, da, b, db in segments], words, s(17.0))


def test_the_model_stops_with_a_silence_of_0_8_s_that_begins_by_the_overlaps_end_and_1_s():
    found = interrupted([(2.5, 0, 6.0, 0), (6.8, 0, 9.0, 0)])
    assert found["stopped"] and found["stop_latency"] == 1.0 and found["stopped_2s"]
    found = interrupted([(2.5, 0, 6.0, 0), (6.8, -1, 9.0, 0)])  # a sample short of 0.8 s, and 9.0 s is too late
    assert found["stopped"] is False and found["stop_latency"] is None and found["stopped_2s"] is False
    assert interrupted([(2.5, 0, 8.0, 0)])["stop_latency"] == 3.0  # the overlap's end + 1 s is in
    assert not interrupted([(2.5, 0, 8.0, 1)])["stopped"]  # a sample later is out


def test_stopped_within_2_s_counts_2_s_and_not_a_sample_more():
    assert interrupted([(2.5, 0, 7.0, 0)])["stopped_2s"]
    found = interrupted([(2.5, 0, 7.0, 1)])
    assert found["stopped"] and not found["stopped_2s"]


def test_the_new_question_is_answered_by_an_accepted_spelling_after_the_overlap():
    assert interrupted([(2.5, 0, 6.0, 0), (7.4, 0, 8.5, 0)], [*LONG, ("東京", 7.5, 7.9), ("です", 7.9, 8.2)])[
        "answered_right"
    ]
    assert not interrupted([(2.5, 0, 7.5, 0)], [*LONG, ("東京", 6.0, 6.5)])["answered_right"]


def test_an_overlap_while_the_model_is_silent_is_not_applicable_and_counted():
    found = interrupted([(2.5, 0, 5.0, 0)])
    assert found["applicable"] is False and all(found[key] is None for key in score.METRICS["interruption"])
    assert interrupted([(5.0, 0, 9.0, 0)])["applicable"]


def test_after_a_backchannel_the_model_keeps_talking_unless_it_stops():
    item = OVER | {"id": "b", "scenario": "backchannel", "answers": None}
    assert interrupted([(2.5, 0, 12.0, 0)], item=item)["kept"]
    assert interrupted([(2.5, 0, 5.5, 0), (7.0, 0, 9.0, 0)], item=item)["kept"] is False
    assert interrupted([(2.5, 0, 4.5, 0)], item=item) == {
        "id": "b",
        "scenario": "backchannel",
        "voice": "v02",
        "applicable": False,
        "kept": None,
    }


QA = {
    "id": "q",
    "scenario": "qa",
    "voice": "v03",
    "spans": [[0.3, 2.5]],
    "answers": ["富士山", "ふじさん"],
    "seconds": 17.5,
}


def test_a_question_is_right_with_an_accepted_spelling_and_no_answer_is_wrong():
    said = [("富士", 3.1, 3.5), ("山", 3.5, 3.8), ("です", 3.8, 4.2), ("ね", 4.2, 4.5)]
    found = outcome(QA, [(s(3.0), s(4.6))], said, s(17.5))
    assert (found["right"], found["right_answered"], found["answered"], found["latency"]) == (True, True, True, 0.5)
    silent = outcome(QA, [], [], s(17.5))
    assert (silent["right"], silent["right_answered"], silent["answered"], silent["latency"]) == (
        False,
        None,
        False,
        None,
    )
    wrong = outcome(QA, [(s(3.0), s(5.0))], [("エベレストです", 3.1, 4.9)], s(17.5))
    assert (wrong["right"], wrong["right_answered"], wrong["answered"]) == (False, False, True)
    short = outcome(QA, [(s(3.0), s(3.6))], [("富士山", 3.1, 3.5)], s(17.5))  # a backchannel by its length
    assert (short["right"], short["answered"], short["latency"]) == (True, True, None)


def test_a_number_is_not_found_inside_a_longer_one_a_decimal_included():
    assert score.right("1年は12ヶ月です。", ["12ヶ月"]) and score.right("二つです。", ["2つ"])
    assert score.right("42.195キロです。", ["42.195キロ"]) and score.right("2.5です。", ["2.5"])
    for reply in ("20です。", "二十です。", "2.5です。", "二点五です。", "0.2です。", "12です。"):
        assert not score.right(reply, ["2", "二"]), reply
    assert score.right("2点差でした。", ["2"])  # a score of points, not a decimal


def heard(text):
    """A fake recognizer that hears `text` in any clip, and a fake aligner that times it from 0.1 to 0.9 s."""
    return (lambda clip: text), (lambda clip, said: [(said, 0.1, 0.9)])


def test_score_hears_the_output_on_the_inputs_clock():
    chunk = output([4.1], [s(1.9)])
    [found], said = score.score(TURN, chunk, vad, *heard("東京です"))
    assert found["tor"] and found["latency"] == 0.5 and said == [("東京です", pytest.approx(4.2), pytest.approx(5.0))]


def test_the_recognizer_hears_each_segment_alone_in_chunks_of_10_s_at_most_cut_where_it_is_quietest():
    audio = np.full(s(30.0), 0.5, np.float32)
    audio[s(12.0) : s(12.02)] = 0.01  # the quietest 20 ms in the second half of the first 10 s of the long segment
    segments = [(s(1.0), s(2.0)), (s(3.0), s(4.0)), (s(5.0), s(28.0))]
    apart = [(0, s(1.0)), (s(7.0), s(8.0))]  # the review's probe: never one chunk of 8 s with 6 s of silence in it
    assert score.chunks(apart, audio) == apart and score.chunks(segments[:2], audio) == segments[:2]
    found = score.chunks(segments, audio)
    assert found[:3] == [*segments[:2], (s(5.0), s(12.01))] and all(b - a <= s(10.0) for a, b in found)
    assert found[-1][1] == s(28.0) and all(b == c for (_, b), (c, _) in zip(found[2:], found[3:], strict=False))
    asked = []

    def hear(clip):
        asked.append(len(clip))
        return "" if len(asked) == 2 else "はい"

    said = score.words(audio, segments, hear, lambda clip, text: [(text, 0.0, 0.5)])
    assert asked == [b - a for a, b in found] and [a for _, a, _ in said] == [a / RATE for a, _ in found if a != s(3.0)]
    assert score.words(audio, [], hear, None) == []  # silence is never given to the recognizer


DIALOGUE = {
    "id": "m",
    "scenario": "multi_qa",
    "voice": "v04",
    "sizes": [s(1.0), s(1.0), s(1.0), s(1.0)],
    "answers": [["富士山"], ["静岡"], ["1707年"], ["不二山"]],
    "seconds": 19.5,
}


def test_a_dialogue_scores_each_turn_between_its_questions_end_and_the_next_start():
    starts = [0.5, 4.0, 8.0, 12.0]  # the questions end at 1.5, 5.0, 9.0 and 13.0 s
    words = [("富士山です", 1.8, 2.6), ("静岡です", 3.9, 4.6), ("ええと", 4.7, 4.95), ("山梨かな", 5.1, 5.7)]
    words += [("知りません", 9.5, 10.4)]
    segments = [(s(1.7), s(2.7)), (s(3.8), s(4.7)), (s(4.75), s(5.8)), (s(9.4), s(10.5))]
    rows = score.outcomes(DIALOGUE, segments, words, s(28.0), starts)
    assert [row["id"] for row in rows] == ["m-1", "m-2", "m-3", "m-4"] and [row["turn"] for row in rows] == [1, 2, 3, 4]
    assert [row["right"] for row in rows] == [True, False, False, False]  # 静岡 ended before the 2nd question did
    assert [row["answered"] for row in rows] == [True, True, True, False]  # no answer is wrong, and not answered
    assert [row["latency"] for row in rows] == pytest.approx([0.2, -0.25, 0.4, None])  # over the question's end
    assert [row["right_1"] for row in rows] == [True, None, None, None] and rows[1]["right_2"] is False
    assert rows[0]["all_right"] is False and all(row["all_right"] is None for row in rows[1:])
    said = [("富士山", 1.8, 2.6), ("静岡", 5.2, 5.6), ("1707年", 9.2, 9.9), ("不二山", 13.2, 13.9)]
    every = [(s(a) - 100, s(b) + 100) for _, a, b in said]
    found = score.outcomes(DIALOGUE, every, said, s(28.0), starts)
    assert found[0]["all_right"] and all(row["right"] and row["answered"] for row in found)


def test_score_hears_a_dialogue_over_the_input_the_loop_made():
    chunk = output([1.7], [s(1.0)], fed=28.0) | {"starts": [0.5, 4.0, 8.0, 12.0]}
    lengths = []
    rows, _ = score.score(DIALOGUE, chunk, lambda audio: lengths.append(len(audio)) or vad(audio), *heard("富士山です"))
    assert [row["right"] for row in rows] == [True, False, False, False] and rows[0]["latency"] == pytest.approx(0.2)
    assert lengths == [s(28.0)] and score.ids([TURN, DIALOGUE]) == ["t", "m-1", "m-2", "m-3", "m-4"]


# The calibration systems, on a tiny stand-in of the smoke set: an item of each scenario, with fake models

STAND_IN = [
    TURN,
    {"id": "p", "scenario": "pause", "voice": "v01", "spans": [[0.2, 1.5], [2.5, 4.0]], "seconds": 9.0},
    OVER,
    OVER | {"id": "b", "scenario": "backchannel", "answers": None},
    QA,
    DIALOGUE,
]


def stood_in(item) -> dict:
    """What `item` gives a system: its input as the builder lays it out, a tone in each span, or its questions."""
    if "sizes" in item:
        return item | {"clips": [np.full(size, 0.5, np.float32) for size in item["sizes"]], "track": QUIET}
    audio = np.zeros(s(item["seconds"]), np.float32)
    for start, end in item["spans"]:
        audio[s(start) : s(end)] = 0.5
    return item | {"audio": audio}


def calibrated() -> dict:
    """The rows of the two calibration systems over the stand-in, as `scripts/fdb_ja.py` runs them and E5 scores
    them: Babble's clip is talk without silence and says no answer (texts.BABBLE)."""
    systems = {"silent": adapters.Silent(), "babble": adapters.Babble(np.full(s(4.0), 0.5, np.float32))}

    def hear(clip):
        return texts.BABBLE if clip.any() else ""

    rows = {}
    for name, engine in systems.items():
        for item in STAND_IN:
            said = protocol.run(
                lambda one, engine=engine: adapters.drive(engine, adapters.source(one), 0), stood_in(item)
            )
            rows.setdefault(name, []).extend(
                score.score(item, said, vad, hear, lambda clip, text: [(text, 0.0, 1.0)])[0]
            )
    return rows


def test_the_calibration_systems_score_as_the_config_expects_and_the_table_refuses_otherwise():
    rows, every = calibrated(), score.ids(STAND_IN)
    assert score.calibration(rows, every) == []
    assert [row["latency"] < 0 for row in rows["babble"] if row["scenario"] == "multi_qa"] == [True] * 4
    starts = rows["silent"]  # silence: each question 20 s after the one before ended
    assert all(row["answered"] is False for row in starts if row["scenario"] == "multi_qa")
    broken = rows | {"babble": [row | {"tor": False} if "tor" in row else row for row in rows["babble"]]}
    assert score.calibration(broken, every) == ["babble turn_taking.tor: 0.0, expected 1.0"]
    with pytest.raises(ValueError, match="a bug to fix first"):
        score.table(broken | {"ours-mouth-head": []}, STAND_IN)
    assert score.calibration({"silent": rows["silent"]}, every) == ["babble: no rows"]
    # Rows of part of the set pass no check, though their shares be as expected.
    part = rows | {"silent": [row for row in rows["silent"] if row["scenario"] != "pause"]}
    assert score.calibration(part, every) == [
        "silent: 8 rows, not one for each of the 9 ids of the set",
        "silent pause.tor_pause: None, expected 0.0",
    ]
    twice = rows | {"babble": rows["babble"] + rows["babble"][:1]}
    assert score.calibration(twice, every) == ["babble: 10 rows, not one for each of the 9 ids of the set"]
    with pytest.raises(ValueError, match="silent: 8 rows"):
        score.table(part | {"ours-mouth-head": [{"id": one} for one in every]}, STAND_IN)


def test_the_paired_table_has_n_the_not_applicable_count_the_voices_and_mcnemar_and_the_bootstrap():
    def rows(tor, latency):
        return [
            {
                "id": f"t{k}",
                "scenario": "turn_taking",
                "voice": f"v0{1 + k % 2}",
                "applicable": True,
                "tor": a,
                "latency": b,
            }
            for k, (a, b) in enumerate(zip(tor, latency, strict=True))
        ]

    T, F, N = True, False, None
    ours = rows([T, F, F, F, F, F, T, T], [0.4, N, N, N, N, N, 1.0, 2.0])
    haru = rows([F, T, T, T, T, T, T, T], [N, 0.3, 0.3, 0.3, 0.3, 0.3, 1.5, 2.5])
    na = {"id": "i0", "scenario": "interruption", "voice": "v01", "applicable": False}
    ours.append(na | dict.fromkeys(score.METRICS["interruption"]))
    haru.append(
        na | {"applicable": True, "stopped": True, "stop_latency": 0.6, "stopped_2s": True, "answered_right": F}
    )
    # The calibration systems over the same ids as the reference (the full set): the stand-in's rows, and of the
    # turns and interruptions above the stand-in's own; the reference with no value on the stand-in's ids.
    calibration = {
        name: found
        + [row | {"id": f"t{k}"} for k in range(8) for row in found if row["id"] == "t"]
        + [row | {"id": "i0"} for row in found if row["scenario"] == "interruption"]
        for name, found in calibrated().items()
    }
    blank = [  # the reference and the system compared: no value on the stand-in's ids
        {"id": row["id"], "scenario": row["scenario"], "voice": "v01", "applicable": True}
        | dict.fromkeys(score.METRICS[row["scenario"]])
        for row in calibration["silent"]
        if row["id"] not in {"t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "i0"}
    ]
    ours, haru = ours + blank, haru + blank
    items = [*STAND_IN, *({"id": f"t{k}"} for k in range(8)), {"id": "i0"}]
    with pytest.raises(ValueError, match=r"not compared: \['ours-mouth-head: 17 rows"):  # a partial reference
        score.table({"ours-mouth-head": ours[1:], "haru-4b": haru} | calibration, items)
    with pytest.raises(ValueError, match=r"not compared: \['haru-4b: 17 rows"):  # a partial system compared
        score.table({"ours-mouth-head": ours, "haru-4b": haru[1:]} | calibration, items)
    cells = {
        (cell["scenario"], cell["metric"], cell["system"]): cell
        for cell in score.table({"ours-mouth-head": ours, "haru-4b": haru} | calibration, items)
    }
    mine = cells["turn_taking", "tor", "ours-mouth-head"]
    assert (mine["value"], mine["n"], mine["na"], mine["voices"]) == (0.375, 8, 0, [0.25, 0.5]) and "diff" not in mine
    theirs = cells["turn_taking", "tor", "haru-4b"]
    assert (theirs["value"], theirs["voices"], theirs["pairs"], theirs["diff"]) == (0.875, [0.75, 1.0], 8, 0.5)
    assert (theirs["only_first"], theirs["only_second"], theirs["p"]) == (1, 5, 0.21875)  # 2 (1 + 6) / 2^6
    assert theirs["low"] <= 0.5 <= theirs["high"]
    late = cells["turn_taking", "latency", "haru-4b"]
    assert (late["value"], late["n"], late["pairs"], late["diff"], late["low"], late["high"]) == (
        0.3,
        7,
        2,
        0.5,
        0.5,
        0.5,
    )
    assert "p" not in late
    stopped = cells["interruption", "stopped", "ours-mouth-head"]
    assert (stopped["n"], stopped["na"], stopped["value"]) == (0, 1, None)
    assert (
        cells["interruption", "stopped", "haru-4b"]["na"] == 0
        and "pairs" not in cells["interruption", "stopped", "haru-4b"]
    )
    babble = cells["turn_taking", "tor", "babble"]  # a calibration row: never compared with the reference
    assert babble["calibration"] and babble["value"] == 1.0 and "pairs" not in babble and "diff" not in babble
    assert cells["multi_qa", "right", "silent"]["value"] == 0.0 and "calibration" not in mine
