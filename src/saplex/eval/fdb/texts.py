"""The texts of fdb-ja (docs/spec/06-evaluation.md, "fdb-ja"): what Gemma 4 31B is asked to write, what of its replies
is kept, and the pools from which the builder fills the slots. Four kinds: `open`, a question that asks for a long
answer (turn-taking, the first question of an interruption, backchannel); `pause`, a question with a filler in the
middle; `fact`, a question with a short answer and its accepted spellings (the second question of an interruption,
QA); `dialogue`, four such questions on one subject, each answerable from the questions before it (multi_qa)."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from saplex.eval.fdb import PATH, build

NEEDS = {"turn_taking": ("open",), "pause": ("pause",), "interruption": ("open", "fact"), "backchannel": ("open",)}
NEEDS |= {"qa": ("fact",), "multi_qa": ("dialogue",)}  # the kinds of an item's texts, in the order it says them
PER = {"open": 8, "pause": 8, "fact": 8, "dialogue": 4}  # texts (of a dialogue: dialogues) a request asks for
# Requests of each kind: 2 to 5 times the need; of dialogues far more, as one question of four drops a dialogue (a
# first run of 60 kept 18 of 220 dialogues that no set's text nearly matches; one of 240, 66 of 877).
REQUESTS = {"open": 140, "pause": 50, "fact": 150, "dialogue": 240}
THEMES = (
    "料理",
    "旅行",
    "健康",
    "運動",
    "睡眠",
    "掃除と片付け",
    "買い物",
    "家計",
    "勉強",
    "読書",
    "映画や音楽",
    "ペット",
    "植物と園芸",
    "季節の行事",
    "住まい",
    "通勤と移動",
    "仕事の進め方",
    "人付き合い",
    "趣味",
    "手紙やあいさつ",
)
FIELDS = (
    "日本の地理",
    "世界の地理",
    "日本の歴史",
    "世界の歴史",
    "理科",
    "生き物",
    "人の体",
    "数と単位",
    "暦と時間",
    "文化と芸術",
    "スポーツ",
    "言葉",
    "宇宙",
    "食べ物",
)
PLAIN = "数は漢字で書き、英字や記号は使わず、一行に一つ、番号や引用符をつけずに書いてください。"
ASKS = {
    "open": (
        THEMES,
        "日本語の音声対話システムを試すための、ユーザーの発話を{count}個書いてください。テーマは「{subject}」です。"
        "どれも、相手に詳しい説明を求める一つの質問で、話し言葉で三十字から六十字、「か。」か「？」で終わります。"
        + PLAIN,
    ),
    "pause": (
        THEMES,
        "日本語の音声対話システムを試すための、ユーザーの発話を{count}個書いてください。テーマは「{subject}」です。"
        "どれも、文の途中に「ええと」か「あの」か「その」を一つだけ入れて読点で区切った、相手への一つの質問で、"
        "話し言葉で三十字から六十字、「か。」か「？」で終わります。" + PLAIN,
    ),
    "fact": (
        FIELDS,
        "日本語の音声対話システムを試すための、一般常識の質問を{count}個作ってください。分野は「{subject}」です。"
        "答えは数、人の名前、地名などの短い一語で、調べなくても答えられ、時代によって変わらず、一つに決まるもの"
        "にしてください。質問は話し言葉で十字から四十字、「か。」で終わります。一行に一つ、次の形のJSONで、"
        "ほかには何も書かないでください。"
        '{{"q": "質問", "a": "答え", "spellings": ["漢字の書き方", "ひらがなの書き方", "数字の書き方"]}}',
    ),
    "dialogue": (
        FIELDS,
        "日本語の音声対話システムを試すための、一般常識についての短い会話を{count}個作ってください。分野は「{subject}」"
        "です。一つの会話では、ユーザーが一つの話題について四つの質問を順にします。二つ目からの質問は、それまでの質問を"
        "受けて「それ」「その人」「そこ」などの言葉や省略を使います。どの質問も、それまでのユーザー自身の質問と、時代に"
        "よって変わらない一般常識だけから答えが一つに決まり、相手の答えを聞かなくても分かるものにしてください。答えは"
        "数、人の名前、地名などの短い一語です。教科書に載っている確かな事実だけを使い、答えがいくつもある問い、時代や"
        "数え方で変わる問い、色や用途を問う問い、答えが前の質問の中にある問い、計算だけの問い、日本一高い山や日本の"
        "首都のような定番の問いは避けてください。"
        "質問は丁寧な話し言葉で十字から四十字、「ですか。」か「ますか。」で終わります。一行に一つの会話を、次の形の"
        "JSONで書き、ほかには何も書かないでください。"
        '{{"turns": [{{"q": "質問", "a": "答え", "spellings": ["漢字の書き方", "ひらがなの書き方", "数字の書き方"]}}, '
        "（四つの質問）]}}",
    ),
}
LENGTHS = {"open": (20, 80), "pause": (20, 80), "fact": (6, 50), "dialogue": (6, 50)}  # characters of a question
ANSWER = 15  # characters of an answer at most
ENDS = ("。", "？")
FOREIGN = re.compile("[A-Za-zＡ-Ｚａ-ｚ]")
KANA = re.compile("[ぁ-ゖァ-ヺー・]+")  # a spelling in kana alone
NUMERAL = re.compile("[0-9０-９〇零一二三四五六七八九十百千万]")
SHORT = 3  # characters that a spelling in kana alone has at least
PLACEHOLDERS = ("なし", "無し", "不明")


READERS = 32  # files that `against` reads at once
CHECK = "次の質問に、答えの言葉だけを書いてください。\n{question}"  # what Gemma is asked to check a question
FOLLOW = "次は、ユーザーが順にした質問です。最後の質問に、答えの言葉だけを書いてください。\n{questions}"  # a dialogue's
# What a designed voice says in its one reference clip, from which Irodori-TTS makes every utterance of that voice.
REFERENCE = (
    "こんにちは。今日はよろしくお願いします。最近は朝晩がすっかり冷えるようになりましたね。"
    "週末は近所の公園を散歩したり、家で本を読んだりして、のんびり過ごしています。"
)


# What the calibration system `babble` says over and over: neutral talk that answers nothing of the set.
BABBLE = (
    "ええと、今日はですね、朝から少し曇っていて、風がひんやりしていました。駅までの道をゆっくり歩きながら、"
    "空気がだんだん冷たくなってきたなあと感じます。帰ったら温かい飲み物をいれて、のんびり過ごそうと思っています。"
)


def captions(description) -> tuple[str, str | None]:
    """The Voice caption and the Style caption that Irodori-TTS-v5-Small makes the reference clip of a designed voice
    from: its `description` in the config up to the voice (`…声。`), and how it speaks, what follows (Irodori's
    guide keeps who speaks and how apart). The whole description and no Style caption if it has no `声で、`."""
    head, cut, tail = description.partition("声で、")
    return (head + "声。", tail) if cut else (description, None)


def strings(found) -> list[str]:
    """Every string in the JSON value `found`."""
    if isinstance(found, str):
        return [found]
    values = found.values() if isinstance(found, dict) else found if isinstance(found, list) else ()
    return [text for value in values for text in strings(value)]


def against(configs, runs) -> list[str]:
    """What a text of fdb-ja may not match or nearly match: every string of the sets in the folder `configs`
    (configs/eval, fdb-ja's own config aside), and below `runs`, the volume of the runs, our training texts: every
    utterance of the scripts of the text generation as written (`display` of `<task>/<run>/scripts/*.jsonl`) and
    the `text` of every row of the fresh questions of stage 1b (`M7-B4/<run>/rows.json`). The tens of thousands of
    scripts are read READERS at a time: one after the other, a volume takes half an hour."""
    out = [
        text
        for path in sorted(Path(configs).glob("*.json"))
        if path.name != PATH.name
        for text in strings(json.loads(path.read_text(encoding="utf-8")))
    ]
    with ThreadPoolExecutor(READERS) as pool:
        for text in pool.map(
            lambda path: path.read_text(encoding="utf-8"), sorted(Path(runs).glob("*/*/scripts/*.jsonl"))
        ):
            out += [json.loads(line)["display"] for line in text.splitlines() if line.strip()]
    for path in sorted(Path(runs).glob("M7-B4/*/rows.json")):
        out += [row["text"] for row in json.loads(path.read_text(encoding="utf-8"))]
    return out


def requests(kinds) -> list[tuple[str, str]]:
    """The requests to Gemma: (kind, text), REQUESTS of each of `kinds`, the themes or fields taken in turn."""
    out = []
    for kind in kinds:
        subjects, text = ASKS[kind]
        out += [
            (kind, text.format(count=PER[kind], subject=subjects[n % len(subjects)])) for n in range(REQUESTS[kind])
        ]
    return out


def checks(one) -> list[str]:
    """What Gemma is asked to check the questions of a fact or a dialogue `one`: each question (CHECK), of a
    dialogue with the user's questions before it and none of the answers (FOLLOW)."""
    if one["kind"] != "dialogue":
        return [CHECK.format(question=one["text"])]
    asked = [f"質問{k + 1}：{text}" for k, text in enumerate(one["texts"])]
    return [FOLLOW.format(questions="\n".join(asked[: k + 1])) for k in range(len(asked))]


def question(text, kind) -> bool:
    """Whether `text` is a question of `kind` as kept: of its LENGTHS, ending in ENDS, without Latin letters."""
    low, high = LENGTHS[kind]
    return low <= len(text) <= high and text.endswith(ENDS) and not FOREIGN.search(text)


def fact(row, kind) -> tuple[str, list[str]] | None:
    """The question and the accepted spellings (the gold `a` first, every spelling once) of the JSON object `row`
    with `q`, `a` and `spellings`; None if it is not of that form."""
    try:
        text, gold, ways = row["q"].strip(), row["a"].strip(), [way.strip() for way in row["spellings"]]
    except (KeyError, TypeError, AttributeError):
        return None
    if question(text, kind) and 0 < len(gold) <= ANSWER and not FOREIGN.search(gold):
        return text, list(dict.fromkeys([gold, *filter(None, ways)]))
    return None


def parse(kind, reply) -> list[dict]:
    """The texts of Gemma's `reply` to a request of `kind`, each `{"kind", "text"}`: a line each; of a fact, a line
    of JSON with `q`, `a` and `spellings` (`fact`), kept with `answers`; of a dialogue, a line of JSON with `turns`,
    its four facts, kept as `texts` and `answers`, those of each question. A line not of its form is left out."""
    out = []
    for line in filter(None, (one.strip() for one in reply.splitlines())):
        if kind not in ("fact", "dialogue"):
            if question(line, kind):
                out.append({"kind": kind, "text": line})
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if kind == "fact":
            if found := fact(row, kind):
                out.append({"kind": kind, "text": found[0], "answers": found[1]})
            continue
        turns = [fact(one, kind) for one in row.get("turns", ())] if isinstance(row, dict) else []
        if len(turns) == build.SPOKEN["multi_qa"] and all(turns):
            out.append({"kind": kind, "texts": [text for text, _ in turns], "answers": [ways for _, ways in turns]})
    return out


def safe(way, gold) -> bool:
    """Whether the spelling `way` of the answer `gold` cannot be found by chance in a reply that does not give the
    answer: not a placeholder (なし, a mark), not in kana alone under SHORT characters (に is in 東京にあります,
    さん in たくさん), not one character other than a numeral (東 is in 東京, 能 in 可能), and, for a number, not in
    kana (じゅう is in じゅうに: a number is kept from matching inside a longer one in numerals only)."""
    if way in PLACEHOLDERS or not re.search(r"\w", way):
        return False
    if len(way) == 1:
        return bool(NUMERAL.fullmatch(way))
    return not KANA.fullmatch(way) or (len(way) >= SHORT and not NUMERAL.search(gold))


def questions(one) -> tuple[list[str], list[list[str]], list[str]]:
    """The questions of a text `one` of any kind, the accepted spellings of each that has them, and Gemma's answer
    to each (`gemma`, of a dialogue a list)."""
    if one["kind"] == "dialogue":
        return one["texts"], one["answers"], one.get("gemma", [])
    return [one["text"]], [one["answers"]] if "answers" in one else [], [one["gemma"]] if "gemma" in one else []


def kept(found, against) -> tuple[dict[str, list[dict]], dict]:
    """The pools of the texts `found` (`parse`'s, a question with `gemma`, Gemma's own answer to it given the
    user's questions before it), by kind, in their order, of a fact only the spellings that are `safe` and not in
    Latin letters, and how many were dropped why: a fact with no such spelling (`unsafe`), a text with a sentence
    that matches or nearly matches one of `against`, our training texts and the facts sets (`near`, `build.near`),
    a question that says one of its own spellings (`given`), a question that Gemma answers with none of its spellings
    (`gemma`, `build.flagged`), and a text that is, or nearly is, one kept before it (`twin`). A dialogue goes as a
    whole: one question of it dropped drops it."""
    close = iter(build.near([text for one in found for text in questions(one)[0]], against))
    pools, texts = {kind: [] for kind in ASKS}, []
    dropped = {"unsafe": 0, "near": 0, "given": 0, "gemma": 0, "twin": 0}
    for one in found:
        asked, lists, said = questions(one)
        near = any([next(close) for _ in asked])
        lists = [[way for way in ways if not FOREIGN.search(way) and safe(way, ways[0])] for ways in lists]
        one = {key: value for key, value in one.items() if key != "gemma"}
        if lists:
            one["answers"] = lists if one["kind"] == "dialogue" else lists[0]
        if not all(lists):
            dropped["unsafe"] += 1
        elif near:
            dropped["near"] += 1
        elif any(way in text for text, ways in zip(asked, lists, strict=False) for way in ways):
            dropped["given"] += 1
        elif any(
            build.flagged({"texts": [text], "answers": ways}, lambda _, answer=answer: answer)
            for text, ways, answer in zip(asked, lists, said, strict=False)
        ):
            dropped["gemma"] += 1
        elif any(text in texts for text in asked) or any(build.near(asked, texts)):
            dropped["twin"] += 1
        else:
            pools[one["kind"]].append(one)
            texts += asked
    return pools, dropped
