"""The Japanese texts of the text generation, in one place: what the user simulator is told, and the request for
the readings (docs/spec/03-data-pipeline.md, "Text generation").

A model copies the spelling it is shown (docs/decisions/0016-persona-writes-ai-in-katakana.md), so these texts
show no letter, no digit and no bracket: only what an utterance may have, line breaks, and the colon of a label.
No native speaker has read them (docs/reports/M1-02-textgen.md).
"""

import functools
from pathlib import Path

# What the dialogues are about, one a line, each fitting the sentence 「今日の話題は、…です。」: the 30 typed for the
# dry run (small talk, advice, knowledge, how-to, opinions, recent events, design-plan 5.2, five of each), then those
# that Gemma wrote (`textgen.topics`) and a review kept. Read when a script is drawn: only the image of the text
# generation carries the file, and the other images that import this module never open it.
TOPICS_FILE = Path(__file__).resolve().parents[3] / "configs" / "data" / "topics.txt"


@functools.cache
def topics() -> tuple[str, ...]:
    return tuple(TOPICS_FILE.read_text(encoding="utf-8").split())


# Who speaks. Each fits the sentence 「あなたの役は、…」.
PERSONAS = (
    "二十代の大学生です。明るくて、少しせっかちです。",
    "三十代の会社員です。仕事が忙しくて、少し疲れています。",
    "四十代の看護師です。落ち着いていて、てきぱきと話します。",
    "五十代の自営業の人です。話好きで、よく笑います。",
    "六十代の、定年で仕事をやめた人です。ゆっくり、ていねいに話します。",
    "七十代の、一人で暮らしている人です。のんびりしていて、昔の話が好きです。",
    "高校生です。遠慮がちで、言葉を探しながら話します。",
    "三十代の、子育てをしている人です。いつも急いでいて、手短に話します。",
    "二十代の、会社に入ったばかりの人です。まじめで、少し緊張しています。",
    "四十代の、料理が好きな人です。気さくで、たとえ話をよくします。",
)
# The register of the speaker.
STYLES = (
    "です・ます調で、ていねいに話します。",
    "友だちに話すような、くだけた言葉で話します。",
    "です・ます調を基本に、ときどきくだけた言い方がまじります。",
)
# The kinds of a user utterance: its share of the mix in percent, and what the simulator is told. Design-plan 5.2
# has 45/25/15/15; trailing ends are raised and statements lowered because recorded speech is almost all statements
# and seldom trails (docs/decisions/0135-aimed-synthetic-dialogues.md).
KINDS = {
    "question": (40, "次の発話では、はっきりした質問かお願いを一つします。長さは一文から三文です。"),
    "statement": (10, "次の発話では、自分のことや最近あったことを、質問にしないで話します。長さは一文から三文です。"),
    "trailing": (
        35,
        "次の発話では、何かを言いかけて、最後まで言い切らずに終わります。"
        "「{}」や「{}」のような言葉で止めて、終わりに「…」と書きます。",
    ),
    "short": (15, "次の発話では、相づちやお礼のような、ひとことだけの短い反応をします。"),
}
# Percent of the utterances of a drawn kind other than `short` that are asked for a thinking pause at a place of the
# writer's choosing (`textgen.pause`): behind a filler or a form that goes on, where the composer can put one.
THINK = 25
# A writer copies the examples it is shown (the pilots of M7-C8): PAUSE shows two fillers of FILLERS and the trailing
# kind two endings of ENDINGS, drawn per script (`textgen.fillers`, `textgen.endings`), so that copies spread; PAUSE
# names the other place in words, with no content word to copy, and keeps every other "…" out of the utterance.
FILLERS = ("えーと", "あの", "うーん", "その", "なんか", "ええと", "まあ")
ENDINGS = ("んですけど", "んだけど", "と思って", "けど", "ので", "から", "とか", "かなって", "みたいな")
PAUSE = (
    "この発話の途中で一度だけ、言葉を探して止まります。"
    "「{}…」か「{}…」のような言いよどみのすぐ後か、文がまだ続く助詞のすぐ後で止まり、"
    "そこに「…」を一つ書いて、そのあと発話を続けます。"
    "途中の「…」はそこだけにして、ほかの言いよどみの後や、「。」や「？」のすぐ後には書きません。"
)
SIMULATOR = (
    "あなたは、音声で話すエーアイの「サプ」と会話をしている人の役を演じます。その人が声に出して言う言葉だけを書きます。\n"
    "あなたはサプではなく、サプに話しかける側の人です。サプが言いそうな返事や、手伝いの申し出は書きません。\n"
    "あなたの役は、{persona}\n"
    "今日の話題は、{topic}です。\n"
    "{style}\n"
    "日本語の話し言葉で書きます。「えーと」や「あの」のような言いよどみや、言い直しが入ってもかまいません。\n"
    "書いた言葉はそのまま声に出して読まれます。ひらがな、カタカナ、漢字、句読点だけを使います。\n"
    "アルファベット、算用数字、記号、絵文字、かっこは使いません。数字は漢数字で書き、英語の言葉はカタカナで書きます。\n"
    "発話は改行をせずに一行で書きます。話し手の名前、説明、ト書きは書きません。"
)
NAMES = {"user": "人", "agent": "サプ"}  # the speakers, as the judge of stage 4a reads them
OPENING = "会話はまだ始まっていません。あなたから話しかけます。\n{kind}\n最初の発話を書いてください。"
NEXT = "ここまでの会話です。\n{lines}{kind}\nあなたの次の発話を書いてください。"
READING = (
    "次の文を声に出して読むとき、下の言葉は文の中でどう読みますか。\n"
    "一行に一つ、言葉、コロン、カタカナの読みの順に、下の順番のまま書いてください。"
    "伸ばす音は「ー」で書きます。ほかのことは書きません。\n"
    "たとえば、言葉が「三日」なら「三日：ミッカ」と書きます。\n"
    "文：{display}\n"
    "言葉：\n{words}"
)


# Stage 4a: the user speaks over a reply (docs/spec/03-data-pipeline.md, "Barge-in on the data side").
OVER = (
    "サプの最後の返事は、あなたが途中で話し始めたので、「…」のところで止まりました。その先は聞いていません。\n"
    "次の発話は、その返事をさえぎって言う言葉です。聞いていない先の内容には触れません。\n"
)
STOP_PHRASE = "次の発話では、「ちょっと待って」のような、相手の話を止める短いひとことだけを言います。"
MONOLOGUE = (
    "次の発話では、最近あったことや、いま考えていることを、ひとりで長く話します。"
    "六文から八文で、全部で百五十字から二百字くらいです。短い文を「。」で区切って続けます。途中で質問はしません。"
)
OTHER = {"stop_phrase": STOP_PHRASE, "monologue": MONOLOGUE}  # the kinds that are not drawn for a dialogue
JUDGE = (
    "次は、音声で話すエーアイの「サプ」と、ある人との会話です。\n{lines}"
    "サプの最後の返事は、人が途中で話し始めたので、「…」のところで止まりました。人はその先を聞いていません。\n"
    "このあと、会話は次のように続きます。\n{rest}"
    "この続きは、人が聞いたところまでの会話と合っていますか。人が聞いていない内容に触れていたり、"
    "返事をさえぎって言う言葉として不自然だったりすれば「いいえ」、合っていれば「はい」と、一言だけ答えてください。"
)

# What Gemma is asked for the topics (`textgen.topics`): eight of each category of design-plan 5.2 in each domain.
CATEGORIES = (
    "ふだんの暮らしの雑談",
    "身近な悩みの相談",
    "ものごとの知識や仕組みについての質問",
    "何かのやり方やこつ",
    "どちらがよいかなどの意見",
    "自分に最近あった出来事",
)
DOMAINS = (
    "食べ物と料理",
    "住まいと家事",
    "仕事と職場",
    "学校と勉強",
    "家族と子育て",
    "友だちと人づきあい",
    "体の調子と睡眠",
    "お金と買い物",
    "趣味と遊び",
    "旅行と乗り物",
    "季節と天気",
    "自然と生き物",
    "町と地域の暮らし",
    "道具と機械",
    "言葉と文化",
    "運動とスポーツ",
    "音楽と絵",
    "本と映画",
    "年中行事",
    "動物とペット",
)
TOPIC_ASK = (
    "音声で話すエーアイと人が会話をするときの、今日の話題を考えます。\n"
    "話題の種類は、{category}です。\n"
    "分野は、{domain}です。\n"
    "この種類と分野に合う話題を、ちがうものを八つ考えてください。\n"
    "どれも「今日の話題は、…です。」の「…」のところにそのまま入る、短い言葉にします。"
    "たとえば「週末の過ごし方」や「緑茶と紅茶の違い」のような形です。\n"
    "実在の人、会社、店、商品、作品の名前は使いません。病気の治療、法律、政治、宗教、大人向けの話題は選びません。\n"
    "ひらがな、カタカナ、漢字だけで書きます。一行に一つずつ書き、番号、記号、説明は書きません。"
)


def simulator(persona, topic, style, kind, history, over=False, pause=(), endings=()) -> list[dict]:
    """The conversation that asks the simulator for the next utterance of the user, of the kind `kind`. `history`
    has the texts of the exchanges so far as (user, agent). With `over` the user speaks over the last reply, which
    ends in "…" where the user stopped hearing it; a `stop_phrase` is what such an utterance can be. A `monologue`
    is the long utterance of a script of stage 4b. With `pause`, two fillers, the utterance has a "…" where the user
    stops to find words (PAUSE, showing them). A trailing utterance is shown the two `endings` (ENDINGS)."""
    lines = "".join(f"あなた：{user}\nサプ：{agent}\n" for user, agent in history)
    told = OTHER.get(kind) or KINDS[kind][1].format(*endings)
    said = (OVER if over else "") + told + (PAUSE.format(*pause) if pause else "")
    ask = NEXT.format(lines=lines, kind=said) if history else OPENING.format(kind=said)
    system = SIMULATOR.format(persona=persona, topic=topic, style=style)
    return [{"role": "system", "content": system}, {"role": "user", "content": ask}]


def judge(heard, rest) -> list[dict]:
    """The conversation that asks whether `rest`, the utterances that follow as (role, text), fit the dialogue
    `heard`, (role, text) as the user heard it: its last reply ends in "…" where the user spoke over it."""
    lines, rest = ("".join(f"{NAMES[role]}：{text}\n" for role, text in said) for said in (heard, rest))
    return [{"role": "user", "content": JUDGE.format(lines=lines, rest=rest)}]


def reading(display, words) -> list[dict]:
    """The conversation that asks for the readings of `words`, parts of the utterance `display`, one per line."""
    return [{"role": "user", "content": READING.format(display=display, words="\n".join(words))}]
