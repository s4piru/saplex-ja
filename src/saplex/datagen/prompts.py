"""The Japanese texts of the text generation, in one place: what the user simulator is told, and the request for
the readings (docs/spec/03-data-pipeline.md, "Text generation").

A model copies the spelling it is shown (docs/decisions/0016-persona-writes-ai-in-katakana.md), so these texts
show no letter, no digit and no bracket: only what an utterance may have, line breaks, and the colon of a label.
No native speaker has read them (docs/reports/M1-02-textgen.md).
"""

# What the dialogues are about: small talk, advice, knowledge, how-to, opinions, recent events (design-plan 5.2),
# five of each. Each fits the sentence 「今日の話題は、…です。」.
TOPICS = (
    "このごろの天気や季節のこと",
    "好きな食べ物のこと",
    "週末の過ごし方",
    "子どものころの思い出",
    "最近見た映画やドラマ",
    "職場の人間関係の悩み",
    "夜なかなか眠れない悩み",
    "引っ越しをするかどうかの迷い",
    "友だちとけんかをしてしまったこと",
    "勉強のやる気が出ない悩み",
    "富士山の高さや歴史",
    "虹ができる仕組み",
    "緑茶と紅茶の違い",
    "日本の祝日の由来",
    "月の満ち欠けの仕組み",
    "おいしいご飯の炊き方",
    "部屋の片づけの進め方",
    "早起きを続けるこつ",
    "観葉植物の育て方",
    "風邪をひいたときの過ごし方",
    "在宅勤務と出社のどちらがよいか",
    "紙の本と電子書籍のどちらがよいか",
    "都会の暮らしと田舎の暮らし",
    "朝型の生活と夜型の生活",
    "ペットを飼うこと",
    "昨日やっと終わった引っ越し",
    "先週行ってきた旅行",
    "今日の仕事での失敗",
    "新しく始めた習い事",
    "久しぶりに会った友だち",
)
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
# The kinds of a user utterance: its share of the mix in percent (design-plan 5.2), and what the simulator is told.
KINDS = {
    "question": (45, "次の発話では、はっきりした質問かお願いを一つします。長さは一文から三文です。"),
    "statement": (25, "次の発話では、自分のことや最近あったことを、質問にしないで話します。長さは一文から三文です。"),
    "trailing": (
        15,
        "次の発話では、何かを言いかけて、最後まで言い切らずに終わります。"
        "「…んですけど」や「…と思って」のような形で止めて、終わりに「…」と書きます。",
    ),
    "short": (15, "次の発話では、相づちやお礼のような、ひとことだけの短い反応をします。"),
}
SIMULATOR = (
    "あなたは、音声で話すエーアイの「サプ」と会話をしている人の役を演じます。その人が声に出して言う言葉だけを書きます。\n"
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


def simulator(persona, topic, style, kind, history, over=False) -> list[dict]:
    """The conversation that asks the simulator for the next utterance of the user, of the kind `kind`. `history`
    has the texts of the exchanges so far as (user, agent). With `over` the user speaks over the last reply, which
    ends in "…" where the user stopped hearing it; a `stop_phrase` is what such an utterance can be. A `monologue`
    is the long utterance of a script of stage 4b."""
    lines = "".join(f"あなた：{user}\nサプ：{agent}\n" for user, agent in history)
    said = (OVER if over else "") + (OTHER.get(kind) or KINDS[kind][1])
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
