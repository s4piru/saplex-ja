"""The questions of stage 1b (task M7-B4; docs/spec/03-data-pipeline.md, "Fresh questions for stage 1b"): spoken
statements with one to three details (a number with its counter, a time or a date, a name) that the answer must
repeat, each question unique, a tenth or more of them in minimal pairs.

A question is a plan: an optional opener, one to three clauses of CLAUSES and an ask of ASKS, and the details that
fill the slots of the clauses (`{N人}` a number with the counter 人, `{T}` a time, `{D}` a date, `{P}` a surname,
`{L}` a place, `{K}` a name in katakana). A detail keeps its surface as written in the question and every
spelling that `saplex.eval.sets.right` folds to it, so a scorer and a loss weight can find it in an answer. The
frame of a question is its text with every detail replaced by ＊.
"""

import random
import re
from collections import Counter

from saplex.cloud.real_sets import HIRAGANA, spellings
from saplex.text.kana import to_kana

SLOT = re.compile(r"\{(T|D|P|L|K|N[^}]*)\}")
MARK = "＊"
DETAILS = (1, 2, 3)  # the details of a question, and how often each is drawn
WEIGHTS = (0.45, 0.35, 0.20)
OPENER = 0.4  # of the questions begin with an opener
PAIRS = 0.15  # of the questions are in minimal pairs

# (counter, fewest, most, step) of a number, and the clauses that hold it.
COUNTERS = {
    "人": (2, 60, 1), "個": (2, 99, 1), "枚": (2, 99, 1), "冊": (2, 40, 1), "本": (2, 99, 1), "台": (2, 80, 1),
    "匹": (2, 30, 1), "回": (2, 50, 1), "階": (2, 40, 1), "歳": (3, 95, 1), "年": (2, 99, 1), "ページ": (12, 480, 1),
    "円": (300, 9800, 100), "キロ": (2, 90, 1), "度": (5, 38, 1), "点": (20, 99, 1), "号室": (101, 960, 1),
    "段": (12, 300, 1), "番": (2, 99, 1), "袋": (2, 30, 1), "箱": (2, 40, 1), "杯": (2, 20, 1), "件": (2, 60, 1),
    "分間": (5, 90, 5), "日間": (2, 30, 1), "メートル": (20, 900, 10),
}  # fmt: skip
NUMBERS = [
    ("人", "今度の飲み会には{N人}が来る予定です。", "party"),
    ("人", "うちのクラスの生徒は全部で{N人}います。", "school"),
    ("人", "新しく会社に入った社員は{N人}です。", "work"),
    ("個", "お土産のお菓子を{N個}買ってきました。", "shopping"),
    ("個", "冷蔵庫にりんごが{N個}入っています。", "home"),
    ("枚", "コピー用紙を{N枚}用意しておきました。", "work"),
    ("枚", "年賀状を{N枚}書かないといけません。", "home"),
    ("冊", "図書館で本を{N冊}借りてきました。", "hobby"),
    ("冊", "今月は漫画を{N冊}買いました。", "hobby"),
    ("本", "ペットボトルのお茶を{N本}買っておきました。", "shopping"),
    ("本", "花壇にチューリップを{N本}植えました。", "home"),
    ("台", "あの駐車場には車が{N台}止められます。", "town"),
    ("台", "うちの会社のパソコンは全部で{N台}あります。", "work"),
    ("匹", "庭に野良猫が{N匹}来ています。", "pets"),
    ("匹", "水槽に金魚が{N匹}います。", "pets"),
    ("回", "今週はジムに{N回}行きました。", "sports"),
    ("回", "この映画はもう{N回}も見ました。", "hobby"),
    ("階", "新しい事務所は{N階}にあるそうです。", "work"),
    ("歳", "祖母は来月で{N歳}になります。", "family"),
    ("歳", "うちの犬は今年で{N歳}なんです。", "pets"),
    ("年", "このお店は創業して{N年}になります。", "town"),
    ("ページ", "いま読んでいる小説は{Nページ}あります。", "hobby"),
    ("円", "昨日食べたお弁当は{N円}でした。", "shopping"),
    ("円", "今月の食費の予算は{N円}までです。", "home"),
    ("キロ", "今朝は川沿いを{Nキロ}走りました。", "sports"),
    ("度", "今日の最高気温は{N度}だそうです。", "weather"),
    ("点", "この前の英語のテストは{N点}でした。", "school"),
    ("号室", "友達が泊まっているホテルの部屋は{N号室}です。", "travel"),
    ("段", "裏山の石段は全部で{N段}あるそうです。", "travel"),
    ("番", "病院の受付で渡された番号札は{N番}でした。", "town"),
    ("袋", "お米を{N袋}買わないといけません。", "shopping"),
    ("箱", "引っ越しの荷物は段ボール{N箱}になりました。", "home"),
    ("杯", "朝からコーヒーをもう{N杯}も飲んでいます。", "home"),
    ("件", "今朝からメールが{N件}も届いています。", "work"),
    ("分間", "毎朝{N分間}ストレッチをしています。", "sports"),
    ("日間", "夏休みは{N日間}もらえることになりました。", "travel"),
    ("メートル", "あの橋の長さは{Nメートル}ほどあるそうです。", "town"),
]  # fmt: skip
TIMES = [
    ("明日は{T}に家を出る予定です。", "plans"),
    ("病院の予約が{T}に入りました。", "town"),
    ("次の電車は{T}に出発します。", "travel"),
    ("会議は{T}から始まることになりました。", "work"),
    ("目覚まし時計を{T}にセットしておきました。", "home"),
    ("友達とのランチは{T}に決まりました。", "plans"),
    ("宅配便が{T}に届く予定になっています。", "home"),
    ("サッカーの試合は{T}に始まります。", "sports"),
    ("美容院の予約を{T}にしました。", "town"),
    ("映画館に{T}に着けばいいそうです。", "hobby"),
    ("授業は{T}に終わります。", "school"),
    ("夕食は{T}に食べることが多いです。", "home"),
]
DATES = [
    ("旅行の出発日は{D}です。", "travel"),
    ("母の誕生日は{D}なんです。", "family"),
    ("引っ越しは{D}に決まりました。", "home"),
    ("歯医者の予約が{D}に入っています。", "town"),
    ("レポートの締め切りは{D}までです。", "school"),
    ("同窓会は{D}に開かれます。", "plans"),
    ("コンサートのチケットは{D}の公演です。", "hobby"),
    ("新しい仕事は{D}から始まります。", "work"),
]
NAMES = [
    ("{P}さんから昼ごろに電話がありました。", "work"),
    ("来週は{P}さんとランチに行くことになりました。", "plans"),
    ("隣に引っ越してきたのは{P}さんという方です。", "town"),
    ("部長の{P}さんに仕事の相談をしました。", "work"),
    ("来月から{P}先生がうちの担任になります。", "school"),
    ("友達の{P}さんが結婚するそうです。", "family"),
    ("来月は{L}に旅行する予定です。", "travel"),
    ("祖母は{L}で一人暮らしをしています。", "family"),
    ("先週は出張で{L}まで行ってきました。", "work"),
    ("帰りは{L}の駅で乗り換えます。", "travel"),
    ("今度の週末は{L}へ遊びに行きます。", "plans"),
    ("うちの犬の名前は{K}といいます。", "pets"),
    ("駅の近くで{K}というカフェを見つけました。", "town"),
    ("息子は今年から{K}というチームに入りました。", "sports"),
    ("先日、{K}というゲームを買いました。", "hobby"),
]
BOTH = [  # two or three details in one clause
    ("{T}に{L}の駅前で{P}さんと待ち合わせです。", "plans"),
    ("{D}に{P}さんと{L}へ出かける約束をしました。", "travel"),
    ("{P}さんの家は{L}にあって、駅から歩いて{N分間}かかります。", "town"),
    ("{D}の{T}に{K}というお店を予約しました。", "town"),
    ("{L}までの切符を{N枚}買って、{T}の電車に乗ります。", "travel"),
    ("{P}さんは{N歳}で、{L}に住んでいます。", "family"),
    ("{D}の{T}から{N人}で会議をします。", "work"),
    ("{K}の散歩は毎朝{T}で、{Nキロ}ほど歩きます。", "pets"),
]
OPENERS = [
    "ちょっと聞いてください。", "今日、思い出したことがあります。", "お願いがあるんですが、聞いてもらえますか。",
    "さっき友達と話したんですが、", "実は最近こんなことがありました。", "あのね、聞いてほしいことがあるんです。",
    "予定のことで相談があります。", "昨日の夜に決まったことなんですが、", "ええと、まず状況を話しますね。",
    "メモがわりに話しますね。", "忘れないうちに話しておきます。", "今ちょっと困っているんです。",
]  # fmt: skip
ASKS = [
    "念のため、今の内容をもう一度確認してもらえますか。", "忘れないように、まとめて復唱してください。",
    "メモを取りたいので、いま話したことを繰り返してもらえますか。", "間違っていないか、もう一度言ってみてください。",
    "今の話を短くまとめてください。", "私が言ったことを、そのまま確認してください。",
    "一つずつ確認しながら、整理してもらえますか。", "今の内容で合っているか教えてください。",
    "いま言ったことを、もう一度聞かせてください。", "大事なところだけ、読み上げてもらえますか。",
    "聞き間違いがないように、繰り返してくれますか。", "予定を忘れないように、何か一言ください。",
    "どう思いますか。私の話の要点も添えて答えてください。", "この予定でうまくいくと思いますか。理由も教えてください。",
    "何か気をつけることはありますか。話の内容にふれながら教えてください。", "要点をひとことで言うと、どうなりますか。",
    "今の話を、あなたの言葉で言い直してもらえますか。", "確認のために、いま聞いたことを言ってみてください。",
    "ちゃんと伝わったか心配なので、聞こえた通りに言ってください。", "手帳に書くので、もう一度ゆっくり言ってください。",
    "これで準備は足りていますか。聞いた内容に合わせて教えてください。", "私の話を整理して、順番に教えてください。",
    "あとで人に伝えるので、内容を確認させてください。", "いまの話を、そのまま言い直すとどうなりますか。",
    "ここまでの話で、大事な点を教えてください。", "聞いた内容を、一文にまとめてもらえますか。",
    "間違えて覚えていたら困るので、確かめてください。", "今言った内容を、順番に読み上げてください。",
]  # fmt: skip
SURNAMES = (
    "佐藤 鈴木 高橋 田中 伊藤 渡辺 佐々木 山口 斎藤 山崎 阿部 後藤 長谷川 石井 遠藤 青木 福田 "
    "太田 西村 藤井 金子 岡本 藤原 三浦 中川 原田 松田 竹内 中島 小野 田村 中野 原 平野 上田 "
    "大野 武田 杉山 千葉 菊地 野口 松井 今井 河野 工藤 大塚 小島 古川 内田 横山 宮崎 石田 谷口 "
    "安藤 丸山 大久保 久保 柴田 関 平井 北村 新井 西田 菅原 増田 高木 河合 市川 水野 土屋 川崎 "
    "内山 大川 吉川 星野 浅野 堀 荒木 野村 黒田 松尾 秋山 久保田 岩崎 木下 島田 本田 宮本 大橋 "
    "平田 三宅 今村 白石 沢田 小松 富田 山下 森田 高田 上野 渡部 大島 赤坂 竹田 永井 福島 川口 "
    "服部 田口 松下 西川 中田 川村 菊池 吉村 浜田 矢野 和田 桜井 古賀 長田"
).split()
PLACES = (
    "函館 盛岡 秋田 山形 福島 水戸 宇都宮 前橋 川越 千葉 鎌倉 富山 福井 甲府 岐阜 浜松 津 大津 "
    "京都 奈良 姫路 和歌山 鳥取 松江 山口 徳島 高松 松山 高知 佐賀 長崎 大分 宮崎 那覇 品川 "
    "渋谷 上野 吉祥寺 八王子 大宮 川崎 藤沢 小田原 熱海 軽井沢 高山 倉敷 尾道 別府 日光 宇治 "
    "鳴門 萩 酒田 弘前 唐津 呉 湯布院 草津 箱根 伊勢 出雲 佐世保 長岡 小樽 旭川 帯広 釧路 大阪 "
    "堺 西宮 尼崎 豊田 岡崎 浦和 柏 松戸 立川 町田 川口 所沢 高崎 郡山 会津 米沢 鶴岡 能代 "
    "大館 宮古 気仙沼 石巻"
).split()
KATAKANA = (
    "ルナ ミルキー ティアラ ポポ チョコ ハナ ブルーム ネオン サクラ クローバー アポロ "
    "ジュピター ホープ スマイル ドルフィン タイガース イーグル コメット スターズ リバー カモメ "
    "フェニックス ブレイブ ひまわり オリーブ モンブラン パレット ランタン コスモス ハーバー "
    "ノースウィンド リリー ベル チャオ ポテト クッキー プリン ハッピー シロ クロ トラ モモ "
    "ダイス ピース ライオン ホーク ドラゴン ペガサス ウィング サンライズ ムーン スプリング "
    "ブリーズ ミルク ベリー マーブル ジンジャー"
).split()


def number(counter, rng) -> dict:
    """A detail of type number: a value of `counter` (2 to the most of its range), in kanji or in digits."""
    low, high, step = COUNTERS[counter]
    value = rng.randrange(low, high + 1, step)
    forms = spellings("", [(value, counter)])[1:]
    return {"type": "number", "surface": rng.choice(forms[:2]), "forms": forms}


def clock(rng) -> dict:
    """A detail of type time: an hour, with 半 or minutes in steps of five or neither."""
    hour = rng.randint(1, 12) if rng.random() < 0.85 else rng.randint(13, 21)
    kind = rng.random()
    parts, tail = [(hour, "時")], ""
    if kind < 0.25:
        tail = "半"
    elif kind < 0.55:
        parts.append((5 * rng.randint(1, 11), "分"))
    forms = spellings("", parts, tail)[1:]
    return {"type": "time", "surface": rng.choice(forms[:2]), "forms": forms}


def date(rng) -> dict:
    """A detail of type time: a month and a day."""
    month = rng.randint(1, 12)
    day = rng.randint(1, [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1])
    forms = spellings("", [(month, "月"), (day, "日")])[1:]
    return {"type": "time", "surface": rng.choice(forms[:2]), "forms": forms}


def name(pool, rng) -> dict:
    """A detail of type name: a word of `pool` with its readings in hiragana and katakana."""
    written = rng.choice(pool)
    kana = to_kana(written)
    forms = list(dict.fromkeys([written, kana.translate(HIRAGANA), kana]))
    return {"type": "name", "surface": written, "forms": forms}


def detail(kind, rng) -> dict:
    """The detail that fills a slot of `kind` (the letter of the slot, and for a number its counter)."""
    return {
        "T": lambda: clock(rng), "D": lambda: date(rng), "P": lambda: name(SURNAMES, rng),
        "L": lambda: name(PLACES, rng), "K": lambda: name(KATAKANA, rng),
    }.get(kind[0], lambda: number(kind[1:], rng))()  # fmt: skip


def kinds(clauses) -> list[str]:
    """The slots of the clauses, in the order in which they are spoken."""
    return [kind for clause in clauses for kind in SLOT.findall(clause)]


def render(plan, found) -> str:
    """The text of `plan` (`opener`, `clauses`, `ask`) with `found`, one detail per slot, in its slots. With
    None as a detail a slot is MARK: the frame of the question."""
    shown = iter(found)
    text = "".join(
        SLOT.sub(lambda _: (lambda one: one["surface"] if one else MARK)(next(shown)), c) for c in plan["clauses"]
    )
    return plan["opener"] + text + plan["ask"]


def frame(plan) -> str:
    return render(plan, [None] * len(kinds(plan["clauses"])))


def draw(rng) -> dict:
    """A plan with its details: `{opener, clauses, ask, topic, details}`. The details of one question are all
    different."""
    count = rng.choices(DETAILS, WEIGHTS)[0]
    for _ in range(100):
        clauses, topic, slots = [], "", 0
        while slots < count:
            room = count - slots
            many = [one for one in BOTH if len(SLOT.findall(one[0])) <= room]
            options = many if many and rng.random() < 0.25 else [*NUMBERS, *TIMES, *DATES, *NAMES]
            row = rng.choice(options)
            clause, group = (row[1], row[2]) if len(row) == 3 else (row[0], row[1])
            clauses.append(clause)
            topic, slots = topic or group, slots + len(SLOT.findall(clause))
        plan = {"opener": rng.choice(OPENERS) if rng.random() < OPENER else "", "clauses": clauses}
        plan |= {"ask": rng.choice(ASKS), "topic": topic}
        found = [detail(kind, rng) for kind in kinds(clauses)]
        if len({one["forms"][0] for one in found}) == len(found):
            return plan | {"details": found}
    raise RuntimeError("no plan with different details")


def partner(plan, rng) -> dict:
    """The plan of the minimal pair of `plan`: one detail is another of the same slot, everything else is the
    same. Also names the slot (`changed`)."""
    slots = kinds(plan["clauses"])
    at = rng.randrange(len(slots))
    for _ in range(100):
        new = detail(slots[at], rng)
        if new["forms"][0] not in {one["forms"][0] for one in plan["details"]}:
            found = [new if k == at else one for k, one in enumerate(plan["details"])]
            return plan | {"details": found, "changed": at}
    raise RuntimeError("no other detail for a minimal pair")


def questions(count, seed, taken=lambda text: False) -> tuple[list[dict], dict]:
    """`count` unique questions in the order of their ids, PAIRS of them in minimal pairs (the two members next to
    each other, one id `p<number>` and a role `a` or `b`), and the numbers of the draw. A question that `taken`
    says is not for training (`saplex.datagen.fresh.overlaps`), or has a text that is already there, is drawn
    again. A question: `id`, `text`, `frame`, `topic`, `details` (`type`, `surface`, `forms`), `pair` (None or
    `{id, role, changed}`)."""
    rng, seen, rows, numbers = random.Random(f"details:{seed}"), set(), [], Counter()

    def make(plan, pair):
        text = render(plan, plan["details"])
        if text in seen:
            numbers["same text"] += 1
        elif taken(text):
            numbers["overlap"] += 1
        else:
            return {
                "text": text,
                "frame": frame(plan),
                "topic": plan["topic"],
                "details": plan["details"],
                "pair": pair,
            }
        return None

    while len(rows) < count:
        if rng.random() < PAIRS / (2 - PAIRS) and len(rows) + 2 <= count:  # PAIRS of the questions, two of them each
            first = draw(rng)
            second = partner(first, rng)
            pair = {"id": f"p{len(rows):06d}", "changed": second["changed"]}
            made = [make(first, pair | {"role": "a"}), make(second, pair | {"role": "b"})]
            if all(made) and made[0]["text"] != made[1]["text"]:
                seen.update(one["text"] for one in made)
                rows += made
        elif one := make(draw(rng), None):
            seen.add(one["text"])
            rows.append(one)
    for number, row in enumerate(rows):
        row["id"] = f"q{number:06d}"
    return rows, dict(numbers)


# How a user asks back later for a detail that it stated (M7-D2, the pool `recall` of the head data): by the slot of
# the detail, a number by its counter (何 and the counter, but for 円).
BACK = {"T": "何時", "D": "何月何日", "P": "誰", "L": "どこ", "K": "何という名前", "N円": "いくら"}
LEADS = ("", "ところで、", "そういえば、", "えっと、", "あれ、")
TAILS = ("でしたっけ。", "でしたか。", "だったか、もう一度教えてください。")


def recalls(count, seed, taken=lambda text: False) -> list[dict]:
    """`count` statements of one to three details (a plan of `draw` without its ask), each with a question that
    asks back one of its details whose slot no other detail of the statement has: `id`, `text`, `details`,
    `question` and `asked` (the detail). A statement that is there already, or of which `taken` says that it or
    its question is not for training, is drawn again."""
    rng, seen, rows = random.Random(f"recall:{seed}"), set(), []
    while len(rows) < count:
        plan = draw(rng)
        slots = kinds(plan["clauses"])
        alone = [k for k, slot in enumerate(slots) if slots.count(slot) == 1]
        if not alone:
            continue
        at = rng.choice(alone)
        word = BACK.get(slots[at] if slots[at][0] == "N" else slots[at][0], "何" + slots[at][1:])
        question = rng.choice(LEADS) + word + rng.choice(TAILS)
        text = render(plan | {"ask": ""}, plan["details"])
        if text in seen or taken(text) or taken(question):
            continue
        seen.add(text)
        rows.append({"id": f"k{len(rows):06d}", "text": text, "details": plan["details"], "question": question})
        rows[-1]["asked"] = plan["details"][at]
    return rows
