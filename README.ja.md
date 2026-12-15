# saplex-ja

論文 "An LLM Is All You Need" (arXiv:2611.14774) の日本語版の実装です。凍結した Qwen3-Omni の thinker が 80 ms ごとに、
話す・間を置く・相手に譲る・話を引き取るを自分で決める、全二重の音声対話モデルです。

- デモ: https://saplex-lemon.pages.dev/ (日本語ページ `/ja/`、英語ページ `/en/`)
- モデルの重み: https://huggingface.co/s4piru/saplex-ja
- ブログ (日本語): https://zenn.dev/s4piru/articles/e7636dfbe02d0f
- ブログ (英語): https://s4piru.org/blog/saplex-ja/
- English: [README.md](README.md) (開発者向けの説明もこちらにあります)

## 公開モデルを動かす

このガイドでは、リポジトリを clone してから、録音した質問にモデルが声で答えるまでを順に説明します。重い処理はすべて
[Modal](https://modal.com) の上で動きます。お手元のコンピュータはコマンドと質問を送り、答えを受け取るだけです。

### 何ができるか

- **高速モード** (既定): mouth だけで動きます。mouth の LoRA を載せた凍結 thinker が聞き取り、80 ms ごとに話す・間を
  置く・譲るを決め、talker が声にします。起動が速く、1 回あたりの費用も安く済みます。
- **スマートモード** (`--head`): 上に加えて head を使います。長めの答えの中身を mouth が head (LoRA なしの同じ
  thinker) に任せ、head が書いた内容を mouth が話します。起動が遅く、1 回あたりの費用はおよそ 2 倍です。

構成、学習データ、測定結果、両モードの限界は `MODEL_CARD.md` にあります。

### 必要なもの

- Python 3.10 以上 (`pyproject.toml`) と git。
- 支払い方法を登録した [Modal](https://modal.com) のアカウント。H200 GPU (141 GB 級) を借りられること。
- [Hugging Face](https://huggingface.co) のアカウントと読み取り用トークン (Settings の Access Tokens で作れます)。
  ベースモデルは公開されていますが、ダウンロードには毎回このトークンを使います。
- お手元に GPU や大きなディスクは要りません。checkout のほかには何も保存しません。ファイルは Modal の 2 つの
  volume に置きます。`saplex-models` (ベースモデル、約 87 GB) と `saplex-runs` (公開ファイル、約 3 GB) です。
- 録音の変換用に、お手元に `ffmpeg` (手順 7)。

### 手順

1. **submodule ごと clone します** (著者の推論コード `third_party/awaken`)。

   ```
   git clone --recurse-submodules https://github.com/s4piru/saplex-ja && cd saplex-ja
   ```

2. **パッケージと Modal のクライアント (extra `cloud`) を入れます。**

   ```
   make setup
   python -m pip install -e ".[cloud]"
   ```

   先に仮想環境を作っておくと安心です (`python -m venv .venv && . .venv/bin/activate`)。

3. **Modal にログインします。** ブラウザが開き、トークンが `~/.modal.toml` に保存されます。

   ```
   modal setup
   ```

4. **Hugging Face のトークンを Modal の secret `huggingface` に、キー `HF_TOKEN` で保存します。** ジョブはここから
   読みます。リポジトリには入りません。

   ```
   modal secret create huggingface HF_TOKEN=<読み取り用トークン>
   ```

5. **ベースモデルを volume `saplex-models` に取ってきます** (1 回だけ。GPU は使いません。Modal 上で detach して動くので、
   途中でターミナルを閉じてもかまいません)。

   ```
   modal run --detach scripts/fetch_models.py::fetch --release --full --minutes 90
   ```

   `run <id>, function call <id>` と表示し、ジョブの終わりを待ちます。`--release` を付けると、公開モデルが読む
   3 つのベースモデルだけを、このプロジェクトが固定したリビジョンで取ってきます。Qwen3-Omni-30B-A3B-Instruct、
   LLM-jp-Moshi-v1、`kyutai/moshiko-pytorch-bf16` の Mimi コーデックで、約 87 GB です。`--release` 付きなら
   お手元の checkout のファイルは何も変わりません (付けないと、固定したモデルをすべて、約 173 GB 取ってきて
   `locks/models.json` を書き換えます)。ジョブは締め切り、つまりコマンドから `--minutes` 分で終わります。

6. **公開ファイルを Hugging Face から volume `saplex-runs` に取ってきます** (1 回だけ。GPU は使いません)。

   ```
   modal run scripts/release.py::pull
   ```

   `configs/serve/profile_ja_live.yaml` が指すパスに、volume にまだないファイルを取ってきて、それぞれ MD5 を
   確かめてから置き、`saplex-runs: <k> files of s4piru/saplex-ja kept, <d> downloaded, every MD5 the release's` と
   表示します。2 回目は何も取ってきません。

7. **質問を録音します。** 日本語で、数秒 (1、2 文) 話してください。録音の道具は何でもかまいません。コマンドが受け付ける
   形式は mono PCM16 WAV 24 kHz だけなので、次のように変換します。

   ```
   ffmpeg -i my_recording.m4a -ac 1 -ar 24000 -c:a pcm_s16le question.wav
   ```

8. **モデルと話します。** 高速モードかスマートモードを選びます。

   ```
   modal run scripts/release.py::talk --wav question.wav           # 高速モード
   modal run scripts/release.py::talk --wav question.wav --head    # スマートモード
   ```

   | オプション | 既定値 | 意味 |
   |---|---|---|
   | `--wav` | (必須) | 質問。mono PCM16 WAV 24 kHz |
   | `--out` | `answer.wav` | 答えを書き出す、お手元のファイル |
   | `--head` | オフ | スマートモード (head を使う) |
   | `--seconds` | 質問の長さ + 20 (最大 180) | 会話全体の秒数 (質問とその後の無音)。質問より短くはならず、最大 180 |
   | `--minutes` | 20 | ジョブの締め切り。コマンドを打った時から数えます |

   モデルは、質問とその後の無音を、実際の会話と同じ速さで聞きます。ジョブが終わると 2 行を表示します。モデルが
   話したテキストと、`answer.wav: opened in <s> s, <s> s, $<cost>` (エンジンの読み込みにかかった秒数、ジョブ全体の
   秒数、Modal の料金での GPU 費用) です。`answer.wav` にはモデルの声だけが会話全体の長さで入っています (mono 24 kHz)。
   あなたが話している間は無音です。好きなプレーヤーで再生してください (macOS なら `afplay answer.wav`、ほかでは
   `ffplay answer.wav`)。

質問の音声は Modal がジョブへの入力として運ぶだけで、どの volume にも書かれません。

### 1 回あたりの時間と費用

`talk` は毎回、H200 1 枚の新しいコンテナを起動し、モデルを読み込んでエンジンをコンパイルしてから答えます。この
プロジェクトの CPU とメモリの設定での Modal の H200 の料金、1 時間 6.39 USD で計算すると次のとおりです。

| モード | エンジンの起動 | 16 秒の質問 1 回の費用 |
|---|---|---|
| 高速 | 約 122 秒 | 約 0.30 USD |
| スマート (`--head`) | 約 275 秒 | 約 0.60 USD |

最初の `talk` だけは、コンテナのイメージを作る (著者のコードを clone して入れる) ため、さらに数分かかります。
GPU メモリは高速モードで約 82 GB、スマートモードで約 84 GB、最大で約 111 GB 使います。

### うまくいかないとき

| 症状 | 対処 |
|---|---|
| ジョブが始まる前に、secret `huggingface` についてのエラーで Modal が止まる | 手順 4 のとおり作ってください。キーの綴りは `HF_TOKEN` です。 |
| `talk` が GPU 待ちのまま進まない | Modal に空いている H200 がありません。待ち時間も `--minutes` に含まれます。時間をおくか、`--minutes` を増やしてください。 |
| `pull` が `these files differ from the release and are not overwritten: [...]` で失敗する | `saplex-runs` に公開版と違うファイルがあります。表示されたファイルを `modal volume rm saplex-runs <path>` で消してから、もう一度 `pull` してください。 |
| `pull` が `<file>: the download has another MD5 than the release` で失敗する | ダウンロードが壊れていました。何も残っていないので、もう一度 `pull` してください。 |
| `talk --head` が `the head pack is not the release's` で失敗する | `pull` (手順 6) を実行してください。 |
| `question.wav: a mono PCM16 file at 24 kHz is needed` | 手順 7 の `ffmpeg` のコマンドで変換してください。 |
| `question.wav: a conversation of <n> s; the engine holds at most 180 s` | 質問を短くするか、`--seconds` を小さくしてください。 |
| 最初の `talk` が表の時間よりずっと長くかかる | イメージは 1 回だけ作られ、エンジンは新しいコンテナごとにコンパイルされます。想定どおりです。 |
| `TimeoutExpired`、ログ付きの `talk failed`、または Modal のタイムアウト | ジョブが締め切りを過ぎました (GPU を長く待った後によく起きます)。`--minutes` を大きくしてやり直してください。 |
| `talk` がモデルの読み込みで失敗する | ベースモデルがありません。手順 5 を最後まで終えてください。 |

### できないこと

- お手元のコンピュータや CPU では動きません。Modal の H200 が 1 枚必要です。
- `talk` はマイクで話し続けるクライアントではなく、録音した質問 1 つに答えます。ストリーミングでのライブ会話は Web の
  デモ (上のリンク) でお試しください。
- 話せるのも聞き取れるのも日本語だけです。研究用のデモで、製品ではありません。答えを人が聞いて確かめてはいません
  (`MODEL_CARD.md`)。

### 次に読むもの

- `MODEL_CARD.md`: 学習データ、測定結果、限界。
- `docs/spec/00-overview.md`: システムの仕組み。
- 一から学習するには: `docs/guide/` の各マイルストーンのガイド。かかった費用は `docs/reports/costs.md` にあります。

## ライセンス

コードは Apache-2.0 です (`LICENSE`、`NOTICE`)。商用利用もできます。重みは Hugging Face で公開しており、作者自身の
権利の範囲では Apache-2.0 です。ただし学習データには、非商用や目的限定の条件が付いたものが含まれます。
`MODEL_CARD.md` の学習データの一覧を確認のうえ、最終的にはご自身の責任で使ってください。作者は法律の専門家では
ありません。モデル、データセット、声には、それぞれの条件があります (`docs/spec/08-costs-licenses-risks.md`)。
