# M7-D4 The page's switch

Code only: nothing was served or deployed, no GPU. Decision: `docs/decisions/0112-the-head-switch.md`.

| Part | Where | Tested by |
|---|---|---|
| `hello{v: 2, ticket, head}`; v1 refused (`protocol`) | `protocol.py`, `protocol.js`, `protocol_vectors.json` | `test_protocol.py`, `protocol.test.mjs` |
| No switch in mid-conversation: a second `hello` closes with `protocol` | `relay._paced` | `test_relay.py` |
| Gateway to worker: `{"epoch", "seconds", "head"}`; missing `head` is off | `gateway.forward`, `worker.py` | `test_gateway.py`, `test_worker.py` |
| Off = start pack alone, delegate 151657 banned; on = head pack + head | `PaperJaEngine.start`, `head_pack` | `test_paper_engine.py` (tiny engine: off equals the engine without a head, token for token) |
| Head pack setting `SAPLEX_HEAD`; persona `configs/persona_ja.txt` in the image | `paper_worker.py`, `cloud_app.py` | `test_paper_worker.py`, `test_cloud_app.py` |
| Mode in the log: `conversation: <reason> after <s> s, the head on/off; ...` | `relay._converse` | `test_relay.py` |
| Page: check box before start, as `HEAD_ON` (off until D5), disabled from start; shown only with `HEAD = true` | `index.html`, `app.js` | `app.test.mjs`, `page.test.mjs` |
| Limits in the texts: `limits` of the answer to a POST, the page's defaults equal to the server's (decision 0122) | `admission.py`, `app.js` (`fill`) | `test_admission.py`, `test_gateway.py`, `app.test.mjs`, `page.test.mjs` |
| The contact on every screen that turns a visitor away; the address in parts, in no file whole | `app.js` (`contact`) | `app.test.mjs` (each state and reason), `page.test.mjs` |

## Left for the temporary server (levels 2 and 3, once a head LoRA exists)

- Deploy with `SAPLEX_ENGINE=paper_ja SAPLEX_HEAD=/runs/<D3 run>/.../model.pt` and a page with `HEAD = true`.
- `open` reads the head pack and swaps it in and back (a bad `SAPLEX_HEAD` stops the cold start): time what it adds.
- `smoke_deploy` (`visit`: `head: false`) and `check_live` (no `head`) run head off; the "on" run needs
  `"head": true` in their first message.

## Text on the page (the owner, 2026-12-10: no explanation; the blog post explains)

| Text a visitor sees | Now |
|---|---|
| Title and heading: saplex-ja 音声対話デモ | kept |
| AI と日本語で話せる、研究用の実験的なデモです。聞くことと話すことを同時に行う音声対話モデルと、最長 3 分間会話できます。パソコンの Chrome または Edge でご利用ください。 | removed |
| AI の声をマイクが拾わないように、ヘッドホンかイヤホンのご利用をおすすめします。 → ヘッドホンをお使いください（スピーカーだと自分の声を拾って止まることがあります） | replaced, now above every state |
| Link to the blog post (address `BLOG` of `app.js`, text in `index.html`) | added, not shown until it has both |
| ヘッド（答えを考える AI）を使う and its description → じっくり答えるモード（試験中） | replaced: the label alone |
| 自由に話しかけてください。 / AI は聞きながら話します。AI が話している途中で話しかけてもかまいません。 | kept / removed |
| Token legend: 文字 話す内容, SE 話し始める, SS 話し終える, pause 間をおく, PAD 無音 | removed |
| Controls: 上の内容を読み、同意します。, マイクを確認する, マイクの音量, 会話を始める, 取り消す, 会話を終了する, 最初に戻る; headings: ご利用の前に, マイクの確認, 順番を待っています, AI を起動しています, 会話中です, 終了しました, ただいまご利用いただけません | kept |
| Status: あなたは N 番目です…, 起動には 3 分ほど…, 残り時間, まもなく終了します。, AI の状態: 聞いています / 話しています, モデル（リビジョン）, AI の発話, AI が出したトークン; the 7 messages of the microphone check, the 11 reasons of `ended`, 4 of the 6 of `closed`, the `noscript` line; the notices below | kept |
| 最長 1 分, 20 秒間 (the notice, and the reason `silence`) | kept; the numbers are the server's limits (N 分 for whole minutes, else N 秒) |
| 本日の公開は終了しました。また後日お試しください。 → 本日の利用枠がなくなりました。次は〇〇（あなたの時間）から使えます。 | replaced (`budget`); 〇〇 is the next 00:00 UTC in the visitor's time and zone, as 12月11日 9:00 JST |
| 本日ご利用いただける回数の上限に達しました。また後日お試しください。 → 本日ご利用いただける回数（2 回）を使い切りました。次は〇〇（あなたの時間）から使えます。 | replaced (`quota`); the 2 is the server's limit |
| もっと試したい方は the contact address までメールでご連絡ください。 (the address a mailto link) | added: every reason of `closed`, the unsupported browser, a microphone check that failed (worklets, audio device), `ended` by a fault (any reason but `end`, `cancelled`, `deadline`, `silence`) |

## Waits for the owner

- The blog post's URL (`BLOG` in `app.js`) and its link text (`<a id="blog">` in `index.html`).
- A microphone that is refused or missing, and JavaScript off, are states in which the visitor cannot start but
  which the owner's list does not name: they show no contact (JavaScript off cannot: the script builds the address).
- The notices kept on the page (remove any that should go):
  - 会話の相手は AI です。人間ではありません。
  - 会話中のマイクの音声は、処理のために海外（既定ではアメリカ合衆国）のサーバーへ送信されます。
  - 音声も会話の内容も保存しません。記録するのは、応答の速さなどの数値だけです。
  - AI の返答は、不正確なことや不適切なことがあります。
  - 緊急のときや、医療・法律・お金に関する判断には使わないでください。
  - 1 回の会話は最長 1 分です。20 秒間あなたの声が聞こえないと、会話は自動的に終了します。
  - ほかのタブやアプリに切り替えても、会話は続きます。終えるときは「会話を終了する」を押してください。
  - 「会話を始める」を押すと、自動的なアクセスでないことを確認するために、Cloudflare 社の Turnstile という仕組みを読み込みます。この確認のために、お使いのブラウザは Cloudflare 社のサーバーと通信します。
  - 会話の前に、マイクの音量を確認します。確認はこの端末の中だけで行い、音声はどこにも送信しません。
  - 待っている間、マイクの音声は送信されません。
