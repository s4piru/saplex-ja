# M7-D4 The page's switch

Nothing deployed: the levels below ran in a temporary app. Decision: `docs/decisions/0112-the-head-switch.md`.

| Part | Where | Tested by |
|---|---|---|
| `hello{v: 2, ticket, head}`; v1 refused (`protocol`) | `protocol.py`, `protocol.js`, `protocol_vectors.json` | `test_protocol.py`, `protocol.test.mjs` |
| No switch in mid-conversation: a second `hello` closes with `protocol` | `relay._paced` | `test_relay.py` |
| Gateway to worker: `{"epoch", "seconds", "head"}`; missing `head` is off | `gateway.forward`, `worker.py` | `test_gateway.py`, `test_worker.py` |
| Off = start pack alone, delegate 151657 banned; on = head pack + head | `PaperJaEngine.start`, `head_pack` | `test_paper_engine.py` (tiny engine: off equals the engine without a head, token for token) |
| Head pack setting `SAPLEX_HEAD`; persona `configs/persona_ja.txt` in the image | `paper_worker.py`, `cloud_app.py` | `test_paper_worker.py`, `test_cloud_app.py` |
| Mode in the log: `conversation: <reason> after <s> s, the head on/off; ...` | `relay._converse` | `test_relay.py` |
| Page: check box before start, as `HEAD_ON` (off until D5), disabled from the connection (M7-C7); shown only with `HEAD = true` | `index.html`, `app.js` | `app.test.mjs`, `page.test.mjs` |
| Page while the head is built (M7-C7, the owner's design of 2026-12-10): the switch stays clickable; on, it shows her line じっくり答えるモードは準備中です（あと約30秒、最大1分）。ここで待つか、今回は通常モードで始めて、続けてもう1回話すときに使ってください。 (numbers from `limits`: `head_s` rounded to 10 s, `head_wait_s` in minutes), then the server's countdown by phase | `index.html` (`#window`), `app.js` (`offer`) | `app.test.mjs`, `page.test.mjs`, `test_admission.py` |
| The lead's drafts, until the owner rewrites the page text at its redesign: buttons 待つ / じっくり答えるモードで始める / 通常モードで始める; countdown 残り N 秒; wait 準備中です（あと約N秒、最大M秒）。; head built 準備ができました。; the 60 s over 準備が間に合いませんでした。; heading 会話を始められます; time ran out (`expired`, with the contact) 時間切れのため、受付を終了しました。もう一度お試しください。; queue and start 目安：あと約 N 秒 | `index.html` | `page.test.mjs` |
| A conversation that asked for the head before it was built (a race): head off, never refused, the switch off with the owner's line じっくり答えるモードは準備中のため、この会話では使えません (2026-12-10; this case alone is the coordinator's reading, for the owner to confirm) | `relay.py`, `app.js` (`receive`) | `test_relay.py`, `app.test.mjs` |
| Limits in the texts: `limits` of the answer to a POST, the page's defaults equal to the server's (decision 0122) | `admission.py`, `app.js` (`fill`) | `test_admission.py`, `test_gateway.py`, `app.test.mjs`, `page.test.mjs` |
| The contact on every screen that turns a visitor away; the address in parts, in no file whole | `app.js` (`contact`) | `app.test.mjs` (each state and reason), `page.test.mjs` |

## Levels 2 and 3, head off and on (2026-12-10)

`scripts/check_live.py --head /runs/M7-D3/20261210T010654Z/pack.pt` (`--off` for the second run): one H200 container
of the app `saplex-check-live` in the runs workspace, closed (`SAPLEX_RECORD=1`, never `SAPLEX_OPEN=1`; the
gateway of level 3 is open on the loopback interface alone, as in M6-08). The head LoRA is the pilot's, 200
updates, provisional: for testing only, never released. Same items and pass rule as M6-08 (0.9 at every turn, p50
<= 1.0 s): `--data` the six single-turn runs of M1-10, ways dev 4 room / dev 3 silence / ojt 4 room, 3 pages, 2
plain. No human listened.

| Way (conv.) | Head off: answered, turn 1 to 5; inside; p50 / p90 | Head on: the same |
|---|---|---|
| 2 dev, room (4) | 4 4 4 **3** 4; 4; 0.48 / 2.00 s | 4 4 4 4 4; 0; 0.48 / 1.84 s |
| 2 dev, silence (3) | 3 3 3 3 3; 1; 0.48 / 0.96 s | 3 3 3 3 3; 0; 0.48 / 0.96 s |
| 2 other voice, room (4) | 4 4 4 4 4; 0; 0.96 / 1.12 s | 4 4 4 4 4; 0; 0.96 / 1.12 s |
| 3 page as served (3) | 3 **2** 3 3 3; 2; 0.48 / 0.72 s | 3 3 3 3 3; 3; 0.48 / 1.12 s |
| 3 page, no noise suppression (2) | 2 2 2 2 2; 1; 0.48 / 0.56 s | 2 2 2 2 2; 1; 0.48 / 0.64 s |
| `conversation:` lines | 16 of 16 `the head off` | 16 of 16 `the head on` |
| The head (`turns:` lines) | none | 20 delegations in 16 conversations (0 to 5 each; 9 of 16 delegated), 24 scripts fed, 20 confirmed |
| Mouth step p99 (worst conv.), longest; steps over 80 ms | 63.3 ms, 76.6 ms; 0 | 54.4 ms, 66.7 ms; 0 |
| Errors of the head or the engine | none | none |
| Cold start (`open`, the head and the pack's check in it); `ready` after the grant | 307 s; 1.41 to 1.49 s | 291 s; 1.40 to 1.47 s |
| Run, list price | `ap-RINlYIoHXSuIi8G90k0pxy`, $2.73 | `ap-cwbtDL5YCYt8dD8wuunpen`, $2.71 |

- **Head off misses the rule in two ways by one turn each**, for two reasons. Dev room turn 4 (3/4,
  `20261210T031342Z-1001`: "宅宅在宅勤務は…"): the mouth took the floor inside the question, 1.5 s before its end, the
  failure that M6-08 names (10 of 80). Page turn 2 (2/3, `20261210T032828Z-3`): the page's fake microphone asks after
  a fixed 6 s gap, so question 2 came while the answer to question 1 still ran; the mouth spoke on through it into
  the answer to question 2 without a pause (one stretch, frames 199 to 398, `early` none), so no new turn is counted.
  There level 3 tested a question asked over the agent's speech, not one asked after the answer.
- Off is the start pack to the token (`test_paper_engine.py`); neither miss is the switch's. Decision on them: none
  here; M7-D5 judges the mouth on its sets.
- **Head on works as a switch**: every conversation started and ran with the head, with no error and the step inside
  its frame; 9 of 16 delegated and were fed scripts, 7 never delegated. Its quality numbers are given without a
  verdict (provisional LoRA).
- **The first head-on conversation costs nothing before `ready`** now that `open` swaps the pack in and back: 1.4 s
  in either mode, the same as every later one. `open` with the head takes 291 to 307 s (the mouth alone: 150 s, `M7-D1-head.md`).
- Billed to M7-D4: $5.61 (an attempt whose image lacked the persona, $0.16, fixed in `check_live.py`).

The owner's page text of 2026-12-10 is in `web/site/index.html` (what changed: pull requests #243, #247).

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
