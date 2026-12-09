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
| Page: check box before start, off, disabled from start; shown only with `HEAD = true` | `index.html`, `app.js` | `app.test.mjs`, `page.test.mjs` |

## Left for the temporary server (levels 2 and 3, once a head LoRA exists)

- Deploy with `SAPLEX_ENGINE=paper_ja SAPLEX_HEAD=/runs/<D3 run>/.../model.pt` and a page with `HEAD = true`.
- `open` reads the head pack and swaps it in and back (a bad `SAPLEX_HEAD` stops the cold start): time what it adds.
- `smoke_deploy` (`visit`: `head: false`) and `check_live` (no `head`) run head off; the "on" run needs
  `"head": true` in their first message.

## Waits for the owner

The page text of the switch (a draft; nothing is published by this task):

> ヘッド（答えを考える AI）を使う
>
> オンにすると、数字や日時、名前を含む質問には、別の AI（ヘッド）が考えた答えを読み上げます。応答が少し遅れることがある、試験中の機能です。会話の途中では切り替えられません。
