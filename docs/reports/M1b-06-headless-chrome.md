# M1b-06 The page in headless Chrome

## Purpose

"Works in desktop Chrome against the fake engine and the baseline" is for the owner to judge: it takes a voice, a
loudspeaker and an ear, and the baseline waits for the deployment of M1b-05. This report is what could be checked
before that: the page of commit `6ff13b6` in a real Chrome with a fake microphone, against the real admission and
the real relay with the fake engine. It was a one-off: the harness is not in the repository.

Result in short: every state of the page is reached, the mic packets leave at 50.000 a second with exact `seq` and
`first_sample` for the whole 180 s, the relay closes with the reason that each case calls for, and the End button
stops capture and playback within 3 ms. One fault of the design was found and removed (page and server on one
origin, see "What it changed").

## Method

| Item | Value |
|---|---|
| Browser | Google Chrome 158.0.8127.90, `--headless=new`, driven over the DevTools protocol by a script for Node.js 22.14.0; macOS 15.8.3 on an Apple M2 Pro |
| Microphone | `--use-fake-device-for-media-stream --use-fake-ui-for-media-stream --use-file-for-fake-audio-capture=<file>`, with `--mute-audio --disable-audio-output`: no sound device of the machine is opened |
| File | 8 s at 48 kHz that Chrome plays in a loop: the harmonics of a pitch that glides between 100 and 180 Hz, 3.5 syllables a second, peak -6 dBFS |
| Page | `web/site` of commit `6ff13b6` as it is, served from `http://127.0.0.1:8000` |
| Server | `http://127.0.0.1:8001`, the address in `app.js`: uvicorn 0.55.0 with `ws_max_size=1024`; `Admission` and `Ledger` of M1b-04 (its branch at `65a837a`) on SQLite in memory; `relay_app` of this branch with the `FakeEngine`, which here also gives one token per step so that the strip has something to draw |
| Stand-in | for the rows marked * a stand-in took the place of the relay, to say what the real relay cannot be made to say |

- Everything listened on 127.0.0.1 only, nothing was recorded, and every process was stopped at the end.
- Chrome needs `--disable-features=AudioServiceSandbox` to read the file; without it the fake microphone is silent
  and Chrome says so only in its log. A steady tone does not do as the file: with noise suppression on, a 1 kHz tone
  of -12 dBFS reaches the page at -31 dBFS, below the level that the microphone check waits for.
- Where the fake microphone cannot be steered, the script replaced it inside the page: a tone whose gain it sets (the
  cases "silence" and "quiet microphone") and a `getUserMedia` that fails (`NotFoundError`, `NotReadableError`). The
  refused permission is Chrome's own (`Browser.setPermission`, without `--use-fake-ui-for-media-stream`).
- The script read the frames of the WebSocket and the requests from the DevTools protocol, the level and the pitch
  of what the playout worklet hands to the loudspeaker from an `AnalyserNode` (every 100 ms), and the side of the
  server from counters in the harness. The fake engine answers every frame that has speech with a tone of 440 Hz at
  an RMS of 0.0884.

## Conversations

In every case the page sent no request and opened no socket before the start button, the console of Chrome stayed
empty, every mic packet had 976 bytes, the next `seq` and `first_sample = 480 * seq`, and the agent packets came in
order. Where the script listened (the first six cases and the long one), the tone was in every window of the
analyser (89 of 89, and 1672 of 1672) at an RMS of 0.088. Where the End button ended the case (the first six), the
tracks of the microphone were ended and the `AudioContext` closed 3 ms after the click, and the only frame sent
after it was `end`.

| Case | States after `available` | Mic packets | per s | Gap p50 / p99 / max (ms) | Agent packets | Relay closed with |
|---|---|---|---|---|---|---|
| Cold engine (2 s), `AudioContext` at 24 kHz | starting, conversation | 517 | 50.004 | 20.1 / 20.2 / 20.3 | 129 | `end` after 10.3 s |
| Warm engine: the POST answers `ready` | conversation, 21 ms after the click | 518 | 50.001 | 20.1 / 20.2 / 20.3 | 129 | `end` |
| Two sessions ahead | queued (2), queued (1), starting, conversation | 517 | 49.999 | 20.1 / 20.2 / 20.3 | 129 | `end` |
| `AudioContext` at 48 kHz | starting, conversation | 518 | 49.998 | 20.1 / 20.2 / 20.2 | 129 | `end` |
| `AudioContext` at 44.1 kHz | starting, conversation | 517 | 49.998 | 20.1 / 30.2 / 30.3 | 129 | `end` |
| Engine without tokens | starting, conversation; no strip is shown | 518 | 50.002 | 20.1 / 20.3 / 20.3 | 129 | `end` |
| Grant of 24 s | starting, conversation; the warning shows from 0:20 | 1200 | 50.000 | 20.1 / 20.2 / 20.3 | 300 | `deadline` after 24.002 s |
| The whole 180 s | starting, conversation | 9001, of them 9000 before the deadline | 50.000 | 20.1 / 21.1 / 24.2 | 2250 | `deadline` after 180.002 s |
| Tab hidden for 8 s of the conversation | starting, conversation | 428, of them 400 in the 8.0 s | 49.998 | 20.1 / 20.8 / 21.1 | 107 | `end` |

At 44.1 kHz Chrome calls the worklet in bursts of three or four blocks, so packets leave 10 ms early or late; the
rate holds.

## Other ends

| Case | What the page showed | What went over the wire |
|---|---|---|
| Ticket too old | ended, text of `ticket` | `hello`, then `closed{ticket}`; the page sent a DELETE and the lease was settled |
| Admission ends the wait (cancelled behind the page; admission closes) | ended, text of `ticket` | the GET answers `ended`; no socket; the page sends a DELETE that changes nothing |
| No speech (limit set to 3 s, microphone muted) | ended, text of `silence` | `closed{silence}` after 3.02 s |
| The page stalls for 700 ms | ended, text of `stale` | 77 packets on time, `closed{stale}`, then the 34 that had waited in the page, in one burst |
| The engine raises | ended, text of `engine` | `closed{engine}` |
| The relay refuses the origin | ended, text of `connection` | handshake answered with 403; DELETE |
| `closed{sequence}`, `closed{protocol}` * | ended, each with its text | |
| A reason that the page does not know; a close without `closed` * | ended, text of `connection` | |
| A binary message of version 2; a text that is not JSON * | ended, text of `connection` | the page closed the socket |
| The relay does not answer `end` * | ended at once | no mic packet after `end`; the socket stays open until the tab goes |
| Cancel while queued | ended, text of `cancelled` | DELETE, lease billed 0; no request afterwards |
| Cancel while starting | ended, text of `cancelled` | DELETE, lease billed its reservation |
| Cancel while the relay does not say `ready` * | ended, text of `cancelled` | `end` and DELETE |
| Leaving the page while queued | | the DELETE arrived (with its preflight) |
| Leaving the page in a conversation | | `end` arrived; the relay closed with `end` |
| `AudioContext` suspended, or the track of the microphone ended | ended, text of `suspended` | `end` in a conversation, DELETE in the queue |
| Tab hidden while queued | queued, starting, conversation | a GET every 2 s all the while |
| Budget, quota, opening hours, full queue, bot check | closed, each with its text | 403 `{reason}` |
| `mismatch` | closed, the text for any other reason | 403 |
| Admission refuses the origin | ended, text of `connection` | the preflight is answered 403 without CORS headers, so Chrome fails the request |
| The server cannot be reached (`fetch` made to fail) | ended, text of `connection` | |
| Microphone refused, missing, in use; no `mediaDevices` | available, each with its text; nothing sent | after the three first a second check heard the voice |
| Microphone at -40 dBFS | available; the start button stays off | |

## Added after the review

Three cases on the page of the commit that adds this section, which ends a session that the relay has not closed 3 s
after its deadline and ends one on a text of an unknown type. Same Chrome and microphone; a stand-in answered for
admission, and for the relay in the rows marked *. 127.0.0.1 only, nothing recorded, every process stopped.

| Case | What the page showed | What went over the wire |
|---|---|---|
| The relay says `ready` with a deadline of 3 s, then nothing * | ended 6.0 s after `ready`, text of `connection`; microphone and context closed. The same with the tab hidden | 300 mic packets, then `end` |
| The real relay, a session of 4 s | ended, text of `deadline` | 200 mic packets; the relay closed with `deadline` after 4.002 s |
| The text `{"type":"pong"}` 0.5 s after `ready` * | ended, text of `connection`; microphone and context closed | 25 mic packets; the page closed the socket without `end` |

## Follow-up: the bot check and a gateway without a container

The deployment report of M1b-05 named two things that the page lacked: the widget of the bot check, and a POST that
is sent again while the gateway has no container. This is the page of commit `b0c9dab`, which has both, in the same
Chrome with the same fake microphone. Again a one-off outside the repository, on 127.0.0.1 only, nothing recorded,
every process stopped at the end.

| Item | Value |
|---|---|
| Page | `web/site` of `b0c9dab` from `http://127.0.0.1:18790`; only the address in `SERVER` is that of the harness |
| Server | `http://127.0.0.1:18791`: `Admission` and `Ledger` of `main` on SQLite in memory and `relay_app` with the `FakeEngine`, behind a stand-in for the proxy of the provider that can answer 503 without CORS headers, before admission sees a request or after it has answered one |
| Bot check of the server | a stand-in that takes a token once, as `siteverify` does; without a site key it takes the empty token |
| Widget | none (the empty `SITE_KEY` of the repository) unless the row says otherwise |

Without a site key, the path of the first check:

| Case | States after `available` | Over the wire | Relay closed with |
|---|---|---|---|
| Cold engine (2 s) | starting 0.1 s after the click, conversation at 2.1 s | before the start button the tab asked for `/`, `app.js` and `protocol.js` only, and opened no socket; then one POST with `bot: ""`, one GET; 303 mic packets at 49.999 a second, in order; 75 agent packets | `end` after 6.05 s; microphone ended and context closed |
| Session of 20 s | starting, conversation, ended with the text of `deadline` at 22.1 s | 1000 mic packets at 50.000 a second; 249 agent packets | `deadline` after 20.000 s |
| The bot check refuses | closed, text of `bot` | one POST, answered 403; none in the 5 s after it | |

In these three the console stayed empty, but for Chrome's line about the 403.

A gateway without a container (no site key):

| Case | What the page showed | Over the wire |
|---|---|---|
| The proxy answers 503 without CORS headers for 7 s | starting 0.1 s after the click, conversation at 10.1 s | 4 POSTs fail at their preflight, 2.0 s apart; the fifth is answered `starting`; then as above, closed with `end` |
| It answers so for good | starting, then ended with the text of `connection` 60.2 s after the click; microphone ended, context closed | 31 POSTs, 2.0 s apart, none in the 5 s after the end |
| Two POSTs reach admission and their answers are lost | starting, conversation at 4.0 s | 3 POSTs with one request key; the ledger has one lease, billed once |
| The visitor cancels after 5 s of it | ended, text of `cancelled` | 3 POSTs before the click, none in the 6 s after it |

Chrome writes two lines into the console for every POST that fails so ("blocked by CORS policy", then
`net::ERR_FAILED`): 62 lines in the second row. The page cannot prevent them.

With a site key. In the first four rows the script of Turnstile was a stand-in on a third origin
(`http://127.0.0.1:18792`, written into `app.js` as it was served) that gives a new token 0.3 s after `render` and
after every `reset`. In the last row it was Cloudflare's own script, with Cloudflare's published test key
`1x00000000000000000000AA`, which passes every visitor, needs no account and gives everyone the same dummy token:
the only requests that left the machine.

| Case | What the page showed | Over the wire |
|---|---|---|
| Stand-in; the proxy answers 503 for 5 s | until the click: no request for the script, `#bot` hidden. 150 ms after it: `#bot` shows the widget. Starting at 0.2 s, conversation at 9.1 s, `#bot` hidden again | the script once, then POSTs 2.3 s apart; `render` got `#bot`, the key and `never` twice; the POST that was answered carried the fourth token; closed with `end` |
| Stand-in; one answer is lost after admission took the POST | starting, conversation at 2.6 s | 2 POSTs with one request key and the tokens 1 and 2, both taken; one lease |
| Stand-in whose widget reports an error | closed, text of `bot`, 0.3 s after the click; microphone ended | the script, and no request to the server |
| No script at the address (404) | closed, text of `bot`, 0.1 s after the click | the same |
| Cloudflare's script and test key; two answers are lost | starting at 2.3 s (the first token), conversation at 9.7 s; console empty | 3 POSTs with one request key, 3.7 s apart: `reset` gives the page a token again, 1.7 s after it is asked. Off the machine the tab asked `challenges.cloudflare.com` only: `api.js`, the file it points to, and one request per token |

## What it changed

- **Page and server are two origins.** With both on one origin Chrome sends a GET without an `Origin` header, and
  the admission of M1b-04 answers every request without an allowed `Origin` with 403: the POST was admitted, the
  first poll was refused, and the page gave up a session that held the slot (billed its reservation). `app.js` now
  names the server by a full address, `http://127.0.0.1:8001` until M1b-05 writes that of its deployment. A
  deployment that served the site from the origin of the API would need another rule in admission.
- A message that is not of the protocol made the earlier draft of the page end the session and leave the socket
  open. The page now closes it.
- The text of `ticket` covers a wait that admission ends.
- In the follow-up: the repeated POSTs are ended by the clock, 60 s after the first one without an answer, and no
  longer after 30 of them. With a widget a token takes its time before every POST (1.7 s with the test key), and 30
  POSTs would have lasted 111 s.

## What remains unknown

- Everything that needs the owner: a real microphone and loudspeaker, echo cancellation, how the playout buffer of
  60 to 240 ms sounds on a real network, and whether the Japanese of the page reads naturally.
- The baseline engine, a real network between Japan and the server, and a browser other than Chrome 158 on macOS.
- A tab that is hidden for minutes. The hidden cases above lasted seconds. Chrome may run the timers of a tab that
  has been hidden for five minutes once a minute, and admission drops a session that waits and has not asked for
  30 s: the page would then show the text of `ticket`.
- The bot check with a widget of the owner: a real site key, a widget that asks the visitor for a click, and what
  Turnstile does when one browser asks for a token every 4 s for a minute.
- The proxy of the provider itself. The follow-up took the deployment report of M1b-05 at its word: 503 at once and
  no CORS headers while the gateway has no container. If the proxy holds the request instead, the page stays in
  `available` with the start button off until the answer comes.
