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

## What it changed

- **Page and server are two origins.** With both on one origin Chrome sends a GET without an `Origin` header, and
  the admission of M1b-04 answers every request without an allowed `Origin` with 403: the POST was admitted, the
  first poll was refused, and the page gave up a session that held the slot (billed its reservation). `app.js` now
  names the server by a full address, `http://127.0.0.1:8001` until M1b-05 writes that of its deployment. A
  deployment that served the site from the origin of the API would need another rule in admission.
- A message that is not of the protocol made the earlier draft of the page end the session and leave the socket
  open. The page now closes it.
- The text of `ticket` covers a wait that admission ends.

## What remains unknown

- Everything that needs the owner: a real microphone and loudspeaker, echo cancellation, how the playout buffer of
  60 to 240 ms sounds on a real network, and whether the Japanese of the page reads naturally.
- The baseline engine, a real network between Japan and the server, and a browser other than Chrome 158 on macOS.
- A tab that is hidden for minutes. The hidden cases above lasted seconds. Chrome may run the timers of a tab that
  has been hidden for five minutes once a minute, and admission drops a session that waits and has not asked for
  30 s: the page would then show the text of `ticket`.
- The bot check: the page sends an empty token, and the harness accepted it.
