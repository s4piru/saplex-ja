# 0064 A second of slack with late silence left out; speech from about -42 dBFS

- **Choice:** `stale` ends a session when input has waited 1 s (was 0.4 s). While a frame and 0.3 s wait and
  neither they nor the frame before them hold speech, the relay leaves the oldest frame out, so a late session is
  about 0.3 s late again once the user pauses. A mic packet is speech with a sample beyond 1/128 of full scale (was 1/32), in the
  relay and in the page; the page turns the automatic gain of the browser on (pull request #37).
- **Reason:** issue #19, third session. A real microphone at a normal voice stayed under -30 dBFS: `silence` after
  50.8 s. A gap of 249 ms from the browser was 361 ms at the worker: `stale` after 8 s; sessions that held were up
  to 247 ms late. One lost packet between Japan and us-east holds a TCP stream back for about that long, so 0.4 s
  ends healthy sessions, and without the leaving out a wider slack would only keep every session late.
- **Cost:** no money. A session that was late stays up to about 0.3 s late: that backlog carries the agent's audio
  over the next hiccup (without it every hiccup broke it, on the test clock). A pause is shorter for the engine.
- **Undo:** `STALE_S`, `MIC_PEAK` in `saplex.serve.relay` and the rule in `_paced`; `MIC_PEAK` in `web/site/app.js`.
- Decided by the agent under the owner's standing delegation (2026-12-04); the owner asked for both on 2026-12-07.
