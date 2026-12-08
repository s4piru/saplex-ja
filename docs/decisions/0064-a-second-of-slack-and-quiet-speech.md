# 0064 A second of slack with late silence left out; speech from about -42 dBFS

- **Choice:** `stale` ends a session when input has waited 1 s (was 0.4 s). While a frame and 0.3 s wait without
  speech in or just before them, the relay leaves the oldest frame out: a late session is about 0.3 s late again
  once the user pauses. A mic packet is speech with a sample beyond 1/128 of full scale (was 1/32), in the relay
  and in the page, which turns the automatic gain of the browser on (pull request #37).
- **Reason:** issue #19, third session: a normal voice stayed under -30 dBFS (`silence` after 50.8 s), and a gap
  of 249 ms from the browser, 361 ms at the worker, was `stale` after 8 s. One lost packet between Japan and
  us-east holds a TCP stream back about that long; a wider slack alone would keep every session late.
- **Cost:** no money. The 0.3 s stay on purpose: they carry the agent's audio over the next hiccup.
- **Undo:** `STALE_S`, `KEEP_S`, `MIC_PEAK` in `saplex.serve.relay`; `MIC_PEAK` in `web/site/app.js`.
- Decided by the agent under the owner's standing delegation; the owner asked for both on 2026-12-07.
