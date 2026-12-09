# 0113 Input is stale after 1.5 s (was 1 s); the rule stays

- **Choice:** `STALE_S = 1.5` in `saplex.serve.relay` (ring 1.5 s and a packet). What is left out and when the reader
  catches up stay as decision 0064 set them: late silence beyond 0.3 s and a frame, never input beside speech.
- **Reason:** M6-03 lost 2 of 20 sessions (plan v2, section 1). One had an uplink gap of 0.93 s: 1 s of slack ends a
  session after a gap of 0.94 s less its packets' lateness behind the earliest one (spec 07, "Log"), so 10 ms of it
  sufficed; 1.5 s holds that gap with 0.5 s of lateness (`test_an_uplink_gap_of_the_load_test_of_m6_03_...`).
  The other, a downlink packet 1.3 s late, is lost at the page's playout: no `STALE_S` reaches it, no rule changes.
- **Cost:** a session may run up to 1.5 s late before it ends; it is read 0.3 s late again at the user's next pause.
- **Undo:** `STALE_S = 1.0` and the test numbers it moves; C5's load test on the final engine checks it.
