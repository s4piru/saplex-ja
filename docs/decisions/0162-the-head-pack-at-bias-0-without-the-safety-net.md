# 0162 The head pack of step 1000, bias 0, the safety net off (M7-D3)

**Choice** (the lead's): the head LoRA of the release is `M7-D3/20261214T062358Z/pack.pt` (step 1000 on the C2 pack,
`provisional: false`), served with bias 0 on the delegate token and the safety net off; D5 measures it on the C2 pack
at C4's decoding (T1.0, no nudge; decision 0160). Its shortfalls are known limits (`docs/reports/M7-D3-head.md`).
**Reason:** on Common Voice dev bias 0 gives 32 of 51 right against 10 for the pack alone (+25 / -3, p < 0.0001),
+3 gives 29 (more names miscopied, 7 of 12) and -3 gives 18; the net gains nothing (Common Voice -4 / +1, p 0.38; dev
voices 5 / 5) and brings the slowest steps (149 ms). Step 1000: `read` lowest and flat from update 700, KL flat.
**Undo:** tune the engine with `net=True` or another `delegate` bias (a plan's `how`; the worker serves the defaults,
0.0 and off), no retraining; or pack another checkpoint of the run (`model-<step>.pt`).
