# 0161 The release asks the browser for no noise suppression (M7-C4, M7-L3)

**Choice:** the release front end (Lemon, `micProcessing`) asks for echo cancellation and automatic gain control and
for no noise suppression. `web/site` keeps its request: it is not the release front end (decision 0158).
**Reason:** a pause as digital silence is taken over twice as often (0.153 against 0.077 of 300 items, +0.077
[+0.043, +0.107], paired), and a suppressor only moves pauses toward that; behind the spectral gate of the `-ns` sets
E11 gains nothing (Common Voice -0.025 [-0.075, +0.020], dev voices -0.005); the ear was trained on rooms as recorded.
No human listened (issue #51): a browser's own suppressor in a noisy room was not measured, and the owner's hands-on
check is its first test. Echo cancellation stays on: the agent's voice must not come back through the microphone.
**Undo:** `micProcessing.noiseSuppression` to `true` in Lemon's `config/operations.json`; one value, no code.
