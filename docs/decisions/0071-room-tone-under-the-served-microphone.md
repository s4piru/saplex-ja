# 0071 Room tone under the served microphone (M6-05)

Proposed by the coding agent; the pull request is not merged, and the owner decides.

- **Choice:** the worker serves `configs/serve/profile_ja_live.yaml`: the profile of the evaluations with the authors' room tone of -78 to -63 dBFS under the user's channel. The offline evaluations keep `profile_ja.yaml`, without it, because their records carry their own room tone.
- **Reason:** it is what stage 4 trained on and the authors' default. It is not the cause of the silent agent: offline the engine answers 50 of 50 questions with digital silence and 50 of 50 with the floor (`docs/reports/M6-05-floor.md`). The floor costs nothing on these numbers and removes one difference between training and serving.
- **Undo:** set `PROFILE` in `src/saplex/serve/cloud_app.py` back to `profile_ja.yaml` and delete the live profile; or do not merge the pull request. Nothing else depends on it but the debug recording, which then shows the microphone without a floor.
