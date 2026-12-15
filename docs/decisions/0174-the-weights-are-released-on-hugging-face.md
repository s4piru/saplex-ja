# 0174 The weights are released on Hugging Face, Apache-2.0 with a notice (M7-R1)

**Choice** (the owner's, 2026-12-14): the release's files (`saplex.release.files`: what `profile_ja_live.yaml` pins and
the head pack `M7-D3/20261214T062358Z/pack.pt`) go to the model repository `s4piru/saplex-ja` at their paths below
`/runs`, with MODEL_CARD.md as its card. Licence tag `apache-2.0` with her notice: her code may be used commercially
without limits; for the weights, "look at the list of training data used and in the end use them at your own
responsibility". The agent uploads and makes the repository public (`scripts/release.py::push --public`); she makes
the GitHub repository public herself.
**Reason:** anyone can download and run the model with this repository's commands unchanged.
**Undo:** make the Hugging Face repository private or delete it; revert README.md, MODEL_CARD.md and NOTICE.
