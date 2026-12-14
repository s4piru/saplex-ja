# 0158 The release front end is Lemon, and the UI follows the model (M7-L1 to M7-L5)

The owner, 2026-12-14. **Choice:** the release front end is Lemon (`s4piru/saplex-ja-lemon-demo`), not `web/site`,
which stays working for our tests with no design work beyond D4's and C5's "Done when". saplex-ja's interfaces (the
admission API, WebSocket v2, the PCM header, `ready`'s frame sizes, `token` messages, `cloud_app`'s deploy) are the
reference and never change for Lemon's convenience; a change D4 or C5 needs moves Lemon and its pin in the same step.
The lead writes both repositories, Codex Lemon only; tasks M7-L1 to L5 (issues #343 to #347). One Modal environment
for the public demo: `main` of the saplex-demo workspace, staging and production alike. The release page's contact
email follows Lemon's handling; our own page's rule is unchanged. Deploying stays the owner's.
**Reason:** saplex-ja is published as open source for others to use. **Undo:** the owner's; plan v2, "L1-L5".
