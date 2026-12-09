# 0081 J-CHAT windows: show, thresholds, storage (M7-B1)

Decided by the coding agent under the owner's standing delegation.

- **Choice:** (1) the show of a dialogue is the recording id of its manifest; `held` hashes it (1% dev, 1% sealed). (2) Three signal filters (`noise`, `music`, `voices`) with the first values of `jchat.FILTERS`; no model. (3) Audio of the windows stays as one 16 kHz FLAC per archive beside `train.npz`.
- **Reason:** (1) the corpus names no speaker and no channel in what the card shows; a recording is the widest unit that is known without data. (2) cheap and testable on made-up audio; the thresholds are priors. (3) a later job needs the audio for the teacher; one file per archive keeps the number of files small.
- **Undo:** (1) change `jchat.show` to a channel field once the manifest shows one (held-out parts must then be cut again). (2) edit `FILTERS`. (3) cut the audio per window.
- **Blocked:** the gate is accepted and the lists read, but the audio is on `s3ds.mdx.jp`, not in the repository; nothing was fetched from it, so nothing was measured on real audio.
