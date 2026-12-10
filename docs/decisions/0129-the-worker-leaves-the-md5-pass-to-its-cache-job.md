# 0129 The worker leaves the MD5 pass to the job that built its compiler's cache (M7-C7)

Decided by the lead under the owner's standing delegation, 2026-12-10 (plan v2 C7, step 3: "the weights' checks stay
out of the start (decision 0009)").

- **Choice:** a worker that loads the compiler's cache of its key does not let the authors' loader hash the files of
  its profile (`PaperJaEngine.verify`); without that cache it hashes them as before.
- **Reason:** the key holds the profile with the MD5 of every file (`realized_md5`), and `scripts/precompile.py`
  publishes a cache only behind a start whose loader hashed those files and found them; the worker reads the same
  files from the same volumes, mounted read-only. As in 0009, the check is made once, offline, not at every start.
- **Undo:** set `engine.verify = True` in `paper_worker.main`.
