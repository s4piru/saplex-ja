# 0168 Lemon's volume copy trusts a file already in saplex-demo when its size matches the source (the owner; M7-L4)

**Choice:** the owner's decision of 2026-12-14: a file already in `saplex-demo` with the size of its source counts as
present, with no download and no hash (s4piru/saplex-ja-lemon-demo#9, merged 6aa6c0e). The `verify` state and
`.env.volumes.verified.json` are gone; copied files are still checked before upload and read back after.
**Reason:** re-hashing meant downloading up to 86.7 GB over hours.
**Limit:** a corrupt file of the same size already there is not detected.
**Undo:** revert Lemon PR #9 (6aa6c0e).
