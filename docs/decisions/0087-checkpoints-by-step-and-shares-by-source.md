# 0087 Checkpoints by step, shares by source, the CER of a checkpoint on stored sets (M7-B2)

Decided by the coding agent under the owner's standing delegation.

- **Choice:** (1) `--every N` saves `model-<step, 6 digits>.pt` beside `checkpoint.pt` every N steps in every stage; `--start` takes a run or such a file. (2) `--shares name=f` fixes the share of a `--data` entry (`jchat` is all finished J-CHAT parts); the others split the rest by their windows; draws follow a fixed pattern of 1,000 per period, the shares enter the manifest. (3) `hear --sets` encodes the clips of cer sets in an L4 job (the thinker image cannot hold moshi) and reads them in the H200 job.
- **Reason:** (1) the best checkpoint is picked afterwards (B4 early stopping). (2) reproducible and stable across a resume, with no history. (3) one model load for all sets.
- **Undo:** omit the arguments: a run without them is as before.
