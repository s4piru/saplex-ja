# 0112 The head's switch on the page (M7-D4)

Decided by the coding agent under the owner's standing delegation.

- **Choice:** (1) wire protocol v2: `hello{v: 2, ticket, head}`; a client of version 1 is refused with `protocol`, as any other version is. (2) A second `hello` in a conversation is refused with `protocol`, not ignored. (3) The page's check box is off by default. (4) A worker without a head pack (`SAPLEX_HEAD` empty) runs head off whatever `hello` says, and its page (`HEAD` false in `app.js`) shows no choice. (5) A grant on the worker link without `head` is head off.
- **Reason:** (1) the page and the relay are deployed together; a stale page fails loudly instead of running in a mode nobody chose. (2) a refusal cannot be mistaken for a switch. (3) off is the stage-C mouth, the release candidate if stage D misses its bar (plan v2, D5); on adds latency and is the experiment. (4) the log records the mode that ran. (5) the tools that talk to a worker directly (`smoke_deploy`, `check_live`) keep working.
- **Undo:** (1) accept `v: 1` without `head` in `protocol.unpack_control`. (2) let `_paced` skip a `hello`. (3) add `checked` to `#head` in `index.html`. (4) raise in `_paced` when `grant.head` and no `head_pack`. (5) read `granted["head"]` in `worker.py`.
