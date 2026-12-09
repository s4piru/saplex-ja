# M7-A4 Barge-in data with a shorter overlap

Issue #156, decision 0078. The 675 records of M4-01 composed again from their clips with `--overlap 0.3,0.8`
(the table has 0.8 to 1.3 s): no clip was synthesized, recognized or aligned again, and every other draw of a
record is the same (same seed). Both sets were reviewed by one script over every record (events,
`heard_tokens`, the two channels of `audio.flac`; not in the repository, as in M4-01). No human listened.
The backchannel records of M4-02 are untouched.

## Runs (volume `saplex-runs`)

| Text run (`M4-01/`) | Clips: first run and its two tries (`M4-01/`) | New records (`shards/000000.tar`) | Records, hours | Job, s |
| --- | --- | --- | --- | --- |
| `20261207T032450Z` | `20261207T033302Z`, `050312Z`, `052527Z` | `M7-A4/20261207T033302Z` | 174, 4.08 | 630 |
| `20261207T032450Z` | `20261207T033342Z`, `052443Z`, `053439Z` | `M7-A4/20261207T033342Z` (pilot) | 160, 3.72 | 540 |
| `20261207T032530Z` | `20261207T033422Z`, `051348Z`, `053553Z` | `M7-A4/20261207T033422Z` | 178, 4.16 | 341 |
| `20261207T032530Z` | `20261207T033502Z`, `053049Z`, `055447Z` | `M7-A4/20261207T033502Z` | 163, 3.70 | 776 |

    SAPLEX_TASK=M7-A4 SAPLEX_SOURCE=M4-01 modal run --detach scripts/tts_bakeoff.py::records --scripts <text run> \
        --first 0|185 --count 185|167|169 --each 3 --stage 4a --resume <the three runs> --overlap 0.3,0.8

A new record has the id, the split (all `train`) and the user voice of its record of M4-01, and
`gen.overlap_s = "0.3,0.8"`. In a worktree the command needs `PYTHONPATH=<worktree>/src:<worktree>/scripts`
(the image takes the package that Python imports; the first pilot failed on that).

## Barge-ins, before and after

Overlap = `(cut_f + LEAD - user_f) x 0.08 s`, the measure of M4-01: from the frame in which the user's first
word starts to the end of the agent's clip. The two voices sound together for up to 0.08 s less.

| | M4-01 (0.8 to 1.3 s) | M7-A4 (0.3 to 0.8 s) |
| --- | --- | --- |
| Records, hours | 675, 15.55 | 675, 15.65 |
| Records dropped by `check_record`; read back from the shard as written | 0; 675 | 0; 675 |
| Answers in the records | 3,531 | 3,531 |
| Barge-ins made (of 813 planned whose answer is in a record), records with one | 757, 460 | 757, 460 |
| Overlap, s: lowest, median, mean, highest | 0.88, 1.12, 1.09, 1.36 | **0.40, 0.56, 0.59, 0.80** |
| Barge-ins by overlap in frames | 11: 125, 12: 125, 13: 120, 14: 107, 15: 112, 16: 126, 17: 42 | 5: 163, 6: 116, 7: 120, 8: 105, 9: 112, 10: 141 |
| SS behind the frame in which the user starts, frames (s) | 8 to 14 (0.64 to 1.12) | 2 to 7 (0.16 to 0.56) |
| Tokens fed and not heard: 0, 1, more | 753, 4, 0 | 725, 32, 0 |
| Tokens fed beyond the plan: 0, 1, 2, 3 to 6 | 324, 269, 114, 50 | 314, 267, 120, 56 |
| Agent's channel silent from the cut to the next SE | 756 | 756 |
| Agent above -46 dBFS in the 0.5 s before the cut | 740 | 740 |
| User above -46 dBFS in the overlap | 757 | 755 |
| Stop phrases among the barge-ins | 126 | 126 |

## What bounds the overlap

- **Floor: five frames.** The SS goes on the first decision frame at or after `max(c_f, u0_f + 2)` and the
  clip ends LEAD = 3 frames behind it, so the clip ends at least five frames behind the start of the frame in
  which the user starts: 0.32 to 0.40 s of both voices, never less. A draw under 0.4 s (a fifth of them) lands
  there: 163 of 757 barge-ins (21.5%).
- **Price of the floor.** There the cut is behind the group boundary `c`: 29 barge-ins, all of five frames,
  feed one token more than in M4-01, and in 28 of them it is not heard to its end. None has more than the 2
  that `barge_in.cut` allows, so no barge-in and no answer was lost.
- **Ceiling: ten frames**, the 0.8 s asked. The mean moved by the 0.50 s asked (1.093 to 0.593 s).
- A lower floor needs an SS less than two frames behind the user's start (`cut_for_barge_in`) or a shorter LEAD.

## Cost

Billed under the tag `M7-A4`: **$1.14** (planned 5), L4 at $1.06 an hour, no synthesis.

| App | What | Billed |
| --- | --- | --- |
| `ap-T3wqMcbApNQyMC2R0m2q2G` | pilot: `20261207T033342Z` (`ap-iqKPctpj6IFNXiGDDNLuYK` before it failed in 33 s, $0.00) | $0.16 |
| `ap-cJ95ZnXZqz4RKYXWZQGAAu`, `ap-mwEzjmkPAYs52A5k32ydi3` | `20261207T033302Z`, `20261207T033502Z` | $0.19, $0.23 |
| `ap-ZpiGqJYHV7ozMhJcqNcBBC` | `20261207T033422Z`: hung to its limit of 25 min without a log line, nothing written | $0.44 |
| `ap-xBtXRWHXTyILfhYGnQK26t` | `20261207T033422Z` again, alone | $0.11 |
| `saplex-m7a4-review` (3 apps, CPU) | the review of the eight shards | $0.00 |
