# M7-C8: C2's data, stages 3b, 4a and 4b
Counted from the folders on the volume (`records.json`, every turn and frame), manifest seed 0, `real_3b` 0.62
(decision 0144). The manifest's `shares` shows the last write; each stage's `read` holds what it read.

## What C2's 3b reads, by pool (29 folders, 10,237 records, 154.3 h)
| Pool | Folders read | Records | Hours | User turns | Pause turns | True turn ends |
|---|---|---|---|---|---|---|
| real | 8 of 8 | 6,440 (0.629) | 57.7 | 15,655 | 2,428 | 13,227 |
| processed (Track B's `-3b2-p`, one run each) | 12 of 26 | 2,092 (0.204) | 52.9 | 11,297 | 1,024 | 10,273 |
| plain (Track B's 11 `-3b-p`, Track C's first 3) | 9 of 14 | 1,705 (0.167) | 43.6 | 9,255 | 1,266 | 7,989 |
| all | 29 | 10,237 | 154.3 | 36,207 | 4,718 (0.130) | 31,489 |
| **4a** (0145): 8 real once, 18 processed, 14 plain; echo 0.144, pairs 0.088; 13,600 barge-ins (3,778 real, 67.8 an hour); the gates above hold (149 SE/SS, all in barge-in turns; `clean` 0); four of Track B's `-4a-p` not named (the M4-01 `-c8-p` hold their compositions at that draw) | 40 | 12,752 (real 0.505) | 200.7 (real 0.263) | 49,607 | 5,189 (0.105; 0.468 on real) | 44,418 |
| **4b** (0145): 4a's first folders (8 real, 12 processed, 9 plain) and M4-02 at draws 1-3 (6 processed, 5 plain: 1,934 records, 0.154; 4,632 agent backchannels); echo 0.147; 10,420 barge-ins (3,778 real); the 8 new draws and 2 new parts: ids distinct, `d4b`, 0 pause frames not PAD, 0 SE/SS in a user turn outside an agent backchannel; `clean` 0 | 40 | 12,553 (real 0.513) | 180.1 (real 0.293) | 41,864 | 4,408 (0.105; 0.551 on real, 0.552 by clips) | 37,456 |

| Real set | Records | Hours | User turns | Own pause turns |
|---|---|---|---|---|
| `20261210T131427Z-3b` J-CHAT dialogues | 2,655 | 22.69 | 6,359 | 585 |
| Common Voice replies `20261210T224421Z`, `224426Z`, `224431Z`, `224542Z`, `224745Z` (`-3b`) | 1,962 | 27.02 | 7,453 | 0 |
| `20261211T025631Z-3b` C1's natural-pause clips, draw 0 | 1,180 | 4.89 | 1,200 | 1,200 |
| `20261211T030559Z-3b` new natural-pause clips, draw 0 | 643 | 3.10 | 643 | 643 |

## The rule for `real_3b`: C1's draw 2 (`025406Z-3b`) not needed; Track C's last three `-3b-p` left out
| Track C's folders named | `real_3b` for every real record once / for half the pauses | Pause turns on real voices | Passes (at most 0.62) |
|---|---|---|---|
| 6, 5, 4 | 0.46 / 0.66, 0.47 / 0.64, 0.49 / 0.65 | 0.524, 0.504, 0.535 | no |
| **3 (chosen: the most that pass)** | **0.51 / 0.62** | **0.515** | **yes** |
| 2, 1, 0 | 0.54 / 0.60, 0.56 / 0.56, 0.59 / 0.59 | 0.501, 0.515, 0.557 | yes |

## Gates and leak sweep (3b as read; the id check over all 101 folders of 3b, 4a and 4b)
| Gate | Result |
|---|---|
| records = distinct record ids | 101 of 101 folders; the retired sets are named nowhere |
| prefixes | `d3b` only, in all 29 folders |
| pause frames not PAD; SE or SS inside a user turn | 0; 0 |
| clear delay p50, late share | 6 frames, 0.052 of 30,561 |
| trailing delay p50, late share | 10 frames, 0.052 of 5,646 |
| pause turns on real voices (at least 0.50) | 0.515 by readings; 0.515 by distinct clips |
| pause turns of user turns (at most 0.16) | 0.130 |
| pairs, echo, asides | 0, 0, 0 |
| pause audio louder than the room | 139: 135 in the recordings' own pauses, 4 composed fills in Track C's folders (#322, kept) |
| diversity | 5,404 user voices (J-CHAT 4,363, Common Voice 884, designed 157); turns: statement 0.51, question 0.26, trailing 0.16, short 0.07 |
| leak sweep (`clean`, every folder of the manifest and the head sets) | 3b's 29, 4a's 40 and 4b's 40 folders: 0 matches with any held set, voice or source; 16 read-out windows share a text with an `e1-jchat-dev-v2` item (an upper bound by text; no exclusion) |
| real barge-in onsets (4a; every 20th barge-in record of step 6 and the Common Voice sets) | 29 of 196 outside 0-3 frames behind the label: 27 of them 1-2 frames early, 2 with no loud frame within 8; user-turn onsets alike; designed voices 0.00-0.03; no change (the lead); no human listened. For C4: compare the stop delay at real and designed barge-ins |
| reader's flag "user not louder on channel 0 where the user speaks" (4a) | 241 of 12,752 records; step 6's 97: 93 with a barge-in, 4 with neither barge-in nor echo (each a user backchannel over an answer); Common Voice `013029Z-4a`: 30 of 30 with a barge-in. The user speaks under the agent's voice; kept |
| `configs/data/left_out.json` | unchanged but for its stamps, so not written again (4b's sweep: unchanged) |

## The two faults found by the final check, and the remake
| Fault | Sets retired | Fix | Remade at e8dc284 |
|---|---|---|---|
| one-exchange dialogues named alike: 13 record ids twice each | `000736Z-3b`, `000750Z-3b`, `004259Z-4a`, `010334Z-4a` | `real --fewest 1` numbers them by place (#326) | `025631Z-3b`, `025406Z-3b`, `033113Z-4a`, `032749Z-4a`: 0 repeated ids |
| a nod opening a left-out turn stayed in the backchannel bank (774 against the cut's 824) | `010514Z-3b`, `015531Z-4a` | `floor --paused` keeps it out (#326) | `030559Z-3b`, `040016Z-4a`: bank 903 = cut 903 |

## Cost (M7-C8 tag, `modal billing report`, by the apps each track started, 2026-12-11 05:10 UTC)
| Track | Work | Billed USD |
|---|---|---|
| A | J-CHAT dialogues, natural-pause clips, their replies and remakes | 30.20 |
| B | recompositions at 0.10 and their processing | 49.57 |
| C | the aimed dialogues (text, voices, compositions; 2,667 records, $0.015 a record), the twelve recompositions ($2.24, not the $33 first reported) and the scans | 38.90 |
| checks | J-CHAT probes, audits | 2.53 |
| M7-C8 | of the $190 of plan v2 for the data and the extra updates | 121.20 |
