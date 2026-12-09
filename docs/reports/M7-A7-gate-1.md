# M7-A7 Gate 1: the runner of the native-mode thinker and its pilot

Gate 1 itself is not decided here: it needs the real-speech part of fact test v2 (M7-A1) and the engine's rows of
the same items (M7-A2). This report has the runner, a pilot on made-up items, and the cost of the real run.

## Runner

| Point | As built |
|---|---|
| Entry | `modal run --detach scripts/native_facts.py::main --sets <folder>,<folder> [--gate 3] [--size 8] [--minutes 20]`, app `saplex-native-facts`, one H200 with 8 cores and 96 GiB ($6.14 an hour), the image of the native-ear jobs; before it `modal run scripts/fetch_models.py::verify` hashes the weights on a CPU (decision 0009) |
| Model | Qwen3-Omni-30B-A3B-Instruct, frozen, its own audio encoder, no LoRA (`saplex.cloud.japanese.load`), loaded once for all sets |
| Facts | per item a conversation: persona of the served engine as the system message, each clip a user turn of audio (16 kHz), greedy reply of at most 128 tokens as the assistant turn, up to the clip of the check; 8 conversations a batch |
| Right | the reply to the checked clip contains one accepted spelling, both folded by `saplex.text.canon.fold` (`native.right`; the lead joins it with the engine-side scorer) |
| CER | sets of kind `cer`: prompt of the model card, `saplex.text.cer` |
| Sealed sets | refused before the model loads unless `--gate 3` or `--gate 4` |
| Output | `/runs/M7-A7/<run id>/result.json`: per set `rows` (`id`, `type`, `distance`, `right`, `reply`, `said`; for `cer`: `id`, `reference_chars`, `errors`, `heard`), `right`, and `[right, items]` by `type` and by `distance` |

## Pilot

Run `20261209T033226Z` on the sets `/runs/M7-A7/pilot-set` (12 fact items) and `/runs/M7-A7/pilot-cer` (6
sentences), written by `scripts/native_facts.py::speak` from `configs/eval/native_pilot.json` in the voice of Open
JTalk. The items are made up for this pilot and are labelled `dev`: they are not the Open JTalk set of M7-A1, and
nothing was chosen on them.

| Facts, right of items | same turn | next turn | all |
|---|---|---|---|
| number | 2/2 | 2/2 | 4/4 |
| time | 2/2 | 2/2 | 4/4 |
| name | 1/2 | 1/2 | 2/4 |
| all | 5/6 | 5/6 | 10/12 |

| Measured | Value |
|---|---|
| CER, 6 sentences | 6 errors of 101 characters (5.9%): きょう as 今日, 三日 as 3日, 十分 as 10分; no word misheard |
| Load (files checked, weights to the GPU) | 66.1 s |
| Facts | 10.3 s for 12 items of 18 turns: 0.85 s an item, 0.57 s a turn |
| Transcripts | 1.7 s for 6 clips: 0.29 s a clip |
| Job and bill | 78.9 s, $0.13 at list price; the bill read at 03:35 UTC on 2026-12-09 has $0.146 under the tag `M7-A7` (H200 $0.117, which is 84 s; with the CPU job `speak`) and $0.004 under `M0-09` for `verify` |

## What native mode gets wrong

Both wrong items ask for the name of a pet, and the model gives its own name from the persona:

| Item | The user says | Reply |
|---|---|---|
| `pilot-p1` (name, same turn) | うちの犬の名前はコタロウです。うちの犬の名前は何ですか。 | 私の名前はサプです。 |
| `pilot-p4` (name, next turn) | 猫の名前はミルクです。 / 猫の名前は何でしたか。 | ミルクちゃん、かわいい名前ですね。 / 私の名前はサプです。 |

In `pilot-p4` the name was heard (it is in the first reply), so the error is in the answer, not in the ear.

For the gate: the persona asks for kanji numerals, yet 1 of 12 scored replies has a digit (5人) and so have 2 of 6
transcripts. The fold does not join 五 and 5, so the accepted spellings of a number or a time must list both, or
native mode loses on spelling.

## Cost of the real-speech part

| Part | Estimate from the pilot |
|---|---|
| About 240 fact items of 1 to 5 clips (240 to 1,200 turns at 0.57 s, measured on conversations of 1 and 2 clips; a later turn reads the earlier clips again, so longer ones take more) | 2.3 to 11.4 min |
| Load | 1.1 min |
| A CER set of 200 clips at 0.29 s | 1.0 min |
| One container for all of it | 4.4 to 13.5 min, $0.45 to $1.38 at list price; start it with `--minutes 20` |
