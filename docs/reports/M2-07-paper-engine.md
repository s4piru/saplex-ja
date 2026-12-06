# M2-07 Paper engine: our thinker and talker in the authors' runtime

Run `M2-07/20261206T022623Z` on the volume of the runs (`scripts/run_paper.py::main`), files of the profile from
`pack` in `M2-07/20261206T021645Z`. One H200, 8 cores, 128 GiB. Thinker: `M2-06/20261206T005738Z` (stage 2),
half-duplex. Talker: v0 of M1-14 (candidate D, LoRA merged), voice `a000`. One process, three conversations of 48 s
(600 frames) at real-time pace, each the user's channel of a single turn of `dev`. `open` took 146.2 s (185.7 s in
the smoke run), with the compilation and a dry conversation in it.

## Answers

No human listened. `hear` gives the sounding frames of each answer to Qwen3-ASR; kana of both texts by the dictionary.

| Record | Question ends, frame | Sound, frames | The thinker's text | Qwen3-ASR hears | Kana errors |
| --- | --- | --- | --- | --- | --- |
| `d1b-003614` | 111 | 118 to 172 | 風邪の子供には、まずは十分な休養が大切ですよ。 | 風の言葉には、まずは十分な休みようが大切ですよ。 | 5 of 30 |
| `d1b-003675` | 90 | 96 to 202 | こんにちは。私はエーアイなので、週末を過ごすようなことはできませんが、お話しできるのは嬉しいです。 | こんにちは。私はAIなので、週末を過ごすようなことはできませんが、お話しできるのは嬉しいです。 | 4 of 53 |
| `d1b-003756` | 142 | 149 to 258 | こんにちは。私はサプというエーアイで、体や五感はありませんし、在宅勤務も出社も経験していません。 | こんにちは。私はサブというAIで、体や五官はありませんし、在宅勤務も出張も経験していません。 | 8 of 58 |

All: 17 of 141 (12.1%; talker v0 alone 11.2% in M1-14). Each answer is on the question of its record (the first:
a child with a cold; the record answers 風邪の子供には、まずは安静にして水分をしっかり取ることが大切です。). The
authors' check of the fed stream finds no violation, and their gate of the talker's input is green in all three.
With 6 quiet frames as the end of a question (the smoke run) the first question was cut at a pause of 7 frames and
the answer was not on it; 12 frames are used (decision 0046).

## Frame time (ms)

| | Conversation 1 | 2 | 3 | Gate of M6 |
| --- | --- | --- | --- | --- |
| p50 | 67.3 | 67.1 | 68.8 | |
| p90 | 70.1 | 72.0 | 73.8 | |
| p95 | 71.8 | 74.2 | 76.0 | <= 68: not met |
| p99 | 76.3 | 78.6 | 80.5 | < 80: met in two |
| Largest step (its frame) | 216.4 (111) | 214.4 (90) | 217.8 (142) | |
| Steps above 80 ms | 4 | 6 | 9 | |
| Milliseconds above 80, summed | 171.9 | 148.8 | 151.8 | |
| Encode, p50 (p99) | 12.2 (17.2) | 12.0 (17.6) | 12.4 (18.3) | |
| Thinker, p50 (p99, largest) | 29.6 (31.7, 178.5) | 29.7 (32.3, 176.8) | 30.6 (32.4, 179.5) | |
| Talker, p50 (p99) | 14.39 (14.42) | 14.39 (14.43) | 14.39 (14.43) | |
| Decode, p50 (p99) | 10.5 (15.0) | 10.4 (15.8) | 10.9 (16.3) | |

- The largest step is the frame in which the question ends: the half-duplex thinker reads the 6 tokens of the end
  of the user's turn in it, six steps of 30 ms. It comes once in every conversation, not once in a process, so `open`
  cannot take it; without it 35.5, 14.4 and 14.0 ms are above 80. A full-duplex thinker (stage 3) has no such frame.
- Against spec 05: the talker's step is 14.4 ms (budget for the p95 of the gate 2.3 to 8.0 ms, for 80 ms 14.3 to
  20.0 ms). The p95 is 3.8 to 8.0 ms above the gate and below the frame, as spec 05 derived (risk R15). The gate is
  not changed here (decision 0018); M6-01 measures the full-duplex engine against it.

## GPU memory (GB of 10^9 bytes)

| | Measured | Budget of spec 05 |
| --- | --- | --- |
| Largest sample of the device (`nvidia-smi`) | 112.3 (107,141 MiB) | 129.4 of 150.1 for this persona |
| Allocator, peak allocated / reserved | 105.2 / 111.5 | |
| `arm.mem_gb` of every session | free 37.8, cached 29.2, need 26.8, reserved 111.5 before and after | |
| Persona in the layout of the engine | 302 tokens (the system turn and the start of the user's turn) | about 575 with D |

The budget is `0.9 + 71.8 + 17.7 + 16.2 + 0.0755 x 302`. The engine is 17.1 GB below it and leaves 37.8 GB of the
device free: D fits next to the thinker (decision 0019), and the smoke run has the same largest sample.
