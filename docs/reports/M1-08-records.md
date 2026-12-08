# M1-08 Real records

`SAPLEX_TASK=M1-08 modal run --detach scripts/tts_bakeoff.py::records --scripts <folder> --count 10 --minutes 40`:
the first 10 dialogues of text generation run `M1-02/20261204T095217Z`, the agent `a000` and the user voices `u000`
to `u009` of the registry, on one L4. Four jobs: synthesis, recognition, second hearing, and the records
(`saplex.cloud.records`: compose, Mimi, shard). The shard: `modal volume get saplex-runs
M1-08/20261204T140443Z/shards/000000.tar <file>`; `saplex.datagen.shards.read_shard` reads it.

## Results

Run `20261204T140443Z`: 867 s for the four jobs.

| Of the records | |
|---|---|
| Dialogues, and records (a dialogue with a usable exchange) | 10, 9 |
| Exchanges in the records, of those of the scripts | 47 of 62 (75.8%) |
| Frames, minutes | 11,012, 14.7 |
| Records read back from the shard as written | 9 of 9 |
| Shard, MB a minute of dialogue: with the audio, codes and streams alone | 1.77, 0.036 |
| Fourth job on the L4, s a minute of dialogue | 2.5 |

## What later tasks need

- A dialogue ends before the first exchange with a clip above its kana CER gate or a reply the planner
  rejects; nothing is made again yet. That loses a quarter of the exchanges and one whole dialogue: the three
  tries of the quality table (M1-09) belong before this cut.
- The codes and streams of an hour of dialogue are 2.2 MB; the FLAC of the two channels is 49 times that, so
  keeping the audio of 5% of the records adds about 5 MB an hour.
- Mimi gives digital silence no single row of 8 codes. Its first codebook holds 1316 in 39 of the 50 frames of
  the tone test (the first frames differ) and the rising note at most 7 times one code: the tone test reads the
  first codebook, and a channel is silent if one code fills half of its frames.
- On CUDA every call of a Mimi stream must have one shape, so `encode` fills the last call up with silence.
- The whole run costs about $0.017 a minute of dialogue at list price, most of it synthesis.

## Cost

$0.58 billed under the tag `M1-08`: three smoke runs of 2 dialogues (two failed in the fourth job), two checks of
the tone on a CPU, and the run of 10 dialogues ($0.25 at list price); the month stands at $8.79.
