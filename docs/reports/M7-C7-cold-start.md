# M7-C7 The worker's cold start

Step 1 of 4: the phases as they are (measured on 2026-12-10). Nothing is changed yet; the steps after it add their
columns. Nothing deployed: `scripts/measure_start.py` starts the worker of a closed deployment in a temporary app.

## Phases before any change

Four new containers (H200, 8 cores, 128 GiB, us-west at AWS), two with the head pack `M7-D3/20261210T010654Z`
(provisional) and two with the mouth alone; each started the worker twice: the first start reads its files for
the first time on that host, the second reads them again. Seconds, as the worker says them
(`paper_worker.phases`); the mouth's phases are those of all eight starts, the head's of the four with the head.
Runs `M7-C7/20261210T045227Z` and `…050926Z` (head), `…050313Z` and `…051920Z` (mouth alone).

| Phase | First read on a host | Read again on that host | Of it compiling; capturing CUDA graphs |
|---|---|---|---|
| Call to the start of the container; to the job; the process until `main` and from `open` to listening | 3.8 to 4.8; 1.4 to 2.2; 0.5 to 1.0 | same | |
| The authors' loader hashes the 7 files of the profile (MD5) | 8.1 to 8.7 | 5.1 to 6.2 | |
| Thinker from the volume into host memory (70.5 GB) | 36.1 to 45.7 | 20.1 to 20.6 | |
| Thinker to the device, with the LoRA and the dense experts | 12.9 to 13.7 | 11.1 to 13.2 | |
| Talker built on the device (reads Moshi and the shard of Qwen) | 7.8 to 9.8 | 4.6 to 5.3 | |
| Ear and codec on the device | 0.8 to 1.0 | 0.7 to 0.9 | |
| Mouth: first prefill of the persona | 1.0 to 1.1 | 0.9 to 1.0 | |
| Mouth: the step compiled and warm (20 steps) | 67.3 to 73.4 | 67.4 to 72.4 | 62.9 to 67.3; 0.9 to 1.6 |
| Mouth: second prefill (the warm steps purged) | 0.7 | 0.7 | |
| Talker warm (moshi captures its own graphs here) | 6.2 to 7.1 | 5.9 to 7.1 | 2.4 to 2.7; 0 |
| Codec warm (two frames through both Mimi, their graphs) | 8.4 to 10.5 | 7.9 to 10.6 | 2.5 to 2.7; 0 |
| First conversation: its start and first step; its other 24 steps | 1.5 to 1.6; 1.2 to 1.3 | same | |
| **Mouth alone, `open`** | **152.8 and 170.5** | **127.6 and 134.2** | 67.9 to 72.6; 0.9 to 1.2 |
| Head: persona read, its step compiled and warm | 49.5 to 53.9 | 50.0 to 53.4 | 47.8 to 51.8; 0.8 to 1.4 |
| Head: the positions of text merged, compiled and warm | 52.7 to 55.9 | 52.4 to 53.5 | 51.0 to 54.3; 0.9 to 1.1 |
| Head: 50 turns of noise that set the costs of its slices | 32.3 to 34.1 | 31.9 to 33.4 | |
| Head pack read, swapped in, checked, swapped back | 0.9 to 1.0 | 0.5 to 0.8 | |
| **With the head, `open`** | **294.1 and 318.3** | **269.5 and 280.8** | 167.4 to 178.8; 3.1 to 4.0 |

Peaks, the same in all eight starts: 106,839 to 106,841 MiB on the device (the head adds none during the start),
119.7 to 120.2 GiB of host memory in use, 55.1 to 55.5 GiB of it anonymous.

## What the measure says

- **Compilation is the largest part**: 68 to 73 s of the mouth alone (43 to 45% of a first start, 53% on a host
  that has the files) and 167 to 179 s with the head (56 to 62%). Each of the three compiled steps of the thinker costs 48
  to 67 s. Capturing the CUDA graphs is 1 to 4 s. The worker compiles into a new folder at every start
  (`upstream.environment`); in M0-10 a second process with the folder of the first compiled nothing.
- **The head adds 135 to 145 s**: 99 to 106 s are two compilations, 32 to 34 s the turns of noise, 4 to 5 s the
  rest. Its persona, its merged weights and its pack are about 2 s together: building those offline saves nothing.
- **Three phases depend on the host's file cache**: the hashing, the thinker into host memory and the talker's
  files, 53 to 64 s on a new host and 30 to 32 s on one that read them before: a first start is 25 to 38 s longer.
  The cache is the host's, below the container: the container's own page cache held 0.1 to 4.1 GiB before the
  second start. With the cache the thinker still takes 20 s into host memory and 11 to 13 s to the device.
- Container, image and imports are 6 to 8 s. The conversation that `open` runs first (decision 0020) is 3 s.

## Not adopted

Nothing yet.

## Cost

| Step | Containers | List price | Billed (`task` = M7-C7) |
|---|---|---|---|
| 1 | 4 (8 starts) | $3.15 | $3.12 |
