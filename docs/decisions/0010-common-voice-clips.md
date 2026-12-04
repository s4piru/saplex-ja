# 0010 The Common Voice archive is not kept; the chosen clips lie on a private volume

## Context

- Common Voice 27.0 Japanese is CC0, but the terms of the Mozilla Data Collective forbid hosting the dataset
  again and identifying a speaker (spec 08). The platform allows seven downloads a day, and the Japanese release
  is one archive of 15.4 GB.
- The probe of M0-12 needs 200 clips with their sentences, and a job with a GPU must not download anything.
- The repository may hold ids and hashes of clips, never audio and never a dataset.

## Decision

- One job without a GPU downloads the archive to the disk of its container, checks its SHA-256, chooses the clips
  and writes them with their sentences to the private volume `saplex-data`. The archive is gone with the
  container.
- The clips are chosen by a rule that needs no stored state (`saplex.cloud.commonvoice.RULE`): a hash order of
  the test split and one clip per speaker. The speaker field is read in memory and is never written, printed or
  returned.
- The repository gets the manifest `docs/reports/M0-12-clips.json`: clip names, sentence ids, SHA-256 and
  durations. A job that reads a clip compares its hash with the manifest first.
- Reports give numbers. They quote no sentence of the dataset and no transcript of a clip; the transcripts of a
  run stay on the volume `saplex-runs`.

## Consequences

- Any task that needs other clips (the Common Voice windows of stage 1a) downloads the archive again, which
  takes one of the seven downloads of that day. Keeping the archive on the private volume instead needs the
  owner's reading of the platform's terms (Data Consumer Terms 2.b (ix): no storing of a dataset on another
  platform) and is not decided here.
- The 200 clips of the probe can be found again from the manifest alone, in any copy of the same release.
- Deleting the volume `saplex-data` removes every copy of the audio that this project holds.

## Status

Accepted for M0-12. The owner may change it for stage 1a.
