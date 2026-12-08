# 0029 TTS engine, agent voice and user-voice recipe (M1-03)

Decided by the coding agent as the owner would (CLAUDE.md, standing delegation). No human listened.

- **Engine:** Qwen3-TTS 12Hz 1.7B, `VoiceDesign` for one reference clip of a voice and `Base` for every clip.
- **Agent voice:** `af1`, cloned by speaker embedding (`xvec`). M1-04 designs its reference with seeds 0 to 4 and keeps the first whose 20 test clips speak at 7.0 to 7.5 morae a second with no tail above 0.5 s.
- **User voices:** a Japanese description (age, gender, pitch, tempo) -> `VoiceDesign`, seed = number of the voice -> `Base` continues the reference (`icl`). A reference outside 6.5 to 9.5 morae a second is designed again with the next seed.
- **Readings:** a span with a stored reading (number, counter, date, name) is given to the engine in hiragana. A clip above its kana CER gate is made again once, not more.
- **Reason** (`docs/reports/M1-03-tts.md`): `af1` is 0.13 below the rate band and has no long tail, `am1` is 0.84 above it with tails up to 2.7 s; `xvec` is at least as good as `icl` for `af1` (kana CER 0.068 against 0.074) and needs no reference text; the six user voices pass 92 to 96%; hiragana takes names from 0.163 to 0.030; a third try adds 1 to 3 points.
- **Undo:** change `VOICES` and the recipe in M1-04 and make the voice bank again (about $0.3 for an hour of audio); the clips of run `20261204T100647Z` stay on the volume for a listener (issue #51).
