# 0016 The persona writes エーアイ in katakana

## Context

- `configs/persona_ja.txt` (design-plan Appendix A) forbids the alphabet and asks for English words in katakana,
  and wrote `AI` in Latin letters twice. Issue #43 asked the owner whether to reword it; the owner delegated the
  question on 2026-12-04.
- The thinker copies the spelling it is shown (`replies.json` of run `20261203T163526Z`, mask off): `AI` in 2 of
  200 replies (9 and 199, which repeat the persona's words), エーアイ in 2 (8 and 125, whose user message wrote it
  so), 人工知能 in none, アシスタント in one (199). None of the 100 answers of step 3 names itself.
- With the mask on `AI` cannot be written. What the thinker writes in its place was not measured.
- The persona becomes part of the trained prompt; no training reply has been generated. One test pins the file to
  Appendix A (`tests/test_probe_inputs.py`); no lock holds its hash. Every number of
  `docs/reports/M0-12-japanese.md` was measured with the old wording (287 tokens, SHA-256 `6c2de0e2...`).

## Options

1. Keep `AI`. The prompt breaks its own rule, and the reply that names itself copies a word the mask bans.
2. エーアイ. The persona's own rule for an English word, the spelling the user messages of the probe use, and
   one reading.
3. 人工知能. All kanji, but a written word: stiffer than the spoken register the persona asks for.

## Decision

Option 2, and nothing else of the persona is touched:

| First sentence of | Old | New |
|---|---|---|
| line 1 | あなたは音声で会話するAIの話し相手です。 | あなたは音声で会話するエーアイの話し相手です。 |
| line 9 | - 自分がAIであることを隠しません。 | - 自分がエーアイであることを隠しません。 |

The prompt should show the spelling it asks for, and the change is free now and costs a regeneration of the
training replies later.

## Consequences

- `configs/persona_ja.txt` and design-plan Appendix A; the persona has 293 tokens (was 287).
- The report keeps its numbers and says which wording it measured. The effect of the new wording on the replies
  is not measured; the first replies of M1-02 will show it.
- No native speaker read the new wording; it is on the listening backlog.

## How to undo

Put `AI` back in the two lines of both files, before M1-02 generates replies. After that, a change of the persona
means generating them again.

## Status

Decided on 2026-12-04 by the coding agent under the owner's delegation of that day; the owner can overturn it.
