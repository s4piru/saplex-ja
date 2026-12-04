# 0015 The zero 〇 joins the allowed character set

## Context

- Issue #43 asked the owner whether the zero 〇 (U+3007) joins the allowed characters of design-plan 4.4. The owner
  delegated the question on 2026-12-04. 〇 is a symbol of row 1 of JIS X 0208, so the kanji rows did not bring it.
- The frozen thinker writes numbers digit by digit of its own accord. Of the 50 answers of step 3 without the
  mask, 22 have a kanji number of two or more characters; 8 of these are positional (一八六八年, 一九六四年
  twice, 八八四八メートル, 三点一四一五九, 一一九番) and 2 of the 8 need the zero (三〇万キロメートル, 一一〇番).
  None of the 200 replies of step 2 has 〇 (`questions.json` and `replies.json` of run `20261203T163526Z`).
- With the mask on, both answers lose their number: 三、、万 and 一一々 (`docs/reports/M0-12-japanese.md`, step 3).
  The pinned tokenizer has no token that holds 〇: it is written as the token 1277 (bytes 0xE3 0x80) and the token
  229 (0x87). The mask let the first one pass, because the same two bytes open 、。「」々〜, and then had only
  these to close it with. None of the six needs that opening: each has a token of its own, and 1277 is the only
  token that ends in these two bytes.
- Counted on the pinned `vocab.json` (sha256 `ca10d7e9...`) with 〇 in the set: `saplex.text.mask.census` is
  unchanged (14,460 allowed tokens, 1,448 partial ones) and `OPEN` has the same 334 states; after 0xE3 0x80 eight
  tokens fit instead of seven. Both answers can then be written under the mask, token for token.
- The reading is not fixed by the character: ゼロ, れい or まる as a digit, and no sound of its own in 三〇万
  (さんじゅうまん) or 一一〇番 (ひゃくとおばん). `saplex.text.kana.to_kana` (UniDic) reads it レー where it
  takes it for a digit (一一〇番 gives イチイチレーバン) and gives it no reading where it takes it for a symbol
  (それは〇です). Spec 03 fixes the reading of numbers when the script is generated and rejects a clip whose kana
  error rate after recognition is above 0.10.

## Options

1. Keep 〇 out. A reply that starts the zero under the mask gets punctuation in its place, and the talker speaks a
   wrong number. The reply filter of design-plan 5.2 drops every training reply with 〇.
2. Allow 〇. Positional numbers with a zero can be written; their reading has to come from the script.
3. Keep 〇 out and stop the mask from opening it: take 0xE3 0x80 out of `mask.OPEN`. That bans token 1277
   between characters and token 222 (0x80) after 0xE3, and no allowed character is lost. What the thinker writes
   in place of the zero (三十万, 零, something else) is not measured; that needs step 3 of the probe again on a GPU.

## Decision

Option 2. A wrong character in a number is worse than an ambiguous reading: the first is spoken wrong every time,
the second is checked in the training data by rules that spec 03 already has and M1 implements (reading fixed at
script time, kana error rate of the round trip). It costs no token and changes no count of the mask. Option 3
would keep the wrong punctuation out too, but what replaces the number is unmeasured, it adds a special case to
`OPEN`, which is derived from the set alone, and the reply filter of design-plan 5.2 would still drop every
training reply that writes a number with 〇; with option 2 both answers are written token for token.

## Consequences

- `saplex.text.charset.ALLOWED` has 〇; tests in `tests/text/test_charset.py` and `tests/text/test_mask.py`.
- Design-plan 4.4 and 15 (item 8) and spec 03 (text generation: the reading of a number written digit by digit).
- Recomputed for `docs/reports/M0-12-japanese.md`, not run again: 57 of 250 replies without the mask have a
  disallowed character (22.8%, was 59 and 23.6%), so `content_mask` stays on; with the mask on, 11 answers would
  differ and 4 of them lose or change the name or number (was 13 and 6).
- Open with it: 〇〇 as a placeholder (まるまる) passes the mask and the filter too. None was seen in 250 replies.
  At inference nothing fixes the reading: the talker reads 〇 as it learnt it, from few examples (2 of 50 number
  answers, 0 of 200 replies), which is unmeasured until talker v0 (M1-14).

## How to undo

Remove 〇 from `ALLOWED` in `src/saplex/text/charset.py` (and from the comment above it). In
`tests/text/test_charset.py` take 〇 out of the set of marks (eleven again, in the name of the test too) and drop
the sentence with 一一〇番; delete `test_the_zero_is_closed_after_the_bytes_that_also_open_punctuation` in
`tests/text/test_mask.py`. Restore the sentences of design-plan 4.4, 15 (item 8) and spec 03 and the bullet on the
zero in the open points of the report. No data was generated with either set.

## Status

Decided on 2026-12-04 by the coding agent under the owner's delegation of that day; the owner can overturn it.
