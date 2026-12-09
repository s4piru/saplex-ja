# 0096 Open JTalk speaks the text at every try (M7-A1)

Decided by the coding agent under the owner's standing delegation; amends 0083.

- **Choice:** `factsets.retry` gives only the aligner another reading (`display`); Open JTalk always speaks the text.
  The two clips spoken wrongly (facts-ojt-dev 027 and 051) are to be made again; their variants with them.
- **Reason:** the dictionary's katakana read 潮干狩り as シオヒカリ and 三百四号室 as サンビャクシゴーシツ, where Open
  JTalk reads the text right; the failures the retry was written for were the aligner's timing, which needs only `display`.
- **Undo:** give Open JTalk `to_kana(text)` again in `retry` and `scripts/build_sets.py`.
