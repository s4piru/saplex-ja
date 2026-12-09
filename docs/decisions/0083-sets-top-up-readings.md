# 0083 Top-up of the synthetic sets: another reading for a failed clip (M7-A1)

Decided by the coding agent under the owner's standing delegation.

- **Choice:** a clip that fails is aligned from the fourth try on in one of three readings of its text (katakana, hiragana for the first two kana, katakana with a comma) and Open JTalk speaks the katakana (`factsets.retry`); designed voices get up to 8 more seeds. One text, 一周して of dev monologue 27, is replaced (いつもの公園をぐるりと回って、); its designed clip was made again, no other item changed. The gate itself is not changed.
- **Reason:** the failures were the aligner timing the first word 0.25 to 0.5 s late for some texts, not wrong audio or readings.
- **Undo:** drop `retry` and `--tries`, put the old clause back in `configs/eval/monologues.json`, build again from the run `20261209T033801Z` (its clips are kept).
