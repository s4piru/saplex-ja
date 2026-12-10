# 0115 Head data after the pilot of the head LoRA: facts, the closed filler, fragments stay (M7-D2)

Decided by the coding agent under the owner's standing delegation, on the three findings of M7-D3's pilot.

- **Choice 1:** a pool `fact`: the plain train utterances of M7-B4's fresh questions (`train-000`, `train-001`; never `dev`), one delegated turn each, planned where the head's script has a number or a name. No share by script length: 19 of 1,100 scripts have 3 tokens or fewer, and a longer search costs $0.06 a script.
- **Choice 2:** every filler ends with the comma `、` (a reply closes such a phrase so before a pause), and behind another filler, in a quarter of those turns (19% of all), a pause and then そうですね follow, so that the filler has 3 or 6 word pieces.
- **Choice 3:** the fragments that the head writes behind a stopped script (118 of 2,674 scripts of the full write have 3 tokens or fewer) stay in the data: they are what the served head gives the mouth to read. Whether the head should keep a stopped script as its turn before is M7-D1's code and the lead's decision.
- **Reason:** D3's pilot read no short script, glued filler and reading, and copied names worst; the full set alone has 136 number, 37 time and 158 name scripts, the fact set 502, 294 and 183.
- **Undo:** leave `/data/head/20261210T025454Z` out of `--data`; `TWICE` share 0 and no comma in `head_data.build`; drop the turns counted as `script short`.
