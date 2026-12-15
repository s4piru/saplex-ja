# Source summary for the release blog post

Facts for a blog post about saplex-ja, collected from this repository at main `ce3dda3d` and from the Lemon front end
(`s4piru/saplex-ja-lemon-demo` at `c31f174`), each with its source. "Estimate" and "inference" mark the lead's own
reading; everything else is copied from the named file. No human listened to any audio (issue #51): every quality
number is automatic, except the owner's own impression in section 5. Money is in USD. Short names: RG =
`docs/reports/M7-release-gate.md`, FDB = `docs/reports/M7-fdb-ja.md`, FIN = `docs/reports/M7-final.md`, C5 =
`docs/reports/M7-C5-release.md`, S0x = `docs/spec/0x-*.md`, DP = `docs/spec/design-plan.md`, D nnnn = `docs/decisions/nnnn-*`.

## 1. What was built

- A Japanese implementation of "An LLM Is All You Need" (arXiv:2611.14774): full-duplex spoken dialogue with a frozen
  Qwen3-Omni thinker that decides every 80 ms whether to speak, pause, yield or take the floor (README.md:3-4). It is
  "a port of the paper's recipe to Japanese plus a reimplementation of the unreleased training code and data
  generation, not a reproduction of the paper" (DP:25).
- The paper, as the repo records it: a frozen speech-understanding LLM (Qwen3-Omni-30B-A3B thinker) emits one token per
  80 ms frame; speaking, silence, pausing, yielding and taking the floor are 17 timing tokens added to the vocabulary;
  97.4M trained parameters (0.32%): audio adapter 75.5M, channel fusion 8.4M, LoRA 13.4M, token rows 0.07M; a
  three-state machine; a four-stage curriculum (seven runs, 30.5 GPU-hours on one B200); a separate Moshi-style talker
  that reads only the thinker's text tokens and emits 8 Mimi codes 3 frames (240 ms) later (DP:59-63).
- The authors released inference code (Apache-2.0) and English weights whose licence is undecided; training code and
  data are not public (DP:69-72). Their repository is the read-only submodule `third_party/awaken` at `a83ed751`
  (`docs/reports/M0-05-upstream.md`:24).
- Taken unchanged: the 17 tokens and their grammar (checked against the authors' feed: "no difference and no
  violation", M0-05), the 80 ms frame (12.5 Hz, 1,920 samples at 24 kHz), the text lead of 3 frames, LoRA rank 16 on
  q/k/v/o, checkpoint keys in the authors' format, the authors' session, codec and talker stepping for serving
  (S02:8-9; S04:13-17; S07:238-241).
- Not taken: the English weights (never an initialization, never redistributed: S08:45; NOTICE:12-13).
- New for Japanese: timing groups are bunsetsu, not words (S02:185); 0.58 tokens per mora (S00:76); backchannel and
  trailing-off data (DP:112-113); a Japanese talker started from LLM-jp-Moshi-v1 (S05:8); a Japanese character mask on
  by default, because 59 of 250 replies of the frozen thinker held a disallowed character (`M0-12-japanese.md`); a
  canonicalizer for the talker (S05:27-34); all training conversations synthesized with open models (S00:15-16).
- Two departures from the paper: (1) a streaming ear, a student of Qwen3-Omni's own audio encoder, replaces the
  paper's Mimi-code adapter: CER 19.8% against 58.0% for the best Mimi-ear arm on Common Voice dev (D 0099); (2) a
  "head" that answers by delegation (section 4), which design plan v1 had listed as out of scope (DP:131).
- Release candidate: the C2 mouth pack `M7-C2/20261214T000634Z` (temperature 1.0 while silent, no nudge) and the D3
  head `M7-D3/20261214T062358Z` (bias 0, safety net off) behind a switch (RG:3-5). The weights go to Hugging Face as
  `s4piru/saplex-ja` (D 0174); the demo is not published yet: publishing is the owner's call
  (Lemon `docs/release-ja.md`:11).

## 2. Why

- Recorded motivation: Japanese public benchmarks "are still being prepared" (DP:115); the project rests on
  Apache-2.0 bases (DP:29-33); J-Moshi is research-only (DP:31). The repo has no sentence saying that no openly usable
  Japanese full-duplex model exists: that claim needs the outside sources of section 9.
- Japanese full-duplex systems the repo ran (licences from `configs/rights.jsonl` and S08:42-55): LLM-jp-Moshi-v1
  (Apache-2.0; the talker's starting point), J-Moshi-ext (CC BY-NC 4.0, evaluation only), Haru-4B and Haru-122B
  (Apache-2.0), GPT-Live-1.1 (snapshot `gpt-live-1.1`, backend `gpt-6-luna`, `configs/eval/fdb_ja.json`:78; a cloud model; no licence row; the owner accepted OpenAI's terms, D 0155).
- From the outside sources (`docs/blog/sources.md`, section 4): J-Moshi (June 2025) calls itself the first publicly
  available Japanese full-duplex model, under CC BY-NC 4.0; NII calls LLM-jp-Moshi-v1 (February 2026, Apache-2.0) the
  first commercially usable one; Haru-4B (2026-11-13) and Haru-122B-A10B-Preview (2026-12-03) are Apache-2.0 and
  "released for research"; aunvox-duplex-ja is non-commercial. So the openly usable Japanese models are few and
  recent, and each is a model trained on tens of thousands of hours of speech: LLM-jp-Moshi-v1 on about 69,000 h of
  J-CHAT and about 1,000 h of Zoom talk, Haru-4B on 40M+ hours with 256 B200 for about 8 days. This project's angle
  is the opposite recipe: a frozen general LLM, a few hundred hours, about 30 GPU-hours in the paper.
- The same sources bear on the robotic voice (section 5): LLM-jp-Moshi-v1 learned its voice from recorded
  conversation; our talker starts from it but is adapted to one synthetic voice (inference).

## 3. How it compares (fdb-ja)

fdb-ja is this repo's Japanese full-duplex benchmark, built after Full-Duplex-Bench v1/v1.5 (S06:240): 150 items each
of turn-taking, pause, interruption, backchannel and QA, and 50 dialogues of 4 questions; 20 designed voices
(Irodori-TTS-v5-Small); texts by Gemma 4 31B; scoring by Silero VAD, Qwen3-ASR and string matching, no LLM judge; two
calibration systems (`silent`, `babble`) must score as pinned before any number is read. The protocol was frozen
before any system ran, nothing was tuned on it, and it fed no decision of the plan (FDB:3-12; D 0154, 0170).

| System (share %, median s) | Turn taken | Latency | Starts in user's pause (lower better) | Stopped in 2 s | Kept through backchannel | QA right | Multi-turn QA right |
|---|---|---|---|---|---|---|---|
| ours, mouth + head | 100.0 | 0.79 | 40.0 | 86.2 | 44.4 | 33.3 | 17.0 |
| ours, mouth | 100.0 | 0.77 | 25.3 | 88.0 | 41.4 | 32.7 | 18.0 |
| LLM-jp-Moshi-v1 | 88.7 | 1.95 | 0.0 | 57.3 | 75.0 | 0.7 | 1.0 |
| J-Moshi-ext (non-commercial) | 48.7 | 0.56 | 10.0 | 73.2 | 60.0 | 2.7 | 0.0 |
| Haru-4B | 98.7 | 0.28 | 40.0 | 34.6 | 86.7 | 6.7 | 7.5 |
| Haru-122B (Preview, NVFP4) | 88.0 | 0.39 | 4.0 | 33.3 | 87.1 | 36.7 | 30.0 |
| GPT-Live-1.1 | 98.7 | 1.68 | 0.0 | 67.8 | 91.8 | 62.7 | 63.5 |

(FDB:14-24; paired differences with 95% intervals at FDB:30-39; within about 7.5 points is a tie.)

- What it means for a user (inference from the paired table): ours always takes the turn and stops most often when
  interrupted (next J-Moshi-ext, 73.2% over only 56 scored interruptions, a tie, FDB:19,55; GPT-Live-1.1 -18.8 points [-28.5, -9.0]); it answers 0.89 s sooner than GPT-Live-1.1 and 1.16 s
  sooner than LLM-jp-Moshi-v1; the Haru models answer 0.40 to 0.51 s sooner than ours but stop in a third of
  interruptions. Ours is the worst at talking on through a mere backchannel and, with Haru-4B, at starting inside the
  user's pause. On facts ours ties Haru-122B on single questions (+3.3 [-6.0, +12.7]), loses to it on multi-turn
  (+13.0 [+5.5, +21.0]) and to GPT-Live-1.1 on both (+29.3, +46.5), and is far above both Moshi models and Haru-4B.
- Read with care (FDB:54-62): J-Moshi-ext's overlap numbers rest on about 55 of 150 items (it was silent when the
  others began); GPT-Live-1.1's latencies include the network (median round trip 46.6 ms); Haru-4B uses 133 ms frames;
  Haru-122B is a preview build; a latency is a median over the items where a system took the turn.
- Our own sets were not used to compare with other models: they are built like our training data (D 0154).

## 4. The two modes

- The head is "the same thinker without its LoRA, behind the thinker's own offline ear, writing the answers that the
  mouth delegates. It has no weights of its own" (S07:298-300). It is not a second model.
- Off (Lemon: direct mode, 頭なし(すばやい)モード): the mouth alone, the delegate token banned.
- On (Lemon: smart mode, 賢いモード): the head LoRA is swapped in; the mouth emits a delegate token as the first piece
  of its turn and fills; the head, which heard the user in 8 s windows, writes a script of at most 40 tokens; the
  script is fed to the mouth as text between frames and the mouth says it in spoken style (S07:312-343; S02:194-208).
  The visitor chooses before a conversation and the choice holds for it (S07:377-386).
- Head LoRA: only the mouth's LoRA is retrained to delegate and to read a script; 25,503 examples, 10,374 with a
  delegation, 1,000 updates (`M7-D3-head.md`:11,27).
- Gain: sealed Common Voice facts 24/45 with the head, 12/45 without, native mode 35/45 (RG:33,38).
- Cost: script fed a median 0.56 s after the user's turn ends, paired delay +0.08 s (`M7-D3-head.md`:53-55); stops
  0.48 s later [+0.08, +0.72] on sealed designed voices (RG:28); copy errors on numbers and names 6/30 (RG:41); fdb-ja
  pause take-overs 40.0 against 25.3 (FDB:16-17); a longer preparation: Lemon waits 180 s (direct) and 240 s (smart)
  for a cold start (Lemon `config/operations.json`:10-11).
- The owner decided the release ships with the head behind its switch (D 0171); gate 4 approved with known limits
  (D 0172).

## 5. Known problems: cause, what a fix needs

The owner's hands-on impression (2026-12-15): kanji misreadings, numbers and names above all, and a robotic voice are
the two most noticeable problems; the voice sounds much more robotic than LLM-jp-Moshi's; there is no persona or cute
voice; the model sometimes does not stop when interrupted. The repo measured no naturalness, pitch accent, speaker
similarity or persona (`M1-03-tts.md`:34), so the causes of the voice problems below are inferences.

The released talker is still v1 of M4-05; plan v2 trained no new talker and the planned improvement pass (M5-03) was
skipped (`docs/guide/STATUS.md`:67). "Retry cost" is the lead's estimate from the ledger rows of section 6.

| Problem | Number | Recorded cause or hypothesis | Tried | Untried fix | Retry cost (estimate) | Blocker: money or data |
|---|---|---|---|---|---|---|
| Kanji misread, numbers and names | talker kana CER 7.98% on dialogue turns but 26.2% on sentences of dates, counters and names (`M4-05-talker-v1.md`:24-25); kana CER hides a misreading written with the right kanji (D 0002) | the talker learns readings from synthetic speech only (risk R3, DP:42); the TTS that made its training audio misreads numbers most (kana CER 0.237, names 0.163; `M1-03-tts.md`:27-34); "No program checks that a reading is the right one" (S03:260-270); readings depend on the following characters and the talker sees 3 frames ahead (DP:366) | hiragana readings at synthesis, 12,074 coverage sentences, leads 3/4/5, 10,000 more steps (coverage 35.8% to 26.2%) | more coverage data aimed at numbers, counters and names; unfreeze the last blocks or candidate A; the thinker writing hard words in kana (DP:1010) | coverage text and audio about $12 to $15 for 15,000 sentences, talker run $14 to $21, evaluation $30 to $65: about $60 to $100 a try | money suffices; missing is a checked source of readings: a recognizer that writes kana or a reading dictionary with confirmed terms (issue #74) |
| Robotic voice | not measured | inference: one designed TTS voice at a fixed 7.0 to 7.5 morae a second (DP:455), cloned from one reference clip; a frozen base with a rank-16 LoRA trained on TTS output only; real voices never train the talker (D 0085) | none | agent speech from a more expressive TTS or a consented, licensed voice; varied rate; then the talker again | agent audio again (239 h at about $0.017 a minute of dialogue, about $250), talker $21; the thinker's timing labels come from the agent audio, so stage C data and training follow ($123 + $55): about $270 to $450, to $510 with the head's data and LoRA | data and terms: a natural Japanese voice that may train a released model (the owner's approval); money for one try exists in a new month |
| No persona, no cute voice | not measured | one agent voice designed as a calm woman in her thirties (`src/saplex/datagen/voices.py`:23); persona text asks for です・ます; "agent name and voice" left to the owner (S08:81) | none | a new voice description (designed voices only), a new persona text, data and talker again | as the row above | neither: a decision (name, voice, tone), then the retry |
| Does not always stop when interrupted | E4 stopped 0.817 / 0.800 sealed, 0.700 dev against 0.90 (RG:27-29); fdb-ja 86 to 88%, the best of seven (FDB) | a trained behaviour, no rule; items with no interruptible answer count as failures: 42 of the 46 interrupted stopped (C4:33); with the head, the mouth voices the script it already holds: about 6 of 60 in-time stops lost (RG:43-48) | the nudge (no gain), shorter overlaps in the data, `held` 1.0 (worse) | more barge-in data on recorded voices; teach the head LoRA to drop a script at a barge-in | barge-in data $25, stage 4a/4b $16, evaluation $40 to $80: about $80 to $120; with head data $51 and LoRA $6.5 about $140 to $180 | money suffices; open two-channel Japanese conversation with real interruptions is missing |
| Stops on a mere backchannel | fdb-ja kept talking 44.4 / 41.4%, others 60 to 92% (FDB); own E5 0.65 passes its 0.50 (RG:30) | not recorded; inference: the release data puts a user backchannel over 30% of answers of 3 s or more (S03:338; count not recorded) against 13,600 and 10,420 barge-ins in stages 4a and 4b (`M7-C8-data.md`:12-13; the first model's data had 331 against 757, `M4-02-backchannel.md`, `M4-01-barge-in.md`), and a bank of 14 items without short vowels (`M1-04-voices.md`:35-46) | minimal pairs at 0.15 since C8 | many more user backchannels over answers, a wider bank | data $20 to $50, 4b $7 (or $16 from 4a), evaluation $40 to $80: about $70 to $150 | money suffices; recorded backchannels with labels are missing |
| Starts inside the user's pause | E1 0.35 against 0.30 (RG:26); fdb-ja 25.3% mouth, 40.0% with the head | the owner's rule "when in doubt, speak": E11 outranks E1; thinking pauses in 10% of eligible turns (D 0144); the head's effect on fdb-ja has no recorded cause and dev E1 shows none | pause arms, delay tables, `held` 1.0, the nudge (raises E1 to 0.60) | pause data on recorded voices | stage C again: about $180 to $300 | data: natural pauses in recorded conversation with labels |
| Facts often wrong | fdb-ja QA 33.3%, multi-turn 17.0% (GPT-Live-1.1 62.7, 63.5); head 0.686 of native against 0.80; copy errors 6/30 (RG:38,41) | scripts said whole in 48% / 37% of delegated turns; scripts of 1 to 3 tokens rare in the head data (`M7-D3-head.md`:62-64); cause on fdb-ja not recorded | head bias +3 / -3, safety net (no gain) | head data with short scripts, numbers and names | head data $51, LoRA $6.5, evaluation $20 to $80: about $80 to $140 | money suffices; data can be synthesized |

Other recorded limits: E2 backchannel placement 0.765 / 0.844 against 0.9, cause not recorded (RG:35); Common Voice
E11 0.860 with 20 measurement items, 0.956 without (RG:22-23); levels 78/80 and 76/80 (D 0167). The standing rule "no
rule-based decoding fixes" excludes patches at decoding time.

## 6. Money

- All spend falls in December 2026 (first commit 2026-12-02). Modal: **$1,894.24** of the $2,000 cap (read 2026-12-15
  03:01 UTC); OpenAI about $13.16; total about **$1,907** (`docs/reports/costs.md`:15-22). Not in it: the demo
  workspace's own bills, Cloudflare, the ledger database (not recorded).
- By milestone (sums of the ledger rows; inference): M0 $4.04, M1b $0.20, M1 $93.88, M2 $184.08, M3 $66.39, M4
  $298.99, M6 $23.44 (M0 to M6 $671.02; the header says $673.77 outside the plan); M7 (plan v2) $1,220.47: stage A
  123.57, B 170.01, C 611.38, D 190.35, E (fdb-ja) 118.16, L 6.97.
- Largest items: M7-C1 $260.08 (stage C at a quarter of the updates, pause arms), M4-03 $209.34 (ear trials about
  $147), M7-C2 $142.86 (final stages), M2-04 $131.66 (production data), M7-C8 $123.19 (aimed dialogues), M7-D5 $80.98
  (release gate).
- Caps over time: $90, $240, $440, $840 a month, then one cap of $2,000 from 2026-12-10 (CLAUDE.md history). Plan v1.2
  expected about $1,860 ($1,170 to $2,670) (S08:3-13).
- GPUs: H200 for training and the engine ($6.39 an hour list), L4 for synthesis and recognition ($1.06), also A10,
  L40S, A100-80GB, RTX PRO 6000 (S08:14-15; ledger rows).

**Straight through with the published code, no trial and error (the lead's estimate; prices as billed in December
2026; assumes no failed job; each data row still holds its own smoke runs and remakes):**

| Step | Ledger basis | USD |
|---|---|---|
| Synthetic conversations for the talker and the thinker: voices and bank, single turns and coverage, pilot and production dialogues, barge-in, backchannel | M1-04 1.50, M1-10 35.04, M1-11 15.87, M2-04 131.66, M4-01 25.05, M7-A4 1.14, M4-02 18.07 | 228 |
| Fresh questions for stage 1b | M7-B4 build, about 72 | 72 |
| J-CHAT windows, processed user side, aimed dialogues and compositions for stage C | M7-B1 14.28, M7-A3 28.64, M7-C8 123.19 | 166 |
| Head data | M7-D2 51.33 | 51 |
| Talker: 500 + 14,000 steps | M1-14 D 7.02 + M4-05 v1 14.14 (list) | 21 |
| Streaming ear, stages 1a and 1b | M7-B5 run 4.80, M7-B11 5.58, 1b about 1.4 | 12 |
| Stages 2, 3a, 3b, 4a, 4b | M7-C2: 10.64, 25.98, 9.03, 6.80 | 52 |
| Head LoRA | M7-D3 final run 6.49 | 6 |
| **Data and training** | | **about 610** |
| Evaluation sets, the candidate's evaluation, the head's evaluation, the release gate, engine checks | M7-A1 4.83, M7-C4 without the nudge runs 37.88, M7-D3 20.64, M7-D5 80.98, M7-C5 9.35, M7-L5 6.84 | 161 |
| **With evaluation and release checks** | | **about 770** |
| Optional: checks at the end of stages 3b, 4a, 4b | M7-C2 18.76, 19.86, 20.04 | 59 |

So about $600 to $850 against $1,894 spent: roughly 40% of the money went to the final path, the rest to trials
(ear comparison, pause arms, the first model of M4, baselines) and to fdb-ja ($118 + $13 of OpenAI). Not counted: the
demo's running cost, Common Voice's limit of 7 downloads a day, the time (about 13 days of calendar time were used).

Public demo caps (S07; Lemon `config/operations.json`; C5):

| Limit | Value | Why |
|---|---|---|
| Month | $100 (`SAPLEX_MONTH_CENTS=10000`; D 0159) | the owner's budget; was $40 |
| Day | the price of 60 GPU-minutes of the worker's host: $11.19 for an H200 in `us-west` | a bad day cannot take the month |
| A visitor | 2 conversations a UTC day (by a hash of the visitor; the address is not kept) | many visitors instead of one |
| A conversation | 60 s, hard stop; ends after 20 s without user speech | 180 s / 45 s before the owner's cut (D 0120); only the user's silence counts, or a talking AI would hold the GPU |
| Concurrency | one GPU container, one conversation, a queue of 5 | one H200 holds one conversation |
| Admission | closed unless `SAPLEX_OPEN=1`; optional opening hours | the owner opens it |

- A day's cap buys 7 conversations if each finds the worker cold, 12 back to back; the month's $100 holds 8.9 such
  days. A conversation alone costs 132 to 147 cents billed, 81 cents warm; the 180 s of idle after one cost 56 cents,
  three times the 19-cent conversation (C5:20-32).
- Why caps at all: the worker is an H200 at $11.19 an hour in `us-west`; two warm hours ($12.78 at list) are more
  than a day's cap; on demand "every GPU second then belongs to a lease, so the caps of the ledger bound the spend"
  (S07:1080-1089; D 0021).

## 7. Licences

- Code: Apache-2.0 (LICENSE, NOTICE), commercial use allowed. Weights: on Hugging Face as `s4piru/saplex-ja` under
  Apache-2.0 as far as the authors' rights go, with the owner's notice: "look at the list of training data used and in
  the end use them at your own responsibility" (D 0174).
- Models: Qwen3-Omni-30B-A3B-Instruct, Qwen3-TTS, Qwen3-ASR, Qwen3-ForcedAligner, Gemma 4 and LLM-jp-Moshi-v1
  Apache-2.0; Mimi weights CC BY 4.0; the authors' inference code Apache-2.0, their English weights undecided and
  used for private verification only (S08:42-48).
- Data: Common Voice Japanese 27.0 CC0 (no speaker identification, no re-hosting); ReazonSpeech `medium`
  CDLA-Sharing-1.0, for Article 30-4 of the Japanese Copyright Act only, non-commercial research; J-CHAT CC BY-NC 4.0,
  Article 30-4, so "the demo stays non-commercial" (S08:49-51). Basis Conversations 1500: its own licence, not in the
  released pack (D 0151). Emilia and Emilia-YODAS: never used (an employer clause, S08:53).
- For evaluation only: Irodori-TTS-v5-Small (MIT), Haru-4B and Haru-122B (Apache-2.0), J-Moshi-ext (CC BY-NC 4.0)
  (`configs/rights.jsonl`).
- Lemon: Live2D Cubism Core under Live2D's proprietary licence, with conditions for AI chatbots (Lemon
  `docs/live2d.md`:16).
- "This project's authors are not lawyers. The human confirms every license before a public release" (S08:57).
- To fix before a release (found while collecting): README and `MODEL_CARD.md` still describe the M4 model; NOTICE
  lists Common Voice and ReazonSpeech but not J-CHAT, which trained the released ear; the model card says
  conversations of 3 minutes, the page allows 1.

## 8. Next (candidates; the order is the owner's)

1. Fewer misreadings: aimed coverage data with checked readings, the talker again (section 5, row 1).
2. A natural voice, then a persona and a cute voice: both need the agent's audio made again, so they are one job; the
   decision on the voice and its terms comes first (rows 2 and 3).
3. Stopping and backchannels: more overlap data on recorded voices; the head dropping its script (rows 4 and 5).
4. An English version: the pipeline is language-neutral in code but every Japanese choice of section 1 has an English
   counterpart to make (word groups instead of bunsetsu, an English talker base, English texts and voices); a
   straight run would cost about what the table of section 6 shows (inference).
5. Operations left open: the GPU memory snapshot on the deployed worker (restore 42 to 49 s against 122 s, never
   tried there), human listening (issue #51), a benchmark with recorded speech.

## Deep dive A: mechanism

- Per 80 ms frame: browser microphone (20 ms PCM packets) -> relay -> 1,920 samples -> ear (one vector a frame; 3.2 ms
  of a 49 to 51 ms step) -> thinker: `fuse(user[t], embed(fed[t-1]))`, the state mask, one sampled token -> the fed
  token goes back as the next frame's input and on to the talker -> 8 Mimi codes -> Mimi decoder -> 1,920 samples ->
  browser (S01:9-29; S04:432-455).
- The 17 tokens: `PAD` (silent), `SE` (take the floor), `EPAD`, `pause_0..12` (a gap of m frames inside speech), `SS`
  (yield). States: SILENCE may sample only `PAD` or `SE`; `SE` forces `EPAD`, then SPEECH; SPEECH may sample word
  pieces, pauses and `SS`; `pause_m` feeds m `PAD`s then `EPAD`; `SS` returns to SILENCE (S02:32-62). A turn is
  `SE, EPAD, [group], gap, ..., SS`. So "speak or stay silent" is one sample between `PAD` and `SE` every frame.
- Sampling as served: temperature 1.0 while silent, 0.2 in speech, repetition penalty 1.2, no repeated 3-gram
  (`configs/serve/profile_ja_live.yaml`:18-24).
- Thinker: Qwen3-Omni-30B-A3B-Instruct's text decoder, 48 layers, hidden 2048, frozen; trained parts are the ear, the
  fusion `proj` (Linear 4096 -> 2048, starts as [I, I]), the 17 rows in and out, and a LoRA (rank 16, alpha 32) on
  q/k/v/o of all layers (S04:5-13,29). The persona is a prefilled system message.
- Ear as released: 24 kHz -> 16 kHz -> log-mel -> a streaming student of Qwen3-Omni's own audio encoder -> the
  thinker's audio projector; trained on 400 h of J-CHAT; frozen from stage 2 (S04:19-25,432-455; D 0099, 0126).
- Curriculum: 1a read-out, 1b distillation from the text-reading teacher, 2 pauses, 3a two channels, 3b multi-turn,
  4a barge-in, 4b backchannel, then the head LoRA; from 3a a KL term to the previous stage (S04:55-64).
- Talker: Moshi-style, from LLM-jp-Moshi-v1 (temporal 32 x 4096, depth 6 x 1024, 8 codebooks); never sees user
  audio; text input is a frozen copy of Qwen's embedding table through trained projections; all 32 layers frozen plus
  a rank-16 LoRA; temperature 0.8, top-k 250; step 14.6 ms median (S05:3-16; `M4-05-talker-v1.md`:26).
- Lead and delay: each token sits 3 frames before its sound; audible delay is about `(se_offset + 6) x 80 ms` plus
  decoding, network and playout (S02:92-101).
- Barge-in is a trained behaviour: the mouth itself samples `SS`; no rule stops it (RG:48).
- Head: section 4. It runs in the time left of each 80 ms after the mouth's step, on the same GPU (S07:304-313);
  mouth step p99 54.6 to 57.0 ms with the head running (RG:40).
- Hardware: one H200; the mouth holds 82.3 GB at open, 84.3 GB with the head, peak 111.2 of 150.1 GB
  (`M7-D1-head.md`:46-47). Lemon's live check: time to first audio 112 to 115 ms.

## Deep dive B: data

- Text: the user side by Gemma 4 31B (and, for 35% of scripts since C8, by the frozen thinker in text mode); the
  agent side by the frozen thinker under the Japanese persona, its token ids saved and never re-tokenized, so the
  LoRA learns the thinker's own wording (S03:191-196,248-259; D 0076, 0135). Replies kept: 1 to 2 sentences, at most
  60 tokens, allowed characters only; 67% of replies pass, the main reject is a third sentence (`M1-02-textgen.md`).
- Speech: Qwen3-TTS 12Hz 1.7B, "the only candidate whose terms are confirmed" (D 0029); one designed agent voice, 200
  designed user voices split 157 train / 10 dev / 33 sealed (`M1-04-voices.md`:27-33); readings of numbers, counters
  and names asked from Gemma and given to the TTS in hiragana (S03:260-270,294-295).
- Timing: Qwen3-ForcedAligner on an 80 ms grid, checked by a second hearing (96.7% of 1,808 group heads within one
  frame); the placement unit is the bunsetsu: 0 rejected replies against 140 of 189 with punctuation spans
  (`M1-05-alignment.md`; `M1-06-units.md`).
- Gates: agent kana CER <= 0.10, user <= 0.20 by a Qwen3-ASR round trip, up to 3 tries (S03:547-558).
- Designed events: response delay drawn by the ending (clear median 4 frames, trailing 8, 5% late at 1.5 to 3 s);
  thinking pauses made by lengthening a silence inside one synthesized utterance (a cut half-sentence gets a falling
  contour); barge-ins with 0.3 to 0.8 s overlap (first 0.88 to 1.36 s, shortened because stopping was slow);
  monologues of 20 to 40 s with agent backchannels at 40 to 60% of clause ends; user backchannels over answers
  (S03:333-339; `M4-01-barge-in.md`; `M7-A4-barge-in.md`; `M4-02-backchannel.md`).
- Sizes: single turns 23.8 h, coverage 23.5 h, pilot dialogues 17.5 h, production dialogues 111.2 h and questions
  27.3 h, barge-in 15.5 h, backchannel 40.5 h; the talker trained on 239 h (section B of the reports named above).
- Recorded speech, user side only: Common Voice Japanese (held-out sets, user turns; ear stage 1a of the dropped Mimi
  ear only, `M7-B5-streaming-ear.md`:65), ReazonSpeech
  `medium` (ear, single turns), J-CHAT (ear windows 981.7 h; 2,655 one-voice dialogues, 22.69 h). Stage C's records
  are half recorded voices: 3b 0.629 of records, 4a 0.505, 4b 0.513; 5,404 user voices (`M7-C8-data.md`:8-13,41).
- Real voices never train the talker (D 0085). Basis Conversations 1500 (42.7 h Japanese, no labels) was built and
  dropped: with it "every measure is worse or equal" (D 0151).
- Tried and dropped, with the number: Mimi-code ear (CER 58.0% against 19.8%, D 0099); read speech for the streaming
  ear (CER +3.11 points, `M7-B8-student-read-speech.md`); talker candidates A to C (25.5% and above 94% against 11.2%,
  `M1-14-talker-v0.md`); talker leads 4 and 5; the nudge (E1 to 0.60, D 0160); `held` 1.0 (E4 43 to 37 of 60, D 0143);
  thinking pauses at 0.20 (only 0.09 of pause turns on real voices, D 0144); head bias and safety net (D 0162).
- Not used and why: Emilia / Emilia-YODAS (employer clause); J-Moshi (research only); Montreal Forced Aligner, other
  recognizers and TTS engines (terms not confirmed); Open JTalk and Irodori-TTS only as evaluation voices.
- What open data would have helped (repo statements): a confirmed kana-writing recognizer (D 0035); a confirmed word
  frequency list (D 0037); recordings with trailing turns and chosen pauses (D 0135); show ids and reference
  transcripts in J-CHAT (D 0081); speaker ids in ReazonSpeech (S03:631-632). Inference: an openly licensed Japanese
  two-channel conversation corpus with human transcripts, speaker ids and turn labels would close most of these.
- One spec line is stale: S03:335 says thinking pauses in 20% of eligible turns; config and D 0144 say 0.10.

## Deep dive C: evaluation

- Metrics (S06): E3 turn-taking (bar >= 0.95, median <= 1.0 s), E1 take-overs inside an inserted thinking pause
  (<= 0.30; never read without E3: a silent model wins it), E4 barge-in (stopped >= 0.90, median <= 1.0 s), E5
  talking on through a user backchannel (>= 0.50), E2 agent backchannels on monologues (rate and placement), E11 five
  questions in a closed loop (>= 0.9 at every turn), facts by string match after normalization, native mode (the
  frozen thinker, turn-based, the head's best case), on-topic reading, levels 2 and 3 (a client and the real page in
  headless Chromium), 20 sessions, step time under 80 ms.
- Sets: designed voices (10 dev, 33 sealed), one Open JTalk voice, Common Voice (held-out speakers), J-CHAT dev pause
  items; sealed sets are read once, at the release gate only, and logged (`M7-A1-sets.md`; D 0169).
- Gate 4 (RG; D 0172), mouth: passes E11 sealed designed voices (lowest turn 0.925, p50 0.72 s) and Open JTalk
  (0.925), E3 0.971, E5 0.65, facts against the earlier model M4-03 (0.625 vs 0.125, 0.608 vs 0.017, 12/45 vs 2/45),
  on topic 32/35 (the same blind reading gives M4-03 8/35; the bar was clearly above 12), load 20/20; misses E1 0.35, E4 0.817 / 0.800 / 0.700, E2 placement 0.765 / 0.844, Common
  Voice E11 0.860. Head: passes latency (medians 0.64 to 0.80 s) and step time; misses 0.686 of native (bar 0.80),
  copy errors 6/30 (bar under 0.20), a later stop on sealed designed voices.
- Weaknesses recorded: most voices are synthetic and Common Voice is read speech; small sets (45 sealed fact items, 3
  of them times); each sealed set read once at temperature 1.0, so no run-to-run spread; recognizer and aligner
  errors (Qwen3-ASR writes words on pure silence, D 0170); E1's pauses mostly follow a sentence (D 0139); no sealed
  version of E1, E3, E5; no human listened; a real room, microphone and loudspeaker are not covered; fdb-ja has one
  TTS and 20 voices, and its pause metric favours silence (DP:685).
- One open disagreement: fdb-ja shows the head adding 14.7 points of pause take-overs; dev E1 shows +0.000.

## Deep dive D: operations

- Path: static page on Cloudflare Pages -> Turnstile token in the browser -> `POST /api/session` to a CPU gateway on
  Modal (1 core) -> Turnstile `siteverify` -> ledger transaction (PostgreSQL: claim the slot, reserve the worst case,
  206 cents) -> only then the GPU worker is woken (not public: no token, no start) -> the browser polls, gets a
  single-use ticket -> WebSocket through the gateway to the worker, 80 ms frames both ways -> at the end the ledger
  settles the held time; the worker stops 180 s after its last request, the gateway 220 s (S07:3-43,788-874,961-962).
- Idle cost: $0 for the GPU worker and the gateway when stopped; a refusal (`origin`, `closed`, `bot`, `budget`,
  `quota`, `full`) never starts a GPU. Reserve-then-settle means a lost session is billed its full reservation, so
  the caps hold even when something breaks (S07:104-114,843-858).
- No audio is stored; the ledger keeps a hash of the visitor, never the address (S07:1152-1154).
- Cold start, measured: the authors' English demo 159 to 210 s; ours before the work 294 to 318 s with the head;
  final engine 88.7 to 95.8 s from boot to ready and 117.5 to 128.2 s to the head built; worst from the call about
  102 s and 134.5 s (`M7-C7-cold-start.md`:12-14; C5:63-66).
- What made it faster: a cache of the compiled engine (compile 67 to 73 s -> 15.8 s; without it a start takes about
  378 s, past the 300 s lease; any source change makes a new key); skipping the MD5 pass when the cache loads (8 s);
  reading the thinker straight to the GPU in 16 threads (47 to 60 s -> 29.2 s, host memory 119.7 -> 24.9 GiB);
  building the head after "ready" (about 30 s that the visitor no longer waits) (`M7-C7-cold-start.md`; D 0137).
- Tried, not used yet: Modal's GPU memory snapshot (restore 42.0 to 48.7 s against 122 s, equal outputs) is off
  because it was never tried on the deployed worker, which needs the owner's deployment (D 0138, 0163).
- Not chosen: warm hours (one warm hour a day would cost more than the month's cap, `M6-release.md`:35-41).
- Serving quality: 20 of 20 sessions, packets 41 ms behind their frame, step p99 54.8 ms, none over 80 ms (C5:56-58);
  levels 78/80 (head on) and 76 to 77/80 (off) (C5:48-49,72-75). A deployed 20-session test was dropped: release
  settings allow 2 conversations a visitor (D 0173).
- Stale lines found: C5:8 says the gateway stays 180 s (code: 220 s); C5:18 still lists 162 to 210 s.

## 9. Outside sources

`docs/blog/sources.md` holds the papers, model cards and licences of the other systems, each with its URL and marked
verified or not: the paper and its code, the Qwen models, Moshi, the Japanese full-duplex models, the closed
real-time models, background literature (dGSLM, SyncLLM, Freeze-Omni, SALMONN-omni, OmniFlatten, MinMo,
Full-Duplex-Bench, turn-taking and backchannel studies) and the corpora (J-CHAT, Common Voice, Emilia, CALLHOME, CSJ,
CEJC). Not verified there, so not to be stated as fact: Common Voice's licence page, CEJC's price, GPT-Live-1.1's
voice list and its Japanese support, the claim that Japanese has twice as many backchannels as English.
