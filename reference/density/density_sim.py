"""Frame-budget simulation for the Japanese agent stream (design plan v1.2, Appendix D).

Timing is SYNTHETIC: each mora lasts 1/rate s with +-15% jitter; a comma adds 0.15-0.35 s, a full stop
0.35-0.6 s. It estimates token density and the planner's behavior only. Task M0-07 reruns it with the official
tokenizer; task M1-06 replaces the synthetic timing with real TTS alignments.

Usage:  python density_sim.py <tokenizer.json> sentences_ja.txt
Needs:  pip install tokenizers fugashi unidic-lite
"""
import random
import sys
import unicodedata
from pathlib import Path

from fugashi import Tagger
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stream_ref import PMAX, Spec, build_agent_turn, plan_groups, replay, to_arrays  # noqa: E402

FRAME = 0.08
tk = Tokenizer.from_file(sys.argv[1])
lines = [line.strip() for line in open(sys.argv[2], encoding="utf-8") if line.strip()]
tagger = Tagger()

SMALL = set("ャュョァィゥェォヮ")
def moras(kana: str) -> int:
    return sum(1 for c in kana if c not in SMALL and unicodedata.category(c)[0] in "LM" or c == "ー")

CONTENT = {"名詞", "代名詞", "動詞", "形容詞", "形状詞", "副詞", "連体詞", "接続詞", "感動詞"}

def analyse(text):
    """-> list of morphemes: dict(surface, start, end, pos, pos2, mora)"""
    out, pos = [], 0
    for w in tagger(text):
        s = w.surface
        i = text.index(s, pos)
        kana = getattr(w.feature, "pron", None) or getattr(w.feature, "kana", None) or s
        p1, p2 = w.feature.pos1, w.feature.pos2
        m = 0 if p1 in ("補助記号", "記号", "空白") else max(1, moras(kana))
        out.append(dict(surface=s, start=i, end=i + len(s), pos=p1, pos2=p2, mora=m))
        pos = i + len(s)
    return out

def bunsetsu_starts(morphs):
    """char offsets where a new bunsetsu starts (rule-based on UniDic POS)."""
    starts, prev = {0}, None
    for mph in morphs:
        new = False
        if prev is not None and mph["pos"] in CONTENT:
            new = True
            if prev["pos"] == "接頭辞":
                new = False
            if mph["pos"] == "名詞" and prev["pos"] == "名詞":
                new = False                                   # compound noun
            if mph["pos"] in ("動詞", "形容詞") and mph["pos2"] == "非自立可能" and prev["pos"] in ("助詞", "動詞", "形容詞", "助動詞"):
                new = False                                   # ～ている / ～てみる / ～やすい
        if prev is not None and mph["pos"] == "接頭辞":
            new = True
        if new:
            starts.add(mph["start"])
        prev = mph
    return starts

def char_times(text, morphs, rate, rng):
    """synthetic onset time of every char + total duration."""
    t, on = 0.0, [0.0] * (len(text) + 1)
    for mph in morphs:
        n = mph["end"] - mph["start"]
        if mph["mora"] == 0:
            dur = rng.uniform(0.15, 0.35) if mph["surface"] in "、," else rng.uniform(0.35, 0.6) if mph["surface"] in "。？！?!" else 0.0
        else:
            dur = sum(rng.uniform(0.85, 1.15) / rate for _ in range(mph["mora"]))
        for j in range(n):
            on[mph["start"] + j] = t + dur * j / n
        t += dur
    on[len(text)] = t
    return on, t

spec = Spec(pad=1, epad=2, ss=3, se=4, pause=tuple(range(10, 23)))
def q(xs, p): xs = sorted(xs); return xs[min(len(xs) - 1, max(0, -(-len(xs) * p // 100) - 1))]   # nearest rank

print("rate | grp/s elapsed | tok/grp | tok late 0/1/2 (%) | advance med/p90/p99/max | bunsetsu starts dropped | morph splits | G>13: event/chain | rejected | pause mode")
for rate in (6.5, 7.5, 8.5, 9.5):
    rng = random.Random(0)
    late, adv, ngrp, ntok, dur, t1_all, t1_used, t2_used, ev, ch, rej, pm = [], [], 0, 0, 0.0, 0, 0, 0, 0, 0, 0, {}
    for text in lines:
        morphs = analyse(text); enc = tk.encode(text); spans = list(enc.offsets)
        on, total = char_times(text, morphs, rate, rng)
        punct = {m["start"] for m in morphs if m["mora"] == 0}; pend = {m["end"] for m in morphs if m["mora"] == 0}
        bun = bunsetsu_starts(morphs) - punct; mor = {m["start"] for m in morphs} - punct
        n = len(spans); real = [round(on[s] / FRAME) + 10 for s, _ in spans]
        cand = {i: (1 if spans[i][0] in bun else 2) for i in range(1, n) if spans[i][0] in bun or spans[i][0] in mor}
        sil = [spans[i][0] in pend for i in range(n)]
        starts, firsts, cost = plan_groups(real, cand, sil)
        if starts is None: rej += 1; continue
        turn, why = build_agent_turn(list(range(100, 100 + n)), real, cand, sil, spec)
        lab, fed = to_arrays(turn, turn[-1][0] + 2, spec); assert not replay(lab, fed, spec)
        mono = real[:]
        for i in range(1, n): mono[i] = max(mono[i], mono[i - 1])
        for gi, a in enumerate(starts):
            b = starts[gi + 1] if gi + 1 < len(starts) else n
            for j in range(b - a):
                late.append(max(0, firsts[gi] + j - mono[a + j])); adv.append(max(0, mono[a + j] - firsts[gi] - j))
            if b < n:
                G = firsts[gi + 1] - (firsts[gi] + b - a)
                if G > PMAX + 1: ev += sil[b]; ch += (not sil[b])
                pm[min(G - 1, 13)] = pm.get(min(G - 1, 13), 0) + 1
        ngrp += len(starts); ntok += n; dur += total
        t1 = [i for i in cand if cand[i] == 1]; t1_all += len(t1); t1_used += sum(1 for i in t1 if i in starts)
        t2_used += sum(1 for i in starts if cand.get(i) == 2)
    tot = len(late); top = sorted(pm, key=pm.get, reverse=True)[:5]
    gaps = sum(pm.values())
    print(f"{rate} | {ngrp / dur:.2f} | {ntok / ngrp:.2f} | {100 * late.count(0) / tot:.1f}/{100 * late.count(1) / tot:.1f}/{100 * late.count(2) / tot:.1f}"
          f" | {q(adv, 50)}/{q(adv, 90)}/{q(adv, 99)}/{max(adv)} | {100 * (1 - t1_used / t1_all):.1f}% ({t1_all - t1_used}/{t1_all})"
          f" | {t2_used} | {ev}/{ch} of {gaps} | {rej}/{len(lines)} | m={min(top)}..{max(top)}")
