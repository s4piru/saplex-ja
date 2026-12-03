"""Group planner of the agent stream: which tokens form a group and on which frame each group starts.

`real[i]` is the wanted frame of token i. The caller has already subtracted the text lead; nothing here adds it."""

from saplex.stream.spec import PMAX


def plan_groups(
    real,
    cand,
    sil_before,
    *,
    lag_head=1,
    lag_tok=2,
    adv_soft=6,
    adv_hard=25,
    w_late=8.0,
    w_adv=1.0,
    w_drop=2.0,
    w_split=3.0,
    w_chain=4.0,
):
    """Choose group starts by dynamic programming. Always terminates.
    real: desired frame per token. cand: {token index: tier}, tier 1 = bunsetsu start, tier 2 = morpheme start.
    sil_before[i]: a real silence of 0.6 s or more precedes token i.
    Returns (starts, first_frames, cost) or (None, None, reason)."""
    n = len(real)
    if n == 0:
        return None, None, "empty"
    real = list(real)
    for i in range(1, n):  # a later token never wants an earlier frame
        real[i] = max(real[i], real[i - 1])
    pts = [0] + sorted(i for i in cand if 0 < i < n) + [n]
    best = {(0, real[0]): (0.0, None)}
    final, reason = None, "lag"
    for bi, p in enumerate(pts[:-1]):
        for (_, f), (c0, _) in [(k, v) for k, v in best.items() if k[0] == p]:
            skipped = 0.0
            for s in pts[bi + 1 :]:
                k = s - p
                late = [max(0, f + j - real[p + j]) for j in range(k)]
                adv = [max(0, real[p + j] - (f + j)) for j in range(k)]
                if max(late) > lag_tok or max(adv) > adv_hard:
                    reason = "token lag" if max(late) > lag_tok else "token too early"
                    break  # any longer group contains the same tokens
                c = c0 + skipped + w_late * sum(late) + w_adv * sum(max(0, a - adv_soft) for a in adv)
                if s == n:
                    if final is None or c < final[0]:
                        final = (c, (p, f))
                else:
                    d = f + k
                    f2 = max(real[s], d + 1)
                    if f2 - real[s] <= lag_head:
                        G = f2 - d
                        c2 = c + (w_split if cand.get(s, 1) == 2 else 0.0)
                        if G > PMAX + 1 and not sil_before[s]:
                            c2 += w_chain * ((G - 1) // (PMAX + 1))
                        if (s, f2) not in best or c2 < best[(s, f2)][0]:
                            best[(s, f2)] = (c2, (p, f))
                    skipped += w_drop if cand.get(s, 1) == 1 else 0.0
    if final is None:
        return None, None, reason
    cost, node = final
    starts, firsts = [], []
    while node is not None:
        starts.append(node[0])
        firsts.append(node[1])
        node = best[node][1]
    return starts[::-1], firsts[::-1], cost
