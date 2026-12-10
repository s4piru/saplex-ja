"""The outcome of every item of a run (docs/spec/06-evaluation.md, "Plans"): rows with the id of their item beside
the scores, so that two runs over the same items can be paired (`saplex.eval.paired`). A row is the score of its
one trace, by the same rules as the score of all of them."""

from saplex.eval import chain, overlap, paired, scoring, sets

ENDED = 8  # the column of the frame log in which the ear heard a turn end (`saplex.serve.engines.paper_ja.FRAME`)


def turns(trace, asked, checks=()) -> list[dict]:
    """A row for each of the `asked` questions of a conversation (`chain.converse`): `answered`, the `delay_s` of
    the answer, `early` (the turn was taken inside the question), `text`, what the agent wrote from the question
    on, and `nudge`: whether the ear heard the turn end while the agent was silent, between the question and the
    next one, which is where a nudge can act (None without a frame log). A question that the limit cut off is not
    answered. The row of the turn of each of `checks` has its `type` and `distance`, and `right`: whether the
    text has one of the accepted spellings (`sets.right`)."""
    scored, log, rows = chain.e11([trace])["turns"], trace.get("frames"), []
    for turn in range(asked):
        row = {"id": trace["id"], "turn": turn, "answered": False, "delay_s": None, "early": False, "text": ""}
        row["nudge"] = None
        if turn < len(scored):
            until = trace["turns"][turn + 1][0] if turn + 1 < len(scored) else len(trace["loud"])
            delay = scored[turn]["delay_s"]
            row |= {"answered": bool(scored[turn]["answered"]), "delay_s": delay and delay["p50"]}
            row |= {"early": bool(scored[turn]["early"]), "text": trace["said"][turn + 1]}
            if log:
                row["nudge"] = any(frame[ENDED] for frame in log[trace["turns"][turn][1] + 1 : until])
        rows.append(row)
    for check in checks:
        right = sets.right(rows[check["turn"]]["text"], check["answer"])
        rows[check["turn"]] |= {"right": right, "type": check["type"], "distance": check["distance"]}
    return rows


def facts(rows) -> dict:
    """The fact test over the rows of `turns`: the checks that are `right` of all, and by type and by distance
    `[right, checks]`."""
    scored = [row for row in rows if "right" in row]
    found = {"items": len(scored), "right": sum(row["right"] for row in scored)}
    found |= {"rate": found["right"] / len(scored) if scored else None}
    for key in ("type", "distance"):
        found[key] = {
            value: [sum(row["right"] for row in scored if row[key] == value), sum(row[key] == value for row in scored)]
            for value in sorted({row[key] for row in scored})
        }
    return found


def native(rows, items, replies) -> dict:
    """Native mode on the checked turns of `rows`, the rows of `turns` for the `items` of a set of facts:
    `replies` are its replies by the id of the item (the rows of a set of `saplex.eval.native.run`), scored here
    by the check of the item as it is now. Each such row gets `native`. Returns `facts` of native mode on these
    turns, and the test of `paired.mcnemar` of the rows' own `right` (the second) against it."""
    checks = {item["id"]: item["checks"][0] for item in items}  # native mode answers the first check of an item
    scored = [row for row in rows if row["id"] in replies and row["turn"] == checks[row["id"]]["turn"]]
    for row in scored:
        row["native"] = sets.right(replies[row["id"]], checks[row["id"]]["answer"])
    theirs = [row["native"] for row in scored]
    return facts([row | {"right": row["native"]} for row in scored]) | paired.mcnemar(
        theirs, [row["right"] for row in scored]
    )


def single(trace) -> dict:
    """The row of an item with one turn. As it is (E3): `answered` behind the speech, `delay_s`, `early`. With a
    thinking pause (E1): `taken`, the turn was taken in the pause, and `never`. Both have the `text`."""
    row = {"id": trace["id"], "text": trace["text"]}
    if trace["pause"]:
        found = scoring.e1([trace])
        return row | {"taken": bool(found["takeovers"]), "never": bool(found["never"])}
    found = scoring.e3([trace])
    row |= {"answered": bool(found["takeovers"]), "delay_s": found["delay_s"] and found["delay_s"]["p50"]}
    return row | {"early": bool(found["early"])}


def barged(plain, trace) -> dict:
    """The row of an item of E4: `plain` is its trace without the clip and `trace` the one with it, or None where
    the answer could not be interrupted. `answered` says whether there was an answer at all, `interruptible`
    whether the clip began in it; then `stopped`, `stop_s` and `responded` as in `overlap.e4`."""
    found = overlap.e4([trace] if trace else [], 1)
    row = {
        "id": plain["id"],
        "answered": overlap.answer(plain) is not None,
        "interruptible": bool(found["interrupted"]),
    }
    row |= {"stopped": bool(found["stopped"]), "stop_s": found["stop_s"] and found["stop_s"]["p50"]}
    return row | {"responded": bool(found["responded"]), "text": trace["text"] if trace else plain["text"]}


def backed(plain, trace) -> dict:
    """The row of an item of E5, as `barged`: `continued` behind the user's backchannel as in `overlap.e5`."""
    found = overlap.e5([trace] if trace else [], 1)
    return {"id": plain["id"], "interruptible": bool(found["interrupted"]), "continued": bool(found["continued"])}


def monologue(trace) -> dict:
    """The row of an item of E2: the `seconds` of the monologue, the agent's `backchannels` in it, how many of
    them are `placed` behind the end of a clause, and whether it took the turn inside (`takeover`)."""
    found = overlap.e2([trace])
    many = found["backchannels"]
    row = {"id": trace["id"], "seconds": scoring.SECONDS * (trace["end"] - trace["start"] + 1), "backchannels": many}
    return row | {"placed": round(found["near"] * many) if many else 0, "takeover": bool(found["takeovers"])}
