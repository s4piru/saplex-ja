"""The measures of the mouth with its head (docs/spec/06-evaluation.md, "The head"): what a plan of
`saplex.eval.plan` adds for the paper engine that is held as it is served, at real-time pace, with its head.

`Paced` is that engine for a plan. `turns` adds what the head did to the rows of a conversation, `score` sums
the rows of a run: how often the mouth delegates, what it copies wrongly from the script, how long the user
waits, and what a step of the mouth takes while the head works beside it.
"""

import time

from saplex.eval import scoring, sets
from saplex.serve.engines import script

COPIED = ("number", "time", "name")  # the types of facts that the mouth is to copy from the script as they are


class Paced:
    """The open paper engine with a head (`saplex.serve.engines.paper_ja.PaperJaEngine`) for a plan: a frame is
    stepped when it is due, a frame time after the one before, and the time until then is the head's
    (`PaperJaEngine.rest`), as the relay gives it. `tune` takes what the engine's takes and `head`: False holds
    the conversations that follow without the head, on the pack of the profile. Everything else is the engine's.
    """

    def __init__(self, engine, clock=time.perf_counter, sleep=time.sleep):
        self.engine, self.head, self._clock, self._sleep = engine, True, clock, sleep

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def tune(self, head=True, **how) -> None:
        self.head = head
        self.engine.tune(**how)

    def start(self, seed) -> None:
        self.engine.start(seed, head=self.head)
        self._due, self._done = None, []

    def step(self, pcm):
        now = self._clock()
        self._due = now if self._due is None else self._due + scoring.SECONDS
        self.engine.rest(self._due - now)
        self._sleep(max(0.0, self._due - self._clock()))
        out = self.engine.step(pcm)
        self._done.append(round(1000 * (self._clock() - self._due), 1))
        return out

    def noted(self) -> dict:
        """What `saplex.eval.chain.converse` adds to its trace: `done_ms`, for every frame the milliseconds from
        the moment it was due to the end of its step (a slice of the head that ran over is in them), and
        `scripts`, every script that the mouth was fed: the `frame` that its first position stands before, its
        `text`, and whether it was `confirmed`."""
        scripts = []
        for frame, token in self.engine.fed:
            if token == script.SCRIPT:
                scripts.append({"frame": frame, "ids": [], "confirmed": False})
            elif token == script.CONFIRMED:
                scripts[-1]["confirmed"] = True
            else:
                scripts[-1]["ids"].append(token)
        for one in scripts:
            one["text"] = b"".join(self.engine.tokens[token] for token in one.pop("ids")).decode(errors="replace")
        return {"done_ms": self._done, "scripts": scripts}


def turns(trace, rows, checks=()) -> list[dict]:
    """The rows `rows` of a conversation (`saplex.eval.outcomes.turns` of the trace `trace` of a `Paced` engine
    with its frame log) with what the head did in each turn, from the start of its question to the next one:
    `delegated`, whether the mouth sampled the token that delegates; `script`, the text of the last script that
    it was fed (one before it was cut by the user, who went on), "" for none; `script_s`, the seconds from the end
    of the question to the first position of that script. The turn of each of `checks`, if it was delegated and
    fed a script, has `script_right`, whether the script has an accepted spelling, and if it has, `copied`: whether
    what the mouth wrote has one too."""
    starts = [start for start, _ in trace["turns"]]
    for row in rows[: len(starts)]:
        turn = row["turn"]
        first, until = starts[turn], starts[turn + 1] if turn + 1 < len(starts) else len(trace["loud"])
        asked = any(frame[1] == script.DELEGATE for frame in trace["frames"][first:until])
        fed = [one for one in trace["scripts"] if first <= one["frame"] < until]
        row |= {"delegated": asked, "script": fed[-1]["text"] if fed else ""}
        row["script_s"] = scoring.SECONDS * (fed[-1]["frame"] - trace["turns"][turn][1] - 1) if fed else None
    for check in checks:
        row = rows[check["turn"]]
        if row.get("delegated") and row["script"]:
            row["script_right"] = sets.right(row["script"], check["answer"])
            row |= {"copied": row["right"]} if row["script_right"] else {}
    return rows


def score(rows, traces) -> dict:
    """The head over the rows of `turns` and their traces: `turns` and how many of them were `delegated` (`rate`);
    `copy`, by the type of a fact `[scripts with the fact that the mouth did not copy, scripts with the fact]`;
    `delay_s`, the median delay of the answers of all turns and of the delegated ones (None without any); and
    `done_ms`, of all steps p50, p90, p99 and the largest of the milliseconds from the moment a frame was due to
    the end of its step, with `over_80`, the steps that ended behind the next frame."""
    asked = [row for row in rows if row.get("delegated")]
    found = {"turns": len(rows), "delegated": len(asked), "rate": len(asked) / len(rows) if rows else None}
    copies = [row for row in rows if "copied" in row]
    found["copy"] = {
        kind: [
            sum(not row["copied"] for row in copies if row["type"] == kind),
            sum(row["type"] == kind for row in copies),
        ]
        for kind in COPIED
    }
    found["delay_s"] = {}
    for name, part in (("all", rows), ("delegated", asked)):
        delays = [row["delay_s"] for row in part if row["delay_s"] is not None]
        found["delay_s"][name] = scoring.quantile(delays, 0.5) if delays else None
    done = [ms for trace in traces for ms in trace["done_ms"]]
    found["done_ms"] = {f"p{round(100 * q)}": scoring.quantile(done, q) for q in (0.5, 0.9, 0.99)} if done else {}
    return found | {"steps": len(done), "over_80": sum(ms >= 80 for ms in done), "max_ms": max(done, default=None)}
