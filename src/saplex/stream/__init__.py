"""The agent stream format (docs/spec/02-stream-format.md)."""

from saplex.stream.barge_in import cut_for_barge_in
from saplex.stream.builder import build_agent_turn, gap_fill, pause_run, to_arrays
from saplex.stream.grammar import Feed, replay
from saplex.stream.planner import plan_groups, planner_stats
from saplex.stream.spec import IGNORE, PMAX, Spec

__all__ = [
    "IGNORE",
    "PMAX",
    "Feed",
    "Spec",
    "build_agent_turn",
    "cut_for_barge_in",
    "gap_fill",
    "pause_run",
    "plan_groups",
    "planner_stats",
    "replay",
    "to_arrays",
]
