"""Proposers send lengths. The search loop owns validation, budgets and history."""

from collections.abc import Generator
from dataclasses import asdict, dataclass
from heapq import heappop, heappush
from itertools import product
from math import dist, isfinite
from time import perf_counter

from .geometry import Lengths, Task, Topology
from .verify import Report, evaluate


@dataclass(frozen=True)
class Proposal:
    lengths: Lengths
    source: str = "custom"
    parent: Lengths | None = None
    allocation: int | None = None
    score: float | None = None


@dataclass
class Trial:
    proposal: Proposal
    coarse: Report
    dense: Report | None
    late: bool = False
    repair_budget: int | None = None
    repair_score: float | None = None

    @property
    def report(self):
        return self.dense or self.coarse

    @property
    def passed(self):
        return not self.late and self.dense is not None and self.dense.passed


Proposer = Generator[Proposal, Trial, None]


@dataclass
class Run:
    task: Task
    topology: Topology
    trials: list[Trial]
    reason: str
    seconds: float
    limit: int

    @property
    def solutions(self):
        return [trial for trial in self.trials if trial.passed]

    def summary(self):
        return {
            "stop": self.reason,
            "coarse_calls": len(self.trials),
            "dense_calls": sum(t.dense is not None for t in self.trials),
            "poses": sum(
                t.coarse.samples + (t.dense.samples if t.dense else 0) for t in self.trials
            ),
            "solutions": len(self.solutions),
            "seconds": round(self.seconds, 6),
        }

    def to_dict(self):
        return {**asdict(self), "summary": self.summary()}


def neighbours(lengths: Lengths, origin: Lengths):
    for i, step in product(range(len(origin)), (-1, 1)):
        n = lengths[i] + step
        if abs(n - origin[i]) <= 5:
            yield lengths[:i] + (n,) + lengths[i + 1 :]


def grid(graph: Topology) -> Proposer:
    """Enumerate integer designs nearest to the reference lengths first."""
    origin = graph.initial
    points = product(*(range(v - 5, v + 6) for v in origin))
    for x in sorted(points, key=lambda x: (dist(x, origin), x)):
        yield Proposal(x, "grid")


def feedback(task: Task, graph: Topology) -> Proposer:
    """Expand neighbours of the evaluated point with smallest constraint violation."""
    origin = graph.initial
    seen = {origin}
    frontier = []
    batch = [origin]
    parent = None
    while batch or frontier:
        for x in batch:
            trial = yield Proposal(x, "feedback", parent)
            heappush(frontier, (trial.report.loss(task), dist(x, origin), x))
        _, _, parent = heappop(frontier)
        batch = [x for x in neighbours(parent, origin) if x not in seen]
        seen.update(batch)


def search(
    task: Task,
    graph: Topology,
    proposals: Proposer | None = None,
    *,
    limit: int = 1500,
    max_solutions: int | None = 1,
    seconds: float | None = None,
) -> Run:
    """Each distinct design consumes one initial check, plus a dense check when eligible.

    Wall time is cooperative. Never interrupt a pose or count late successes.
    A generator must yield unique positive length tuples and terminate when exhausted.
    """
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if max_solutions is not None and (not isinstance(max_solutions, int) or max_solutions < 1):
        raise ValueError("max_solutions must be positive or None")
    if seconds is not None and (seconds <= 0 or not isfinite(seconds)):
        raise ValueError("seconds must be finite and positive")
    stream = proposals if proposals is not None else feedback(task, graph)
    seen = set()
    trials = []
    last = None
    found = 0
    start = perf_counter()
    deadline = start + seconds if seconds is not None else float("inf")
    reason = "call_limit"
    for _ in range(limit):
        if perf_counter() >= deadline:
            reason = "time_limit"
            break
        try:
            item = stream.send(last)
        except StopIteration:
            reason = "exhausted"
            break
        if item.lengths in seen:
            raise ValueError("Repeated proposal. Deduplicate candidates in the proposer.")
        if item.parent is not None and item.parent not in seen:
            raise ValueError("A parent must have been evaluated before its child")
        if perf_counter() >= deadline:
            reason = "time_limit"
            break
        seen.add(item.lengths)
        coarse = evaluate(task, graph, item.lengths, 60)
        dense = (
            evaluate(task, graph, item.lengths, 1200)
            if coarse.passed and perf_counter() < deadline
            else None
        )
        late = perf_counter() >= deadline
        last = Trial(item, coarse, dense, late)
        trials.append(last)
        if late:
            reason = "time_limit"
            break
        if last.passed:
            found += 1
            if found == max_solutions:
                reason = "solution_limit"
                break
    return Run(task, graph, trials, reason, perf_counter() - start, limit)
