"""Use one acceptance test for every search strategy."""

from dataclasses import dataclass
from math import atan2, degrees, dist

from .geometry import ClosureError, Lengths, Task, Topology, clearance, pose


@dataclass(frozen=True)
class Event:
    link: str
    previous_deg: float | None
    detected_deg: float


@dataclass(frozen=True)
class Report:
    status: str
    samples: int
    travel_deg: float | None
    gap_mm: float | None
    min_at_deg: float | None
    max_residual_mm: float
    first_margin: Event | None
    first_contact: Event | None
    closure_failed_deg: float | None = None

    @property
    def passed(self):
        return self.status == "pass"

    def loss(self, task: Task):
        if self.travel_deg is None:
            return float("inf")
        miss = abs(self.travel_deg - task.target)
        return (
            max(0, miss - task.tolerance) / task.tolerance
            + max(0, task.margin - self.gap_mm) / task.margin
        )


def evaluate(task: Task, graph: Topology, lengths: Lengths, intervals: int = 1200) -> Report:
    """Inspect both endpoints and every intermediate sample. Never reset the branch."""
    if not isinstance(intervals, int) or intervals < 1:
        raise ValueError("intervals must be a positive integer")
    gap, at, prev, prior = None, None, None, None
    margin = contact = None
    residual = travel = 0.0
    links = graph.links
    for k in range(intervals + 1):
        t = task.start + (task.stop - task.start) * k / intervals
        try:
            points = pose(task, graph, lengths, t)
        except ClosureError:
            return Report("closure_failure", k + 1, None, gap, at, residual, margin, contact, t)
        a, b = (points[s] for s in links[-1])
        angle = degrees(atan2(a[1] - b[1], a[0] - b[0]))
        if prior is not None:
            travel += (angle - prior + 180) % 360 - 180
        prior = angle
        for link, length in zip(links, lengths):
            p, q = points[link[0]], points[link[1]]
            residual = max(residual, abs(dist(p, q) - length))
            g = clearance(task, p, q)
            if gap is None or g < gap:
                gap, at = g, t
            if g < task.margin and margin is None:
                margin = Event(link, prev, t)
            if g <= 0 and contact is None:
                contact = Event(link, prev, t)
        prev = t
    faults = []
    if gap < task.margin:
        faults.append("collision" if gap <= 0 else "insufficient_clearance")
    if abs(travel - task.target) > task.tolerance:
        faults.append("output_error")
    if residual > 1e-8:
        faults.append("numerical_error")
    return Report(
        "+".join(faults) or "pass", intervals + 1, travel, gap, at, residual, margin, contact
    )
