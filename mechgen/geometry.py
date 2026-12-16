"""Planar geometry in millimetres and degrees. All coordinates are synthetic."""

from dataclasses import dataclass
from math import cos, hypot, isfinite, radians, sin, sqrt

Point = tuple[float, float]
Lengths = tuple[int, ...]


@dataclass(frozen=True)
class Task:
    """Drive AB. Constrain the net rotation of the output rocker and the swept gap."""

    target: float = 37.5
    tolerance: float = 0.5
    obstacle: Point = (82.0, 68.0)
    radius: float = 3.0
    margin: float = 2.0
    start: float = 30.0
    stop: float = 150.0
    ground: float = 100.0
    anchor: Point = (80.0, -40.0)

    def __post_init__(self):
        for name in ("obstacle", "anchor"):
            point = tuple(getattr(self, name))
            if len(point) != 2 or not all(map(isfinite, point)):
                raise ValueError(f"{name} requires two finite coordinates")
            object.__setattr__(self, name, point)
        if not all(
            map(
                isfinite,
                (
                    self.target,
                    self.tolerance,
                    self.radius,
                    self.margin,
                    self.start,
                    self.stop,
                    self.ground,
                ),
            )
        ):
            raise ValueError("Task fields must be finite")
        if min(self.ground, self.tolerance, self.radius, self.margin) <= 0:
            raise ValueError("Ground length, tolerance, radius and margin must be positive")
        if not 0 < self.stop - self.start <= 360:
            raise ValueError("Use an increasing drive interval spanning at most 360 degrees")


@dataclass(frozen=True)
class Topology:
    """E is a revolute joint fixed on one of the existing links, not an extra link."""

    name: str
    host: str | None = None
    fraction: float = 0.6
    branch: int = 1
    second_branch: int = 1

    def __post_init__(self):
        if self.host not in (None, "AB", "BC") or not 0 < self.fraction < 1:
            raise ValueError("Select host AB, BC or None and an interior attachment fraction")
        if self.branch not in (-1, 1) or self.second_branch not in (-1, 1):
            raise ValueError("Assembly sign must be +1 or -1")

    @property
    def links(self):
        return ("AB", "BC", "CD") + (("EF", "FG") if self.host else ())

    @property
    def joints(self):
        """Pairs of bodies sharing a pin. Body 0 is the frame."""
        base = ((0, 1), (1, 2), (2, 3), (3, 0))
        if not self.host:
            return base
        return base + ((self.links.index(self.host) + 1, 4), (4, 5), (5, 0))

    @property
    def initial(self) -> Lengths:
        return (30, 90, 70) + ((70, 50) if self.host else ())


FOUR = Topology("four")
SIX_INPUT = Topology("six-input", "AB")
SIX_COUPLER = Topology("six-coupler", "BC")
FAMILIES = {g.name: g for g in (FOUR, SIX_INPUT, SIX_COUPLER)}


class ClosureError(ValueError):
    """The two closing circles cannot meet on a regular assembly branch."""


def intersection(p: Point, q: Point, a: float, b: float, sign: int) -> Point:
    dx, dy = q[0] - p[0], q[1] - p[1]
    d = hypot(dx, dy)
    eps = max(a, b, d) * 1e-10
    if not abs(a - b) + eps < d < a + b - eps:
        raise ClosureError("Disjoint, contained or near-tangent closing circles")
    u = (a * a - b * b + d * d) / (2 * d)
    v = sign * sqrt(max(0.0, (a - u) * (a + u)))
    return p[0] + (u * dx - v * dy) / d, p[1] + (u * dy + v * dx) / d


def pose(task: Task, graph: Topology, lengths: Lengths, angle: float) -> dict[str, Point]:
    """Exact two-circle closure at one sample, on the requested branch."""
    if len(lengths) != len(graph.links) or any(not isfinite(v) or v <= 0 for v in lengths):
        raise ValueError(f"Expected positive lengths for {graph.links}")
    if not isfinite(angle):
        raise ValueError("Angle must be finite")
    t = radians(angle)
    p = {
        "A": (0.0, 0.0),
        "B": (lengths[0] * cos(t), lengths[0] * sin(t)),
        "D": (task.ground, 0.0),
    }
    p["C"] = intersection(p["B"], p["D"], lengths[1], lengths[2], graph.branch)
    if graph.host:
        i, j = graph.host
        x, y = p[i]
        p["E"] = x + graph.fraction * (p[j][0] - x), y + graph.fraction * (p[j][1] - y)
        p["G"] = task.anchor
        p["F"] = intersection(p["E"], p["G"], lengths[3], lengths[4], graph.second_branch)
    return p


def clearance(task: Task, p: Point, q: Point) -> float:
    """Distance from a segment to the disk boundary. Negative means penetration."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    u, v = task.obstacle[0] - p[0], task.obstacle[1] - p[1]
    s = min(1.0, max(0.0, (u * dx + v * dy) / (dx * dx + dy * dy)))
    return hypot(u - s * dx, v - s * dy) - task.radius
