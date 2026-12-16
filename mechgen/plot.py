"""Static diagrams for local runs and documentation. No plotting dependencies."""

import itertools
from html import escape
from pathlib import Path

from .geometry import ClosureError, pose
from .verify import evaluate


def diagram(run, filename, *, zh=False):
    """Show two layouts at one drive angle, scaled identically."""
    task, g = run.task, run.topology
    before = evaluate(task, g, g.initial)
    after = run.solutions[0] if run.solutions else None
    angle = before.min_at_deg if before.min_at_deg is not None else task.start
    cards = [(g.initial, before)]
    if after:
        cards.append((after.proposal.lengths, after.dense))

    def tr(en, cn):
        return cn if zh else en

    bg = "#f6f9fb"
    ink = "#112b42"
    muted = "#446079"
    red = "#bc4a27"
    green = "#007866"
    blue = "#1d66a1"
    art = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 604" width="1280" height="604">',
        '<rect width="1280" height="604" rx="24" fill="' + bg + '"/>',
        '<g font-family="Segoe UI, Noto Sans CJK SC, Microsoft YaHei, sans-serif">',
    ]
    add = art.append

    def label(x, y, s, n=21, color=ink, weight=400, anchor="start"):
        add(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{n}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def line(p, q, col, w):
        add(
            f'<line x1="{p[0]:.2f}" y1="{p[1]:.2f}" x2="{q[0]:.2f}" y2="{q[1]:.2f}" stroke="{col}" stroke-linecap="round" stroke-width="{w}"/>'
        )

    def circle(p, r, fill, stroke, w=2):
        add(
            f'<circle cx="{p[0]:.2f}" cy="{p[1]:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{w}"/>'
        )

    title = (
        tr("Same input angle, different clearances", "同一输入角下的避障结果")
        if after
        else tr("Initial layout", "初始布局")
    )
    label(52, 58, title, 35, ink, 650)
    label(
        1225,
        57,
        f"{g.name}    /    {tr('input', '输入角')} {angle:.1f}°",
        23,
        muted,
        400,
        "end",
    )
    line((52, 86), (1226, 86), "#ccdbe4", 1.5)

    groups = []
    cloud = []
    ox, oy = task.obstacle
    R = task.radius + task.margin
    cloud.extend([(ox - R, oy - R), (ox + R, oy + R)])
    for lengths, rep in cards:
        path = []
        for i in range(81):
            try:
                pt = pose(task, g, lengths, task.start + (task.stop - task.start) * i / 80)
            except ClosureError:
                path = []
                break
            path.append(pt["F" if g.host else "C"])
        try:
            pts = pose(task, g, lengths, angle)
        except ClosureError:
            pts = {}
        groups.append((pts, path))
        cloud.extend(pts.values())
        cloud.extend(path)
    xs, ys = zip(*cloud)
    scale = min(480 / max(1, max(xs) - min(xs)), 255 / max(1, max(ys) - min(ys)))
    for i, ((lengths, rep), (pts, path)) in enumerate(zip(cards, groups)):
        cx = 640 if len(cards) == 1 else 336 + i * 608
        x = cx - 256
        if i:
            line((640, 123), (640, 550), "#ccdbe4", 1.5)
        color = green if rep.passed else red
        label(
            x,
            139,
            tr("Passing layout", "调整后") if i else tr("Initial layout", "初始方案"),
            26,
            ink,
            600,
        )
        label(cx + 255, 139, "  ·  ".join(map(str, lengths)) + " mm", 21, muted, 400, "end")

        def project(p, cx=cx):
            return (
                cx + (p[0] - (max(xs) + min(xs)) / 2) * scale,
                310 - (p[1] - (max(ys) + min(ys)) / 2) * scale,
            )

        if pts:
            for p, q in itertools.pairwise(path):
                line(project(p), project(q), "#a5bdcf", 3)
            points = {name: project(p) for name, p in pts.items()}
            center = project(task.obstacle)
            circle(center, R * scale, "#ffe8d6", "#e89d71", 1.5)
            for link in g.links:
                p, q = (points[name] for name in link)
                col = blue if link in ("AB", "CD") else ink if link == "BC" else "#238579"
                line(p, q, col, 7)
            for name, pt in points.items():
                fixed = name in "ADG"
                if fixed:
                    line((pt[0] - 13, pt[1] + 12), (pt[0] + 13, pt[1] + 12), muted, 3)
                circle(pt, 7, "white", ink, 3)
                label(pt[0] + 12, pt[1] + (23 if fixed else -12), name, 18, muted, 600)
            circle(center, task.radius * scale, "#e16a3a", "#ab3817", 1.5)
        else:
            label(x, 320, tr("Cannot close on this branch", "该支路无法闭合"), 24, red)
        line((x, 470), (cx + 256, 470), "#d7e2eb", 1.5)
        if rep.travel_deg is not None:
            label(x, 514, f"{tr('Net travel', '净转角')}  {rep.travel_deg:.2f}°", 23, ink, 600)
            label(
                cx + 256,
                514,
                f"{tr('Min gap', '最小净距')}  {rep.gap_mm:.2f} mm",
                23,
                color,
                600,
                "end",
            )
        else:
            label(x, 514, tr("Closure failed", "闭环失败"), 23, color, 600)
    note = tr(
        "Disk + required clearance shown in orange. Metrics cover the sampled sweep.",
        "橙色圆盘为障碍，浅色环为要求的净距。下方数值按整个采样行程计算。",
    )
    label(640, 573, note, 20, muted, 400, "middle")
    add("</g></svg>")
    Path(filename).write_text("\n".join(art) + "\n", encoding="utf-8")
