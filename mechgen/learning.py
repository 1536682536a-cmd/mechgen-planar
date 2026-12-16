"""Optional CPU learning example. Only synthetic configurations are used."""

import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import FAMILIES, Task
from .search import Proposal, neighbours
from .verify import evaluate


def task_features(task):
    x, y = task.obstacle
    return [(task.target - 37.5) / 8, (x - 82) / 10, (y - 70) / 10]


def design_features(graph, x):
    return [(v - u) / 5 for v, u in zip(x, graph.initial)] + [0.0] * (5 - len(x))


def failure_features(task, graph, x, report):
    # Use only information available after the first scan.
    event = report.first_contact or report.first_margin
    travel = report.travel_deg
    miss = 0 if travel is None else (travel - task.target) / 10
    gap = 0 if report.gap_mm is None else (task.margin - report.gap_mm) / 5
    t = event.detected_deg if event else task.stop
    link = event.link if event else ""
    return (
        task_features(task)
        + design_features(graph, x)
        + [miss, gap, (t - task.start) / (task.stop - task.start), float(travel is None)]
        + [float(link == s) for s in ("AB", "BC", "CD", "EF", "FG")]
    )


def validate_family(task, graph):
    if FAMILIES.get(graph.name) != graph:
        raise ValueError("Train a new encoder for custom topologies")
    reference = Task(target=task.target, obstacle=task.obstacle)
    if task != reference:
        raise ValueError("The example model varies only target angle and obstacle centre")


def graph_inputs(graph):
    n = len(graph.links) + 1
    adj = torch.eye(6)
    roles = torch.zeros(6, 4)
    for i, j in graph.joints:
        adj[i, j] = adj[j, i] = 1
    for i in range(n):
        roles[i] = torch.tensor([i == 0, i == 1, i == n - 1, (adj[i].sum() - 1) / 3])
    return roles, adj / adj.sum(1, keepdim=True)


def mlp(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, outputs)
    )


class Model(nn.Module):
    """Message passing over rigid bodies, conditional VAE and two supervised heads."""

    def __init__(self):
        super().__init__()
        self.graphs = tuple(FAMILIES.values())
        roles, adj = zip(*(graph_inputs(g) for g in self.graphs))
        self.register_buffer("roles", torch.stack(roles))
        self.register_buffer("adj", torch.stack(adj))
        self.register_buffer(
            "mask",
            torch.tensor([[float(i < len(g.links)) for i in range(5)] for g in self.graphs]),
        )
        self.embed = nn.Linear(4, 16, bias=False)
        self.message = nn.Linear(16, 16, bias=False)
        self.encoder = mlp(16 + 3 + 5, 8)
        self.decoder = mlp(16 + 3 + 4, 5)
        self.repair = mlp(16 + 17, 5)
        self.gate = mlp(16 + 17, 1)

    def graph_embedding(self, index):
        h = self.embed(self.roles)
        for _ in range(2):
            h = torch.tanh(h + self.message(self.adj @ h))
        return h.sum(1)[index]

    def loss(self, index, task, good, failure):
        emb = self.graph_embedding(index)
        cond = torch.cat((emb, task), 1)
        mask = self.mask[index]
        mu, logvar = self.encoder(torch.cat((cond, good), 1)).chunk(2, dim=1)
        logvar = logvar.clamp(-8, 6)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        estimate = self.decoder(torch.cat((cond, z), 1))
        delta = self.repair(torch.cat((emb, failure), 1))
        rebuilt = failure[:, 3:8] + delta

        def mse(pred):
            return (((pred - good).square() * mask).sum(1) / mask.sum(1)).mean()

        kl = 0.5 * (logvar.exp() + mu.square() - 1 - logvar).mean()
        return mse(estimate) + 0.01 * kl + mse(rebuilt)

    @torch.no_grad()
    def generate(self, task, graph, rng):
        idx = self.graphs.index(graph)
        cond = torch.cat(
            (
                self.graph_embedding(idx),
                torch.tensor(task_features(task)),
                torch.tensor([rng.gauss(0, 1) for _ in range(4)]),
            )
        )
        values = self.decoder(cond).tolist()
        return tuple(u + max(-5, min(5, round(5 * v))) for u, v in zip(graph.initial, values))

    @torch.no_grad()
    def advise(self, task, graph, x, report):
        features = torch.tensor(failure_features(task, graph, x, report))
        emb = self.graph_embedding(self.graphs.index(graph))
        row = torch.cat((emb, features))
        return self.repair(row).tolist(), self.gate(row).sigmoid().item()


def perturb(rng, origin, width):
    return tuple(v + rng.randint(-width, width) for v in origin)


def training_pair(rng, g):
    """Create a feasible layout, then corrupt it. Reject accidentally valid parents."""
    for _ in range(500):
        good = perturb(rng, g.initial, 5)
        obstacle = (rng.uniform(72, 92), rng.uniform(64, 80))
        proto = Task(obstacle=obstacle)
        trace = evaluate(proto, g, good, 60)
        if trace.travel_deg is None or not 28 <= trace.travel_deg <= 47 or trace.gap_mm < 2:
            continue
        task = Task(target=trace.travel_deg + rng.uniform(-0.35, 0.35), obstacle=obstacle)
        if not evaluate(task, g, good).passed:
            continue
        for _ in range(8):
            parent = tuple(
                min(b + 5, max(b - 5, v)) for v, b in zip(perturb(rng, good, 3), g.initial)
            )
            report = evaluate(task, g, parent, 60)
            if not report.passed:
                return task, good, parent, report
    raise RuntimeError("Could not sample a training pair")


def repairs(g, x, delta):
    """Rank at most five distinct moves. A rounded proposal may equal its parent."""
    tried = {x}
    for scale in (1.0, 0.5, 1.5, 0.25, 2.0):
        child = tuple(
            max(b - 5, min(b + 5, v + round(5 * scale * d)))
            for b, v, d in zip(g.initial, x, delta)
        )
        if child not in tried:
            tried.add(child)
            yield child
    for child in neighbours(x, g.initial):
        if len(tried) >= 6:
            break
        if child not in tried:
            tried.add(child)
            yield child


def gate_records(model, rng, count):
    """Measure whether at least one of five repair trials passes both checks."""
    rows = []
    for i in range(count):
        g = model.graphs[i % len(model.graphs)]
        for _ in range(200):
            task = Task(
                target=rng.uniform(30, 45), obstacle=(rng.uniform(72, 92), rng.uniform(64, 80))
            )
            x = model.generate(task, g, rng)
            report = evaluate(task, g, x, 60)
            if not report.passed:
                break
        else:
            raise RuntimeError("Unable to sample a failed layout")
        delta, _ = model.advise(task, g, x, report)
        success = any(
            evaluate(task, g, y, 60).passed and evaluate(task, g, y).passed
            for y in repairs(g, x, delta)
        )
        rows.append(
            (model.graphs.index(g), failure_features(task, g, x, report), float(success))
        )
    ids, features, labels = map(torch.tensor, zip(*rows))
    inputs = torch.cat((model.graph_embedding(ids).detach(), features), 1)
    return inputs, labels


def fit(path, *, samples=240, epochs=100, seed=7):
    """Use disjoint streams for supervised pairs, policy labels and score thresholds."""
    if samples < 48 or epochs < 1:
        raise ValueError("Use at least 48 samples and one epoch")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Model()
    pairs = []
    for i in range(samples):
        idx = i % len(model.graphs)
        g = model.graphs[idx]
        task, good, x, trace = training_pair(rng, g)
        pairs.append(
            (
                idx,
                task_features(task),
                design_features(g, good),
                failure_features(task, g, x, trace),
            )
        )
    batch = tuple(map(torch.tensor, zip(*pairs)))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    for _ in range(epochs):
        loss = model.loss(*batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    features, y = gate_records(model, random.Random(seed + 1), samples)
    if y.min() == y.max():
        raise RuntimeError("Only one gate class observed. Increase --samples or change --seed.")
    optimizer = torch.optim.Adam(model.gate.parameters(), lr=0.005)
    for _ in range(epochs):
        logits = model.gate(features).flatten()
        loss = F.binary_cross_entropy_with_logits(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    validation, labels = gate_records(model, random.Random(seed + 2), max(48, samples // 3))
    with torch.no_grad():
        scores = model.gate(validation).flatten().sigmoid()
        low, high = torch.quantile(scores, torch.tensor([0.35, 0.75])).tolist()
    info = {
        "samples": samples,
        "epochs": epochs,
        "seed": seed,
        "gate_positive": int(y.sum().item()),
        "validation_size": len(labels),
        "validation_positive": int(labels.sum().item()),
        "low": low,
        "high": high,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": 1, "model": model.state_dict(), "info": info}, destination)
    return info


def load(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format"] != 1:
        raise ValueError("Unknown checkpoint format")
    model = Model()
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint["info"]


def learned(task, graph, model, info, *, mode="adaptive", seed=23):
    """Share a generator seed. Deduplication depends on the designs already checked."""
    validate_family(task, graph)
    if mode not in ("generate", "always", "adaptive"):
        raise ValueError("Unknown allocation mode")
    rng = random.Random(seed)
    explore = random.Random(seed + 1)
    seen = set()
    misses = 0
    while misses < 100:
        x = model.generate(task, graph, rng)
        if x in seen:
            misses += 1
            continue
        seen.add(x)
        misses = 0
        trial = yield Proposal(x, "cvae")
        if trial.coarse.passed or mode == "generate":
            continue
        delta, score = model.advise(task, graph, x, trial.coarse)
        if mode == "always" or score >= info["high"]:
            steps = 5
        elif score >= info["low"]:
            steps = 2
        else:
            steps = 5 if explore.random() < 0.05 else 0
        trial.repair_budget = steps
        trial.repair_score = score
        for i, y in enumerate(repairs(graph, x, delta)):
            if i >= steps:
                break
            if y not in seen:
                seen.add(y)
                yield Proposal(y, "repair", x, steps, score)
