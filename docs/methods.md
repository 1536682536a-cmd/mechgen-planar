# How a design is checked and repaired

[Home](../README.md) · [中文指南](../README.zh-CN.md)

## What moves?

All examples use millimetres and degrees. A and D are fixed at (0, 0) and (100, 0). The input is the angle of AB from the positive horizontal axis. For each input angle the intersection of two circles determines C, with centres B and D and radii BC and CD. The sign of the oriented triangle BDC selects the assembly branch. The default uses the positive sign. Disjoint, nested and near-tangent circles fail closure.

| Graph | Moving lengths in order (mm) | Extra pin E | Output direction |
|---|---|---|---|
| four | 30, 90, 70 | — | D to C |
| six-input | 30, 90, 70, 70, 50 | 60% along AB | G to F |
| six-coupler | 30, 90, 70, 70, 50 | 60% along BC | G to F |

For the six-bars, G is fixed at (80, −40). Solve a second circle intersection for F using lengths EF and FG. The sign of EGF fixes the second branch. E is a point on a rigid body. The added pair creates two different graphs, depending on which body carries E. The graph is selected by the user. The search changes the lengths in that graph.

## What passes?

1. Reconstruct every pose on the selected branch. Stop on closure failure. Check the largest absolute link-length residual against 1e−8 mm.
2. Compute the signed cumulative change in the output angle by wrapping each successive change into [−180°, 180°). The default target is 37.5° ± 0.5°. This allows reversal within the motion. A very large angular jump between samples can alias.
3. At each pose, project the obstacle centre onto each moving segment and clamp the projection to its endpoints. Subtract the disk radius from the shortest distance. The default disk is centred at (82, 68) with radius 3. A gap below 2 mm violates the margin. A gap at or below zero is contact. The recorded events distinguish these two conditions.
4. Scan 61 equally spaced input angles including both endpoints. Only a pass advances to 1,201 samples over the same interval. The second grid contains the first. The tests include an obstacle that fits between two coarse samples.

These tests are discrete. Segment crossings between different links are ignored. There is no model of joints with finite radii, dynamics or loads. Use separate verification before engineering deployment.

## What does a search step cost?

The built-in methods operate on integer lengths within ±5 mm of the initial values. This gives 1,331 combinations for the four-bar and 161,051 for each six-bar. A custom proposer can supply its own positive lengths in the graph's link order.

The grid baseline sorts by Euclidean distance to the initial design. Feedback search first checks the initial design. It expands the checked candidate with the lowest violation score, changing one length by ±1 mm at a time. It breaks ties by distance to the initial design, then by the length tuple. Failed closure has infinite score. Otherwise it uses

```text
angle penalty = max(0, |travel − target| − tolerance) / tolerance
gap penalty   = max(0, margin − minimum gap) / margin
score         = angle penalty + gap penalty
```

One initial check consumes one unit of the call limit. A dense check is counted separately. The search timer includes generating and checking layouts. It excludes training, loading a model, output plots and file I/O. The time limit is checked between operations. In-flight work may overrun the deadline. Late trials remain in the log and cannot count as solutions. For short timing tests repeat runs and report the environment.

The [sweep](fourbar-sweep.csv) uses 5 horizontal and 8 vertical obstacle coordinates. Each row gives calls to the first solution or exhaustion. The sweep includes tasks inspected during development. It is a regression test, not an independent estimate of generalization.

## How does learning work?

The optional [CPU example](../mechgen/learning.py) learns lengths for the three predefined graphs. The following steps describe this implementation.

1. **Draw synthetic pairs.** Sample lengths inside the box and vary the disk centre. Set the target near the achieved travel of a feasible design. Keep only layouts that also pass the dense check. Perturb each length by up to 3 mm and retain a failed parent. This creates a supervised pair. The original feasible layout is one possible repair, and other repairs may be equally good.
2. **Encode the graph.** Each rigid body has a node. Pins give undirected edges. Node inputs indicate frame, input, output and normalized degree. Two rounds of neighbourhood averaging with self-loops and learned transforms produce a pooled 16-dimensional graph vector. This vector conditions generation and repair alongside task features.
3. **Fit two heads.** The conditional variational autoencoder encodes successful lengths into four latent coordinates. Its decoder reconstructs length offsets from a latent sample, graph vector, requested travel and obstacle centre. A second head predicts a correction to failed lengths using the graph and 17 values describing the task, parent and failure. The joint loss adds masked reconstruction and corrected-length errors to 0.01 times the mean latent KL divergence. Only active lengths contribute. Generated lengths are rounded and bounded before geometric closure.
4. **Measure repair outcomes.** On a fresh stream, generate failed parents and test up to five distinct repairs. Scale the predicted correction by 1, 0.5, 1.5, 0.25 and 2. If rounding or bounds create duplicates, fill spare slots with neighbouring lengths. A positive training label means at least one tested repair passes both checks. Train a separate binary classifier on these labels with the graph encoder frozen.
5. **Set decision thresholds.** Score a third synthetic stream. Use the 35th and 75th score percentiles as thresholds. Above the high threshold, allow five attempts. In the middle, allow two. Below the low threshold, allow five with probability 0.05 and otherwise skip. These are illustrative allocation rules. A sigmoid score is not a calibrated probability.

Training uses the given seed for pairs and seed offsets +1 and +2 for scoring data and thresholds. The graph families overlap by design. Test on genuinely new tasks before drawing conclusions about transfer. New assembly branches and geometry settings require their own encoding and training distribution.

During search a previously checked layout never consumes a second check. Some allocated slots may therefore go unused. After 100 consecutive duplicate draws the learned proposer stops. This is not a proof of grid exhaustion. Identical seeds share the underlying sample stream, but different policies can skip different duplicates. A learned policy can perform worse than a simple ordering rule.

## Reading the log

For each trial, `proposal.lengths` follows the order in the table above. The parent tuple identifies the previously checked design. `coarse` and `dense` hold the two reports. A null dense report means no dense check ran. A solution must have a passing dense report and `late` set to false. For a scored parent, `repair_score` and `repair_budget` record the decision when the proposer resumes. The last trial may have no decision if the search has stopped.

The demo also evaluates the reference design separately for the comparison figure. That descriptive check is outside the search counters. The figure shows the angle of minimum sampled gap of the reference, when available.
