# MechGen · Planar linkage design

[中文指南](README.zh-CN.md) · [How the algorithms work](docs/methods.md) · [Write a search strategy](examples/custom_search.py)

A four-bar linkage moves its output arm by the requested angle. Both ends of the motion are clear. Halfway through, the connecting rod hits an obstacle. **Which lengths could change to keep the motion and clear the obstacle?**

MechGen is a small Python research framework for questions like this. Try a four-bar or either of two six-bar layouts, inspect where the motion fails, then compare search strategies with the same geometry checks.

![Two four-bar layouts at the same input angle. The original rod crosses the disk. The second layout clears it.](docs/fourbar.svg)

## Run the first example

From the repository root, with Python 3.10 or newer, run

```sh
python -m mechgen demo
```

The basic example uses only the standard library. To use MechGen from another directory, install it with `python -m pip install .` in a virtual environment.

Open `runs/demo/layout.svg` to see the original and revised linkage at the same input angle. The orange disk is the obstacle. The pale ring adds 2 mm of required clearance. The light blue curve traces the tip of the output rocker.

| Quantity | Initial linkage | First passing linkage |
|---|---:|---:|
| Moving lengths AB, BC, CD (mm) | 30, 90, 70 | 27, 91, 65 |
| Net output rotation, target 37° to 38° | 37.52° | 37.06° |
| Minimum sampled gap | −2.66 mm | 2.34 mm |

In the original layout the first sampled contact occurs at **67.5° of input rotation**. The drawing shows 89.3°, where the original layout reaches its smallest sampled gap. The two numbers describe different events.

The default search checks 146 layouts before finding this one. Open `runs/demo/result.json` to inspect each proposal, its parent, the first clearance violation and the final check. Repeating a demo replaces the files in the same output directory. Use `--out` to keep runs separate.

## Change one thing

Move the obstacle, or move the pin that connects the extra pair of links on a six-bar mechanism.

```sh
python -m mechgen demo --obstacle 80 71 --out runs/moved
python -m mechgen demo --topology six-input --out runs/input
python -m mechgen demo --topology six-coupler --out runs/coupler
```

The input link AB is driven from 30° to 150°. The target is the change in angle of the output rocker between those endpoints. The four-bar uses CD as its output. On both six-bars the output is GF. Pin E sits on AB in `six-input` and on BC in `six-coupler`.

## Compare two searches

```sh
python -m mechgen compare --limit 300
```

`grid` tries the smallest changes in length first. `feedback` looks at the angle error and clearance shortfall of the designs it has already checked, then explores neighbours of the most promising one.

The demo stops at the first solution. The comparison keeps going and counts **distinct passing layouts**. Each method gets up to 300 initial checks. Extra checks cost time, so the table also reports dense checks, sampled poses and elapsed seconds. Add `--seconds 2` to apply a second limit.

On a [40-position obstacle sweep](docs/fourbar-sweep.csv), both methods found a solution at 24 positions. Feedback needed fewer initial checks at 18 of them, more at 5 and the same number at 1. At the remaining 16 positions both methods exhausted the grid. Run `python examples/sweep.py` after installation to repeat the sweep.

## Train the optional models

From the repository root, in a virtual environment, run

```sh
python -m pip install ".[learn]"
python -m mechgen train --out runs/model.pt
python -m mechgen demo --model runs/model.pt --method adaptive --out runs/learned
python -m mechgen compare --model runs/model.pt --limit 300
```

Training runs on CPU and generates its own examples. A graph-conditioned variational autoencoder proposes link lengths. A repair network predicts a change after a failed check. A separate model scores whether that repair is worth trying. The comparison adds three policies so you can isolate each decision.

| Method | What happens after a generated layout fails the initial check? |
|---|---|
| `generate` | Draw another layout. |
| `always` | Try up to five repairs. |
| `adaptive` | Allocate zero, two or five attempts using the score and an exploration rule. |

The models are teaching and research baselines. They train on all three built-in graphs. See [training data, scoring and limitations](docs/methods.md) before interpreting results.

## Use the Python API

```python
from mechgen import SIX_INPUT, Task, search

task = Task(target=37.5, obstacle=(82, 68))
run = search(task, SIX_INPUT, limit=500)
print(run.summary())
for solution in run.solutions:
    print(solution.proposal.lengths, solution.dense.gap_mm)
```

To try your own method, start with [the short random-search example](examples/custom_search.py). To run the tests, use `python -m unittest discover -s tests -v`. The training test runs when PyTorch is installed.

## Scope

This release covers three planar linkage graphs, fixed assembly branches, line segments and one circular obstacle. A passing result meets the sampled clearance and net rotation criteria. It does not certify continuous clearance, self-collision, loads, or manufacturability. All examples are synthetic.

[MIT license](LICENSE) · [Contributing](CONTRIBUTING.md)
