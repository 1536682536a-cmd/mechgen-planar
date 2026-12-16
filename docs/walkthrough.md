# Reading a search run

[Framework overview](../README.md) · [中文算例](walkthrough.zh-CN.md)

This synthetic example uses `feedback`, a neighbourhood search guided by constraint violations. No trained model is involved. The output arm reaches its target and both endpoints are clear, yet a moving link hits the obstacle during the stroke.

## Run the first example

From the repository root, with Python 3.10 or newer, run

```sh
python -m mechgen demo
```

The basic example uses only the standard library. To use MechGen from another directory, install it with `python -m pip install .` in a virtual environment.

Open `runs/demo/layout.svg` to see the original and revised linkage at the same input angle. The orange disk is the obstacle. The pale ring adds 2 mm of required clearance. The light blue curve traces the tip of the output rocker.

![Two four-bar layouts at the same input angle. The original rod crosses the disk. The second layout clears it.](fourbar.svg)

| Quantity | Initial linkage | First passing linkage |
|---|---:|---:|
| Moving lengths AB, BC, CD (mm) | 30, 90, 70 | 27, 91, 65 |
| Net output rotation, target 37° to 38° | 37.52° | 37.06° |
| Minimum sampled gap | −2.66 mm | 2.34 mm |

In the original layout the first sampled contact occurs at **67.5° of input rotation**. The drawing shows 89.3°, where the original layout reaches its smallest sampled gap. The two numbers describe different events.

The default search finds this solution on its 146th initial check. Open `runs/demo/result.json` to inspect each proposal, its parent, the first clearance violation and the final check. Repeating a demo replaces the files in the same output directory. Use `--out` to keep runs separate.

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

On a [40-position obstacle sweep](fourbar-sweep.csv), both methods found a solution at 24 positions. Feedback needed fewer initial checks at 18 of them, more at 5 and the same number at 1. At the remaining 16 positions both methods exhausted the grid. Run `python examples/sweep.py` after installation to repeat the sweep.

The sweep includes tasks seen during development. It is a regression check for two non-learning strategies. It supplies no evidence about learned policies on unseen tasks.
