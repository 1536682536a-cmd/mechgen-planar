# MechGen · Generative design of planar linkages

[中文介绍](README.zh-CN.md) · [Methods and training](docs/methods.md) · [Example walkthrough](docs/walkthrough.md) · [Custom search policy](examples/custom_search.py)

MechGen is a Python research framework for **inverse design under kinematic and clearance constraints**. Given a linkage topology, a desired output rotation and an obstacle, the task is to find link lengths that produce the requested motion and keep the links clear of the obstacle throughout the sampled stroke.

Several designs may deliver nearly identical output rotations. To tell which ones work, a solver has to reconstruct the motion at many input angles. A failed check can reveal how far the motion missed its target, which link lost clearance and when. **With a limited number of checks, when is it worth using that information to repair a design, and when should the generator start over?**

MechGen separates candidate generation, repair and the decision to spend checks on repairs. Researchers can vary one decision at a time while keeping the solver and acceptance criteria fixed. The user chooses the topology. The generator proposes dimensions within it.

## How a failed check guides the next design

The diagram follows one proposal under the adaptive policy. Each repair consumes an initial check, just like a fresh proposal. The policy logs failed repairs without starting another round of repairs on them.

```mermaid
flowchart LR
    G["Generate"] --> V["Screen design"]
    V -->|Pass| D["Dense check"]
    D -->|Pass| S["Solution"]
    V -->|Generated design fails| F["Failure report"]
    F --> R["Predict edits"]
    F --> A["Allocate checks"]
    R --> P["Repairs"]
    A -->|2 or 5| P
    A -->|0| G
    P --> V
    classDef learn fill:#eaf3ff,stroke:#698db9,color:#143962
    classDef result fill:#dff6ed,stroke:#499881,color:#174c41
    class G,A,R learn
    class S result
```

### Proposing dimensions

A graph network represents rigid bodies as nodes and pin joints as edges. It encodes the roles of the frame, input and output links. A conditional variational autoencoder (CVAE) uses the graph representation, requested rotation and obstacle centre to sample different sets of lengths for the same task.

### Learning what to change

Training starts with verified designs. Perturbing their lengths until they fail gives the repair network a supervised example. The original dimensions supply one possible correction. Other corrections might work just as well.

At search time the network sees the current lengths, angular error, clearance shortfall and closure status. When available, it also sees the affected link and the input angle at which a violation was detected. It predicts a change for each length. The policy tries several step sizes along this direction and fills unused slots with nearby designs if necessary. The solver checks each proposal against all constraints again.

### Deciding how many repairs to try

A separate classifier learns from the outcomes of the repair policy itself. For each generated design that fails screening, training tests up to five repairs. The label is positive if any repair passes both screening and dense verification.

The adaptive policy uses the score to allow **zero, two or five attempts**, reserving some chances for exploration. The score reflects what this particular repair procedure can achieve within a few tries. A low score leaves open the possibility that a different procedure could fix the design.

## Experiments the framework supports

| Research question | Policies to compare | What to hold fixed |
|---|---|---|
| Does the size of a violation help locate a first solution sooner? | `grid` tries small changes first. `feedback` expands neighbours of designs with small violations. | Length grid, reference design and acceptance criteria |
| Does spending some checks on repairs yield more solutions? | `generate` always samples anew. `always` tries up to five repairs after a failed initial check. | Generator checkpoint, task and initial-check limit |
| Does selecting which failures to repair help? | `always` uses a fixed allowance. `adaptive` allocates checks by score. | Generator, repair network and total budget |

**Cost to first solution** and **number of distinct solutions within budget** answer different questions. The `demo` command stops at the first solution. The `compare` command keeps going and counts distinct length tuples that pass. Different tuples can produce very similar motions.

The solver screens designs on a grid of 61 input angles. Only those that pass advance to a grid of 1,201 angles. Equal screening budgets can therefore lead to different verification costs. Report dense checks, sampled poses, search time and the stopping reason alongside the solution count. Search time excludes training and model loading. For claims about learned policies, repeat the comparison across seeds and held-out tasks.

## Run a comparison

Use Python 3.10 or newer from the repository root. Both baseline strategies run with the standard library.

```sh
python -m mechgen compare --limit 300
python -m mechgen demo
```

The first command gives each policy up to 300 initial checks. The second runs `feedback` and saves a diagram and a trial log. The [walkthrough](docs/walkthrough.md) explains how to locate first contact, switch between four-bar and six-bar tasks and reproduce a regression sweep over 40 obstacle positions.

To compare the three learned policies, install the optional dependencies in a virtual environment. Training generates synthetic data locally and runs on CPU.

```sh
python -m pip install ".[learn]"
python -m mechgen train --out runs/model.pt
python -m mechgen compare --model runs/model.pt --limit 300
python -m mechgen demo --model runs/model.pt --method adaptive --out runs/learned
```

In `runs/learned/result.json`, find a failed trial with a non-null `repair_budget` and inspect its `repair_score`. Match the trial's lengths against `proposal.parent` in later records to see which corrections the policy tried and whether they passed. Duplicate proposals are skipped, so the policy may use fewer attempts than it allocated.

## Test a new search policy

A policy proposes a fresh tuple of lengths and receives the previous trial's report. The [search loop](mechgen/search.py) handles the budget, stopping rules and trial history. The [verifier](mechgen/verify.py) decides feasibility. This lets you replace a policy while retaining the evaluation protocol.

```python
from mechgen import SIX_INPUT, Task, feedback, search

task = Task(target=37.5, obstacle=(82, 68))
policy = feedback(task, SIX_INPUT)
run = search(task, SIX_INPUT, policy, limit=300, max_solutions=None)
print(run.summary())
```

Replace `policy` with a [custom proposer](examples/custom_search.py) or modify the [generation and repair models](mechgen/learning.py). Install the package with `python -m pip install .` to import it outside the repository. Run `python -m unittest discover -s tests -v` for the test suite. The learning test requires PyTorch.

## Scope of the results

The implementation covers one four-bar and two six-bar graphs with fixed assembly branches. All three participate in training. The learned example varies only the target rotation and obstacle centre. These experiments cannot establish transfer to unseen topologies.

Links are planar segments and the obstacle is a single disk. A solution meets the closure, net rotation and clearance requirements at the sampled poses. Contacts can occur between samples. The checks omit link-to-link collisions, solid thickness, loads, strength and manufacturing tolerances. All tasks are synthetic.

[MIT license](LICENSE) · [Contributing](CONTRIBUTING.md)
