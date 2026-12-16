"""A proposer with no neural dependencies. Run after installing the package."""

from random import Random

from mechgen import SIX_INPUT, Proposal, Task, search
from mechgen.plot import diagram


def sample_layouts(graph, seed):
    rng = Random(seed)
    seen = set()
    for _ in range(500):
        lengths = tuple(v + rng.randint(-5, 5) for v in graph.initial)
        if lengths in seen:
            continue
        seen.add(lengths)
        trial = yield Proposal(lengths, "random")
        # The proposer can use trial.report.first_contact to choose its next move.
        if trial.passed:
            return


if __name__ == "__main__":
    task = Task(target=38.0, obstacle=(80.0, 72.0))
    run = search(task, SIX_INPUT, sample_layouts(SIX_INPUT, seed=7))
    print(run.summary())
    if run.solutions:
        print("Lengths in mm:", run.solutions[0].proposal.lengths)
    diagram(run, "custom-layout.svg")
