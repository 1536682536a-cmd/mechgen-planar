# Contributing

For a geometry issue, include the graph, input range, target, obstacle, lengths and first unexpected pose. A small synthetic example is ideal. Please keep private datasets and model checkpoints out of issues and commits.

To try a new search strategy, copy [the random proposer](examples/custom_search.py). Yield one unique length tuple at a time. The returned trial contains the initial and, when available, dense report. Keep acceptance checks inside the common search loop.

For changes to geometry, include an example that should pass and another that should fail. For search improvements, include at least one case where the method does not help. Report the stop rule, number of checks, seeds and any excluded costs.

Run these commands in a virtual environment from the project root.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python examples/sweep.py
```

Install `python -m pip install -e ".[learn]"` to include the CPU training test. New figures and example data should be reproducible from scripts in the repository.
