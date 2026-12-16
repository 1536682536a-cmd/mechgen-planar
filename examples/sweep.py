"""Write the four-bar regression sweep to stdout. Each row is a deterministic run pair."""

import csv
import sys
from itertools import product

from mechgen import FOUR, Task, feedback, grid, search


def rows():
    for x, y in product(range(78, 87, 2), range(65, 73)):
        task = Task(obstacle=(x, y))
        a = search(task, FOUR, grid(FOUR))
        b = search(task, FOUR, feedback(task, FOUR))
        if bool(a.solutions) != bool(b.solutions):
            raise RuntimeError(f"Disagreement at {task.obstacle}")
        yield [x, y, len(a.trials), len(b.trials), int(bool(a.solutions))]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["x_mm", "y_mm", "grid_checks", "feedback_checks", "found"])
    writer.writerows(rows())
