"""Command line for the bundled examples."""

import argparse
import json
from pathlib import Path

from .geometry import FAMILIES, Task
from .plot import diagram
from .search import feedback, grid, search
from .verify import evaluate

LEARNED = ("generate", "always", "adaptive")


def options(parser):
    parser.add_argument("--topology", choices=FAMILIES, default="four")
    parser.add_argument(
        "--target", type=float, default=Task.target, help="net output travel in degrees"
    )
    parser.add_argument(
        "--obstacle",
        nargs=2,
        type=float,
        default=Task.obstacle,
        metavar=("X", "Y"),
        help="disk centre in mm",
    )
    parser.add_argument(
        "--limit", type=int, default=1500, help="maximum number of coarse checks"
    )
    parser.add_argument("--seconds", type=float, help="additional wall-time cap per search")
    parser.add_argument("--model", type=Path, help="your own trained checkpoint")
    parser.add_argument("--seed", type=int, default=23, help="inference seed")


def parser():
    p = argparse.ArgumentParser(
        prog="mechgen", description="Design planar linkages around a circular obstacle."
    )
    commands = p.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Find a first feasible layout and draw it")
    options(demo)
    demo.add_argument("--method", choices=("feedback", "grid") + LEARNED, default="feedback")
    demo.add_argument(
        "--out",
        type=Path,
        default=Path("runs/demo"),
        help="directory for result.json and layout.svg",
    )
    demo.add_argument(
        "--zh", action="store_true", help="print results and label the diagram in Chinese"
    )
    compare = commands.add_parser(
        "compare", help="Count distinct passing designs within the same initial-check limit"
    )
    options(compare)
    compare.set_defaults(limit=300)
    train = commands.add_parser(
        "train", help="Fit the optional CPU models from synthetic samples"
    )
    train.add_argument("--samples", type=int, default=240)
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--out", type=Path, default=Path("runs/model.pt"))
    return p


def learning():
    try:
        import torch

        from . import learning as module
    except ImportError as error:
        raise ImportError(
            'Install learning dependencies with python -m pip install ".[learn]"'
        ) from error
    torch.set_num_threads(1)
    return module


def run_cli(args):
    if args.command == "train":
        info = learning().fit(
            args.out, samples=args.samples, epochs=args.epochs, seed=args.seed
        )
        print("Saved", args.out)
        print(json.dumps(info, indent=2))
        return
    task = Task(target=args.target, obstacle=args.obstacle)
    graph = FAMILIES[args.topology]
    model = learning().load(args.model) if args.model else None

    def execute(method, first):
        if method == "feedback":
            stream = feedback(task, graph)
        elif method == "grid":
            stream = grid(graph)
        elif model:
            stream = learning().learned(task, graph, *model, mode=method, seed=args.seed)
        else:
            raise ValueError("Train a model and pass --model runs/model.pt for this method")
        return search(
            task,
            graph,
            stream,
            limit=args.limit,
            seconds=args.seconds,
            max_solutions=1 if first else None,
        )

    if args.command == "compare":
        print(f"{graph.name} | target {task.target:g} deg | obstacle {task.obstacle} mm")
        print("method       coarse   dense   poses  solutions  seconds  stop")
        for name in ("grid", "feedback") + (LEARNED if model else ()):
            stats = execute(name, False).summary()
            print(
                f"{name:11} {stats['coarse_calls']:7} {stats['dense_calls']:7} "
                f"{stats['poses']:7} {stats['solutions']:10} {stats['seconds']:8.3f}  {stats['stop']}"
            )
        return

    run = execute(args.method, True)
    initial = evaluate(task, graph, graph.initial)
    if args.zh:
        print(
            f"目标净转角 {task.target:g}°，允许误差 ±{task.tolerance:g}°，要求净距至少 {task.margin:g} mm"
        )
        print(f"初始杆长 {graph.initial} mm，{'通过' if initial.passed else '未通过'}采样检查")
        if initial.first_contact:
            hit = initial.first_contact
            print(f"输入角为 {hit.detected_deg:g}° 时首次检出 {hit.link} 杆接触障碍")
        if run.solutions:
            winner = run.solutions[0]
            print(
                f"通过检查的杆长 {winner.proposal.lengths} mm，"
                f"输出净转角 {winner.dense.travel_deg:.3f}°，最小采样净距 {winner.dense.gap_mm:.3f} mm"
            )
        else:
            print(f"本轮没有找到合格方案（{run.reason}），无法据此断定无解。")
        print(f"初筛 {len(run.trials)} 次，加密检查 {run.summary()['dense_calls']} 次")
    else:
        print(
            f"{graph.name} | {args.method} | target {task.target:g} +/- {task.tolerance:g} deg"
        )
        print(f"Reference {graph.initial} mm: {initial.status}")
        if initial.first_contact:
            hit = initial.first_contact
            print(f"First sampled contact: {hit.link} at input {hit.detected_deg:g} deg")
        if run.solutions:
            winner = run.solutions[0]
            print(
                f"Solution {winner.proposal.lengths} mm: net travel {winner.dense.travel_deg:.3f} deg, "
                f"min sampled gap {winner.dense.gap_mm:.3f} mm"
            )
        else:
            print(f"No passing design found ({run.reason}). This does not prove infeasibility.")
        print(f"{len(run.trials)} initial checks, {run.summary()['dense_calls']} dense checks")
    args.out.mkdir(parents=True, exist_ok=True)
    diagram(run, args.out / "layout.svg", zh=args.zh)
    record = run.to_dict()
    record.update(
        method=args.method,
        seed=args.seed,
        seconds_limit=args.seconds,
        model_info=model[1] if model else None,
        reference=graph.initial,
        reference_status=initial.status,
    )
    (args.out / "result.json").write_text(
        json.dumps(record, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "示意图 layout.svg 和记录 result.json 已保存到"
        if args.zh
        else "Wrote layout.svg and result.json to",
        args.out,
    )


def main():
    command = parser()
    args = command.parse_args()
    try:
        run_cli(args)
    except (ImportError, ValueError, OSError) as exc:
        command.error(str(exc))
