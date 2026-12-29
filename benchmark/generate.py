"""Generate randomized scenario inputs. No trajectories or robot commands."""

import argparse
import json
import random
import secrets
from pathlib import Path

objects = {
    "jepa": list("JEPA"),
    "cube_turn": ["cube"],
    "marker_insertion": ["marker", "holder"],
    "airpods_insertion": ["case", "target"],
    "jepa_perturbation": list("JEPA"),
}


def generate(master, train=800, test=200):
    rng = random.Random(master)
    seeds = set()
    layouts = set()
    splits = {"train": [], "test": []}
    for task, names in objects.items():
        rows = []
        while len(rows) < train + test:
            seed = rng.getrandbits(63)
            if seed in seeds:
                continue
            trial = random.Random(seed)
            offsets = {name: [round(trial.uniform(-1, 1), 6) for _ in range(2)] for name in names}
            layout = json.dumps(offsets, sort_keys=True)
            if layout in layouts:
                continue
            layouts.add(layout)
            seeds.add(seed)
            row = dict(task=task, seed=seed, offsets=offsets)
            if task == "jepa_perturbation":
                name = trial.choice(names)
                while True:
                    dest = [round(trial.uniform(-1, 1), 6) for _ in range(2)]
                    if sum((a - b) ** 2 for a, b in zip(dest, offsets[name])) >= 0.25:
                        break
                row["perturbation"] = dict(block=name, new_offset=dest)
            rows.append(row)
        rng.shuffle(rows)
        splits["train"].extend(rows[:train])
        splits["test"].extend(rows[train:])
    for rows in splits.values():
        rng.shuffle(rows)
    return splits


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=secrets.randbits(63))
    parser.add_argument("--out", type=Path, default=Path("trials"))
    parser.add_argument(
        "--confirm",
        type=int,
        metavar="N",
        help="Add an independent confirmation sample of N episodes per task",
    )
    args = parser.parse_args()
    if args.confirm is not None:
        if args.confirm <= 0:
            parser.error("--confirm must be positive")
        rows = generate(args.seed, train=0, test=args.confirm)["test"]
        with (args.out / "confirm.jsonl").open("x") as out:
            for row in rows:
                print(json.dumps(row), file=out)
        (args.out / "confirm_seed.txt").write_text(str(args.seed) + "\n")
        raise SystemExit
    splits = generate(args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "seed.txt").write_text(str(args.seed) + "\n")
    for split, rows in splits.items():
        (args.out / (split + ".jsonl")).write_text("".join(json.dumps(row) + "\n" for row in rows))
