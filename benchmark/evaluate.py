"""Evaluate main.py against trials using scene.py."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
_SCENE = None
_POLICY = None


def binom_lower_95(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson binomial lower bound."""
    if n <= 0 or k <= 0:
        return 0.0
    if k >= n:
        return alpha ** (1.0 / n)
    log_c = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    lo, hi = 0.0, k / n
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        log_t = log_c + k * math.log(mid) + (n - k) * math.log1p(-mid)
        if log_t < -745.0:
            lo = mid
            continue
        term = math.exp(log_t)
        prob = term
        odds = mid / (1.0 - mid)
        for i in range(k, n):
            term *= ((n - i) / (i + 1)) * odds
            prob += term
            if term <= 1e-16 * prob:
                break
        if prob < alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _canonical(obj: Any) -> Any:
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, float)):
        v = float(obj)
        return 0.0 if v == 0.0 else v
    if isinstance(obj, list):
        return [_canonical(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _canonical(v) for k, v in sorted(obj.items())}
    return obj


def _layout_key(row: dict[str, Any]) -> str:
    return json.dumps(_canonical(row["offsets"]), sort_keys=True, separators=(",", ":"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing trials file: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for key in ("task", "seed", "offsets"):
                if key not in row:
                    raise ValueError(f"{path}:{lineno} missing required key {key!r}")
            rows.append(row)
    return rows


def validate_splits(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> None:
    seen_seeds: dict[str, set[Any]] = {}
    seen_layouts: dict[str, set[str]] = {}
    for name, rows in (("train", train_rows), ("test", test_rows)):
        seeds: set[Any] = set()
        layouts: set[str] = set()
        for row in rows:
            seed = row["seed"]
            if seed in seeds:
                raise ValueError(f"Duplicate seed {seed} within {name} split")
            seeds.add(seed)
            layout = _layout_key(row)
            if layout in layouts:
                raise ValueError(f"Duplicate initial layout within {name} split (seed={seed})")
            layouts.add(layout)
        seen_seeds[name] = seeds
        seen_layouts[name] = layouts

    seed_overlap = seen_seeds["train"] & seen_seeds["test"]
    if seed_overlap:
        sample = next(iter(seed_overlap))
        raise ValueError(
            f"Split integrity error: {len(seed_overlap)} overlapping seed(s) across train/test (e.g. {sample})"
        )
    layout_overlap = seen_layouts["train"] & seen_layouts["test"]
    if layout_overlap:
        raise ValueError(
            f"Split integrity error: {len(layout_overlap)} overlapping initial layout(s) across train/test"
        )


def _locate_module(name: str) -> Path:
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None or not Path(spec.origin).is_file():
        raise ModuleNotFoundError(f"Could not locate {name}.py on sys.path")
    return Path(spec.origin).resolve()


def _sha256_file(path: Path) -> tuple[str, int]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def _load_worker() -> None:
    global _SCENE, _POLICY
    if _SCENE is None:
        import main as policy_mod
        from . import scene as scene_mod

        policy_fn = getattr(policy_mod, "policy", None)
        run_fn = getattr(scene_mod, "run", None)
        if not callable(policy_fn):
            raise TypeError("main.py must define a callable 'policy'")
        if not callable(run_fn):
            raise TypeError("scene.py must define a callable 'run'")
        _SCENE = scene_mod
        _POLICY = policy_fn


def _run_episode(row: dict[str, Any]) -> dict[str, Any]:
    _load_worker()
    try:
        res = _SCENE.run(copy.deepcopy(row), _POLICY)
    except (ValueError, ArithmeticError) as err:
        # An invalid trajectory still counts in the denominator.
        res = {"success": False, "error": str(err)}
    if not isinstance(res, dict):
        raise TypeError(f"scene.run must return a dict, got {type(res).__name__}")
    if not isinstance(res.get("success"), bool):
        raise TypeError(
            f"scene.run result must include bool 'success', got {type(res.get('success')).__name__}"
        )
    out = {"task": row["task"], "seed": row["seed"]}
    out.update(res)
    out["task"] = row["task"]
    out["seed"] = row["seed"]
    return out


def _summarize(episodes: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    by_task: dict[str, list[bool]] = {}
    for ep in episodes:
        by_task.setdefault(ep["task"], []).append(ep["success"])

    def stats(flags: list[bool]) -> dict[str, Any]:
        n = len(flags)
        k = sum(flags)
        return {
            "successes": k,
            "n": n,
            "rate": (k / n) if n else 0.0,
            "ci95_lower": binom_lower_95(k, n),
        }

    tasks_summary = {t: stats(by_task[t]) for t in sorted(by_task)}
    # Simultaneous one-sided 95% coverage for all selected tasks via Bonferroni.
    for result in tasks_summary.values():
        result["simultaneous_lower"] = binom_lower_95(
            result["successes"], result["n"], 0.05 / len(tasks_summary)
        )
    overall = stats([ep["success"] for ep in episodes])
    return tasks_summary, overall


def _print_summary(report: dict[str, Any], out_path: Path | None) -> None:
    tasks = report["tasks"]
    overall = report["overall"]
    print(
        f"split={report['split']}  tasks={len(tasks)}  episodes={overall['n']}  "
        f"policy={report['policy_bytes']}B  time={report['elapsed_s']:.2f}s"
    )
    width = max([len("overall"), *(len(t) for t in tasks)], default=7)
    print(f"{'task':<{width}}  {'success':>10}  {'rate':>7}  {'lb95':>7}")
    for name, s in tasks.items():
        frac = f"{s['successes']}/{s['n']}"
        print(f"{name:<{width}}  {frac:>10}  {s['rate'] * 100:6.1f}%  {s['ci95_lower'] * 100:6.1f}%")
    print("-" * (width + 30))
    frac = f"{overall['successes']}/{overall['n']}"
    print(
        f"{'overall':<{width}}  {frac:>10}  {overall['rate'] * 100:6.1f}%  "
        f"{overall['ci95_lower'] * 100:6.1f}%"
    )
    if out_path is not None:
        print(f"wrote {out_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate policy on scenario trials.")
    parser.add_argument("--split", choices=("train", "test", "confirm"), default="train")
    parser.add_argument("--limit", type=int, default=None, help="Max trials per task")
    parser.add_argument("--task", type=str, default=None, help="Evaluate only this task")
    parser.add_argument("--jobs", type=int, default=4, help="Worker processes (default: 4)")
    parser.add_argument("--out", type=Path, default=None, help="Path to write JSON report")
    parser.add_argument(
        "--trials",
        type=Path,
        default=ROOT / "trials",
        help="Trials directory containing train.jsonl and test.jsonl",
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.jobs < 1:
        parser.error("--jobs must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    trials_dir = args.trials.resolve()
    train_path = trials_dir / "train.jsonl"
    test_path = trials_dir / "test.jsonl"

    train_rows = load_jsonl(train_path)
    test_rows = load_jsonl(test_path)
    validate_splits(train_rows, test_rows)

    split_rows = train_rows if args.split == "train" else test_rows
    if args.split == "confirm":
        split_rows = load_jsonl(trials_dir / "confirm.jsonl")
        validate_splits(train_rows + test_rows, split_rows)
    del train_rows, test_rows

    available_tasks = sorted({r["task"] for r in split_rows})
    if args.task is not None and args.task not in available_tasks:
        raise ValueError(f"Unknown task {args.task!r}; available: {', '.join(available_tasks)}")

    selected: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for row in split_rows:
        t = row["task"]
        if args.task is not None and t != args.task:
            continue
        if args.limit is not None and counts[t] >= args.limit:
            continue
        counts[t] += 1
        selected.append(row)

    # Locate code files without importing scene/policy in parent process.
    eval_path = Path(__file__).resolve()
    scene_path = _locate_module("benchmark.scene")
    policy_path = _locate_module("main")

    code_hashes: dict[str, str] = {}
    for rel in ("generate.py", "rig.py", "glyphs.py", "requirements.txt"):
        code_hashes[rel], _ = _sha256_file(ROOT / rel)
    for asset in sorted((ROOT / "assets").rglob("*")):
        if asset.suffix in {".xml", ".obj", ".stl"}:
            code_hashes[asset.relative_to(ROOT).as_posix()], _ = _sha256_file(asset)
    code_hashes["evaluate.py"], _ = _sha256_file(eval_path)
    code_hashes["scene.py"], _ = _sha256_file(scene_path)
    code_hashes["main.py"], policy_bytes = _sha256_file(policy_path)

    input_hashes: dict[str, str] = {
        "train.jsonl": _sha256_file(train_path)[0],
        "test.jsonl": _sha256_file(test_path)[0],
    }
    seed_path = trials_dir / "seed.txt"
    if seed_path.is_file():
        input_hashes["seed.txt"] = _sha256_file(seed_path)[0]

    if args.split == "confirm":
        for name in ("confirm.jsonl", "confirm_seed.txt"):
            input_hashes[name] = _sha256_file(trials_dir / name)[0]
    t0 = time.monotonic()
    if not selected:
        episodes: list[dict[str, Any]] = []
    elif args.jobs == 1:
        episodes = [_run_episode(r) for r in selected]
    else:
        workers = min(args.jobs, len(selected))
        chunksize = max(1, min(16, len(selected) // (workers * 4)))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            episodes = []
            for episode in pool.map(_run_episode, selected, chunksize=chunksize):
                episodes.append(episode)
                if len(episodes) % 250 == 0:
                    print(f"{args.split}  {len(episodes)}/{len(selected)}", flush=True)
    elapsed_s = time.monotonic() - t0

    tasks_summary, overall = _summarize(episodes)
    report: dict[str, Any] = {
        "split": args.split,
        "task_filter": args.task,
        "limit_per_task": args.limit,
        "jobs": args.jobs,
        "trials_dir": trials_dir.name,
        "elapsed_s": round(elapsed_s, 6),
        "policy_bytes": policy_bytes,
        "sha256": {
            "code": code_hashes,
            "inputs": input_hashes,
        },
        "overall": overall,
        "tasks": tasks_summary,
        "episodes": episodes,
    }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    _print_summary(report, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
