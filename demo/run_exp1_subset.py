"""Run Experiment 1 for a subset of datasets while keeping the original random seeds.

Every Exp 1 driver in ``src/executor.py`` seeds its folds with
``1000 * rep + 10 * n_cv + dataset_index``, where ``dataset_index`` is the dataset's position in the
*unsorted* ``Path(data_dir).glob("*.csv")`` listing of ALL datasets (see ``caller()``). To reproduce
the paper's folds we therefore build exactly the same listing, loop over every dataset, and skip the ones
we don't need, so each kept dataset gets the same ``dataset_index`` as in the original run.

Nothing in ``src/`` is modified: this script only calls the existing driver functions.

Example (from the repository root):
    python demo/run_exp1_subset.py --data_dir ./dataset --out_root ./demo_runs \
        --keep toxicity energy --methods cdtree syflow sd_kl sd_mean rsd --max_cpu 32
"""
from __future__ import annotations

import os

# Same thread settings as run_exp1.py; must be set before numpy/torch are imported.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.executor import DRIVER_MAP  # noqa: E402
from src.utils import Config_Real_World, Config_SD  # noqa: E402

ALL_METHODS = ["cdtree", "syflow", "sd_kl", "sd_mean", "rsd"]
# Same configs as config/unconstrained.jsonl
METHOD_CONFIGS = {
    "cdtree": None,
    "syflow": Config_Real_World,
    "sd_kl": Config_SD,
    "sd_mean": Config_SD,
    "rsd": Config_SD,
}


def dataset_name_of(path: Path) -> str:
    # Same parsing as the drivers in src/executor.py
    return str(path).split(".csv")[0].split("/")[-1]


def parse_overrides(items: list[str]) -> dict[str, int]:
    out = {}
    for item in items:
        name, _, idx = item.partition("=")
        if not idx:
            raise ValueError(f"--index_override expects name=index, got {item!r}")
        out[name] = int(idx)
    return out


def run_one(method: str, arguments: dict):
    driver = DRIVER_MAP[method]
    t0 = time.time()
    driver(arguments)
    return time.time() - t0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default=str(REPO_ROOT / "dataset"),
                        help="Folder with ALL dataset CSVs, ideally the very folder used for the paper's run.")
    parser.add_argument("--out_root", default=str(REPO_ROOT / "demo_runs"),
                        help="Outputs go to <out_root>/results/Experiment1/results/<method>/ "
                             "(kept apart from the original results).")
    parser.add_argument("--keep", nargs="+", default=["toxicity", "energy"],
                        help="Dataset names (CSV stems) to run; all others are skipped.")
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    parser.add_argument("--n_cv", type=int, default=3)
    parser.add_argument("--rep_num", type=int, default=1)
    parser.add_argument("--max_cpu", type=int, default=8)
    parser.add_argument("--index_override", nargs="*", default=[],
                        help="Optional name=index pairs, used only if the original ordering is known "
                             "and differs from this folder's glob order.")
    parser.add_argument("--list_only", action="store_true",
                        help="Print the dataset ordering and exit without running anything.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_root = Path(args.out_root)
    overrides = parse_overrides(args.index_override)

    # Exactly as caller() in src/executor.py: unsorted glob, same Path form.
    dataset_paths = list(data_dir.glob("*.csv"))
    names = [dataset_name_of(p) for p in dataset_paths]

    missing = [k for k in args.keep if k not in names]
    if missing:
        sys.exit(f"Datasets not found in {data_dir}: {missing}")

    index_of = {name: i for i, name in enumerate(names)}
    index_of.update(overrides)

    print(f"Dataset ordering from glob('{data_dir}/*.csv') ({len(names)} files):")
    for i, name in enumerate(names):
        mark = "KEEP" if name in args.keep else "skip"
        print(f"  [{i:2d}] {mark}  {name}")
    for name, idx in overrides.items():
        print(f"  override: {name} -> dataset_index {idx}")

    out_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "data_dir": str(data_dir.resolve()),
        "glob_order": names,
        "kept": {name: index_of[name] for name in args.keep},
        "overrides": overrides,
        "methods": args.methods,
        "n_cv": args.n_cv,
        "rep_num": args.rep_num,
        "fold_seed_formula": "1000*rep + 10*n_cv + dataset_index",
    }
    (out_root / "exp1_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {out_root / 'exp1_manifest.json'}")

    if args.list_only:
        return

    # Loop over ALL datasets in the original order and skip those not kept, so dataset_index stays intact.
    jobs = []
    for method in args.methods:
        for rep in range(1, args.rep_num + 1):
            for cv in range(1, args.n_cv + 1):
                for position, path in enumerate(dataset_paths):
                    name = names[position]
                    if name not in args.keep:
                        continue
                    idx = index_of[name]
                    if idx != position:
                        # An override puts this dataset at its original index; the drivers look the path
                        # up by index, so place it there in a copy of the list.
                        paths_for_job = list(dataset_paths)
                        paths_for_job[idx], paths_for_job[position] = paths_for_job[position], paths_for_job[idx]
                    else:
                        paths_for_job = dataset_paths
                    arguments = dict(
                        rep=rep,
                        cv=cv,
                        n_cv=args.n_cv,
                        dataset_index=idx,
                        dataset_paths=paths_for_job,
                        root_path=str(out_root),
                        config=METHOD_CONFIGS[method],
                    )
                    jobs.append((method, name, rep, cv, arguments))

    print(f"Submitting {len(jobs)} jobs with max_cpu={args.max_cpu}")
    failures = 0
    with ProcessPoolExecutor(max_workers=args.max_cpu) as pool:
        futures = {pool.submit(run_one, m, a): (m, n, r, c) for m, n, r, c, a in jobs}
        for future in as_completed(futures):
            m, n, r, c = futures[future]
            try:
                seconds = future.result()
                print(f"done  method={m:8s} dataset={n:10s} rep={r} cv={c}  ({seconds:.1f}s)", flush=True)
            except Exception:
                failures += 1
                print(f"FAIL  method={m:8s} dataset={n:10s} rep={r} cv={c}", flush=True)
                traceback.print_exc()

    if failures:
        sys.exit(f"{failures} job(s) failed")
    print("Experiment 1 subset finished.")


if __name__ == "__main__":
    main()
