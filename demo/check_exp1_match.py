"""Check that Experiment 1 raw output (re-run or copied) reproduces the paper's subgroups.

The committed ``results/Experiment1/Experiment1.csv`` was produced by re-scoring each subgroup's raw
membership (``subgroup_ids/*.json``) on the original target scale with ``src/score.py``; subgroups with
fewer than 50 training points were masked (KL = -inf, empty support). The per-fold ``subgroup_scores``
files written during Exp 1 are NOT that reference (e.g. SyFlow scores on standardised Y), so this script
re-scores the memberships the same way and compares, per (dataset, method, fold), the subgroups with at
least 50 training points:

- MATCH     same training sizes, training KL and held-out KL (within --tol)
- MISMATCH  anything else: for CDTree this means the folds differ from the paper's run
- MISSING   no membership file

The script exits with status 1 on a CDTree MISMATCH/MISSING, or on any MISMATCH/MISSING with --strict.

Example:
    python demo/check_exp1_match.py --exp1_dir ./demo_runs/results/Experiment1/results --keep toxicity energy
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.score import score_subgroups  # noqa: E402

MIN_SUPPORT = 50


def rescore(ids: dict, y: np.ndarray) -> list[tuple[int, float, float]]:
    test = np.asarray(ids["test_indices"], dtype=int)
    train_mask = np.ones(len(y), dtype=bool)
    train_mask[test] = False
    y_train, y_test = y[train_mask], y[test]
    lo = min(y_train.min(), y_test.min()) - 1e-3
    hi = max(y_train.max(), y_test.max()) + 1e-3
    out = []
    for key, sub in ids.items():
        if key == "test_indices" or len(sub["train"]) < MIN_SUPPORT:
            continue
        s, edges_all, edges_sub, p_sub, p_all = score_subgroups(y_train, y_train, sub["train"], "train", (lo, hi))
        if len(sub["test"]):
            kl_test = score_subgroups(y_test, y_train, sub["test"], "test", (lo, hi),
                                      edges_all, edges_sub, p_sub, p_all)[0]["KL_test"]
        else:
            kl_test = np.nan
        out.append((len(sub["train"]), s["KL_train"], kl_test))
    return sorted(out, key=lambda t: (t[0], t[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp1_dir", default=str(REPO_ROOT / "demo_runs" / "results" / "Experiment1" / "results"),
                        help="Folder containing <method>/subgroup_ids/.")
    parser.add_argument("--data_dir", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--reference", default=str(REPO_ROOT / "results" / "Experiment1" / "Experiment1.csv"))
    parser.add_argument("--report", default=None, help="CSV report path (default: <exp1_dir>/../../../exp1_match_report.csv)")
    parser.add_argument("--keep", nargs="+", default=["toxicity", "energy"])
    parser.add_argument("--methods", nargs="+", default=["cdtree", "syflow", "sd_kl", "sd_mean", "rsd"])
    parser.add_argument("--n_cv", type=int, default=3)
    parser.add_argument("--rep", type=int, default=1)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--strict", action="store_true", help="Fail on a MISMATCH for any method, not just CDTree.")
    args = parser.parse_args()

    ref_all = pd.read_csv(args.reference)
    exp1_dir = Path(args.exp1_dir)
    rows = []
    for dataset in args.keep:
        y = pd.read_csv(Path(args.data_dir) / f"{dataset}.csv").iloc[:, -1].to_numpy(dtype=float)
        for method in args.methods:
            for cv in range(1, args.n_cv + 1):
                path = exp1_dir / method / "subgroup_ids" / f"{dataset}_cv{cv}_rep{args.rep}_subgroups_ids.json"
                if not path.exists():
                    rows.append(dict(dataset=dataset, method=method, cv=cv, status="MISSING", detail=str(path)))
                    continue
                new = rescore(json.loads(path.read_text()), y)
                ref = ref_all[(ref_all.dataset == dataset) & (ref_all.method == method) & (ref_all.cv == cv)]
                ref = ref[ref.support_train.notna()]
                old = sorted(((int(r.support_train), float(r.KL_train), float(r.KL_test)) for r in ref.itertuples()),
                             key=lambda t: (t[0], t[1]))
                same = len(old) == len(new) and all(
                    a[0] == b[0]
                    and abs(a[1] - b[1]) <= args.tol
                    and (np.isnan(a[2]) and np.isnan(b[2]) or abs(a[2] - b[2]) <= args.tol)
                    for a, b in zip(old, new))
                rows.append(dict(dataset=dataset, method=method, cv=cv, status="MATCH" if same else "MISMATCH",
                                 detail=f"{len(old)} reference vs {len(new)} subgroups with >= {MIN_SUPPORT} training points"))

    report = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_colwidth", 120):
        print(report.to_string(index=False))
    report_path = Path(args.report) if args.report else exp1_dir.parent.parent.parent / "exp1_match_report.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(report_path, index=False)
    print(f"Wrote {report_path}")

    bad = report.status.isin(["MISMATCH", "MISSING"])
    if not args.strict:
        bad &= report.method.eq("cdtree")
    if bad.any():
        sys.exit("Exp 1 output does NOT reproduce the paper's subgroups; see the report above.")
    print("All checked subgroups match the paper." if not report.status.ne("MATCH").any()
          else "CDTree matches the paper (folds reproduced); see the report for other methods.")


if __name__ == "__main__":
    main()
