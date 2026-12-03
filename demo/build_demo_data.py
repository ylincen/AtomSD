"""Export the demo website's data: experiment results -> docs/data/<dataset>.json.

Inputs (all under --runs, default ./demo_runs, as produced by demo/run_server.sh):
  results/Experiment1/results/<method>/subgroup_ids/*.json      subgroup memberships per fold (Exp 1)
  results/Experiment1/results/<method>/subgroup_rules/*.csv     subgroup rules (boxes) per fold
  results/Experiment3/<exp3_dir>/results/subgroup_aux/*.jsonl   AtomSD (GAP) result per fold and alpha

For each dataset the JSON holds:
  - the data (X, y), each point's test fold, a t-SNE layout, and (for large data) a display sample;
  - per fold: the CDTree atoms (box, sizes, KL, atom of every point), the overall target density, and for
    every method the DISTINCT subgroups it returns (membership bitset, rule boxes, sizes, training and
    held-out KL, fitted subgroup density) plus, for every alpha, which subgroup is chosen (-1 = fallback to
    the whole dataset, KL = 0);
  - 3-fold reference means (Table 1 rule), the default (representative) fold, and the check results.

Baselines follow reproduce_results.ipynb: at each alpha, the subgroup with the highest training KL among
those with at least max(alpha, 50) training points; none -> fallback. AtomSD is GAP's result at that alpha.

Checks (the script exits with status 1 if a hard check fails):
  - every chosen subgroup has at least max(alpha, 50) training points;
  - AtomSD's training/test members equal the union of its atom boxes and partial box;
  - re-scored baseline KL equals results/Experiment1/Experiment1.csv;
  - AtomSD KL at the paper's thresholds equals results/Experiment3/.../All_subgroups_scores.csv
    (soft: reported, and the page then labels its reference "re-run" instead of "Table 1").
Soft findings (reported, not fatal): baseline rules that don't reproduce their members (e.g. SyFlow on the
test split), and AtomSD training KL that rises with alpha (an envelope is then exported).

Example:
    python demo/build_demo_data.py --datasets toxicity energy
"""
from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.score import score_subgroups  # noqa: E402
from src.search_subgroup import convert_rule  # noqa: E402

MIN_SUPPORT = 50
PAPER_ALPHAS = [50, 100, 150, 200, 300]
BASELINES = {"rsd": "RSD", "sd_kl": "SD-KL", "sd_mean": "SD-µ", "syflow": "SyFlow"}
METHOD_ORDER = ["AtomSD", "RSD", "SD-KL", "SD-µ", "SyFlow"]

# Display metadata. Axis labels use the column names of the CSVs in dataset/ as they are; the target
# column has no header in these files, so it is labelled "Y".
DATASET_META = {
    "toxicity": {"title": "Toxicity", "target": "Y", "display_sample": None},
    "energy": {"title": "Energy", "target": "Y", "display_sample": 3000},
}


# --------------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------------
def r6(v):
    """Round to 6 decimals for JSON; non-finite -> None."""
    if v is None:
        return None
    v = float(v)
    return round(v, 6) if np.isfinite(v) else None


def r6_list(a):
    return [r6(v) for v in np.asarray(a, dtype=float).ravel()]


def bitset(mask: np.ndarray) -> str:
    return base64.b64encode(np.packbits(mask.astype(np.uint8), bitorder="little").tobytes()).decode("ascii")


def conditions_to_box(conditions, n_features):
    """[(var, low, high), ...] -> per-feature [low, high] (None = unbounded; low == high = equality)."""
    box = [[None, None] for _ in range(n_features)]
    for var, low, high in conditions:
        box[int(var)] = [r6(low), r6(high)]
    return box


def condition_mask(X, conditions):
    mask = np.ones(X.shape[0], dtype=bool)
    for var, low, high in conditions:
        col = X[:, int(var)]
        mask &= (col == low) if low == high else ((col >= low) & (col < high))
    return mask


def load_rule(path: Path):
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0).drop(columns=["cv", "rep", "dataset", "subgroup_id"], errors="ignore")
    return convert_rule(df)


class Fold:
    """Train/test split of one fold, taken from an Exp 1 subgroup_ids file."""

    def __init__(self, ids_json: dict, X: np.ndarray, y: np.ndarray):
        self.test_global = np.asarray(ids_json["test_indices"], dtype=int)
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[self.test_global] = False
        self.train_global = np.flatnonzero(train_mask)
        self.X_train, self.y_train = X[self.train_global], y[self.train_global]
        self.X_test, self.y_test = X[self.test_global], y[self.test_global]
        self.n = len(y)
        lo = min(self.y_train.min(), self.y_test.min()) - 1e-3
        hi = max(self.y_train.max(), self.y_test.max()) + 1e-3
        self.y_lim = (lo, hi)

    def global_mask(self, train_local, test_local) -> np.ndarray:
        mask = np.zeros(self.n, dtype=bool)
        mask[self.train_global[np.asarray(train_local, dtype=int)]] = True
        mask[self.test_global[np.asarray(test_local, dtype=int)]] = True
        return mask

    def score(self, train_local, test_local):
        """Training and held-out KL exactly as src/score.py (and the paper) compute them."""
        s, edges_all, edges_sub, p_sub, p_all = score_subgroups(
            self.y_train, self.y_train, list(train_local), "train", self.y_lim)
        kl_test = None
        if len(test_local):
            kl_test = score_subgroups(self.y_test, self.y_train, list(test_local), "test", self.y_lim,
                                      edges_all, edges_sub, p_sub, p_all)[0]["KL_test"]
        return {
            "n_train": int(len(train_local)), "n_test": int(len(test_local)),
            "KL_train": float(s["KL_train"]), "KL_test": None if kl_test is None else float(kl_test),
            "density": {"edges": r6_list(edges_sub), "p": r6_list(p_sub)},
            "_overall": {"edges": r6_list(edges_all), "p": r6_list(p_all)},
        }


def load_aux(folder: Path, ds: str, method_key: str) -> dict:
    """(cv, alpha) -> aux record from run_exp2/run_exp3 subgroup_aux/*.jsonl files."""
    out = {}
    for path in sorted(glob.glob(str(folder / f"{ds}_{method_key}_*_subgroups_aux.jsonl"))):
        alpha = float(re.search(rf"{re.escape(ds)}_{re.escape(method_key)}_([0-9.]+)_subgroups_aux", path).group(1))
        for line in Path(path).read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                out[(int(rec["cv"]), alpha)] = rec
    return out


def gap_series(fold: "Fold", d: int, alphas, alphas_int, recs: dict, cv: int, label: str, rep: dict):
    """Distinct GAP subgroups (whole atoms + optional partial box) and the subgroup chosen at each alpha."""
    uniq, by_hash, choice = [], {}, []
    for a, a_int in zip(alphas, alphas_int):
        rec = recs.get((cv, a))
        tr_ids = rec.get("new_train_subgroup_ids") if rec else None
        if not tr_ids:
            choice.append(-1)
            continue
        te_ids = rec.get("new_test_subgroup_ids") or []
        mask = fold.global_mask(tr_ids, te_ids)
        h = hashlib.sha1(np.packbits(mask).tobytes()).hexdigest()
        if h not in by_hash:
            boxes, full_atoms, partial_atom, conds = [], [], None, []
            for item in rec.get("new_rule_payload") or []:
                cond = [tuple(c) for c in item["condition"]]
                conds.append(cond)
                kind = "full" if item["kind"] == "full" else "partial"
                atom = int(item["source_name"])
                if kind == "full":
                    full_atoms.append(atom)
                else:
                    partial_atom = atom
                boxes.append({"kind": kind, "atom": atom, "box": conditions_to_box(cond, d)})
            # Check: the union of the boxes reproduces the members on both splits
            union_tr = np.zeros(len(fold.y_train), bool)
            union_te = np.zeros(len(fold.y_test), bool)
            for cond in conds:
                union_tr |= condition_mask(fold.X_train, cond)
                union_te |= condition_mask(fold.X_test, cond)
            want_tr = np.zeros(len(fold.y_train), bool); want_tr[tr_ids] = True
            want_te = np.zeros(len(fold.y_test), bool); want_te[te_ids] = True
            if (union_tr != want_tr).any() or (union_te != want_te).any():
                rep["hard_failures"].append(f"{label} fold {cv} alpha {a_int}: boxes don't reproduce members")
            sc = fold.score(tr_ids, te_ids)
            by_hash[h] = len(uniq)
            uniq.append({
                "members": bitset(mask), "boxes": boxes, "full_atoms": sorted(full_atoms),
                "partial_atom": partial_atom,
                "n_train": sc["n_train"], "n_test": sc["n_test"],
                "KL_train": r6(sc["KL_train"]), "KL_test": r6(sc["KL_test"]), "density": sc["density"],
            })
        idx = by_hash[h]
        if uniq[idx]["n_train"] < max(a_int, MIN_SUPPORT):
            rep["hard_failures"].append(f"{label} fold {cv} alpha {a_int}: support below threshold")
        choice.append(idx)
    return uniq, choice


def table1_mean(values):
    """Table 1 rule: mean over folds with a valid subgroup; 0 if no fold has one."""
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else 0.0


# --------------------------------------------------------------------------------------------------
# Per-dataset export
# --------------------------------------------------------------------------------------------------
def export_dataset(ds: str, args, report: dict) -> dict:
    t0 = time.time()
    runs = Path(args.runs)
    exp1 = runs / "results" / "Experiment1" / "results"
    exp3 = runs / "results" / "Experiment3" / args.exp3_dir.format(ds=ds) / "results" / "subgroup_aux"
    df = pd.read_csv(Path(args.data_dir) / f"{ds}.csv")
    X = df.iloc[:, :-1].to_numpy(dtype=float)
    y = df.iloc[:, -1].to_numpy(dtype=float)
    n, d = X.shape
    meta = DATASET_META.get(ds, {"title": ds, "target": "target", "display_sample": None})
    features = [c if c and not c.startswith("Unnamed") else f"X{i}" for i, c in enumerate(df.columns[:-1])]
    if len(features) != d:
        raise ValueError(f"{ds}: {len(features)} feature names for {d} columns")
    rep = report.setdefault(ds, {"hard_failures": [], "notes": []})

    # ---- AtomSD results per (fold, alpha) from Exp 3 ----
    atomsd_runs = load_aux(exp3, ds, "cdtree")  # (cv, alpha) -> aux record
    if not atomsd_runs:
        raise FileNotFoundError(f"No Exp 3 output for {ds} in {exp3}")
    alphas = sorted({a for _, a in atomsd_runs})
    if any(a <= 1 for a in alphas):
        raise ValueError("Ratio thresholds (alpha <= 1) are not supported by the export")
    alphas_int = [int(round(a)) for a in alphas]

    paper_exp3 = pd.read_csv(REPO_ROOT / "results" / "Experiment3" / "Experiment3_alpha_fixed_mixint"
                             / "results" / "All_subgroups_scores.csv")
    paper_exp3 = paper_exp3[(paper_exp3.dataset == ds) & (paper_exp3.base == "cdtree-cdtree")]
    paper_exp1 = pd.read_csv(REPO_ROOT / "results" / "Experiment1" / "Experiment1.csv")
    paper_exp1 = paper_exp1[(paper_exp1.dataset == ds) & paper_exp1.support_train.notna()]
    exp2 = runs / "results" / "Experiment2" / args.exp2_dir.format(ds=ds) / "results" / "subgroup_aux"
    exp2_runs = {mkey: load_aux(exp2, ds, mkey) for mkey in BASELINES}
    exp2_runs = {k: v for k, v in exp2_runs.items() if v}
    rep["exp2_methods"] = sorted(exp2_runs)
    paper_exp2_path = (REPO_ROOT / "results" / "Experiment2" / "Experiment2_alpha_fixed_mixint" / "results"
                       / "All_subgroups_scores.csv")
    paper_exp2 = pd.read_csv(paper_exp2_path) if exp2_runs else None
    if paper_exp2 is not None:
        paper_exp2 = paper_exp2[paper_exp2.dataset == ds]

    test_fold = np.zeros(n, dtype=int)
    folds_out = {}
    per_fold_kl = {m: {} for m in METHOD_ORDER}  # method -> cv -> list of KL_test per alpha (None = fallback)
    paper_match = True

    for cv in (1, 2, 3):
        ids_cd = json.loads((exp1 / "cdtree" / "subgroup_ids" / f"{ds}_cv{cv}_rep1_subgroups_ids.json").read_text())
        fold = Fold(ids_cd, X, y)
        test_fold[fold.test_global] = cv
        overall = None

        # ---- Atoms (CDTree leaves) ----
        atoms, atom_boxes = [], {}
        atom_of = np.full(n, -1, dtype=int)
        for key, sub in ids_cd.items():
            if key == "test_indices":
                continue
            cond = load_rule(exp1 / "cdtree" / "subgroup_rules" / f"{ds}_cv{cv}_rep1_subgroups{key}_rules.csv")
            atom_boxes[key] = cond
            mask = fold.global_mask(sub["train"], sub["test"])
            atom_of[mask] = int(key)
            entry = {"id": int(key), "box": None if cond is None else conditions_to_box(cond, d),
                     "n_train": len(sub["train"]), "n_test": len(sub["test"]), "KL_train": None, "KL_test": None}
            if len(sub["train"]):
                sc = fold.score(sub["train"], sub["test"])
                entry.update(KL_train=r6(sc["KL_train"]), KL_test=r6(sc["KL_test"]))
                overall = overall or sc["_overall"]
            atoms.append(entry)

        subgroups_out, choice_out = {}, {}

        # ---- Baselines: fixed candidate set from Exp 1, chosen per alpha ----
        for mkey, mname in BASELINES.items():
            ids = json.loads((exp1 / mkey / "subgroup_ids" / f"{ds}_cv{cv}_rep1_subgroups_ids.json").read_text())
            cands = []
            for key, sub in ids.items():
                if key == "test_indices" or len(sub["train"]) < MIN_SUPPORT:
                    continue
                sc = fold.score(sub["train"], sub["test"])
                cond = load_rule(exp1 / mkey / "subgroup_rules" / f"{ds}_cv{cv}_rep1_subgroups{key}_rules.csv")
                mism = None
                if cond is not None:
                    tr = condition_mask(fold.X_train, cond)
                    te = condition_mask(fold.X_test, cond)
                    want_tr = np.zeros(len(fold.y_train), bool); want_tr[sub["train"]] = True
                    want_te = np.zeros(len(fold.y_test), bool); want_te[sub["test"]] = True
                    mism = {"train": int((tr != want_tr).sum()), "test": int((te != want_te).sum())}
                    if mism["train"] or mism["test"]:
                        rep["notes"].append(f"{mname} fold {cv} subgroup {key}: rule differs from members "
                                            f"on {mism['train']} train / {mism['test']} test points")
                # Check re-scored KL against the committed Experiment1.csv
                ref = paper_exp1[(paper_exp1.method == mkey) & (paper_exp1.cv == cv)
                                 & (paper_exp1.subgroup_id == int(key))]
                if len(ref) != 1 or abs(float(ref.KL_train.iloc[0]) - sc["KL_train"]) > 1e-6:
                    rep["hard_failures"].append(f"{mname} fold {cv} subgroup {key}: KL differs from Experiment1.csv")
                cands.append({
                    "source_id": int(key),
                    "members": bitset(fold.global_mask(sub["train"], sub["test"])),
                    "boxes": [] if cond is None else [{"kind": "rule", "box": conditions_to_box(cond, d)}],
                    "rule_mismatch": mism,
                    "n_train": sc["n_train"], "n_test": sc["n_test"],
                    "KL_train": r6(sc["KL_train"]), "KL_test": r6(sc["KL_test"]),
                    "density": sc["density"],
                })
            choice = []
            for a in alphas_int:
                feasible = [i for i, c in enumerate(cands) if c["n_train"] >= max(a, MIN_SUPPORT)]
                best = max(feasible, key=lambda i: (cands[i]["KL_train"], -i)) if feasible else -1
                choice.append(best)
            subgroups_out[mname], choice_out[mname] = cands, choice

        # ---- AtomSD: GAP result per alpha, deduplicated ----
        uniq, choice = gap_series(fold, d, alphas, alphas_int, atomsd_runs, cv, "AtomSD", rep)
        kl_train_series = [0.0 if c < 0 else uniq[c]["KL_train"] for c in choice]
        for a, a_int, c in zip(alphas, alphas_int, choice):
            if a_int not in PAPER_ALPHAS:
                continue
            ref = paper_exp3[(paper_exp3.cv == cv) & (paper_exp3.alpha == a)]
            ours = 0.0 if c < 0 else (uniq[c]["KL_test"] or 0.0)
            if len(ref) and abs(float(ref.KL_test.iloc[0]) - ours) > 1e-5:
                paper_match = False
                rep["notes"].append(f"AtomSD fold {cv} alpha {a_int}: held-out KL {ours} "
                                    f"vs paper {float(ref.KL_test.iloc[0]):.6f}")
        subgroups_out["AtomSD"], choice_out["AtomSD"] = uniq, choice

        # ---- Exp 2: each baseline's subgroups refined by AtomSD (if available) ----
        refined_out = {}
        for mkey, mname in BASELINES.items():
            recs = exp2_runs.get(mkey)
            if not recs:
                continue
            r_uniq, r_choice = gap_series(fold, d, alphas, alphas_int, recs, cv, f"{mname} refined", rep)
            refined_out[mname] = {"subgroups": r_uniq, "choice": r_choice}
            # The original that Exp 2 starts from must be the one the page shows for the baseline
            for a, a_int, oc in zip(alphas, alphas_int, choice_out[mname]):
                rec = recs.get((cv, a))
                orig_ids = rec.get("train_subgroup_ids") if rec else None
                n_orig = len(orig_ids) if orig_ids else None
                n_page = subgroups_out[mname][oc]["n_train"] if oc >= 0 else None
                if rec is not None and n_orig != n_page:
                    rep["notes"].append(f"{mname} fold {cv} alpha {a_int}: Exp 2 original has {n_orig} training "
                                        f"points, page shows {n_page}")
            # Compare refined held-out KL with the paper's Exp 2 at its thresholds
            if paper_exp2 is not None:
                pe = paper_exp2[(paper_exp2.base == f"cdtree-{mkey}") & (paper_exp2.cv == cv)]
                for a, a_int, c in zip(alphas, alphas_int, r_choice):
                    if a_int not in PAPER_ALPHAS or c < 0:
                        continue
                    ref = pe[pe.alpha == a]
                    if len(ref) and np.isfinite(ref.KL_test.iloc[0]) and abs(float(ref.KL_test.iloc[0]) - (r_uniq[c]["KL_test"] or 0.0)) > 1e-5:
                        rep.setdefault("exp2_paper_diffs", []).append(
                            f"{mname} fold {cv} alpha {a_int}: refined held-out KL {r_uniq[c]['KL_test']} vs paper "
                            f"{float(ref.KL_test.iloc[0]):.6f}")

        # ---- Monotonicity of AtomSD's training KL; envelope if violated ----
        series = np.asarray(kl_train_series, dtype=float)
        suffix_best = np.maximum.accumulate(series[::-1])[::-1]
        violations = int(np.sum(series < suffix_best - 1e-9))
        envelope = None
        if violations:
            envelope = []
            for i in range(len(series)):
                j = i + int(np.argmax(series[i:] >= suffix_best[i] - 1e-12))
                envelope.append(choice[j])
            rep["notes"].append(f"AtomSD fold {cv}: training KL rises with alpha at {violations} of "
                                f"{len(series)} thresholds; envelope exported")
        rep.setdefault("monotonicity_violations", {})[cv] = violations

        for m in METHOD_ORDER:
            subs, ch = subgroups_out[m], choice_out[m]
            per_fold_kl[m][cv] = [None if c < 0 else subs[c]["KL_test"] for c in ch]

        folds_out[str(cv)] = {
            "n_train": int(len(fold.y_train)), "n_test": int(len(fold.y_test)),
            "overall_density": overall,
            "atoms": atoms, "atom_of": atom_of.tolist(),
            "subgroups": subgroups_out, "choice": choice_out,
            "atomsd_envelope": envelope,
            "refined": refined_out,
        }

    # ---- 3-fold reference means and the default fold ----
    reference = {m: [r6(table1_mean([per_fold_kl[m][cv][i] for cv in (1, 2, 3)])) for i in range(len(alphas))]
                 for m in METHOD_ORDER}
    paper_idx = [alphas_int.index(a) for a in PAPER_ALPHAS if a in alphas_int]
    fold_scores = {}
    for cv in (1, 2, 3):
        fold_scores[cv] = r6(sum(abs((per_fold_kl[m][cv][i] or 0.0) - (reference[m][i] or 0.0))
                                 for m in METHOD_ORDER for i in paper_idx))
    default_fold = min(fold_scores, key=lambda cv: (fold_scores[cv], cv))
    rep.update(default_fold=default_fold, fold_scores=fold_scores, paper_atomsd_match=paper_match,
               n_alphas=len(alphas))

    # ---- Embedding and display sample ----
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(X)
    tsne = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(Z)
    embedding = {"tsne": [[r6(a), r6(b)] for a, b in tsne]}
    try:
        import umap  # optional
        emb = umap.UMAP(n_components=2, random_state=0).fit_transform(Z)
        embedding["umap"] = [[r6(a), r6(b)] for a, b in emb]
    except ImportError:
        pass

    display_sample = None
    if meta["display_sample"] and n > meta["display_sample"]:
        rng = np.random.default_rng(0)
        display_sample = sorted(rng.choice(n, size=meta["display_sample"], replace=False).tolist())

    rep["seconds"] = round(time.time() - t0, 1)
    return {
        "dataset": ds, "title": meta["title"], "source": meta.get("source"),
        "features": features, "feature_desc": meta.get("feature_desc"),
        "target": meta["target"], "target_desc": meta.get("target_desc"),
        "n": n, "X": [r6_list(row) for row in X], "y": r6_list(y), "test_fold": test_fold.tolist(),
        "embedding": embedding, "display_sample": display_sample,
        "alphas": alphas_int, "paper_alphas": PAPER_ALPHAS, "methods": METHOD_ORDER,
        "min_support": MIN_SUPPORT,
        "reference": reference, "reference_source": "paper" if paper_match else "re-run",
        "default_fold": default_fold, "fold_scores": {str(k): v for k, v in fold_scores.items()},
        "folds": folds_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=["toxicity", "energy"])
    parser.add_argument("--runs", default=str(REPO_ROOT / "demo_runs"))
    parser.add_argument("--data_dir", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--exp3_dir", default="demo_{ds}", help="Exp 3 output folder name; {ds} = dataset")
    parser.add_argument("--exp2_dir", default="demo_{ds}", help="Exp 2 output folder name; {ds} = dataset")
    parser.add_argument("--out_dir", default=str(REPO_ROOT / "docs" / "data"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for ds in args.datasets:
        data = export_dataset(ds, args, report)
        path = out_dir / f"{ds}.json"
        path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
        report[ds]["bytes"] = path.stat().st_size
        r = report[ds]
        print(f"{ds}: {r['n_alphas']} thresholds, default fold {r['default_fold']} {r['fold_scores']}, "
              f"AtomSD matches paper: {r['paper_atomsd_match']}, "
              f"monotonicity violations per fold: {r['monotonicity_violations']}, "
              f"Exp 2 methods: {r.get('exp2_methods')}, Exp 2 paper diffs: {len(r.get('exp2_paper_diffs', []))}, "
              f"{r['bytes'] / 1e6:.2f} MB, {r['seconds']} s")
        for note in r["notes"][:20]:
            print(f"  note: {note}")
        if len(r["notes"]) > 20:
            print(f"  ... {len(r['notes']) - 20} more notes in the report")
        for fail in r["hard_failures"]:
            print(f"  FAIL: {fail}")

    report_path = Path(args.runs) / "export_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str))
    print(f"Wrote {report_path}")
    if any(r["hard_failures"] for r in report.values()):
        sys.exit("Export checks failed; see above.")


if __name__ == "__main__":
    main()
