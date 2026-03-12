"""
Ties together:
  - Existing pipeline: TTA weight learning + logit extraction
  - score_functions.py: THR, APS, RAPS
  - conformal_engine.py: score-agnostic calibration + per-sample evaluation
  - conditional_coverage.py: class-conditional, worst-slab, size-stratified
  - statistical_tests.py: paired bootstrap, Wilcoxon, Cohen's d, win rate

Experiment matrix:
  datasets   × models × seeds × methods × score_functions × alpha_values
  (3)          (1+)     (10)    (4)        (3)               (3)

The expensive part is model inference (logit extraction). Everything else
is pure numpy on cached logits. So the design:
  Phase A: extract + cache logits  (GPU, slow)
  Phase B: evaluate all combinations  (CPU, fast)
  Phase C: statistical tests + reports  (CPU, fast)

Usage:
    python unified_eval.py \\
        --data /path/to/imagenet/val \\
        --dataset imagenet \\
        --num_val 15000 --num_test 5000 \\
        --num_seeds 10 \\
        --alpha 0.01 0.05 0.1 \\
        --scores thr aps raps \\
        --methods all \\
        --save_dir results/imagenet_resnet50 \\
        --batch_size 64

    # Phase B only (from cached logits):
    python unified_eval.py --eval_only --save_dir results/imagenet_resnet50
"""

import os
import json
import time
import pickle
import argparse
import numpy as np
import torch
import torch.utils.data as tdata
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

from score_functions import make_score_function, PredictionResult
from conformal_engine import (
    ConformalEngine,
    extract_temperature,
    evaluate_all_scores,
)
from conditional_coverage import (
    ConditionalCoverageAnalyzer,
    compare_conditional_coverage,
    compute_confidence_scores,
)
from statistical_tests import (
    PairedMethodComparator,
    MultiSeedAggregator,
    compare_all_methods,
    holm_bonferroni,
)

from umtta_conformal import (
    learn_global_tta_weights,
    learn_umtta_parameters,
    get_tta_logits_dataset,
)


DEFAULT_METHODS = ["baseline", "tta_avg", "tta_learned", "umtta"]
DEFAULT_SCORES = ["thr", "aps", "raps"]
DEFAULT_ALPHAS = [0.01, 0.05, 0.1]
RAPS_K_REG = 5
RAPS_LAMBDA_REG = 0.01
NUM_AUGMENTATIONS = 3
TTA_LEARNING_EPOCHS = 10
TTA_LEARNING_LR = 0.01
TTA_SPLIT_RATIO = 0.2  # 20% of val for TTA learning


def extract_and_cache_logits(
    model: torch.nn.Module,
    validation_set: tdata.Dataset,
    test_set: tdata.Dataset,
    seed: int,
    save_dir: str,
    methods: List[str] = DEFAULT_METHODS,
    num_augmentations: int = NUM_AUGMENTATIONS,
    batch_size: int = 32,
    tta_epochs: int = TTA_LEARNING_EPOCHS,
    tta_lr: float = TTA_LEARNING_LR,
    tta_split_ratio: float = TTA_SPLIT_RATIO,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """
    Phase A: Extract TTA-transformed logits for all methods, cache to disk.

    For each seed, this:
      1. Splits validation into D_TTA + D_cal
      2. Learns theta_global on D_TTA
      3. Learns (w, b) for UM-TTA on D_TTA
      4. Extracts logits for all methods on D_cal and D_test
      5. Saves everything to save_dir/seed_{seed}/

    Args:
        model:            base model on CUDA.
        validation_set:   full validation dataset.
        test_set:         test dataset (disjoint from validation).
        seed:             random seed for this split.
        save_dir:         root directory for caching.
        methods:          list of method names to extract.
        num_augmentations: number of TTA augmentations.
        batch_size:       batch size for inference.
        tta_epochs:       epochs for TTA weight learning.
        tta_lr:           learning rate for TTA weight learning.
        tta_split_ratio:  fraction of validation for D_TTA.
        force_recompute:  if True, ignore cache and recompute.

    Returns:
        dict with paths to cached files and learned parameters.
    """
    seed_dir = os.path.join(save_dir, f"seed_{seed}")
    manifest_path = os.path.join(seed_dir, "manifest.json")

    # Check cache
    if not force_recompute and os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        # Verify all expected files exist
        all_exist = all(
            os.path.exists(os.path.join(seed_dir, v))
            for v in manifest.get("files", {}).values()
        )
        if all_exist:
            print(f"[Seed {seed}] Cache hit — loading from {seed_dir}")
            return manifest

    os.makedirs(seed_dir, exist_ok=True)
    print(f"\n{'=' * 70}")
    print(f"[Seed {seed}] Phase A: Extracting logits")
    print(f"{'=' * 70}")

    # Set seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    val_size = len(validation_set)
    tta_size = int(tta_split_ratio * val_size)
    cal_size = val_size - tta_size

    D_TTA, D_cal = tdata.random_split(
        validation_set, [tta_size, cal_size],
        generator=torch.Generator().manual_seed(seed),
    )
    print(f"  D_TTA: {len(D_TTA)}, D_cal: {len(D_cal)}, D_test: {len(test_set)}")

    theta_global = None
    w_umtta, b_umtta = None, None

    needs_learned = any(m in methods for m in ["tta_learned", "umtta"])
    if needs_learned:
        print(f"\n  Learning theta_global on D_TTA...")
        theta_global = learn_global_tta_weights(
            model, D_TTA, num_augmentations,
            num_epochs=tta_epochs, lr=tta_lr, batch_size=batch_size,
        )
        # Save theta_global
        torch.save(theta_global, os.path.join(seed_dir, "theta_global.pt"))

    if "umtta" in methods:
        assert theta_global is not None
        print(f"  Learning UM-TTA (w, b) on D_TTA...")
        w_umtta, b_umtta = learn_umtta_parameters(
            model, D_TTA, num_augmentations, theta_global,
            num_epochs=tta_epochs, lr=tta_lr, batch_size=batch_size,
        )
        with open(os.path.join(seed_dir, "umtta_params.json"), "w") as f:
            json.dump({"w": w_umtta, "b": b_umtta}, f)

    files = {}
    method_configs = {
        "baseline": {"tta_method": "none", "tta_params": None},
        "tta_avg":  {"tta_method": "avg",  "tta_params": None},
        "tta_learned": {
            "tta_method": "learned",
            "tta_params": {"theta_global": theta_global} if theta_global is not None else None,
        },
        "umtta": {
            "tta_method": "umtta",
            "tta_params": {
                "theta_global": theta_global,
                "w": w_umtta,
                "b": b_umtta,
            } if theta_global is not None else None,
        },
    }

    for method in methods:
        config = method_configs[method]
        print(f"\n  Extracting logits: {method}")

        t0 = time.time()

        # Calibration logits
        cal_logits_ds = get_tta_logits_dataset(
            model, D_cal, num_augmentations,
            tta_method=config["tta_method"],
            tta_params=config["tta_params"],
            batch_size=batch_size,
        )
        cal_path = f"{method}_cal.pt"
        torch.save({
            "logits": cal_logits_ds.tensors[0],
            "labels": cal_logits_ds.tensors[1],
        }, os.path.join(seed_dir, cal_path))

        # Test logits
        test_logits_ds = get_tta_logits_dataset(
            model, test_set, num_augmentations,
            tta_method=config["tta_method"],
            tta_params=config["tta_params"],
            batch_size=batch_size,
        )
        test_path = f"{method}_test.pt"
        torch.save({
            "logits": test_logits_ds.tensors[0],
            "labels": test_logits_ds.tensors[1],
        }, os.path.join(seed_dir, test_path))

        elapsed = time.time() - t0
        print(f"    Cached: {cal_path}, {test_path}  ({elapsed:.1f}s)")

        files[f"{method}_cal"] = cal_path
        files[f"{method}_test"] = test_path

    # Baseline: raw logits (~[-10, +10])
    # TTA methods: log(softmax(aggregated) + 1e-10) (~[-23, 0])
    # Each needs its own Platt temperature for correct calibration.
    temperatures = {}
    for method in methods:
        method_cal = torch.load(os.path.join(seed_dir, files[f"{method}_cal"]))
        method_cal_ds = tdata.TensorDataset(
            method_cal["logits"], method_cal["labels"]
        )
        T = extract_temperature(
            model, method_cal_ds, alpha=0.05, batch_size=batch_size,
        )
        temperatures[method] = float(T)
        print(f"  Temperature [{method}]: {T:.6f}")

    manifest = {
        "seed": seed,
        "val_size": val_size,
        "tta_size": tta_size,
        "cal_size": cal_size,
        "test_size": len(test_set),
        "temperature": temperatures.get("baseline", 1.0),
        "temperatures": temperatures,  # per-method temperatures
        "methods": methods,
        "files": files,
        "theta_global_path": "theta_global.pt" if theta_global is not None else None,
        "umtta_params_path": "umtta_params.json" if w_umtta is not None else None,
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"  Manifest saved: {manifest_path}")
    return manifest


def load_cached_logits(
    seed_dir: str, method: str, split: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load cached logits and labels from disk.

    Args:
        seed_dir: path to seed_N directory.
        method:   e.g. 'baseline', 'umtta'.
        split:    'cal' or 'test'.

    Returns:
        (logits, labels) as numpy arrays.
    """
    path = os.path.join(seed_dir, f"{method}_{split}.pt")
    data = torch.load(path, map_location="cpu")
    logits = data["logits"].numpy()
    labels = data["labels"].numpy().astype(int)
    return logits, labels


def recompute_temperatures(
    model: torch.nn.Module,
    save_dir: str,
    seeds: List[int],
    methods: List[str] = DEFAULT_METHODS,
    batch_size: int = 64,
):
    """
    """
    print(f"\n{'=' * 70}")
    print("RECOMPUTING PER-METHOD TEMPERATURES")
    print(f"{'=' * 70}")

    for seed in seeds:
        seed_dir = os.path.join(save_dir, f"seed_{seed}")
        manifest_path = os.path.join(seed_dir, "manifest.json")

        if not os.path.exists(manifest_path):
            print(f"[Seed {seed}] No manifest found, skipping")
            continue

        with open(manifest_path, "r") as f:
            manifest = json.load(f)

        seed_methods = manifest.get("methods", methods)
        temperatures = {}

        for method in seed_methods:
            cal_path = os.path.join(seed_dir, f"{method}_cal.pt")
            if not os.path.exists(cal_path):
                print(f"  [Seed {seed}] {method}_cal.pt not found, skipping")
                continue

            cal_data = torch.load(cal_path, map_location="cpu")
            cal_ds = tdata.TensorDataset(cal_data["logits"], cal_data["labels"])
            T = extract_temperature(model, cal_ds, alpha=0.05, batch_size=batch_size)
            temperatures[method] = float(T)

        # Update manifest
        manifest["temperatures"] = temperatures
        manifest["temperature"] = temperatures.get("baseline", 1.0)

        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

        print(f"  [Seed {seed}] Temperatures: " +
              ", ".join(f"{m}={T:.4f}" for m, T in temperatures.items()))

    print(f"\n✓ Manifests updated. Run --eval_only for Phase B+C.\n")


def run_phase_b(
    save_dir: str,
    seeds: List[int],
    methods: List[str] = DEFAULT_METHODS,
    score_names: List[str] = DEFAULT_SCORES,
    alpha_values: List[float] = DEFAULT_ALPHAS,
    num_classes: int = 1000,
    k_reg: int = RAPS_K_REG,
    lambda_reg: float = RAPS_LAMBDA_REG,
    verbose: bool = True,
) -> Dict:
    """
    Phase B: Run all score functions × alphas × methods from cached logits.

    Produces per-sample PredictionResult + conditional coverage analysis
    for every combination. Pure numpy, no GPU needed.

    Args:
        save_dir:     root results directory.
        seeds:        list of seed indices to evaluate.
        methods:      methods to evaluate.
        score_names:  score functions to use.
        alpha_values: miscoverage levels.
        num_classes:  number of classes in the dataset.
        k_reg:        RAPS k_reg parameter.
        lambda_reg:   RAPS lambda parameter.
        verbose:      print progress.

    Returns:
        Nested dict: results[seed][method][score][alpha] = {
            'result': PredictionResult,
            'summary': dict,
            'conditional': dict (from full_report),
            'confidence_scores': np.ndarray,
        }
    """
    all_results = {}

    for seed in seeds:
        seed_dir = os.path.join(save_dir, f"seed_{seed}")
        manifest_path = os.path.join(seed_dir, "manifest.json")

        with open(manifest_path, "r") as f:
            manifest = json.load(f)

        temperatures = manifest.get("temperatures", None)
        if temperatures is None:
            single_temp = manifest["temperature"]
            temperatures = {m: single_temp for m in methods}
            print(f"  WARNING: Using single temperature {single_temp:.6f} for all methods")
            print(f"  Re-run Phase A to get per-method temperatures.")

        if verbose:
            print(f"\n{'=' * 70}")
            print(f"[Seed {seed}] Phase B: Evaluating "
                  f"({len(methods)} methods × {len(score_names)} scores "
                  f"× {len(alpha_values)} alphas)")
            for m in methods:
                T = temperatures.get(m, temperatures.get("baseline", 1.0))
                print(f"  Temperature [{m}]: {T:.6f}")
            print(f"{'=' * 70}")

        seed_results = {}

        for method in methods:
            method_temp = temperatures.get(method, temperatures.get("baseline", 1.0))

            if verbose:
                print(f"\n  Method: {method}  (T={method_temp:.6f})")

            # Load cached logits
            cal_logits, cal_labels = load_cached_logits(seed_dir, method, "cal")
            test_logits, test_labels = load_cached_logits(seed_dir, method, "test")

            # Compute confidence scores with this method's temperature
            confidence_scores = compute_confidence_scores(
                test_logits, temperature=method_temp,
            )

            method_results = {}

            for score_name in score_names:
                score_fn = make_score_function(
                    score_name,
                    randomized=True,
                    allow_zero_sets=False,
                    k_reg=k_reg,
                    lambda_reg=lambda_reg,
                )

                score_results = {}

                for alpha in alpha_values:
                    engine = ConformalEngine(
                        score_fn, alpha=alpha, temperature=method_temp,
                    )
                    engine.calibrate(cal_logits, cal_labels)
                    result = engine.evaluate(test_logits, test_labels)
                    summary = engine.summary(result)

                    # Conditional coverage analysis
                    analyzer = ConditionalCoverageAnalyzer(
                        prediction_sets=result.prediction_sets,
                        set_sizes=result.set_sizes,
                        covered=result.covered,
                        true_labels=test_labels,
                        num_classes=num_classes,
                        alpha=alpha,
                    )
                    cond_report = analyzer.full_report(
                        confidence_scores=confidence_scores,
                        verbose=False,
                    )

                    score_results[alpha] = {
                        "result": result,
                        "summary": summary,
                        "conditional": cond_report,
                        "confidence_scores": confidence_scores,
                        "qhat": engine.qhat,
                    }

                    if verbose:
                        cc = cond_report["class_conditional"]
                        ws = cond_report["worst_slab_confidence"]
                        print(f"    {score_name:>5} α={alpha}: "
                              f"size={summary['mean_set_size']:.2f}, "
                              f"cov={summary['marginal_coverage']:.4f}, "
                              f"worst_cc={cc.worst_coverage:.4f}, "
                              f"worst_slab={ws.worst_slab_coverage:.4f}")

                method_results[score_name] = score_results

            seed_results[method] = method_results

        all_results[seed] = seed_results

    return all_results


def run_phase_c(
    all_results: Dict,
    seeds: List[int],
    methods: List[str] = DEFAULT_METHODS,
    score_names: List[str] = DEFAULT_SCORES,
    alpha_values: List[float] = DEFAULT_ALPHAS,
    target_method: str = "umtta",
    n_bootstrap: int = 10000,
    bootstrap_seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """
    Phase C: Statistical significance tests and cross-method reports.

    For each (score_function, alpha):
      1. Single-seed paired comparisons (all baselines vs target_method)
      2. Multi-seed aggregation with pooled tests
      3. Holm-Bonferroni correction
      4. Cross-method conditional coverage comparison

    Args:
        all_results:   output of run_phase_b().
        seeds:         list of seeds.
        methods:       methods to compare.
        score_names:   score functions.
        alpha_values:  miscoverage levels.
        target_method: method to compare against (UM-TTA).
        n_bootstrap:   bootstrap samples.
        bootstrap_seed: seed for reproducibility.
        verbose:       print reports.

    Returns:
        Nested dict: stats[score][alpha] = {
            'multi_seed': {baseline: MultiSeedReport, ...},
            'single_seed': {seed: {baseline: PairedComparisonReport, ...}, ...},
            'all_methods': compare_all_methods output (pooled across seeds),
            'conditional_comparison': compare_conditional_coverage output,
        }
    """
    stats = {}
    baseline_methods = [m for m in methods if m != target_method]

    for score_name in score_names:
        score_stats = {}

        for alpha in alpha_values:
            if verbose:
                print(f"\n{'#' * 75}")
                print(f"# PHASE C: {score_name.upper()} | α = {alpha}")
                print(f"{'#' * 75}")

            alpha_stats = {
                "multi_seed": {},
                "single_seed": {},
            }

            for bname in baseline_methods:
                agg = MultiSeedAggregator(name_a=bname, name_b=target_method)

                for seed in seeds:
                    res_b = all_results[seed][bname][score_name][alpha]
                    res_t = all_results[seed][target_method][score_name][alpha]

                    agg.add_seed(
                        seed=seed,
                        sizes_a=res_b["result"].set_sizes,
                        sizes_b=res_t["result"].set_sizes,
                        coverage_a=res_b["summary"]["marginal_coverage"],
                        coverage_b=res_t["summary"]["marginal_coverage"],
                    )

                multi_report = agg.report(
                    n_bootstrap=n_bootstrap,
                    bootstrap_seed=bootstrap_seed,
                    verbose=verbose,
                )
                alpha_stats["multi_seed"][bname] = multi_report

            for seed in seeds:
                seed_comps = {}
                for bname in baseline_methods:
                    res_b = all_results[seed][bname][score_name][alpha]
                    res_t = all_results[seed][target_method][score_name][alpha]

                    comp = PairedMethodComparator(
                        sizes_a=res_b["result"].set_sizes,
                        sizes_b=res_t["result"].set_sizes,
                        name_a=bname,
                        name_b=target_method,
                    )
                    report = comp.full_report(
                        n_bootstrap=n_bootstrap,
                        bootstrap_seed=bootstrap_seed,
                        verbose=False,
                    )
                    seed_comps[bname] = report

                alpha_stats["single_seed"][seed] = seed_comps

            pooled_sizes = {}
            for method in methods:
                pooled = np.concatenate([
                    all_results[seed][method][score_name][alpha]["result"].set_sizes
                    for seed in seeds
                ])
                pooled_sizes[method] = pooled

            alpha_stats["all_methods"] = compare_all_methods(
                pooled_sizes,
                target_method=target_method,
                n_bootstrap=n_bootstrap,
                bootstrap_seed=bootstrap_seed,
                verbose=verbose,
            )

            last_seed = seeds[-1]
            cond_by_method = {}
            for method in methods:
                cond_by_method[method] = \
                    all_results[last_seed][method][score_name][alpha]["conditional"]

            alpha_stats["conditional_comparison"] = compare_conditional_coverage(
                cond_by_method, alpha=alpha, verbose=verbose,
            )

            score_stats[alpha] = alpha_stats

        stats[score_name] = score_stats

    return stats


def save_phase_b_results(
    all_results: Dict,
    save_dir: str,
    seeds: List[int],
    methods: List[str],
    score_names: List[str],
    alpha_values: List[float],
):
    """
    Save Phase B results to disk in a serializable format.

    Saves per-sample set sizes and coverage arrays (not full prediction sets,
    which are large). Full prediction sets can be reconstructed from logits.
    """
    eval_dir = os.path.join(save_dir, "evaluations")
    os.makedirs(eval_dir, exist_ok=True)

    for seed in seeds:
        for method in methods:
            for score_name in score_names:
                for alpha in alpha_values:
                    entry = all_results[seed][method][score_name][alpha]
                    result = entry["result"]
                    summary = entry["summary"]
                    cc = entry["conditional"]["class_conditional"]
                    ws = entry["conditional"]["worst_slab_confidence"]
                    ss = entry["conditional"]["size_stratified"]

                    save_data = {
                        "seed": seed,
                        "method": method,
                        "score": score_name,
                        "alpha": alpha,
                        "summary": summary,
                        "set_sizes": result.set_sizes,
                        "covered": result.covered,
                        "qhat": entry["qhat"],
                        # Conditional coverage summaries
                        "class_conditional": {
                            "mean": cc.mean_coverage,
                            "worst": cc.worst_coverage,
                            "worst_class": cc.worst_class,
                            "std": cc.std_coverage,
                            "median": cc.median_coverage,
                            "fraction_below_target": cc.fraction_below_target,
                            "per_class_coverage": cc.per_class_coverage,
                        },
                        "worst_slab": {
                            "coverage": ws.worst_slab_coverage,
                            "violation": ws.max_slab_violation,
                            "slab_coverages": ws.slab_coverages,
                            "slab_counts": ws.slab_counts,
                        },
                        "size_stratified": {
                            "coverage": ss.worst_stratum_coverage,
                            "violation": ss.max_violation,
                            "strata_coverages": ss.strata_coverages,
                            "strata_counts": ss.strata_counts,
                        },
                    }

                    fname = f"s{seed}_{method}_{score_name}_a{alpha}.pkl"
                    with open(os.path.join(eval_dir, fname), "wb") as f:
                        pickle.dump(save_data, f)

    print(f"Phase B results saved to {eval_dir}")


class NumpySafeEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, (np.bool_,)):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def save_phase_c_summary(stats: Dict, save_dir: str):
    """
    Save Phase C statistical test summaries as JSON-serializable tables.
    """
    summary_dir = os.path.join(save_dir, "statistical_tests")
    os.makedirs(summary_dir, exist_ok=True)

    for score_name, score_stats in stats.items():
        for alpha, alpha_stats in score_stats.items():
            # Multi-seed summary table
            rows = []
            for bname, ms_report in alpha_stats["multi_seed"].items():
                pc = ms_report.pooled_comparison
                rows.append({
                    "baseline": bname,
                    "mean_delta": float(pc.bootstrap.mean_delta),
                    "ci_lower": float(pc.bootstrap.ci_lower),
                    "ci_upper": float(pc.bootstrap.ci_upper),
                    "bootstrap_p": float(pc.bootstrap.p_value),
                    "wilcoxon_p": float(pc.wilcoxon.p_value),
                    "cohens_d": float(pc.effect_size.cohens_d),
                    "effect_magnitude": str(pc.effect_size.magnitude),
                    "pct_improvement": float(pc.effect_size.pct_improvement),
                    "win_rate": float(pc.win_rate.win_rate),
                    "n_seeds": int(ms_report.n_seeds),
                    "seed_t_pvalue": float(ms_report.seed_level_t_pvalue),
                    "significant_005": bool(pc.bootstrap.significant),
                })

            fname = f"{score_name}_a{alpha}_summary.json"
            with open(os.path.join(summary_dir, fname), "w") as f:
                json.dump(rows, f, indent=2, cls=NumpySafeEncoder)

    print(f"Phase C summaries saved to {summary_dir}")

def generate_main_table(
    all_results: Dict,
    stats: Dict,
    seeds: List[int],
    methods: List[str],
    score_names: List[str],
    alpha_values: List[float],
    target_method: str = "umtta",
):
    """
    Generate the main results table for the paper.

    For each (score, alpha): method, mean_size ± std, coverage,
    Δ vs UM-TTA, p-value, Cohen's d, win rate.
    """
    print("\n" + "=" * 100)
    print("MAIN RESULTS TABLE (for paper)")
    print("=" * 100)

    for score_name in score_names:
        for alpha in alpha_values:
            print(f"\n{'─' * 100}")
            print(f"Score: {score_name.upper()}  |  α = {alpha}  |  "
                  f"Target coverage = {1-alpha:.2f}")
            print(f"{'─' * 100}")
            print(f"  {'Method':<15} {'Size':>18} {'Cov':>8} "
                  f"{'Δ size':>8} {'p-val':>10} {'d':>7} {'Win%':>7}")
            print(f"  {'─' * 90}")

            # Compute per-seed mean sizes for each method
            for method in methods:
                per_seed_sizes = []
                per_seed_covs = []
                for seed in seeds:
                    s = all_results[seed][method][score_name][alpha]["summary"]
                    per_seed_sizes.append(s["mean_set_size"])
                    per_seed_covs.append(s["marginal_coverage"])

                mean_size = np.mean(per_seed_sizes)
                std_size = np.std(per_seed_sizes, ddof=1) if len(seeds) > 1 else 0.0
                mean_cov = np.mean(per_seed_covs)

                # Stats vs target
                if method != target_method and \
                   score_name in stats and alpha in stats[score_name]:
                    ms = stats[score_name][alpha]["multi_seed"].get(method)
                    if ms is not None:
                        pc = ms.pooled_comparison
                        delta = pc.bootstrap.mean_delta
                        p_val = pc.bootstrap.p_value
                        d = pc.effect_size.cohens_d
                        wr = pc.win_rate.win_rate
                        stars = _stars(p_val)
                        print(f"  {method:<15} "
                              f"{mean_size:>7.2f} ± {std_size:<7.2f} "
                              f"{mean_cov:>8.4f} "
                              f"{delta:>+8.3f} "
                              f"{p_val:>9.4f}{stars:>2} "
                              f"{d:>+7.3f} "
                              f"{wr:>6.1%}")
                    else:
                        print(f"  {method:<15} "
                              f"{mean_size:>7.2f} ± {std_size:<7.2f} "
                              f"{mean_cov:>8.4f}")
                else:
                    print(f"  {method:<15} "
                          f"{mean_size:>7.2f} ± {std_size:<7.2f} "
                          f"{mean_cov:>8.4f} "
                          f"{'(ref)':>8}")

    print(f"\n{'=' * 100}\n")


def generate_conditional_coverage_table(
    all_results: Dict,
    seeds: List[int],
    methods: List[str],
    score_names: List[str],
    alpha_values: List[float],
):
    """
    Generate conditional coverage summary table (EXP-1 main result).
    """
    print("\n" + "=" * 110)
    print("CONDITIONAL COVERAGE TABLE (EXP-1)")
    print("=" * 110)

    for score_name in score_names:
        for alpha in alpha_values:
            print(f"\n{'─' * 110}")
            print(f"Score: {score_name.upper()}  |  α = {alpha}")
            print(f"{'─' * 110}")
            print(f"  {'Method':<15} {'Marg Cov':>9} {'Mean CC':>9} "
                  f"{'Worst CC':>10} {'Std CC':>8} {'%<target':>9} "
                  f"{'W-Slab':>8} {'W-Size':>8}")
            print(f"  {'─' * 95}")

            for method in methods:
                # Average conditional coverage across seeds
                mean_covs, worst_covs, std_covs = [], [], []
                frac_belows, wslab_covs, wsize_covs = [], [], []
                marg_covs = []

                for seed in seeds:
                    entry = all_results[seed][method][score_name][alpha]
                    cc = entry["conditional"]["class_conditional"]
                    ws = entry["conditional"]["worst_slab_confidence"]
                    ss = entry["conditional"]["size_stratified"]

                    marg_covs.append(entry["summary"]["marginal_coverage"])
                    mean_covs.append(cc.mean_coverage)
                    worst_covs.append(cc.worst_coverage)
                    std_covs.append(cc.std_coverage)
                    frac_belows.append(cc.fraction_below_target)
                    wslab_covs.append(ws.worst_slab_coverage)
                    wsize_covs.append(ss.worst_stratum_coverage)

                print(f"  {method:<15} "
                      f"{np.mean(marg_covs):>9.4f} "
                      f"{np.mean(mean_covs):>9.4f} "
                      f"{np.mean(worst_covs):>10.4f} "
                      f"{np.mean(std_covs):>8.4f} "
                      f"{np.mean(frac_belows):>8.1%} "
                      f"{np.mean(wslab_covs):>8.4f} "
                      f"{np.mean(wsize_covs):>8.4f}")

    print(f"\n{'=' * 110}\n")


def _stars(p: float) -> str:
    if p < 0.001: return "***"
    elif p < 0.01: return "**"
    elif p < 0.05: return "*"
    return ""


def run_full_pipeline(
    model: torch.nn.Module,
    validation_set: tdata.Dataset,
    test_set: tdata.Dataset,
    save_dir: str,
    num_classes: int = 1000,
    seeds: Optional[List[int]] = None,
    methods: List[str] = DEFAULT_METHODS,
    score_names: List[str] = DEFAULT_SCORES,
    alpha_values: List[float] = DEFAULT_ALPHAS,
    batch_size: int = 32,
    n_bootstrap: int = 10000,
    force_recompute: bool = False,
    verbose: bool = True,
) -> Tuple[Dict, Dict]:
    """
    Run the complete EXP-1 + EXP-2 + EXP-3 pipeline.

    Args:
        model:           base model on CUDA.
        validation_set:  validation dataset.
        test_set:        test dataset.
        save_dir:        root directory for all results.
        num_classes:     number of classes.
        seeds:           list of random seeds (default: 0..9).
        methods:         methods to evaluate.
        score_names:     score functions to use.
        alpha_values:    miscoverage levels.
        batch_size:      batch size for inference.
        n_bootstrap:     bootstrap samples for statistical tests.
        force_recompute: bypass logit cache.
        verbose:         print everything.

    Returns:
        (all_results, stats) — Phase B and Phase C outputs.
    """
    if seeds is None:
        seeds = list(range(10))

    os.makedirs(save_dir, exist_ok=True)

    # Save experiment config
    config = {
        "num_classes": num_classes,
        "seeds": seeds,
        "methods": methods,
        "score_names": score_names,
        "alpha_values": alpha_values,
        "batch_size": batch_size,
        "n_bootstrap": n_bootstrap,
        "raps_k_reg": RAPS_K_REG,
        "raps_lambda_reg": RAPS_LAMBDA_REG,
        "num_augmentations": NUM_AUGMENTATIONS,
        "tta_epochs": TTA_LEARNING_EPOCHS,
        "tta_lr": TTA_LEARNING_LR,
        "tta_split_ratio": TTA_SPLIT_RATIO,
    }
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    import gc

    drive_checkpoint_dir = None
    if os.path.isdir("/content/drive/MyDrive"):
        drive_checkpoint_dir = os.path.join(
            "/content/drive/MyDrive",
            f"umtta_checkpoint_{os.path.basename(save_dir)}",
        )
        os.makedirs(drive_checkpoint_dir, exist_ok=True)
        print(f"  Checkpoints → {drive_checkpoint_dir}")
    else:
        print("  WARNING: Google Drive not mounted. No crash recovery.")

    all_results = {}
    completed_seeds = set()

    if drive_checkpoint_dir:
        for seed in seeds:
            ckpt_path = os.path.join(drive_checkpoint_dir, f"seed_{seed}.pkl")
            if os.path.exists(ckpt_path):
                try:
                    with open(ckpt_path, "rb") as f:
                        all_results[seed] = pickle.load(f)
                    completed_seeds.add(seed)
                    print(f"  [Seed {seed}] ✓ Restored from checkpoint")
                except Exception as e:
                    print(f"  [Seed {seed}] ✗ Checkpoint corrupt: {e}")

    remaining_seeds = [s for s in seeds if s not in completed_seeds]
    if completed_seeds:
        print(f"\n  Completed: {sorted(completed_seeds)}")
        print(f"  Remaining: {remaining_seeds}")

    print("# PHASE A+B: STREAMING EXTRACT & EVALUATE")
    print(f"# {len(remaining_seeds)}/{len(seeds)} seeds remaining × "
          f"{len(methods)} methods × {len(score_names)} scores × "
          f"{len(alpha_values)} alphas")
    print("#" * 75)

    for seed in remaining_seeds:
        seed_t0 = time.time()
        print(f"\n{'=' * 70}")
        print(f"[Seed {seed}] Streaming Phase A+B")
        print(f"{'=' * 70}")

        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        val_size = len(validation_set)
        tta_size = int(TTA_SPLIT_RATIO * val_size)
        cal_size = val_size - tta_size

        D_TTA, D_cal = tdata.random_split(
            validation_set, [tta_size, cal_size],
            generator=torch.Generator().manual_seed(seed),
        )
        print(f"  D_TTA: {len(D_TTA)}, D_cal: {len(D_cal)}, D_test: {len(test_set)}")

        theta_global = None
        w_umtta, b_umtta = None, None

        needs_learned = any(m in methods for m in ["tta_learned", "umtta"])
        if needs_learned:
            print(f"\n  Learning theta_global on D_TTA...")
            theta_global = learn_global_tta_weights(
                model, D_TTA, NUM_AUGMENTATIONS,
                num_epochs=TTA_LEARNING_EPOCHS,
                lr=TTA_LEARNING_LR,
                batch_size=batch_size,
            )

        if "umtta" in methods and theta_global is not None:
            print(f"  Learning UM-TTA (w, b)...")
            w_umtta, b_umtta = learn_umtta_parameters(
                model, D_TTA, NUM_AUGMENTATIONS, theta_global,
                num_epochs=TTA_LEARNING_EPOCHS,
                lr=TTA_LEARNING_LR,
                batch_size=batch_size,
            )

        seed_dir = os.path.join(save_dir, f"seed_{seed}")
        os.makedirs(seed_dir, exist_ok=True)
        if theta_global is not None:
            torch.save(theta_global, os.path.join(seed_dir, "theta_global.pt"))
        if w_umtta is not None:
            with open(os.path.join(seed_dir, "umtta_params.json"), "w") as f:
                json.dump({"w": w_umtta, "b": b_umtta}, f)

        method_configs = {
            "baseline": {"tta_method": "none", "tta_params": None},
            "tta_avg":  {"tta_method": "avg",  "tta_params": None},
            "tta_learned": {
                "tta_method": "learned",
                "tta_params": {"theta_global": theta_global} if theta_global is not None else None,
            },
            "umtta": {
                "tta_method": "umtta",
                "tta_params": {
                    "theta_global": theta_global, "w": w_umtta, "b": b_umtta,
                } if theta_global is not None else None,
            },
        }

        seed_results = {}

        for method in methods:
            cfg = method_configs[method]
            print(f"\n  [{method}] Extracting logits...")
            t0 = time.time()

            cal_ds = get_tta_logits_dataset(
                model, D_cal, NUM_AUGMENTATIONS,
                tta_method=cfg["tta_method"],
                tta_params=cfg["tta_params"],
                batch_size=batch_size,
            )
            cal_logits = cal_ds.tensors[0].numpy()
            cal_labels = cal_ds.tensors[1].numpy().astype(int)
            del cal_ds

            test_ds = get_tta_logits_dataset(
                model, test_set, NUM_AUGMENTATIONS,
                tta_method=cfg["tta_method"],
                tta_params=cfg["tta_params"],
                batch_size=batch_size,
            )
            test_logits = test_ds.tensors[0].numpy()
            test_labels = test_ds.tensors[1].numpy().astype(int)
            del test_ds

            elapsed = time.time() - t0
            print(f"    Extracted ({elapsed:.1f}s, "
                  f"cal: {cal_logits.nbytes/1e6:.0f}MB, "
                  f"test: {test_logits.nbytes/1e6:.0f}MB in RAM)")

            cal_ds_temp = tdata.TensorDataset(
                torch.from_numpy(cal_logits),
                torch.from_numpy(cal_labels).long(),
            )
            method_temp = float(extract_temperature(
                model, cal_ds_temp, alpha=0.05, batch_size=batch_size,
            ))
            del cal_ds_temp
            print(f"    Temperature: {method_temp:.6f}")

            confidence_scores = compute_confidence_scores(
                test_logits, temperature=method_temp,
            )

            method_results = {}
            for score_name in score_names:
                score_fn = make_score_function(
                    score_name, randomized=True, allow_zero_sets=False,
                    k_reg=RAPS_K_REG, lambda_reg=RAPS_LAMBDA_REG,
                )
                score_results = {}

                for alpha in alpha_values:
                    engine = ConformalEngine(
                        score_fn, alpha=alpha, temperature=method_temp,
                    )
                    engine.calibrate(cal_logits, cal_labels)
                    result = engine.evaluate(test_logits, test_labels)
                    summary = engine.summary(result)

                    analyzer = ConditionalCoverageAnalyzer(
                        prediction_sets=result.prediction_sets,
                        set_sizes=result.set_sizes,
                        covered=result.covered,
                        true_labels=test_labels,
                        num_classes=num_classes,
                        alpha=alpha,
                    )
                    cond_report = analyzer.full_report(
                        confidence_scores=confidence_scores,
                        verbose=False,
                    )

                    from types import SimpleNamespace
                    slim_result = SimpleNamespace(
                        set_sizes=result.set_sizes,   # np.array (n_test,) 
                        covered=result.covered,        # np.array (n_test,) 
                    )
                    del result

                    score_results[alpha] = {
                        "result": slim_result,
                        "summary": summary,
                        "conditional": cond_report,
                        "confidence_scores": confidence_scores,
                        "qhat": engine.qhat,
                    }

                    if verbose:
                        cc = cond_report["class_conditional"]
                        ws = cond_report["worst_slab_confidence"]
                        print(f"    {score_name:>5} α={alpha}: "
                              f"size={summary['mean_set_size']:.2f}, "
                              f"cov={summary['marginal_coverage']:.4f}, "
                              f"worst_cc={cc.worst_coverage:.4f}, "
                              f"w_slab={ws.worst_slab_coverage:.4f}")

                method_results[score_name] = score_results
            seed_results[method] = method_results

            del cal_logits, cal_labels, test_logits, test_labels
            del confidence_scores
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        all_results[seed] = seed_results
        seed_elapsed = time.time() - seed_t0
        print(f"\n  [Seed {seed}] ✓ Done in {seed_elapsed/60:.1f} min")

        if drive_checkpoint_dir:
            ckpt_path = os.path.join(drive_checkpoint_dir, f"seed_{seed}.pkl")
            with open(ckpt_path, "wb") as f:
                pickle.dump(seed_results, f)
            print(f"  💾 Checkpointed to {ckpt_path}")

        gc.collect()

    print(f"\n{'=' * 70}")
    print(f"All {len(seeds)} seeds complete.")
    print(f"{'=' * 70}")

    save_phase_b_results(
        all_results, save_dir, seeds, methods, score_names, alpha_values,
    )

    print("\n" + "#" * 75)
    print("# PHASE C: STATISTICAL TESTS")
    print("#" * 75)

    stats = run_phase_c(
        all_results=all_results,
        seeds=seeds,
        methods=methods,
        score_names=score_names,
        alpha_values=alpha_values,
        n_bootstrap=n_bootstrap,
        verbose=verbose,
    )

    # Save Phase C
    save_phase_c_summary(stats, save_dir)

    print("\n" + "#" * 75)
    print("# PAPER TABLES")
    print("#" * 75)

    generate_main_table(
        all_results, stats, seeds, methods, score_names, alpha_values,
    )
    generate_conditional_coverage_table(
        all_results, seeds, methods, score_names, alpha_values,
    )

    return all_results, stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="UM-TTA Unified Evaluation Framework (EXP-1 + EXP-2 + EXP-3)",
    )

    # Data
    parser.add_argument("--data", type=str, required=True,
                        help="Path to dataset (ImageNet val, iNat root, CUB root)")
    parser.add_argument("--dataset", type=str, default="imagenet",
                        choices=["imagenet", "inaturalist", "cubirds"])
    parser.add_argument("--num_val", type=int, default=15000,
                        help="Validation set size (D_TTA + D_cal)")
    parser.add_argument("--num_test", type=int, default=5000,
                        help="Test set size")

    # Experiment
    parser.add_argument("--num_seeds", type=int, default=10,
                        help="Number of random seeds/splits")
    parser.add_argument("--alpha", type=float, nargs="+",
                        default=[0.01, 0.05, 0.1],
                        help="Miscoverage levels")
    parser.add_argument("--scores", type=str, nargs="+",
                        default=["thr", "aps", "raps"],
                        help="Score functions to evaluate")
    parser.add_argument("--methods", type=str, nargs="+",
                        default=["baseline", "tta_avg", "tta_learned", "umtta"],
                        help="Methods to evaluate")

    # Compute
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    parser.add_argument("--seed_start", type=int, default=0,
                        help="Starting seed index")

    # Output
    parser.add_argument("--save_dir", type=str, default="results/experiment",
                        help="Root directory for results")
    parser.add_argument("--force_recompute", action="store_true",
                        help="Ignore cached logits")

    # Phase selection
    parser.add_argument("--eval_only", action="store_true",
                        help="Skip Phase A (logit extraction), run B+C only")
    parser.add_argument("--phase_a_only", action="store_true",
                        help="Run Phase A only (logit extraction)")
    parser.add_argument("--recompute_temps", action="store_true",
                        help="Re-extract per-method temperatures from cached logits, "
                             "then run Phase B+C. Does NOT re-extract logits.")

    return parser


def load_dataset_and_model(args) -> Tuple[torch.nn.Module, tdata.Dataset, int]:
    """
    Load model and dataset based on args. Returns (model, full_dataset, num_classes).
    """
    import torchvision
    import torchvision.transforms as transforms

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    if args.dataset == "imagenet":
        print("Loading ResNet-50 (ImageNet pretrained)...")
        model = torchvision.models.resnet50(pretrained=True).cuda()
        model.eval()
        full_dataset = torchvision.datasets.ImageFolder(args.data, transform)
        num_classes = 1000

    elif args.dataset == "inaturalist":
        print("Loading ResNet-50 (iNaturalist)...")
        model = torchvision.models.resnet50(pretrained=False, num_classes=10000)
        checkpoint = torch.load(
            "inat2021_supervised_large_from_scratch.pth.tar",
            map_location="cuda",
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model = model.cuda()
        model.eval()

        from inat_dataset import iNaturalistDataset
        full_dataset = iNaturalistDataset(
            root_dir=args.data,
            json_file=os.path.join(args.data, "val.json"),
            transform=transform,
        )
        num_classes = 10000

    elif args.dataset == "cubirds":
        print("Loading ResNet-50 (CUB-Birds)...")
        model = torchvision.models.resnet50(pretrained=False, num_classes=200)
        checkpoint = torch.load("resnet50_cub.pth", map_location="cuda")
        if isinstance(checkpoint, dict):
            key = "model_state_dict" if "model_state_dict" in checkpoint \
                else "state_dict" if "state_dict" in checkpoint \
                else None
            model.load_state_dict(checkpoint[key] if key else checkpoint)
        else:
            model.load_state_dict(checkpoint)
        model = model.cuda()
        model.eval()
        full_dataset = torchvision.datasets.ImageFolder(args.data, transform)
        num_classes = 200

    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    print(f"  Dataset: {len(full_dataset)} images, {num_classes} classes")
    return model, full_dataset, num_classes


def main():
    parser = build_parser()
    args = parser.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))
    print(f"Seeds: {seeds}")
    print(f"Save dir: {args.save_dir}")

    # Phase B+C only (from cached logits)
    if args.eval_only:
        print("\n[eval_only mode] Skipping Phase A, running Phase B + C...")

        # Read num_classes from config
        config_path = os.path.join(args.save_dir, "config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                config = json.load(f)
            num_classes = config.get("num_classes", 1000)
        else:
            num_classes = 1000
            print(f"  Warning: config.json not found, assuming {num_classes} classes")

        all_results = run_phase_b(
            save_dir=args.save_dir,
            seeds=seeds,
            methods=args.methods,
            score_names=args.scores,
            alpha_values=args.alpha,
            num_classes=num_classes,
        )

        stats = run_phase_c(
            all_results=all_results,
            seeds=seeds,
            methods=args.methods,
            score_names=args.scores,
            alpha_values=args.alpha,
            n_bootstrap=args.n_bootstrap,
        )

        save_phase_b_results(
            all_results, args.save_dir, seeds,
            args.methods, args.scores, args.alpha,
        )
        save_phase_c_summary(stats, args.save_dir)

        generate_main_table(
            all_results, stats, seeds,
            args.methods, args.scores, args.alpha,
        )
        generate_conditional_coverage_table(
            all_results, seeds,
            args.methods, args.scores, args.alpha,
        )
        return

    if args.recompute_temps:
        print("\n[recompute_temps mode] Re-extracting per-method temperatures...")
        model, full_dataset, num_classes = load_dataset_and_model(args)

        recompute_temperatures(
            model=model,
            save_dir=args.save_dir,
            seeds=seeds,
            methods=args.methods,
            batch_size=args.batch_size,
        )

        del model, full_dataset
        torch.cuda.empty_cache()

        print("Now running Phase B + C with corrected temperatures...\n")

        all_results = run_phase_b(
            save_dir=args.save_dir,
            seeds=seeds,
            methods=args.methods,
            score_names=args.scores,
            alpha_values=args.alpha,
            num_classes=num_classes,
        )

        stats = run_phase_c(
            all_results=all_results,
            seeds=seeds,
            methods=args.methods,
            score_names=args.scores,
            alpha_values=args.alpha,
            n_bootstrap=args.n_bootstrap,
        )

        save_phase_b_results(
            all_results, args.save_dir, seeds,
            args.methods, args.scores, args.alpha,
        )
        save_phase_c_summary(stats, args.save_dir)

        generate_main_table(
            all_results, stats, seeds,
            args.methods, args.scores, args.alpha,
        )
        generate_conditional_coverage_table(
            all_results, seeds,
            args.methods, args.scores, args.alpha,
        )
        return

    # Full pipeline
    model, full_dataset, num_classes = load_dataset_and_model(args)

    # Split into validation + test
    total = len(full_dataset)
    remainder = total - args.num_val - args.num_test
    assert remainder >= 0, \
        f"Dataset too small: {total} < {args.num_val} + {args.num_test}"

    validation_set, test_set, _ = tdata.random_split(
        full_dataset,
        [args.num_val, args.num_test, remainder],
        generator=torch.Generator().manual_seed(0),  # fixed outer split
    )
    print(f"  Validation: {len(validation_set)}, Test: {len(test_set)}")

    if args.phase_a_only:
        print("\n[phase_a_only mode] Running Phase A only...")
        for seed in seeds:
            extract_and_cache_logits(
                model=model,
                validation_set=validation_set,
                test_set=test_set,
                seed=seed,
                save_dir=args.save_dir,
                methods=args.methods,
                batch_size=args.batch_size,
                force_recompute=args.force_recompute,
            )
        print("\nPhase A complete. Run with --eval_only for Phase B+C.")
        return

    # Full run
    all_results, stats = run_full_pipeline(
        model=model,
        validation_set=validation_set,
        test_set=test_set,
        save_dir=args.save_dir,
        num_classes=num_classes,
        seeds=seeds,
        methods=args.methods,
        score_names=args.scores,
        alpha_values=args.alpha,
        batch_size=args.batch_size,
        n_bootstrap=args.n_bootstrap,
        force_recompute=args.force_recompute,
    )


if __name__ == "__main__":
    main()
