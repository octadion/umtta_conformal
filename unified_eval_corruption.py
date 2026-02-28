"""
unified_eval_corruption.py — ImageNet-C corruption benchmark with unified evaluation.

Clean ImageNet = calibration set
Corrupted ImageNet-C = test set

This handles the distribution shift scenario where cal ≠ test distribution.

Usage:
    python unified_eval_corruption.py \
        --clean_data /content/imagenet/val \
        --corrupt_data /content/imagenet-c/fog/3 \
        --corruption_name fog \
        --num_cal 25000 \
        --num_seeds 3 \
        --alpha 0.01 0.05 0.1 \
        --scores thr aps raps \
        --methods baseline tta_avg tta_learned umtta \
        --batch_size 128 \
        --save_dir results/imagenetc_fog_sev3
"""

import os
import sys
import json
import time
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as tdata
import torchvision
import torchvision.transforms as transforms
from typing import Dict, List, Tuple, Any

from score_functions import make_score_function, PredictionResult
from conformal_engine import ConformalEngine, extract_temperature
from conditional_coverage import (
    ConditionalCoverageAnalyzer,
    compare_conditional_coverage,
    compute_confidence_scores,
)
from statistical_tests import (
    PairedMethodComparator,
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
TTA_EPOCHS = 10
TTA_LR = 0.01
TTA_SPLIT_RATIO = 0.2


def run_corruption_eval(
    model: nn.Module,
    clean_dataset: tdata.Dataset,
    corrupt_dataset: tdata.Dataset,
    corruption_name: str,
    save_dir: str,
    num_cal: int = 25000,
    seeds: List[int] = None,
    methods: List[str] = DEFAULT_METHODS,
    score_names: List[str] = DEFAULT_SCORES,
    alpha_values: List[float] = DEFAULT_ALPHAS,
    batch_size: int = 128,
    n_bootstrap: int = 10000,
):
    """
    Run the full evaluation pipeline for one corruption type.

    Split:
      - clean_dataset → D_TTA (20%) + D_cal (80%)  [for calibration]
      - corrupt_dataset → D_test (all)               [for testing]

    This tests the distribution shift scenario: calibrate on clean,
    predict on corrupted.
    """
    if seeds is None:
        seeds = [0, 1, 2]

    os.makedirs(save_dir, exist_ok=True)

    # Save config
    config = {
        "corruption_name": corruption_name,
        "num_cal": num_cal,
        "seeds": seeds,
        "methods": methods,
        "scores": score_names,
        "alphas": alpha_values,
    }
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # ---- Phase A: Extract logits per seed ----
    print(f"\n{'#' * 75}")
    print(f"# CORRUPTION: {corruption_name.upper()}")
    print(f"# Clean cal: {num_cal}, Corrupt test: {len(corrupt_dataset)}")
    print(f"{'#' * 75}")

    all_results = {}  # seed → method → score → alpha → {result, summary, conditional}

    for seed in seeds:
        print(f"\n{'=' * 70}")
        print(f"[Seed {seed}] Phase A: Extract logits")
        print(f"{'=' * 70}")

        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        seed_dir = os.path.join(save_dir, f"seed_{seed}")
        os.makedirs(seed_dir, exist_ok=True)

        # Split clean dataset into D_TTA + D_cal
        clean_size = len(clean_dataset)
        tta_size = int(TTA_SPLIT_RATIO * num_cal)
        cal_size = num_cal - tta_size
        leftover = clean_size - num_cal

        D_TTA, D_cal, _ = tdata.random_split(
            clean_dataset, [tta_size, cal_size, leftover],
            generator=torch.Generator().manual_seed(seed),
        )
        print(f"  D_TTA: {len(D_TTA)}, D_cal: {len(D_cal)}, D_test (corrupt): {len(corrupt_dataset)}")

        # Learn TTA weights
        theta_global = None
        w_umtta, b_umtta = None, None

        if any(m in methods for m in ["tta_learned", "umtta"]):
            print(f"\n  Learning theta_global...")
            theta_global = learn_global_tta_weights(
                model, D_TTA, NUM_AUGMENTATIONS,
                num_epochs=TTA_EPOCHS, lr=TTA_LR, batch_size=batch_size,
            )
            torch.save(theta_global, os.path.join(seed_dir, "theta_global.pt"))

        if "umtta" in methods and theta_global is not None:
            print(f"  Learning UM-TTA (w, b)...")
            w_umtta, b_umtta = learn_umtta_parameters(
                model, D_TTA, NUM_AUGMENTATIONS, theta_global,
                num_epochs=TTA_EPOCHS, lr=TTA_LR, batch_size=batch_size,
            )
            with open(os.path.join(seed_dir, "umtta_params.json"), "w") as f:
                json.dump({"w": w_umtta, "b": b_umtta}, f)

        # Method configs
        method_configs = {
            "baseline": {"tta_method": "none", "tta_params": None},
            "tta_avg": {"tta_method": "avg", "tta_params": None},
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

        # Extract + cache logits
        cached = {}
        for method in methods:
            cfg = method_configs[method]
            print(f"\n  Extracting: {method}")
            t0 = time.time()

            cal_ds = get_tta_logits_dataset(
                model, D_cal, NUM_AUGMENTATIONS,
                tta_method=cfg["tta_method"], tta_params=cfg["tta_params"],
                batch_size=batch_size,
            )
            test_ds = get_tta_logits_dataset(
                model, corrupt_dataset, NUM_AUGMENTATIONS,
                tta_method=cfg["tta_method"], tta_params=cfg["tta_params"],
                batch_size=batch_size,
            )

            # Save to disk
            torch.save({"logits": cal_ds.tensors[0], "labels": cal_ds.tensors[1]},
                       os.path.join(seed_dir, f"{method}_cal.pt"))
            torch.save({"logits": test_ds.tensors[0], "labels": test_ds.tensors[1]},
                       os.path.join(seed_dir, f"{method}_test.pt"))

            cached[method] = {
                "cal_logits": cal_ds.tensors[0].numpy(),
                "cal_labels": cal_ds.tensors[1].numpy().astype(int),
                "test_logits": test_ds.tensors[0].numpy(),
                "test_labels": test_ds.tensors[1].numpy().astype(int),
            }
            print(f"    Done ({time.time()-t0:.1f}s)")

        # Extract temperature
        temperature = extract_temperature(
            model,
            tdata.TensorDataset(
                torch.from_numpy(cached["baseline"]["cal_logits"]),
                torch.from_numpy(cached["baseline"]["cal_labels"]).long(),
            ),
            alpha=0.05, batch_size=batch_size,
        )
        print(f"\n  Temperature: {temperature:.6f}")

        # ---- Phase B: Evaluate all combinations ----
        print(f"\n{'=' * 70}")
        print(f"[Seed {seed}] Phase B: Evaluate")
        print(f"{'=' * 70}")

        seed_results = {}

        for method in methods:
            cal_logits = cached[method]["cal_logits"]
            cal_labels = cached[method]["cal_labels"]
            test_logits = cached[method]["test_logits"]
            test_labels = cached[method]["test_labels"]
            confidence_scores = compute_confidence_scores(test_logits, temperature)

            method_results = {}

            for score_name in score_names:
                score_fn = make_score_function(
                    score_name, randomized=True, allow_zero_sets=False,
                    k_reg=RAPS_K_REG, lambda_reg=RAPS_LAMBDA_REG,
                )
                score_results = {}

                for alpha in alpha_values:
                    engine = ConformalEngine(score_fn, alpha=alpha, temperature=temperature)
                    engine.calibrate(cal_logits, cal_labels)
                    result = engine.evaluate(test_logits, test_labels)
                    summary = engine.summary(result)

                    analyzer = ConditionalCoverageAnalyzer(
                        prediction_sets=result.prediction_sets,
                        set_sizes=result.set_sizes,
                        covered=result.covered,
                        true_labels=test_labels,
                        num_classes=1000,
                        alpha=alpha,
                    )
                    cond_report = analyzer.full_report(
                        confidence_scores=confidence_scores, verbose=False,
                    )

                    score_results[alpha] = {
                        "result": result,
                        "summary": summary,
                        "conditional": cond_report,
                    }

                    cc = cond_report["class_conditional"]
                    print(f"    {method:>12} | {score_name:>5} | α={alpha}: "
                          f"size={summary['mean_set_size']:.2f}, "
                          f"cov={summary['marginal_coverage']:.4f}, "
                          f"worst_cc={cc.worst_coverage:.4f}")

                method_results[score_name] = score_results
            seed_results[method] = method_results
        all_results[seed] = seed_results

    print(f"\n{'#' * 75}")
    print(f"# PHASE C: Statistical Tests — {corruption_name}")
    print(f"{'#' * 75}")

    for score_name in score_names:
        for alpha in alpha_values:
            print(f"\n{'─' * 70}")
            print(f"  {score_name.upper()} | α={alpha} | {corruption_name}")
            print(f"{'─' * 70}")

            # Pool across seeds
            pooled_sizes = {}
            for method in methods:
                pooled = np.concatenate([
                    all_results[seed][method][score_name][alpha]["result"].set_sizes
                    for seed in seeds
                ])
                pooled_sizes[method] = pooled

            compare_all_methods(
                pooled_sizes, target_method="umtta",
                n_bootstrap=n_bootstrap, bootstrap_seed=42, verbose=True,
            )

    print(f"\n{'=' * 100}")
    print(f"CORRUPTION SUMMARY: {corruption_name.upper()}")
    print(f"{'=' * 100}")

    for score_name in score_names:
        for alpha in alpha_values:
            print(f"\n  {score_name.upper()} | α={alpha}:")
            print(f"  {'Method':<15} {'Size':>10} {'Coverage':>10} {'Worst CC':>10}")
            print(f"  {'─' * 50}")

            for method in methods:
                sizes, covs, wccs = [], [], []
                for seed in seeds:
                    s = all_results[seed][method][score_name][alpha]["summary"]
                    cc = all_results[seed][method][score_name][alpha]["conditional"]["class_conditional"]
                    sizes.append(s["mean_set_size"])
                    covs.append(s["marginal_coverage"])
                    wccs.append(cc.worst_coverage)

                print(f"  {method:<15} {np.mean(sizes):>10.2f} "
                      f"{np.mean(covs):>10.4f} {np.mean(wccs):>10.4f}")

    # Save results summary
    summary_rows = []
    for score_name in score_names:
        for alpha in alpha_values:
            for method in methods:
                sizes = [all_results[s][method][score_name][alpha]["summary"]["mean_set_size"]
                         for s in seeds]
                covs = [all_results[s][method][score_name][alpha]["summary"]["marginal_coverage"]
                        for s in seeds]
                summary_rows.append({
                    "corruption": corruption_name,
                    "score": score_name,
                    "alpha": alpha,
                    "method": method,
                    "mean_size": float(np.mean(sizes)),
                    "std_size": float(np.std(sizes, ddof=1)) if len(seeds) > 1 else 0.0,
                    "mean_coverage": float(np.mean(covs)),
                })

    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary_rows, f, indent=2)

    print(f"\n✓ Results saved to {save_dir}")
    return all_results


def main():
    parser = argparse.ArgumentParser(
        description="UM-TTA ImageNet-C Corruption Benchmark (Unified Eval)"
    )
    parser.add_argument("--clean_data", type=str, required=True,
                        help="Path to clean ImageNet val")
    parser.add_argument("--corrupt_data", type=str, required=True,
                        help="Path to corrupted data (e.g. /imagenet-c/fog/3)")
    parser.add_argument("--corruption_name", type=str, default="unknown")
    parser.add_argument("--num_cal", type=int, default=25000)
    parser.add_argument("--num_seeds", type=int, default=3)
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.01, 0.05, 0.1])
    parser.add_argument("--scores", type=str, nargs="+", default=["thr", "aps", "raps"])
    parser.add_argument("--methods", type=str, nargs="+",
                        default=["baseline", "tta_avg", "tta_learned", "umtta"])
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    parser.add_argument("--save_dir", type=str, default="results/imagenetc")
    args = parser.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))

    # Load model
    print("Loading ResNet-50 (ImageNet pretrained)...")
    model = torchvision.models.resnet50(pretrained=True).cuda()
    model.eval()

    # Load datasets
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    clean_dataset = torchvision.datasets.ImageFolder(args.clean_data, transform)
    corrupt_dataset = torchvision.datasets.ImageFolder(args.corrupt_data, transform)

    print(f"Clean: {len(clean_dataset)} images")
    print(f"Corrupt ({args.corruption_name}): {len(corrupt_dataset)} images")

    run_corruption_eval(
        model=model,
        clean_dataset=clean_dataset,
        corrupt_dataset=corrupt_dataset,
        corruption_name=args.corruption_name,
        save_dir=args.save_dir,
        num_cal=args.num_cal,
        seeds=seeds,
        methods=args.methods,
        score_names=args.scores,
        alpha_values=args.alpha,
        batch_size=args.batch_size,
        n_bootstrap=args.n_bootstrap,
    )


if __name__ == "__main__":
    main()
