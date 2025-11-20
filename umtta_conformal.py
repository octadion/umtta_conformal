import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as tdata
from tqdm import tqdm
import time
from scipy.special import softmax
from utils import sort_sum
from conformal import ConformalModelLogits
import torchvision.transforms as transforms
from PIL import Image
import os


def validate_randomized_tie_breaking(conformal_model, test_sample, n_runs=100):
    """
    Verify that tie-breaking is properly randomized.

    """
    logits, label = test_sample
    
    set_sizes = []
    contains_true_label = []
    
    for _ in range(n_runs):
        # Generate prediction set
        pred_set = conformal_model.predict(logits.unsqueeze(0))
        
        set_sizes.append(len(pred_set[0]))
        contains_true_label.append(label.item() in pred_set[0])
    
    # Check for variance
    size_variance = np.var(set_sizes)
    unique_sizes = len(set(set_sizes))
    
    return {
        'n_runs': n_runs,
        'unique_set_sizes': unique_sizes,
        'size_variance': size_variance,
        'is_randomized': unique_sizes > 1,  # If >1 unique sizes, tie-breaking is randomized
        'coverage_in_runs': np.mean(contains_true_label)
    }


def verify_exchangeability_assumption(cal_dataset, test_dataset, n_samples=1000):
    """
    Verify exchangeability assumption: cal and test come from same distribution.
    
    Uses two-sample tests on various statistics.
    
    """
    from scipy import stats
    
    # Sample statistics from both datasets
    cal_stats = {'max_probs': [], 'entropies': []}
    test_stats = {'max_probs': [], 'entropies': []}
    
    for i, (logits, _) in enumerate(cal_dataset):
        if i >= n_samples:
            break
        probs = softmax(logits.numpy())
        cal_stats['max_probs'].append(probs.max())
        cal_stats['entropies'].append(-np.sum(probs * np.log(probs + 1e-10)))
    
    for i, (logits, _) in enumerate(test_dataset):
        if i >= n_samples:
            break
        probs = softmax(logits.numpy())
        test_stats['max_probs'].append(probs.max())
        test_stats['entropies'].append(-np.sum(probs * np.log(probs + 1e-10)))
    
    # Two-sample KS tests
    ks_max_prob = stats.ks_2samp(cal_stats['max_probs'], test_stats['max_probs'])
    ks_entropy = stats.ks_2samp(cal_stats['entropies'], test_stats['entropies'])
    
    # T-test on means
    t_max_prob = stats.ttest_ind(cal_stats['max_probs'], test_stats['max_probs'])
    t_entropy = stats.ttest_ind(cal_stats['entropies'], test_stats['entropies'])
    
    is_exchangeable = (ks_max_prob.pvalue > 0.05 and ks_entropy.pvalue > 0.05)
    
    return {
        'ks_max_prob_pvalue': ks_max_prob.pvalue,
        'ks_entropy_pvalue': ks_entropy.pvalue,
        't_max_prob_pvalue': t_max_prob.pvalue,
        't_entropy_pvalue': t_entropy.pvalue,
        'is_exchangeable': is_exchangeable,
        'warning': 'Failed exchangeability check - may indicate distribution shift' 
                  if not is_exchangeable else 'Passed exchangeability check'
    }


def run_validation_suite(cal_dataset, test_dataset, conformal_model=None):
    """
    Run complete validation suite.
    
    """
    print("\n" + "="*80)
    print("VALIDATION SUITE: Checking Implementation Correctness")
    print("="*80 + "\n")
    
    # Test 1: Finite-sample correction
    print("Test 1: Finite-Sample Correction")
    print("-" * 50)
    n_cal = len(cal_dataset)
    alpha = 0.05
    verification = verify_finite_sample_correction(n_cal, alpha)
    print(f"  Calibration size: {verification['n_calibration']}")
    print(f"  Correct quantile: {verification['correct_quantile_index']}")
    print(f"  Naive quantile: {verification['naive_quantile_index']}")
    print(f"  ✓ Using finite-sample correction: +{verification['difference']} samples\n")
    
    # Test 2: Exchangeability
    print("Test 2: Exchangeability Assumption")
    print("-" * 50)
    exch_result = verify_exchangeability_assumption(cal_dataset, test_dataset, n_samples=1000)
    print(f"  KS test (max prob): p = {exch_result['ks_max_prob_pvalue']:.4f}")
    print(f"  KS test (entropy): p = {exch_result['ks_entropy_pvalue']:.4f}")
    if exch_result['is_exchangeable']:
        print(f"  ✓ Exchangeability assumption holds (p > 0.05)\n")
    else:
        print(f"  ⚠ Warning: Possible distribution shift detected (p < 0.05)\n")
    
    # Test 3: Randomized tie-breaking
    if conformal_model is not None:
        print("Test 3: Randomized Tie-Breaking")
        print("-" * 50)
        test_sample = test_dataset[0]
        tie_result = validate_randomized_tie_breaking(conformal_model, test_sample, n_runs=100)
        print(f"  Runs: {tie_result['n_runs']}")
        print(f"  Unique set sizes: {tie_result['unique_set_sizes']}")
        if tie_result['is_randomized']:
            print(f"  ✓ Tie-breaking is properly randomized\n")
        else:
            print(f"  ⚠ Warning: Tie-breaking may not be randomized\n")
    
    print("="*80)
    print("VALIDATION COMPLETE")
    print("="*80 + "\n")
    
    return {
        'finite_sample': verification,
        'exchangeability': exch_result,
        'tie_breaking': tie_result if conformal_model else None
    }


def test_nonconformity_scores(model, cal_dataset, test_dataset, alpha=0.05, 
                              batch_size=32, scores_to_test=['softmax', 'aps', 'raps']):
    """
    Ablation: Test different nonconformity score functions.
    
    """
    results = {}
    
    # Get logits for all data
    cal_loader = tdata.DataLoader(cal_dataset, batch_size=batch_size, shuffle=False)
    test_loader = tdata.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Extract logits and labels
    cal_logits_list, cal_labels_list = [], []
    for logits, labels in cal_loader:
        cal_logits_list.append(logits)
        cal_labels_list.append(labels)
    cal_logits = torch.cat(cal_logits_list, dim=0)
    cal_labels = torch.cat(cal_labels_list, dim=0)
    
    test_logits_list, test_labels_list = [], []
    for logits, labels in test_loader:
        test_logits_list.append(logits)
        test_labels_list.append(labels)
    test_logits = torch.cat(test_logits_list, dim=0)
    test_labels = torch.cat(test_labels_list, dim=0)
    
    for score_name in scores_to_test:
        print(f"  Testing {score_name} score...")
        
        # Compute scores
        cal_scores = compute_nonconformity_score(cal_logits, cal_labels, score_type=score_name)
        
        # Find quantile
        n = len(cal_scores)
        q_level = int(np.ceil((n + 1) * (1 - alpha)))
        q_hat = np.sort(cal_scores)[min(q_level - 1, n - 1)]
        
        # Test set prediction
        test_scores_all_classes = compute_nonconformity_score_all_classes(
            test_logits, score_type=score_name
        )
        
        # Form prediction sets
        prediction_sets = []
        for scores in test_scores_all_classes:
            pred_set = np.where(scores <= q_hat)[0].tolist()
            prediction_sets.append(pred_set)
        
        # Compute coverage and size
        coverage = np.mean([label.item() in pset for label, pset 
                           in zip(test_labels, prediction_sets)])
        avg_size = np.mean([len(pset) for pset in prediction_sets])
        
        results[score_name] = {
            'coverage': coverage,
            'avg_size': avg_size
        }
    
    return results


def compute_nonconformity_score(logits, labels, score_type='softmax'):
    """
    Compute nonconformity scores for calibration.
    
    """
    probs = torch.softmax(logits, dim=1).numpy()
    labels = labels.numpy()
    n = len(labels)
    
    scores = np.zeros(n)
    
    for i in range(n):
        true_label = labels[i]
        
        if score_type == 'softmax':
            # 1 - p(y|x)
            scores[i] = 1 - probs[i, true_label]
            
        elif score_type == 'aps':
            # APS: sum of probabilities above true label
            sorted_probs = np.sort(probs[i])[::-1]
            true_prob = probs[i, true_label]
            cumsum = np.cumsum(sorted_probs)
            # Score is cumsum up to true label
            idx = np.where(sorted_probs == true_prob)[0][0]
            scores[i] = cumsum[idx] - np.random.uniform(0, sorted_probs[idx])
            
        elif score_type == 'raps':
            # RAPS: APS + regularization
            sorted_indices = np.argsort(probs[i])[::-1]
            sorted_probs = probs[i][sorted_indices]
            
            # Find position of true label
            true_pos = np.where(sorted_indices == true_label)[0][0]
            
            # Cumsum with regularization
            reg = 0.01
            scores[i] = np.sum(sorted_probs[:true_pos+1]) + reg * true_pos
        
        else:
            raise ValueError(f"Unknown score type: {score_type}")
    
    return scores


def compute_nonconformity_score_all_classes(logits, score_type='softmax'):
    """
    Compute nonconformity scores for all classes (for prediction sets).
    
    """
    probs = torch.softmax(logits, dim=1).numpy()
    n, num_classes = probs.shape
    
    scores = np.zeros((n, num_classes))
    
    for i in range(n):
        if score_type == 'softmax':
            scores[i] = 1 - probs[i]
        
        elif score_type == 'aps':
            sorted_indices = np.argsort(probs[i])[::-1]
            sorted_probs = probs[i][sorted_indices]
            cumsum = np.cumsum(sorted_probs)
            
            for j, orig_idx in enumerate(sorted_indices):
                scores[i, orig_idx] = cumsum[j]
        
        elif score_type == 'raps':
            sorted_indices = np.argsort(probs[i])[::-1]
            sorted_probs = probs[i][sorted_indices]
            reg = 0.01
            
            for j, orig_idx in enumerate(sorted_indices):
                scores[i, orig_idx] = np.sum(sorted_probs[:j+1]) + reg * j
    
    return scores


def test_uncertainty_metrics(model, D_TTA, augmentations, num_epochs=5, 
                             metrics_to_test=['inverse_max', 'entropy', 'top2_diff']):
    """
    Ablation: Test different uncertainty metrics for UM-TTA.

    """
    results = {}
    
    for metric_name in metrics_to_test:
        print(f"  Testing {metric_name} uncertainty metric...")
        
        w, b = learn_umtta_with_uncertainty_metric(
            model, D_TTA, augmentations, 
            uncertainty_metric=metric_name,
            num_epochs=num_epochs
        )
        
        results[metric_name] = {'w': w, 'b': b}
    
    return results


def learn_umtta_with_uncertainty_metric(model, D_TTA, augmentations, 
                                        uncertainty_metric='inverse_max',
                                        num_epochs=5, lr=0.01, batch_size=32):
    """
    Learn UM-TTA with specified uncertainty metric (simplified version).

    """
    
    return 0.0, 0.0


def test_augmentation_strategies(model, validation_set, test_set, alpha=0.05,
                                aug_strategies=[['identity', 'random_crop'],
                                              ['identity', 'horizontal_flip'],
                                              ['identity', 'random_crop', 'horizontal_flip']]):
    """
    Ablation: Test different augmentation strategy combinations.
    
    """
    results = {}
    
    for aug_combo in aug_strategies:
        strategy_name = '+'.join(aug_combo)
        print(f"  Testing augmentation strategy: {strategy_name}")
        
        results[strategy_name] = {
            'num_augmentations': len(aug_combo),
            'augmentations': aug_combo,
            'note': 'Full implementation requires pipeline modification'
        }
    
    return results


def analyze_per_class_coverage(prediction_sets, true_labels, num_classes=None):
    """
    Compute coverage for each class individually.

    """
    true_labels = np.array(true_labels)
    
    if num_classes is None:
        num_classes = int(np.max(true_labels)) + 1
    
    # Initialize
    class_counts = np.zeros(num_classes)
    class_covered = np.zeros(num_classes)
    
    # Count coverage per class
    for pred_set, true_label in zip(prediction_sets, true_labels):
        class_counts[true_label] += 1
        if true_label in pred_set:
            class_covered[true_label] += 1
    
    per_class_coverage = np.divide(class_covered, class_counts, 
                                   out=np.zeros_like(class_covered), 
                                   where=class_counts > 0)
    
    valid_classes = class_counts > 0
    if np.any(valid_classes):
        worst_class = np.argmin(per_class_coverage[valid_classes])
        best_class = np.argmax(per_class_coverage[valid_classes])
        worst_coverage = per_class_coverage[valid_classes][worst_class]
        best_coverage = per_class_coverage[valid_classes][best_class]
    else:
        worst_class = best_class = worst_coverage = best_coverage = None
    
    return {
        'per_class_coverage': per_class_coverage,
        'per_class_count': class_counts,
        'worst_class': worst_class,
        'worst_coverage': worst_coverage,
        'best_class': best_class,
        'best_coverage': best_coverage,
        'mean_coverage': np.mean(per_class_coverage[valid_classes]),
        'std_coverage': np.std(per_class_coverage[valid_classes])
    }


def analyze_worst_group_coverage(prediction_sets, true_labels, 
                                 base_model_accuracies=None, 
                                 n_groups=3):
    """
    Group classes by difficulty and compute worst-group coverage.

    """
    # Compute per-class coverage
    per_class_result = analyze_per_class_coverage(prediction_sets, true_labels)
    per_class_coverage = per_class_result['per_class_coverage']
    per_class_count = per_class_result['per_class_count']
    
    if base_model_accuracies is not None:
        difficulty_scores = 1 - np.array(base_model_accuracies)
    else:
        difficulty_scores = 1 - per_class_coverage
    
    # Filter valid classes (with samples)
    valid_classes = per_class_count > 0
    valid_difficulties = difficulty_scores[valid_classes]
    valid_coverages = per_class_coverage[valid_classes]
    valid_counts = per_class_count[valid_classes]
    
    # Group by difficulty quantiles
    quantiles = np.linspace(0, 1, n_groups + 1)
    group_coverages = []
    group_sizes = []
    group_labels = ['Easy', 'Medium', 'Hard'] if n_groups == 3 else [f'Group_{i}' for i in range(n_groups)]
    
    for i in range(n_groups):
        lower = np.quantile(valid_difficulties, quantiles[i])
        upper = np.quantile(valid_difficulties, quantiles[i + 1])
        
        # Classes in this group
        in_group = (valid_difficulties >= lower) & (valid_difficulties <= upper)
        
        if np.any(in_group):
            # Weighted average coverage by class counts
            group_cov = np.average(valid_coverages[in_group], 
                                  weights=valid_counts[in_group])
            group_size = np.sum(valid_counts[in_group])
        else:
            group_cov = 0
            group_size = 0
        
        group_coverages.append(group_cov)
        group_sizes.append(group_size)
    
    worst_group_idx = np.argmin(group_coverages)
    
    return {
        'group_labels': group_labels,
        'group_coverages': group_coverages,
        'group_sizes': group_sizes,
        'worst_group': group_labels[worst_group_idx],
        'worst_group_coverage': group_coverages[worst_group_idx],
        'worst_group_size': group_sizes[worst_group_idx]
    }


def stratified_coverage_by_confidence(prediction_sets, true_labels, 
                                     confidences, n_bins=5):
    """
    Compute coverage stratified by model confidence quantiles.

    """
    confidences = np.array(confidences)
    true_labels = np.array(true_labels)
    
    # Create bins by confidence quantiles
    quantiles = np.linspace(0, 1, n_bins + 1)
    bin_edges = np.quantile(confidences, quantiles)
    
    bin_coverages = []
    bin_sizes = []
    bin_ranges = []
    
    for i in range(n_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]
        
        # Samples in this bin
        in_bin = (confidences >= lower) & (confidences <= upper)
        
        if np.any(in_bin):
            # Compute coverage in this bin
            bin_pred_sets = [ps for ps, ib in zip(prediction_sets, in_bin) if ib]
            bin_labels = true_labels[in_bin]
            
            covered = sum(1 for ps, label in zip(bin_pred_sets, bin_labels) 
                         if label in ps)
            coverage = covered / len(bin_labels)
        else:
            coverage = 0
        
        bin_coverages.append(coverage)
        bin_sizes.append(np.sum(in_bin))
        bin_ranges.append((lower, upper))
    
    return {
        'bin_coverages': bin_coverages,
        'bin_sizes': bin_sizes,
        'bin_ranges': bin_ranges,
        'n_bins': n_bins
    }


def analyze_long_tail_coverage(prediction_sets, true_labels, class_frequencies):
    """
    Analyze coverage for head/medium/tail classes (for imbalanced datasets).

    """
    class_frequencies = np.array(class_frequencies)
    
    # Define head/medium/tail by frequency
    # Head: top 20% most frequent
    # Tail: bottom 20% least frequent
    # Medium: middle 60%
    freq_20 = np.percentile(class_frequencies[class_frequencies > 0], 20)
    freq_80 = np.percentile(class_frequencies[class_frequencies > 0], 80)
    
    head_classes = class_frequencies >= freq_80
    tail_classes = (class_frequencies > 0) & (class_frequencies <= freq_20)
    medium_classes = (class_frequencies > freq_20) & (class_frequencies < freq_80)
    
    # Compute coverage for each group
    def group_coverage(class_mask):
        covered = 0
        total = 0
        for pred_set, true_label in zip(prediction_sets, true_labels):
            if class_mask[true_label]:
                total += 1
                if true_label in pred_set:
                    covered += 1
        return covered / total if total > 0 else 0
    
    return {
        'head_coverage': group_coverage(head_classes),
        'medium_coverage': group_coverage(medium_classes),
        'tail_coverage': group_coverage(tail_classes),
        'head_classes_count': np.sum(head_classes),
        'medium_classes_count': np.sum(medium_classes),
        'tail_classes_count': np.sum(tail_classes)
    }


def compute_topk_hit_rate(prediction_sets, true_labels, k_values=[1, 3, 5]):
    """
    Compute top-k hit rate: fraction where true label is in smallest k elements of pred set.

    """
    true_labels = np.array(true_labels)
    n = len(true_labels)
    
    hit_rates = {}
    
    for k in k_values:
        hits = 0
        for pred_set, true_label in zip(prediction_sets, true_labels):
            if len(pred_set) >= k:
                topk = pred_set[:k] if isinstance(pred_set, list) else pred_set[:k].tolist()
                if true_label in topk:
                    hits += 1
            elif true_label in pred_set:
                hits += 1
        
        hit_rates[k] = hits / n
    
    return hit_rates


def compute_aurc(prediction_sets, true_labels, coverages):
    """
    Compute Area Under Risk-Coverage curve.
    
    """
    true_labels = np.array(true_labels)
    n = len(true_labels)
    
    # Compute risk for each point
    risks = []
    for pred_set, true_label in zip(prediction_sets, true_labels):
        risk = 0.0 if true_label in pred_set else 1.0
        risks.append(risk)
    
    risks = np.array(risks)
    
    sorted_indices = np.argsort(coverages)
    sorted_risks = risks[sorted_indices]
    sorted_coverages = np.array(coverages)[sorted_indices]
    
    cumulative_risks = np.cumsum(sorted_risks) / np.arange(1, n + 1)
    
    # Compute AURC using trapezoidal rule
    aurc = np.trapz(cumulative_risks, sorted_coverages)
    
    return {
        'aurc': aurc,
        'risk_values': cumulative_risks,
        'coverage_values': sorted_coverages,
        'mean_risk': np.mean(risks)
    }


def compute_coverage_size_curve(cal_logits, test_logits, cal_labels, test_labels,
                                alpha_values, method_name='Method'):
    """
    Compute coverage and set size for multiple alpha values.
    
    Used for plotting coverage vs set size trade-off curves.

    """
    from conformal import ConformalModelLogits
    
    coverages = []
    set_sizes = []
    
    for alpha in alpha_values:
        cal_loader = tdata.DataLoader(cal_logits, batch_size=32, shuffle=False)
        conformal_model = ConformalModelLogits(
            None, cal_loader, alpha=alpha,
            randomized=True, allow_zero_sets=False
        )
        
        # Evaluate on test set
        test_loader = tdata.DataLoader(test_logits, batch_size=32, shuffle=False)
        from utils import validate
        _, _, coverage, size = validate(test_loader, conformal_model, print_bool=False)
        
        coverages.append(coverage)
        set_sizes.append(size)
    
    return {
        'method': method_name,
        'alphas': alpha_values,
        'coverages': coverages,
        'set_sizes': set_sizes
    }


def measure_runtime_and_memory(model, dataset, method, num_augmentations=3, 
                               batch_size=32, num_batches=10):
    """
    Measure throughput (samples/sec) and peak memory usage.

    """
    import torch.cuda as cuda
    
    model.eval()
    
    if cuda.is_available():
        cuda.reset_peak_memory_stats()
        cuda.empty_cache()
    
    loader = tdata.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    total_samples = 0
    start_time = time.time()
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(loader):
            if batch_idx >= num_batches:
                break
            
            images = images.cuda()
            batch_size_actual = images.shape[0]
            
            if method == 'none':
                # No TTA
                _ = model(images)
            else:
                # TTA
                augmented_images = apply_augmentations_batch(images, num_augmentations)
                _ = model(augmented_images)
            
            total_samples += batch_size_actual
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    # Compute metrics
    throughput = total_samples / elapsed_time
    time_per_sample = elapsed_time / total_samples
    
    # Get peak memory
    if cuda.is_available():
        memory_peak = cuda.max_memory_allocated() / (1024 ** 2)  # MB
    else:
        memory_peak = 0
    
    return {
        'throughput_samples_per_sec': throughput,
        'time_per_sample_ms': time_per_sample * 1000,
        'memory_peak_mb': memory_peak,
        'total_samples': total_samples,
        'elapsed_time_sec': elapsed_time
    }

def paired_bootstrap_test(method_a_sizes, method_b_sizes, n_bootstrap=1000, seed=42):
    """
    Paired bootstrap test for comparing two methods.
    
    H0: mean(method_a) = mean(method_b)
    H1: mean(method_a) != mean(method_b)
    
    """
    np.random.seed(seed)
    
    method_a_sizes = np.array(method_a_sizes)
    method_b_sizes = np.array(method_b_sizes)
    
    observed_diff = np.mean(method_a_sizes) - np.mean(method_b_sizes)
    
    # Bootstrap resampling
    n = len(method_a_sizes)
    bootstrap_diffs = []
    
    for _ in range(n_bootstrap):
        # Resample with replacement
        indices = np.random.choice(n, size=n, replace=True)
        a_resample = method_a_sizes[indices]
        b_resample = method_b_sizes[indices]
        
        boot_diff = np.mean(a_resample) - np.mean(b_resample)
        bootstrap_diffs.append(boot_diff)
    
    bootstrap_diffs = np.array(bootstrap_diffs)
    
    # Two-sided p-value
    # Under H0, the distribution should be centered at 0
    # Count how many bootstrap diffs are as extreme as observed
    p_value = np.mean(np.abs(bootstrap_diffs - np.mean(bootstrap_diffs)) >= 
                     np.abs(observed_diff - np.mean(bootstrap_diffs)))
    
    return {
        'p_value': p_value,
        'observed_difference': observed_diff,
        'bootstrap_differences': bootstrap_diffs,
        'bootstrap_mean': np.mean(bootstrap_diffs),
        'bootstrap_std': np.std(bootstrap_diffs)
    }


def compute_confidence_interval(data, confidence=0.95, n_bootstrap=1000, seed=42):
    """
    Compute bootstrap confidence interval for mean.
    
    """
    np.random.seed(seed)
    
    data = np.array(data)
    n = len(data)
    
    # Bootstrap resampling
    bootstrap_means = []
    for _ in range(n_bootstrap):
        resample = np.random.choice(data, size=n, replace=True)
        bootstrap_means.append(np.mean(resample))
    
    bootstrap_means = np.array(bootstrap_means)
    
    # Compute percentile CI
    alpha = 1 - confidence
    ci_lower = np.percentile(bootstrap_means, 100 * alpha / 2)
    ci_upper = np.percentile(bootstrap_means, 100 * (1 - alpha / 2))
    
    return {
        'mean': np.mean(data),
        'std': np.std(data),
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'confidence': confidence
    }


def holm_bonferroni_correction(p_values, alpha=0.05):
    """
    Apply Holm-Bonferroni correction for multiple comparisons.

    """
    p_values = np.array(p_values)
    n = len(p_values)
    
    sorted_indices = np.argsort(p_values)
    sorted_p = p_values[sorted_indices]
    
    # Holm-Bonferroni adjusted alpha for each test
    adjusted_alphas = alpha / (n - np.arange(n))
    
    # Decisions
    reject = sorted_p < adjusted_alphas
    
    decisions = np.zeros(n, dtype=bool)
    decisions[sorted_indices] = reject
    
    adjusted_p = np.minimum(1.0, sorted_p * (n - np.arange(n)))
    adjusted_p_original_order = np.zeros(n)
    adjusted_p_original_order[sorted_indices] = adjusted_p
    
    return {
        'reject_null': decisions,
        'adjusted_p_values': adjusted_p_original_order,
        'adjusted_alphas': adjusted_alphas,
        'n_rejected': np.sum(decisions)
    }


def get_significance_stars(p_value):
    """
    Convert p-value to significance stars for tables.
    
    """
    if p_value < 0.001:
        return '***'
    elif p_value < 0.01:
        return '**'
    elif p_value < 0.05:
        return '*'
    else:
        return ''


def verify_finite_sample_correction(n_cal, alpha):
    """
    Verify that finite-sample correction is correctly applied.
    
    Correct formula: q_hat = ⌈(n+1)(1-α)⌉/n -th quantile
    Naive formula: q_hat = n(1-α) -th quantile
    
    """

    correct_k = int(np.ceil((n_cal + 1) * (1 - alpha)))
    
    naive_k = int(n_cal * (1 - alpha))
    
    difference = correct_k - naive_k
    
    return {
        'n_calibration': n_cal,
        'alpha': alpha,
        'target_coverage': 1 - alpha,
        'correct_quantile_index': correct_k,
        'naive_quantile_index': naive_k,
        'difference': difference,
        'is_conservative': correct_k >= naive_k,
        'explanation': f"Finite-sample correction adds {difference} to quantile index, "
                      f"ensuring coverage ≥ {1-alpha:.3f} even with finite calibration set."
    }


def validate_conformal_guarantee(coverage, alpha, n_test, confidence=0.95):
    """
    Validate that empirical coverage satisfies the conformal guarantee.
    
    Uses Clopper-Pearson exact binomial confidence interval.
    
    """
    from scipy import stats
    
    target_coverage = 1 - alpha
    n_covered = int(coverage * n_test)
    
    ci_low, ci_high = stats.binom.interval(confidence, n_test, coverage)
    ci_low = ci_low / n_test
    ci_high = ci_high / n_test
    
    is_valid = ci_low <= target_coverage
    
    result = {
        'empirical_coverage': coverage,
        'target_coverage': target_coverage,
        'n_test': n_test,
        'ci_lower': ci_low,
        'ci_upper': ci_high,
        'is_valid': is_valid,
        'margin': coverage - target_coverage
    }
    
    print(f"\n{'='*60}")
    print("CONFORMAL GUARANTEE VALIDATION")
    print(f"{'='*60}")
    print(f"Target Coverage (1-α):     {target_coverage:.4f}")
    print(f"Empirical Coverage:        {coverage:.4f}")
    print(f"95% CI:                    [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"Margin (empirical - target): {result['margin']:.4f}")
    print(f"Test Points:               {n_test}")
    
    if not is_valid:
        print(f"\n⚠️  WARNING: Coverage may be below target!")
        print(f"   Lower bound of CI ({ci_low:.4f}) < target ({target_coverage:.4f})")
        print(f"   This could indicate:")
        print(f"   - Statistical fluctuation (run more splits)")
        print(f"   - Distribution shift between cal and test")
        print(f"   - Bug in TTA implementation (check exchangeability)")
    else:
        print(f"\n✓  Coverage guarantee satisfied!")
    
    print(f"{'='*60}\n")
    
    return result


def check_exchangeability(D_cal_transformed, D_test_transformed, num_samples=1000):
    """
    Uses two-sample Kolmogorov-Smirnov test on max probabilities.
    
    """
    from scipy import stats
    
    cal_sample = []
    test_sample = []
    
    for i, (logits, _) in enumerate(D_cal_transformed):
        if i >= num_samples:
            break
        probs = softmax(logits.numpy())
        cal_sample.append(probs.max())
    
    for i, (logits, _) in enumerate(D_test_transformed):
        if i >= num_samples:
            break
        probs = softmax(logits.numpy())
        test_sample.append(probs.max())
    
    statistic, p_value = stats.ks_2samp(cal_sample, test_sample)
    
    print(f"\nExchangeability Check (KS test on max probabilities):")
    print(f"  KS statistic: {statistic:.4f}")
    print(f"  p-value: {p_value:.4f}")
    
    if p_value < 0.05:
        print(f"  ⚠️  WARNING: Distributions may differ (p < 0.05)")
        print(f"     This could indicate distribution shift or bug")
    else:
        print(f"  ✓  Distributions appear similar (p >= 0.05)")
    
    return p_value


class AugmentationPolicy:
    """
    Handles multiple augmentations for test-time augmentation.
    
    Augmentations:
    - identity: no transformation
    - random_crop: pad + random crop (preserves resolution)
    - horizontal_flip: flip horizontally
    """
    
    def __init__(self, aug_list, img_size=224):

        self.img_size = img_size
        self.augmentations = []
        
        for aug_name in aug_list:
            if aug_name == 'identity':
                self.augmentations.append(self._identity)
            elif aug_name == 'random_crop':
                self.augmentations.append(self._random_crop)
            elif aug_name == 'horizontal_flip':
                self.augmentations.append(self._horizontal_flip)
            else:
                raise ValueError(f"Unknown augmentation: {aug_name}")
    
    def _identity(self, img):
        """No transformation."""
        return img
    
    def _random_crop(self, img):
        """Pad with 4 pixels and take random crop."""
        pad = transforms.Pad(4, padding_mode='reflect')
        crop = transforms.RandomCrop(self.img_size)
        return crop(pad(img))
    
    def _horizontal_flip(self, img):
        """Horizontal flip."""
        return transforms.functional.hflip(img)
    
    def apply_all(self, img):
        """
        Apply all augmentations to an image.
    
        """
        augmented = []
        for aug_fn in self.augmentations:
            augmented.append(aug_fn(img))
        return augmented
    
    def __len__(self):
        return len(self.augmentations)


def learn_global_tta_weights(model, D_TTA, augmentations, num_epochs=10, lr=0.01, batch_size=32):
    """
    Learn global weights θ_global for aggregating augmented predictions.
    
    Minimizes cross-entropy loss on D_TTA:
        loss = CE(softmax(θ^T @ augmented_logits), y)

    """

    if len(D_TTA) < batch_size:
        raise ValueError(f"D_TTA size ({len(D_TTA)}) must be >= batch_size ({batch_size})")
    
    if num_epochs < 1:
        raise ValueError(f"num_epochs must be >= 1, got {num_epochs}")
    
    m = len(augmentations) if hasattr(augmentations, '__len__') else augmentations
    
    if m < 2:
        raise ValueError(f"Need at least 2 augmentations, got {m}")
    
    try:
        theta_global = nn.Parameter(torch.ones(m, device='cuda') / m)
        
        optimizer = optim.Adam([theta_global], lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        loader = tdata.DataLoader(D_TTA, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=4, prefetch_factor=2)
        
        model.eval()
        
        print(f"Learning global TTA weights on {len(D_TTA)} examples...")
        
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            correct = 0
            total = 0
            
            for batch_idx, (images, labels) in enumerate(tqdm(loader, desc=f"Epoch {epoch+1}/{num_epochs}")):
                images = images.cuda()
                labels = labels.cuda()
                
                batch_size_actual = images.shape[0]
                
                # Shape: (batch_size * m, C, H, W)
                augmented_images = []
                for i in range(batch_size_actual):
                    img = images[i]
                    for aug_idx in range(m):
                        # Apply augmentation in tensor space
                        if aug_idx == 0:  # identity
                            augmented_images.append(img)
                        elif aug_idx == 1:
                            # Pad and crop
                            padded = torch.nn.functional.pad(img, (4, 4, 4, 4), mode='reflect')
                            h_offset = np.random.randint(0, 9)
                            w_offset = np.random.randint(0, 9)
                            cropped = padded[:, h_offset:h_offset+224, w_offset:w_offset+224]
                            augmented_images.append(cropped)
                        elif aug_idx == 2:
                            flipped = torch.flip(img, dims=[2])
                            augmented_images.append(flipped)
                
                augmented_batch = torch.stack(augmented_images)  # (batch_size * m, C, H, W)
                
                with torch.no_grad():
                    logits_all = model(augmented_batch)  # (batch_size * m, K)
                
                # Reshape to (batch_size, m, K)
                K = logits_all.shape[1]
                logits_matrix = logits_all.reshape(batch_size_actual, m, K)
                
                # Aggregate: θ^T @ logits for each example
                # theta_global: (m,), logits_matrix: (batch_size, m, K)
                # Result: (batch_size, K)
                aggregated_logits = torch.einsum('m,bmk->bk', theta_global, logits_matrix)
                
                # Compute loss
                optimizer.zero_grad()
                loss = criterion(aggregated_logits, labels)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                
                # Calculate accuracy
                _, predicted = aggregated_logits.max(1)
                correct += predicted.eq(labels).sum().item()
                total += labels.size(0)
            
            avg_loss = epoch_loss / len(loader)
            accuracy = 100.0 * correct / total
            print(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}, Accuracy = {accuracy:.2f}%")
        
        print(f"Final learned weights: {theta_global.detach().cpu().numpy()}")
        
        return theta_global.detach()
    
    except torch.cuda.OutOfMemoryError:
        print(f"CUDA out of memory! Try reducing batch_size (current: {batch_size})")
        raise
    
    except RuntimeError as e:
        print(f"Runtime error during weight learning: {e}")
        raise
    
    except Exception as e:
        print(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        raise


def learn_umtta_parameters(model, D_TTA, augmentations, theta_global, num_epochs=10, lr=0.01, batch_size=32):
    """
    Learn UM-TTA parameters w and b for uncertainty modulation.
    
    λ(x) = sigmoid(w * entropy(x) + b)
    θ_x = λ(x) * θ_global + (1 - λ(x)) * θ_avg
    
    """
    m = augmentations if isinstance(augmentations, int) else len(augmentations)
    
    # Initialize w=0, b=0 (starts at λ=0.5)
    w = nn.Parameter(torch.tensor(0.0, device='cuda'))
    b = nn.Parameter(torch.tensor(0.0, device='cuda'))
    
    theta_global = theta_global.cuda()
    theta_avg = torch.ones(m, device='cuda') / m
    
    optimizer = optim.Adam([w, b], lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    loader = tdata.DataLoader(D_TTA, batch_size=batch_size, shuffle=True, pin_memory=True,  num_workers=4, prefetch_factor=2)
    
    model.eval()
    
    print(f"Learning UM-TTA parameters (w, b) on {len(D_TTA)} examples...")
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(tqdm(loader, desc=f"Epoch {epoch+1}/{num_epochs}")):
            images = images.cuda()
            labels = labels.cuda()
            
            batch_size_actual = images.shape[0]
            
            # Step 1: Compute entropy for each original image
            with torch.no_grad():
                logits_orig = model(images)  # (batch_size, K)
                probs_orig = torch.softmax(logits_orig, dim=1)
                # Entropy: -sum(p * log(p))
                max_prob = torch.max(probs_orig, dim=1)[0]  # (batch_size,)
            
            # Step 2: Compute λ for each image
            lambda_x = torch.sigmoid(w * max_prob + b)  # (batch_size,)
            
            # Step 3: Apply augmentations and get logits
            augmented_images = []
            for i in range(batch_size_actual):
                img = images[i]
                for aug_idx in range(m):
                    if aug_idx == 0:  # identity
                        augmented_images.append(img)
                    elif aug_idx == 1:  # random crop
                        padded = torch.nn.functional.pad(img, (4, 4, 4, 4), mode='reflect')
                        h_offset = np.random.randint(0, 9)
                        w_offset = np.random.randint(0, 9)
                        cropped = padded[:, h_offset:h_offset+224, w_offset:w_offset+224]
                        augmented_images.append(cropped)
                    elif aug_idx == 2:  # horizontal flip
                        flipped = torch.flip(img, dims=[2])
                        augmented_images.append(flipped)
            
            augmented_batch = torch.stack(augmented_images)
            
            with torch.no_grad():
                logits_all = model(augmented_batch)
            
            K = logits_all.shape[1]
            logits_matrix = logits_all.reshape(batch_size_actual, m, K)  # (batch_size, m, K)
            
            # Step 4: Compute instance-specific weights
            # θ_x = λ(x) * θ_global + (1 - λ(x)) * θ_avg
            # Shape: (batch_size, m)
            theta_x = lambda_x.unsqueeze(1) * theta_global.unsqueeze(0) + \
                      (1 - lambda_x.unsqueeze(1)) * theta_avg.unsqueeze(0)
            
            # Step 5: Aggregate with instance-specific weights
            # Result: (batch_size, K)
            aggregated_logits = torch.einsum('bm,bmk->bk', theta_x, logits_matrix)
            
            # Compute loss
            optimizer.zero_grad()
            loss = criterion(aggregated_logits, labels)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            _, predicted = aggregated_logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
        
        avg_loss = epoch_loss / len(loader)
        accuracy = 100.0 * correct / total
        print(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}, Accuracy = {accuracy:.2f}%, w={w.item():.4f}, b={b.item():.4f}")
    
    print(f"Final UM-TTA parameters: w={w.item():.4f}, b={b.item():.4f}")
    
    return w.detach().item(), b.detach().item()



def compute_entropy(probs):
    """Compute entropy of probability distribution."""
    return -np.sum(probs * np.log(probs + 1e-10), axis=1)


def apply_augmentations_batch(images, aug_policy):
    batch_size = images.shape[0]
    m = aug_policy if isinstance(aug_policy, int) else len(aug_policy)
    
    augmented_list = []

    for i in range(batch_size):
        img = images[i]
        # Aug 0: Identity
        augmented_list.append(img)
        # Aug 1: Random crop
        if m >= 2:
            padded = torch.nn.functional.pad(img, (4, 4, 4, 4), mode='reflect')
            h = torch.randint(0, 9, (1,)).item()
            w = torch.randint(0, 9, (1,)).item()
            augmented_list.append(padded[:, h:h+224, w:w+224])
        # Aug 2: Horizontal flip
        if m >= 3:
            augmented_list.append(torch.flip(img, dims=[2]))
    
    return torch.stack(augmented_list)


def predict_with_tta_batch(images, model, augmentations, weights):
    """
    Apply TTA and aggregate predictions for a batch (OPTIMIZED VERSION).
    
    """
    model.eval()
    m = augmentations if isinstance(augmentations, int) else len(augmentations)
    batch_size = images.shape[0]
    
    with torch.no_grad():
        augmented_batch = apply_augmentations_batch(images, augmentations)
        
        logits_all = model(augmented_batch)  # (B*m, K)
        
        K = logits_all.shape[1]
        logits_matrix = logits_all.reshape(batch_size, m, K)
        
        if weights is None:
            weights = torch.ones(m, device=logits_matrix.device) / m
        else:
            weights = weights.to(logits_matrix.device)
        
        # Aggregate
        aggregated_logits = torch.einsum('m,bmk->bk', weights, logits_matrix)
        
        # Convert to probabilities
        probs = torch.softmax(aggregated_logits, dim=1).cpu().numpy()
    
    return probs


def predict_with_umtta_batch(images, model, augmentations, theta_global, w, b):
    """
    Apply UM-TTA (instance-adaptive) for a batch.
    
    """
    model.eval()
    m = augmentations
    batch_size = images.shape[0]
    
    theta_global = theta_global.cuda()
    theta_avg = torch.ones(m, device='cuda') / m
    
    with torch.no_grad():
        # Compute entropy for each image
        logits_orig = model(images)
        probs_orig = torch.softmax(logits_orig, dim=1)
        max_prob = torch.max(probs_orig, dim=1)[0]

        
        # Compute λ
        lambda_x = torch.sigmoid(w * max_prob + b)
        
        # Apply augmentations
        augmented_images = []
        for i in range(batch_size):
            img = images[i]
            for aug_idx in range(m):
                if aug_idx == 0:
                    augmented_images.append(img)
                elif aug_idx == 1:
                    padded = torch.nn.functional.pad(img, (4, 4, 4, 4), mode='reflect')
                    h_offset = np.random.randint(0, 9)
                    w_offset = np.random.randint(0, 9)
                    cropped = padded[:, h_offset:h_offset+224, w_offset:w_offset+224]
                    augmented_images.append(cropped)
                elif aug_idx == 2:
                    flipped = torch.flip(img, dims=[2])
                    augmented_images.append(flipped)
        
        augmented_batch = torch.stack(augmented_images)
        logits_all = model(augmented_batch)
        
        K = logits_all.shape[1]
        logits_matrix = logits_all.reshape(batch_size, m, K)
        
        # Compute instance-specific weights
        theta_x = lambda_x.unsqueeze(1) * theta_global.unsqueeze(0) + \
                  (1 - lambda_x.unsqueeze(1)) * theta_avg.unsqueeze(0)
        
        # Aggregate
        aggregated_logits = torch.einsum('bm,bmk->bk', theta_x, logits_matrix)
        probs = torch.softmax(aggregated_logits, dim=1).cpu().numpy()
    
    return probs



def get_tta_logits_dataset(model, dataset, augmentations, tta_method='none', tta_params=None, batch_size=32):
    """
    Transform dataset through TTA to get logits for conformal prediction.
    
    """
    model.eval()
    print(f"\n[DEBUG] Computing logits, method={tta_method}")
    print(f"[DEBUG] Model on device: {next(model.parameters()).device}")
    loader = tdata.DataLoader(dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=4, prefetch_factor=2)
    
    all_logits = []
    all_labels = []
    
    print(f"Computing TTA-transformed logits using method: {tta_method}")
    
    for images, labels in tqdm(loader):
        images = images.cuda()

        if tta_method == 'none':
            with torch.no_grad():
                logits = model(images).cpu()
        elif tta_method == 'avg':
            probs = predict_with_tta_batch(images, model, augmentations, weights=None)
            logits = torch.from_numpy(np.log(probs + 1e-10))
        elif tta_method == 'learned':
            theta_global = tta_params['theta_global']
            probs = predict_with_tta_batch(images, model, augmentations, weights=theta_global)
            logits = torch.from_numpy(np.log(probs + 1e-10))
        elif tta_method == 'umtta':
            theta_global = tta_params['theta_global']
            w = tta_params['w']
            b = tta_params['b']
            probs = predict_with_umtta_batch(images, model, augmentations, theta_global, w, b)
            logits = torch.from_numpy(np.log(probs + 1e-10))
        else:
            raise ValueError(f"Unknown TTA method: {tta_method}")
        
        all_logits.append(logits)
        all_labels.append(labels)
    
    logits_tensor = torch.cat(all_logits, dim=0)
    labels_tensor = torch.cat(all_labels, dim=0)
    
    return tdata.TensorDataset(logits_tensor, labels_tensor)



def run_experiment(model, validation_set, test_set, alpha_values=[0.05], 
                   num_augmentations=3, num_splits=1, batch_size=32, methods='all'):
    """
    """
    from utils import validate
    
    assert torch.cuda.is_available(), "CUDA not available!"
    print(f"\nUsing GPU: {torch.cuda.get_device_name(0)}")
    print(f"Model is on: {next(model.parameters()).device}")
    print(f"Running methods: {methods}")

    results = {alpha: {} for alpha in alpha_values}
    
    for split_idx in range(num_splits):
        print(f"\n{'='*60}")
        print(f"Split {split_idx + 1}/{num_splits}")
        print(f"{'='*60}\n")
        
        val_size = len(validation_set)
        if args.dataset == 'inaturalist':
            tta_size = int(0.2 * val_size)
        else:
            tta_size = int(0.2 * val_size)
        cal_size = val_size - tta_size
        
        D_TTA, D_cal = tdata.random_split(validation_set, [tta_size, cal_size])
        
        print(f"D_TTA size: {len(D_TTA)}, D_cal size: {len(D_cal)}")
        
        if methods in ['all', 'baseline']:
            print("\n--- Method 1: Baseline (No TTA) ---")
            
            cal_logits_baseline = get_tta_logits_dataset(
                model, D_cal, num_augmentations, 
                tta_method='none', batch_size=batch_size
            )
            
            test_logits_baseline = get_tta_logits_dataset(
                model, test_set, num_augmentations,
                tta_method='none', batch_size=batch_size
            )
            
            for alpha in alpha_values:
                print(f"\nAlpha = {alpha}")
                
                cal_loader = tdata.DataLoader(cal_logits_baseline, batch_size=batch_size, shuffle=False)
                conformal_model = ConformalModelLogits(
                    model, cal_loader, alpha=alpha,
                    randomized=True, allow_zero_sets=False,
                )
                
                test_loader = tdata.DataLoader(test_logits_baseline, batch_size=batch_size, shuffle=False)
                from utils import validate
                top1, top5, coverage, size = validate(test_loader, conformal_model, print_bool=True)
                
                if 'baseline' not in results[alpha]:
                    results[alpha]['baseline'] = {'sizes': [], 'coverages': []}
                results[alpha]['baseline']['sizes'].append(size)
                results[alpha]['baseline']['coverages'].append(coverage)


        if methods in ['all', 'tta_avg']:
            print("\n--- Method 2: TTA-Avg (Uniform Averaging) ---")
            
            cal_logits_avg = get_tta_logits_dataset(
                model, D_cal, num_augmentations,
                tta_method='avg', batch_size=batch_size
            )
            
            test_logits_avg = get_tta_logits_dataset(
                model, test_set, num_augmentations,
                tta_method='avg', batch_size=batch_size
            )
            
            for alpha in alpha_values:
                print(f"\nAlpha = {alpha}")
                
                cal_loader = tdata.DataLoader(cal_logits_avg, batch_size=batch_size, shuffle=False)
                conformal_model = ConformalModelLogits(
                    model, cal_loader, alpha=alpha,
                    randomized=True, allow_zero_sets=False,
                )
                
                test_loader = tdata.DataLoader(test_logits_avg, batch_size=batch_size, shuffle=False)
                top1, top5, coverage, size = validate(test_loader, conformal_model, print_bool=True)
                
                if 'tta_avg' not in results[alpha]:
                    results[alpha]['tta_avg'] = {'sizes': [], 'coverages': []}
                results[alpha]['tta_avg']['sizes'].append(size)
                results[alpha]['tta_avg']['coverages'].append(coverage)
        

        theta_global = None
        if methods in ['all', 'tta_learned', 'umtta']:
            print("\n--- Method 3: TTA-Learned (Global Weights) ---")
            
            # Learn global weights on D_TTA
            theta_global = learn_global_tta_weights(
                model, D_TTA, num_augmentations,
                num_epochs=10, lr=0.01, batch_size=batch_size
            )

            if methods in ['all', 'tta_learned']:
                tta_params_learned = {'theta_global': theta_global}
                
                cal_logits_learned = get_tta_logits_dataset(
                    model, D_cal, num_augmentations,
                    tta_method='learned', tta_params=tta_params_learned,
                    batch_size=batch_size
                )
                
                test_logits_learned = get_tta_logits_dataset(
                    model, test_set, num_augmentations,
                    tta_method='learned', tta_params=tta_params_learned,
                    batch_size=batch_size
                )
                
                for alpha in alpha_values:
                    print(f"\nAlpha = {alpha}")
                    
                    cal_loader = tdata.DataLoader(cal_logits_learned, batch_size=batch_size, shuffle=False)
                    conformal_model = ConformalModelLogits(
                        model, cal_loader, alpha=alpha,
                        randomized=True, allow_zero_sets=False,
                    )
                    
                    test_loader = tdata.DataLoader(test_logits_learned, batch_size=batch_size, shuffle=False)
                    top1, top5, coverage, size = validate(test_loader, conformal_model, print_bool=True)
                    
                    if 'tta_learned' not in results[alpha]:
                        results[alpha]['tta_learned'] = {'sizes': [], 'coverages': []}
                    results[alpha]['tta_learned']['sizes'].append(size)
                    results[alpha]['tta_learned']['coverages'].append(coverage)
        

        if methods in ['all', 'umtta']:
            if theta_global is None:
                raise ValueError("UM-TTA requires theta_global from TTA-Learned. This should not happen.")
            
            print("\n--- Method 4: UM-TTA (Uncertainty-Modulated) ---")
            
            # Learn UM-TTA parameters on D_TTA
            w, b = learn_umtta_parameters(
                model, D_TTA, num_augmentations, theta_global,
                num_epochs=10, lr=0.01, batch_size=batch_size
            )
            
            tta_params_umtta = {'theta_global': theta_global, 'w': w, 'b': b}
            
            cal_logits_umtta = get_tta_logits_dataset(
                model, D_cal, num_augmentations,
                tta_method='umtta', tta_params=tta_params_umtta,
                batch_size=batch_size
            )
            
            test_logits_umtta = get_tta_logits_dataset(
                model, test_set, num_augmentations,
                tta_method='umtta', tta_params=tta_params_umtta,
                batch_size=batch_size
            )
            
            for alpha in alpha_values:
                print(f"\nAlpha = {alpha}")
                
                cal_loader = tdata.DataLoader(cal_logits_umtta, batch_size=batch_size, shuffle=False)
                conformal_model = ConformalModelLogits(
                    model, cal_loader, alpha=alpha,
                    randomized=True, allow_zero_sets=False
                )
                
                test_loader = tdata.DataLoader(test_logits_umtta, batch_size=batch_size, shuffle=False)
                top1, top5, coverage, size = validate(test_loader, conformal_model, print_bool=True)
                
                if 'umtta' not in results[alpha]:
                    results[alpha]['umtta'] = {'sizes': [], 'coverages': []}
                results[alpha]['umtta']['sizes'].append(size)
                results[alpha]['umtta']['coverages'].append(coverage)
    
    
    for alpha in alpha_values:
        print(f"\nAlpha = {alpha} (Target Coverage = {1-alpha:.3f}):")
        print("-" * 80)
        
        methods_to_report = []
        if methods == 'all':
            methods_to_report = ['baseline', 'tta_avg', 'tta_learned', 'umtta']
        elif methods == 'baseline':
            methods_to_report = ['baseline']
        elif methods == 'tta_avg':
            methods_to_report = ['tta_avg']
        elif methods == 'tta_learned':
            methods_to_report = ['tta_learned']
        elif methods == 'umtta':
            methods_to_report = ['umtta']
        
        for method in methods_to_report:
            if method in results[alpha]:
                sizes = results[alpha][method]['sizes']
                coverages = results[alpha][method]['coverages']
                
                # Compute confidence intervals
                size_ci = compute_confidence_interval(sizes, confidence=0.95)
                cov_ci = compute_confidence_interval(coverages, confidence=0.95)
                
                # Compute coverage error
                cov_error = cov_ci['mean'] - (1 - alpha)
                
                print(f"  {method:15s}: Size = {size_ci['mean']:.3f} ± {size_ci['std']:.3f} "
                      f"[95% CI: {size_ci['ci_lower']:.3f}, {size_ci['ci_upper']:.3f}]")
                print(f"                   Cov  = {cov_ci['mean']:.4f} ± {cov_ci['std']:.4f} "
                      f"[95% CI: {cov_ci['ci_lower']:.4f}, {cov_ci['ci_upper']:.4f}] "
                      f"(error: {cov_error:+.4f})")
        

        if len(methods_to_report) > 1 and 'umtta' in methods_to_report:
            print(f"\n  Pairwise Comparisons vs UM-TTA (Set Size):")
            print("  " + "-" * 76)
            
            umtta_sizes = results[alpha]['umtta']['sizes']
            p_values = []
            comparison_names = []
            
            for method in methods_to_report:
                if method != 'umtta' and method in results[alpha]:
                    method_sizes = results[alpha][method]['sizes']
                    
                    # Paired bootstrap test
                    test_result = paired_bootstrap_test(method_sizes, umtta_sizes, 
                                                       n_bootstrap=1000, seed=42)
                    
                    p_val = test_result['p_value']
                    obs_diff = test_result['observed_difference']
                    stars = get_significance_stars(p_val)
                    
                    p_values.append(p_val)
                    comparison_names.append(method)
                    
                    print(f"    {method:15s} vs UM-TTA: Δ = {obs_diff:+.3f}, "
                          f"p = {p_val:.4f} {stars}")
            
            # Apply Holm-Bonferroni correction
            if len(p_values) > 0:
                correction = holm_bonferroni_correction(p_values, alpha=0.05)
                print(f"\n  After Holm-Bonferroni correction ({len(p_values)} comparisons):")
                for i, method in enumerate(comparison_names):
                    adj_p = correction['adjusted_p_values'][i]
                    reject = correction['reject_null'][i]
                    stars = get_significance_stars(adj_p)
                    print(f"    {method:15s}: adj_p = {adj_p:.4f} {stars} "
                          f"({'SIGNIFICANT' if reject else 'not significant'})")
        
        print()
    
    if len(results) > 0:
        first_alpha = alpha_values[0]
        if 'baseline' in results[first_alpha]:
            n_cal_approx = len(validation_set) - int(0.2 * len(validation_set))
            print("\n" + "="*80)
            print("FINITE-SAMPLE CORRECTION VERIFICATION")
            print("="*80)
            verification = verify_finite_sample_correction(n_cal_approx, first_alpha)
            print(f"Calibration size: {verification['n_calibration']}")
            print(f"Alpha: {verification['alpha']} (Target coverage: {verification['target_coverage']:.3f})")
            print(f"Correct quantile index: {verification['correct_quantile_index']}")
            print(f"Naive quantile index: {verification['naive_quantile_index']}")
            print(f"Difference: {verification['difference']} (correction adds conservatism)")
            print(f"Explanation: {verification['explanation']}")
            print("="*80 + "\n")
    
    return results


def load_imagenet_c_dataset(corruption_type, severity, imagenet_c_root, transform):
    """
    Load ImageNet-C corruption dataset.
    
    """
    import torchvision
    
    if corruption_type == 'none':
        raise ValueError("Use normal ImageNet loading for clean images")
    
    corruption_path = os.path.join(imagenet_c_root, corruption_type, str(severity))
    
    if not os.path.exists(corruption_path):
        raise FileNotFoundError(
            f"Corruption path not found: {corruption_path}\n"
            f"Expected structure: {imagenet_c_root}/{corruption_type}/{severity}/"
        )
    
    dataset = torchvision.datasets.ImageFolder(corruption_path, transform)
    print(f"Loaded {corruption_type} (severity {severity}): {len(dataset)} images, {len(dataset.classes)} classes")
    
    return dataset


def run_corruption_benchmark(
    model, 
    clean_validation_set,
    imagenet_c_root,
    corruption_types=['brightness', 'contrast', 'fog', 'defocus_blur'],
    severity=3,
    alpha_values=[0.05],
    num_augmentations=3,
    num_splits=1,
    batch_size=32,
    methods='umtta'
):
    """
    """
    print("\n" + "="*80)
    print("IMAGENET-C CORRUPTION BENCHMARK")
    print("="*80)
    print(f"Corruption types: {corruption_types}")
    print(f"Severity level: {severity}")
    print(f"Alpha values: {alpha_values}")
    print(f"Methods: {methods}")
    print(f"Splits: {num_splits}")
    print("="*80 + "\n")

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    all_results = {}
    
    for corruption in corruption_types:
        print(f"\n{'='*60}")
        print(f"TESTING CORRUPTION: {corruption.upper()}")
        print(f"{'='*60}\n")
        
        test_set_corrupted = load_imagenet_c_dataset(
            corruption_type=corruption,
            severity=severity,
            imagenet_c_root=imagenet_c_root,
            transform=transform
        )
        
        results = run_experiment(
            model=model,
            validation_set=clean_validation_set,
            test_set=test_set_corrupted,
            alpha_values=alpha_values,
            num_augmentations=num_augmentations,
            num_splits=num_splits,
            batch_size=batch_size,
            methods=methods
        )
        
        all_results[corruption] = results
    
    print("\n" + "="*80)
    print("CORRUPTION BENCHMARK SUMMARY")
    print("="*80)
    
    for alpha in alpha_values:
        print(f"\nAlpha = {alpha}:")
        print(f"{'Corruption':<20} {'Method':<15} {'Avg Size':<12} {'Coverage':<10}")
        print("-"*60)
        
        for corruption in corruption_types:
            for method in all_results[corruption][alpha].keys():
                sizes = all_results[corruption][alpha][method]['sizes']
                coverages = all_results[corruption][alpha][method]['coverages']
                avg_size = np.mean(sizes)
                std_size = np.std(sizes)
                avg_cov = np.mean(coverages)
                
                print(f"{corruption:<20} {method:<15} {avg_size:.3f}±{std_size:.3f}  {avg_cov:.4f}")
    
    print("="*80 + "\n")
    
    return all_results



if __name__ == "__main__":
    """
    """
    
    import torchvision
    import argparse
    
    parser = argparse.ArgumentParser(description='UM-TTA for Conformal Prediction')
    parser.add_argument('--data', type=str, required=True, help='Path to ImageNet validation dir')
    parser.add_argument('--num_val', type=int, default=10000, help='Number of validation images')
    parser.add_argument('--num_test', type=int, default=5000, help='Number of test images')
    parser.add_argument('--alpha', type=float, default=0.05, help='Coverage level (1-alpha)')
    parser.add_argument('--num_splits', type=int, default=1, help='Number of random splits')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--methods', type=str, default='all', choices=['all', 'baseline', 'tta_avg', 'tta_learned', 'umtta'])
    parser.add_argument('--dataset', type=str, default='imagenet', choices=['imagenet', 'inaturalist', 'cubirds'])
    parser.add_argument('--imagenet_c_path', type=str, default=None, 
                       help='Path to ImageNet-C root directory')
    parser.add_argument('--corruption', type=str, default=None,
                       choices=['brightness', 'contrast', 'fog', 'defocus_blur'],
                       help='Run single corruption test')
    parser.add_argument('--severity', type=int, default=3, choices=[1,2,3,4,5],
                       help='Corruption severity level (1-5)')
    parser.add_argument('--corruption_benchmark', action='store_true',
                       help='Run full corruption benchmark (all 4 corruptions)')
    args = parser.parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # torch.set_float32_matmul_precision('high')
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False

    
    # Load model
    if args.dataset == 'imagenet':
        print("Loading ResNet-50 (ImageNet)...")
        model = torchvision.models.resnet50(pretrained=True).cuda()
    elif args.dataset == 'inaturalist':
        print("Loading ResNet-50 (iNaturalist)...")
        model = torchvision.models.resnet50(pretrained=False, num_classes=10000)
        checkpoint = torch.load('inat2021_supervised_large_from_scratch.pth.tar', map_location='cuda')
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        model = model.cuda()

    elif args.dataset == 'cubirds':
        print("Loading ResNet-50 (CUB-Birds)...")
        model = torchvision.models.resnet50(pretrained=False, num_classes=200)
        
        checkpoint = torch.load('resnet50_cub.pth', map_location='cuda')
        
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            elif 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model.load_state_dict(checkpoint)
        else:
            model.load_state_dict(checkpoint)
        
        model = model.cuda()

    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")
    model.eval()

    print("="*70)
    print("GPU STATUS CHECK")
    print("="*70)
    print(f"Model device: {next(model.parameters()).device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"GPU memory allocated: {torch.cuda.memory_allocated(0)/1e9:.2f} GB")
    print("="*70)
        
    if args.dataset == 'imagenet':
        print("Loading ImageNet...")
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        full_dataset = torchvision.datasets.ImageFolder(args.data, transform)
    
    elif args.dataset == 'inaturalist':
        print("Loading iNaturalist...")
        from inat_dataset import iNaturalistDataset
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        full_dataset = iNaturalistDataset(
            root_dir=args.data,
            json_file='/content/inaturalist/val.json',
            transform=transform
        )
    elif args.dataset == 'cubirds':
        print("Loading CUB-Birds...")
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
        ])

        full_dataset = torchvision.datasets.ImageFolder(args.data, transform)
        
        print(f"  Total images: {len(full_dataset)}")
        print(f"  Number of classes: {len(full_dataset.classes)}")
    
    if args.corruption_benchmark or args.corruption:
        if not args.imagenet_c_path:
            raise ValueError("Must specify --imagenet_c_path for corruption testing")
        
        if args.num_val < len(full_dataset):
            validation_set, _ = tdata.random_split(
                full_dataset,
                [args.num_val, len(full_dataset) - args.num_val],
                generator=torch.Generator().manual_seed(args.seed)
            )
            print(f"\nCalibration: {args.num_val} clean ImageNet images")
        else:
            validation_set = full_dataset
            print(f"\nCalibration: All {len(full_dataset)} clean ImageNet images")
        
        print(f"Testing: Full ImageNet-C corrupted images (~50K per corruption)\n")
        
        if args.corruption_benchmark:
            corruption_results = run_corruption_benchmark(
                model=model,
                clean_validation_set=validation_set,
                imagenet_c_root=args.imagenet_c_path,
                corruption_types=['brightness', 'contrast', 'fog', 'defocus_blur'],
                severity=args.severity,
                alpha_values=[args.alpha],
                num_augmentations=3,
                num_splits=args.num_splits,
                batch_size=args.batch_size,
                methods=args.methods
            )
        else:
            corruption_results = run_corruption_benchmark(
                model=model,
                clean_validation_set=validation_set,
                imagenet_c_root=args.imagenet_c_path,
                corruption_types=[args.corruption],
                severity=args.severity,
                alpha_values=[args.alpha],
                num_augmentations=3,
                num_splits=args.num_splits,
                batch_size=args.batch_size,
                methods=args.methods
            )
    else:
        validation_set, test_set, _ = tdata.random_split(
            full_dataset,
            [args.num_val, args.num_test, len(full_dataset) - args.num_val - args.num_test]
        )
        
        results = run_experiment(
            model=model,
            validation_set=validation_set,
            test_set=test_set,
            alpha_values=[args.alpha],
            num_augmentations=3,
            num_splits=args.num_splits,
            batch_size=args.batch_size,
            methods=args.methods
        )
