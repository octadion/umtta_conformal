import numpy as np
import torch
import torch.utils.data as tdata
from scipy.special import softmax


def estimate_importance_weights(cal_features, test_features, method='kde'):
    """
    Estimate importance weights w(x) = p_test(x) / p_cal(x).

    """
    if method == 'kde':
        from sklearn.neighbors import KernelDensity
        
        # Fit KDE on calibration set
        kde_cal = KernelDensity(bandwidth=1.0, kernel='gaussian')
        kde_cal.fit(cal_features)
        
        # Fit KDE on test set
        kde_test = KernelDensity(bandwidth=1.0, kernel='gaussian')
        kde_test.fit(test_features)
        
        # Compute density ratios
        log_dens_test = kde_test.score_samples(cal_features)
        log_dens_cal = kde_cal.score_samples(cal_features)
        
        weights = np.exp(log_dens_test - log_dens_cal)
        
        # Clip to avoid extreme weights
        weights = np.clip(weights, 0.1, 10.0)
        
        # Normalize
        weights = weights / np.sum(weights) * len(weights)
        
    elif method == 'discriminator':
        # Train binary classifier to discriminate cal vs test
        # Weight is proportional to p(test|x) / p(cal|x)
        
        from sklearn.ensemble import RandomForestClassifier
        
        # Label calibration as 0, test as 1
        X = np.vstack([cal_features, test_features])
        y = np.concatenate([np.zeros(len(cal_features)), np.ones(len(test_features))])
        
        # Train classifier
        clf = RandomForestClassifier(n_estimators=100, max_depth=10)
        clf.fit(X, y)
        
        # Predict probabilities on calibration set
        probs = clf.predict_proba(cal_features)[:, 1]  # p(test|x)
        
        # Weight = p(test|x) / p(cal|x) = p(test|x) / (1 - p(test|x))
        weights = probs / (1 - probs + 1e-6)
        
        # Clip and normalize
        weights = np.clip(weights, 0.1, 10.0)
        weights = weights / np.sum(weights) * len(weights)
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return weights


def weighted_conformal_predict(cal_logits, cal_labels, test_logits, test_labels,
                               cal_weights, alpha=0.05, score_type='softmax'):
    """
    Weighted conformal prediction with importance weights.
    
    """
    # Compute nonconformity scores
    cal_probs = softmax(cal_logits, axis=1)
    test_probs = softmax(test_logits, axis=1)
    
    n_cal = len(cal_labels)
    n_test = len(test_labels)
    
    # Calibration scores
    cal_scores = np.zeros(n_cal)
    for i in range(n_cal):
        if score_type == 'softmax':
            cal_scores[i] = 1 - cal_probs[i, cal_labels[i]]
        else:
            raise ValueError(f"Score type {score_type} not implemented for weighted CP")
    
    # Weighted quantile
    # Sort scores and weights
    sorted_indices = np.argsort(cal_scores)
    sorted_scores = cal_scores[sorted_indices]
    sorted_weights = cal_weights[sorted_indices]
    
    # Cumulative weighted sum
    cum_weights = np.cumsum(sorted_weights)
    total_weight = np.sum(cal_weights)
    
    # Find quantile
    target_weight = (1 - alpha) * total_weight
    q_idx = np.searchsorted(cum_weights, target_weight)
    q_hat = sorted_scores[min(q_idx, n_cal - 1)]
    
    # Form prediction sets on test
    prediction_sets = []
    for i in range(n_test):
        test_scores_all = 1 - test_probs[i]
        pred_set = np.where(test_scores_all <= q_hat)[0].tolist()
        prediction_sets.append(pred_set)
    
    # Compute coverage and size
    coverage = np.mean([test_labels[i] in pred_set 
                       for i, pred_set in enumerate(prediction_sets)])
    avg_size = np.mean([len(pred_set) for pred_set in prediction_sets])
    
    return {
        'coverage': coverage,
        'avg_size': avg_size,
        'prediction_sets': prediction_sets,
        'q_hat': q_hat
    }


def run_weighted_cp_experiment(model, clean_cal_set, corrupted_test_set, 
                               alpha=0.05, batch_size=32):
    """
    Run weighted CP experiment on distribution shift scenario.
    
    """
    print("\n" + "="*80)
    print("WEIGHTED CONFORMAL PREDICTION FOR DISTRIBUTION SHIFT")
    print("="*80)
    
    # Extract logits and features
    print("Extracting logits and features...")
    
    cal_loader = tdata.DataLoader(clean_cal_set, batch_size=batch_size, shuffle=False)
    test_loader = tdata.DataLoader(corrupted_test_set, batch_size=batch_size, shuffle=False)
    
    model.eval()
    
    # Calibration
    cal_logits_list, cal_labels_list, cal_features_list = [], [], []
    with torch.no_grad():
        for images, labels in cal_loader:
            images = images.cuda()
            logits = model(images)
            
            # Extract features from penultimate layer
            if hasattr(model, 'avgpool'):
                features = model.avgpool(model.layer4(model.layer3(
                    model.layer2(model.layer1(model.maxpool(
                        model.relu(model.bn1(model.conv1(images))))))))) 
                features = torch.flatten(features, 1)
            else:
                features = logits
            
            cal_logits_list.append(logits.cpu())
            cal_labels_list.append(labels)
            cal_features_list.append(features.cpu())
    
    cal_logits = torch.cat(cal_logits_list, dim=0).numpy()
    cal_labels = torch.cat(cal_labels_list, dim=0).numpy()
    cal_features = torch.cat(cal_features_list, dim=0).numpy()
    
    # Test
    test_logits_list, test_labels_list, test_features_list = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.cuda()
            logits = model(images)
            
            if hasattr(model, 'avgpool'):
                features = model.avgpool(model.layer4(model.layer3(
                    model.layer2(model.layer1(model.maxpool(
                        model.relu(model.bn1(model.conv1(images)))))))))
                features = torch.flatten(features, 1)
            else:
                features = logits
            
            test_logits_list.append(logits.cpu())
            test_labels_list.append(labels)
            test_features_list.append(features.cpu())
    
    test_logits = torch.cat(test_logits_list, dim=0).numpy()
    test_labels = torch.cat(test_labels_list, dim=0).numpy()
    test_features = torch.cat(test_features_list, dim=0).numpy()
    
    print(f"  Calibration: {len(cal_labels)} samples")
    print(f"  Test: {len(test_labels)} samples")
    
    # Estimate importance weights
    print("\nEstimating importance weights...")
    weights = estimate_importance_weights(cal_features, test_features, method='kde')
    print(f"  Weight statistics: min={weights.min():.3f}, max={weights.max():.3f}, "
          f"mean={weights.mean():.3f}")
    
    # Standard CP (no weights)
    print("\nRunning standard CP (no weights)...")
    uniform_weights = np.ones(len(cal_labels))
    standard_results = weighted_conformal_predict(
        cal_logits, cal_labels, test_logits, test_labels,
        uniform_weights, alpha=alpha
    )
    
    # Weighted CP
    print("Running weighted CP...")
    weighted_results = weighted_conformal_predict(
        cal_logits, cal_labels, test_logits, test_labels,
        weights, alpha=alpha
    )
    
    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)
    print(f"Target coverage: {1-alpha:.3f}")
    print(f"\nMethod              Coverage    Set Size    Coverage Error")
    print("-" * 70)
    print(f"Standard CP         {standard_results['coverage']:.4f}      "
          f"{standard_results['avg_size']:.3f}       "
          f"{standard_results['coverage'] - (1-alpha):+.4f}")
    print(f"Weighted CP         {weighted_results['coverage']:.4f}      "
          f"{weighted_results['avg_size']:.3f}       "
          f"{weighted_results['coverage'] - (1-alpha):+.4f}")
    print("\nNote: Under distribution shift, standard CP may fail to maintain coverage.")
    print("      Weighted CP attempts to correct for shift, often improving coverage.")
    print("="*80 + "\n")
    
    return {
        'standard_cp': standard_results,
        'weighted_cp': weighted_results,
        'weights': weights
    }


if __name__ == "__main__":
    import argparse
    import torchvision
    import torchvision.transforms as transforms
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True, help='Clean ImageNet val path')
    parser.add_argument('--imagenet_c', type=str, required=True, help='ImageNet-C root')
    parser.add_argument('--corruption', type=str, default='brightness')
    parser.add_argument('--severity', type=int, default=3)
    parser.add_argument('--num_cal', type=int, default=5000)
    parser.add_argument('--alpha', type=float, default=0.05)
    args = parser.parse_args()
    
    model = torchvision.models.resnet50(pretrained=True).cuda()
    model.eval()
    
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    clean_dataset = torchvision.datasets.ImageFolder(args.data, transform)
    clean_cal_set, _ = tdata.random_split(clean_dataset, 
                                          [args.num_cal, len(clean_dataset) - args.num_cal])
    
    corruption_path = f"{args.imagenet_c}/{args.corruption}/{args.severity}"
    corrupted_test_set = torchvision.datasets.ImageFolder(corruption_path, transform)
    
    results = run_weighted_cp_experiment(
        model, clean_cal_set, corrupted_test_set, alpha=args.alpha
    )
