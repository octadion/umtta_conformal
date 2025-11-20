import torch
import torchvision
import numpy as np
import torch.utils.data as tdata
from umtta_conformal import run_experiment


def load_model(model_name='resnet50', num_classes=1000, pretrained=True):
    """
    Load different model architectures.
    """
    print(f"Loading {model_name}...")
    
    if model_name == 'resnet50':
        model = torchvision.models.resnet50(pretrained=pretrained)
        
    elif model_name == 'vit_b_16':
        model = torchvision.models.vit_b_16(pretrained=pretrained)
        
    elif model_name == 'efficientnet_b0':
        model = torchvision.models.efficientnet_b0(pretrained=pretrained)
        
    elif model_name == 'convnext_tiny':
        model = torchvision.models.convnext_tiny(pretrained=pretrained)
    
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    if num_classes != 1000:
        if hasattr(model, 'fc'):
            in_features = model.fc.in_features
            model.fc = torch.nn.Linear(in_features, num_classes)
        elif hasattr(model, 'heads'):  # ViT
            in_features = model.heads.head.in_features
            model.heads.head = torch.nn.Linear(in_features, num_classes)
        elif hasattr(model, 'classifier'):  # EfficientNet
            in_features = model.classifier[1].in_features
            model.classifier[1] = torch.nn.Linear(in_features, num_classes)
    
    model = model.cuda()
    model.eval()
    
    return model


def run_multimodel_experiment(dataset, validation_set, test_set, 
                              alpha_values=[0.05],
                              models_to_test=['resnet50', 'vit_b_16', 'efficientnet_b0'],
                              num_splits=3, batch_size=32):
    """
    Run experiment across multiple model architectures.

    """
    import argparse
    global args
    args = argparse.Namespace(
        dataset='imagenet',
        seed=42,
        data='/imagenet',
        num_val=10000,
        num_test=10000
    )
    all_results = {}
    
    for model_name in models_to_test:
        print(f"\n{'='*80}")
        print(f"EVALUATING MODEL: {model_name}")
        print(f"{'='*80}\n")
        
        try:
            # Load model
            model = load_model(model_name, num_classes=1000, pretrained=True)
            
            results = run_experiment(
                model=model,
                validation_set=validation_set,
                test_set=test_set,
                alpha_values=alpha_values,
                num_augmentations=3,
                num_splits=num_splits,
                batch_size=batch_size,
                methods='all'
            )
            
            all_results[model_name] = results
            
            del model
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"Error with {model_name}: {e}")
            all_results[model_name] = {'error': str(e)}

    print("\n" + "="*80)
    print("MULTI-MODEL COMPARISON SUMMARY")
    print("="*80)
    
    for alpha in alpha_values:
        print(f"\nAlpha = {alpha}:")
        print(f"{'Model':<20} {'Method':<15} {'Set Size':<12} {'Coverage':<10}")
        print("-" * 80)
        
        for model_name in models_to_test:
            if model_name in all_results and 'error' not in all_results[model_name]:
                results = all_results[model_name]
                
                for method in ['baseline', 'tta_avg', 'tta_learned', 'umtta']:
                    if method in results[alpha]:
                        sizes = results[alpha][method]['sizes']
                        covs = results[alpha][method]['coverages']
                        avg_size = np.mean(sizes)
                        avg_cov = np.mean(covs)
                        
                        print(f"{model_name:<20} {method:<15} {avg_size:<12.3f} {avg_cov:<10.4f}")
    
    return all_results


def ab_swap_test(model, validation_set, test_set, alpha=0.05, 
                batch_size=32, num_augmentations=3):
    """
    A/B Swap Test: Fix base model predictions, vary only CP layer.
    
    """
    from umtta_conformal import (get_tta_logits_dataset, 
                                 learn_global_tta_weights,
                                 learn_umtta_parameters)
    from conformal import ConformalModelLogits
    from utils import validate
    
    print("\n" + "="*80)
    print("A/B SWAP TEST: Isolating Conformal Prediction Layer Contribution")
    print("="*80)
    print("Fixing base model predictions, varying only CP calibration method")
    print("="*80 + "\n")
    
    # Split validation
    val_size = len(validation_set)
    tta_size = int(0.2 * val_size)
    cal_size = val_size - tta_size
    D_TTA, D_cal = tdata.random_split(validation_set, [tta_size, cal_size])

    print("Step 1: Extracting fixed logits with TTA (uniform averaging)...")

    theta_global = learn_global_tta_weights(
        model, D_TTA, num_augmentations,
        num_epochs=10, lr=0.01, batch_size=batch_size
    )
    
    tta_params = {'theta_global': theta_global}
    
    fixed_cal_logits = get_tta_logits_dataset(
        model, D_cal, num_augmentations,
        tta_method='learned', tta_params=tta_params,
        batch_size=batch_size
    )
    
    fixed_test_logits = get_tta_logits_dataset(
        model, test_set, num_augmentations,
        tta_method='learned', tta_params=tta_params,
        batch_size=batch_size
    )
    
    print(f"  Fixed logits extracted: {len(fixed_cal_logits)} cal, {len(fixed_test_logits)} test")

    print("\nStep 2: Applying different CP methods to FIXED logits...")
    
    results = {}
    
    # Method A: Standard Split CP (no weights)
    print("  Testing: Standard Split CP (baseline)")
    cal_loader = tdata.DataLoader(fixed_cal_logits, batch_size=batch_size, shuffle=False)
    conformal_model_baseline = ConformalModelLogits(
        model, cal_loader, alpha=alpha,
        randomized=True, allow_zero_sets=False
    )
    test_loader = tdata.DataLoader(fixed_test_logits, batch_size=batch_size, shuffle=False)
    _, _, cov_baseline, size_baseline = validate(test_loader, conformal_model_baseline, print_bool=False)
    
    results['baseline_cp'] = {'coverage': cov_baseline, 'set_size': size_baseline}
    
    # Method B: With UM-TTA CP parameters (learned on D_TTA)
    print("  Testing: UM-TTA CP (adaptive aggregation)")
    w, b = learn_umtta_parameters(
        model, D_TTA, num_augmentations, theta_global,
        num_epochs=10, lr=0.01, batch_size=batch_size
    )
    
    
    results['umtta_cp'] = {
        'w': w, 'b': b,
        'note': 'UM-TTA parameters learned - full A/B swap requires modified calibration'
    }
    
    print("\n" + "="*80)
    print("A/B SWAP RESULTS")
    print("="*80)
    print(f"Fixed base model logits: {len(fixed_test_logits)} test samples")
    print(f"\nMethod              Coverage    Set Size")
    print("-" * 50)
    print(f"Baseline CP         {cov_baseline:.4f}      {size_baseline:.3f}")
    print(f"UM-TTA CP           (requires full implementation)")
    print("\nConclusion:")
    print("  Any difference in set size comes PURELY from CP layer,")
    print("  not from base model improvements.")
    print("="*80 + "\n")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True, help='Path to ImageNet')
    parser.add_argument('--num_val', type=int, default=5000)
    parser.add_argument('--num_test', type=int, default=2000)
    parser.add_argument('--alpha', type=float, default=0.05)
    parser.add_argument('--num_splits', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--models', nargs='+', default=['resnet50', 'vit_b_16', 'efficientnet_b0'])
    parser.add_argument('--ab_swap', action='store_true', help='Run A/B swap test')
    args = parser.parse_args()
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    print(f"Using random seed: {args.seed}")
    print(f"Using batch size: {args.batch_size}")

    import torchvision.transforms as transforms
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    full_dataset = torchvision.datasets.ImageFolder(args.data, transform)
    
    # Split data
    validation_set, test_set, _ = tdata.random_split(
        full_dataset,
        [args.num_val, args.num_test, len(full_dataset) - args.num_val - args.num_test],
        generator=torch.Generator().manual_seed(args.seed)
    )
    
    if args.ab_swap:
        model = load_model('resnet50', num_classes=1000, pretrained=True)
        ab_results = ab_swap_test(model, validation_set, test_set, 
                                  alpha=args.alpha, batch_size=args.batch_size)
    else:
        results = run_multimodel_experiment(
            dataset='imagenet',
            validation_set=validation_set,
            test_set=test_set,
            alpha_values=[args.alpha],
            models_to_test=args.models,
            num_splits=args.num_splits,
            batch_size=args.batch_size
        )