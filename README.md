# UM-TTA: Uncertainty-Modulated Test-Time Augmentation for Conformal Prediction

## Core Modules

| File | Description |
|------|-------------|
| `umtta_conformal.py` | UM-TTA method: `learn_global_tta_weights()`, `learn_umtta_parameters()`, `predict_with_umtta_batch()` |
| `conformal_engine.py` | Split conformal prediction pipeline with Platt scaling |
| `score_functions.py` | THR, APS, RAPS non-conformity scores |
| `conditional_coverage.py` | Class-conditional, worst-slab, and size-stratified coverage analysis |
| `statistical_tests.py` | Paired bootstrap with Holm–Bonferroni correction |
| `unified_eval.py` | Main evaluation pipeline (in-distribution) |
| `unified_eval_corruption.py` | ImageNet-C evaluation pipeline |

## Experiment Notebooks (Google Colab, A100)

| Notebook | Dataset | Seeds |
|----------|---------|-------|
| `notebook_1_imagenet.py` | ImageNet (1K classes) | 10 |
| `notebook_2_inaturalist.py` | iNaturalist 2018 (8K classes) | 10 |
| `notebook_3_cubirds.py` | CUB-200-2011 (200 classes) | 10 |
| `notebook_4_imagenetc.py` | ImageNet-C, severity 3 (15 corruptions) | 3 |
| `notebook_4b_severity_sweep.py` | ImageNet-C, severity 1–5 | 1 |
| `notebook_5_plots.py` | Figure generation |

## Quick Start

```bash
# In-distribution evaluation (e.g., ImageNet)
python unified_eval.py \
    --data /path/to/imagenet/val \
    --dataset imagenet \
    --num_val 25000 --num_test 25000 \
    --num_seeds 10 \
    --scores thr aps raps \
    --alpha 0.01 0.05 0.1 \
    --methods baseline tta_avg tta_learned umtta \
    --batch_size 128

# ImageNet-C evaluation
python unified_eval_corruption.py \
    --clean_data /path/to/imagenet/val \
    --corrupt_data /path/to/imagenet-c/fog/3 \
    --corruption_name fog \
    --num_seeds 3 \
    --scores thr aps raps
```

## Requirements

Python 3.10+, PyTorch ≥ 2.0, torchvision, numpy, scipy, tqdm
