# Hierarchical Shape-Specific Ensemble for BOT-2 Motor Proficiency Scoring

A deep learning system for automated scoring of the Bruininks-Oseretsky Test of Motor Proficiency, Second Edition (BOT-2) using a hierarchical ensemble approach with shape-specific expert models.

## Overview

This project implements a novel 3-stage hierarchical ensemble architecture that:
1. Routes input images to shape-specific expert models
2. Uses specialized experts trained on individual shape types
3. Employs knowledge distillation for joint fine-tuning

The system achieves good performance with a Quadratic Weighted Kappa (QWK) of **0.9998** and score accuracy of **79.97%** across 5-fold cross-validation.

## Dataset

The dataset consists of hand-drawn shapes across 8 categories:
- Circle
- Diamond
- Overlapped circle
- Overlapped pencils
- Square
- Star
- Triangle
- Wave

Each image is scored on a scale: {0, 2, 3, 4, 5, 6} based on motor proficiency criteria.

### Score Distribution
- Score 5: 45%
- Score 4: 31.6%
- Score 6: 14.3%
- Score 3: 7.8%
- Score 0: 1%
- Score 2: 0.4%

## Architecture

### 3-Stage Training Process

#### Stage 1: Shape Router Training
- Model: MobileNetV3-Small
- Purpose: Classify input images into one of 8 shape categories
- Training: 30 epochs with focal loss

#### Stage 2: Shape-Specific Expert Training
- Model: MobileNetV3-Large (one per shape)
- Purpose: Score images of a specific shape type
- Training: 80 epochs with focal loss and class weighting
- Features: Handles severe class imbalance with custom loss functions

#### Stage 3: Joint Fine-Tuning with Knowledge Distillation
- Purpose: Unified ensemble optimization
- Training: 100 epochs
- Features: Knowledge transfer between shape experts

### Key Features
- Mixed precision training (FP16)
- Gradient clipping for stability
- Focal loss with label smoothing
- Class-balanced weighting for imbalanced scores
- 5-fold cross-validation

## Requirements

```
torch>=2.0.0
torchvision>=0.15.0
timm>=0.9.0
albumentations>=1.3.0
opencv-python>=4.8.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
tqdm>=4.66.0
Pillow>=10.0.0
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd <dir>
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
Paper_two/
├── dataset/                    # Training data organized by shape
│   ├── Circle/
│   ├── Diamond/
│   ├── Overlapped circle/
│   ├── Overlapped pencils/
│   ├── Square/
│   ├── Star/
│   ├── Triangle/
│   └── Wave/
├── scripts/                    # Source code
│   ├── train_hierarchical_ensemble.py   # Main training script
│   ├── models.py                         # Model architectures
│   ├── data_preprocessing.py             # Data loading and augmentation
│   └── evaluation.py                     # Metrics and visualization
├── outputs/                    # Results and checkpoints
│   ├── checkpoints/           # Trained model weights
│   ├── fold_1_results.json   # Per-fold results
│   ├── fold_2_results.json
│   ├── fold_3_results.json
│   ├── fold_4_results.json
│   ├── fold_5_results.json
│   └── final_results.json    # Aggregated results
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Usage

### Training

Run the complete 3-stage training pipeline with 5-fold cross-validation:

```bash
python scripts/train_hierarchical_ensemble.py
```

The training script will:
1. Load and split the dataset
2. Train each fold through all 3 stages
3. Generate evaluation metrics and visualizations
4. Save checkpoints and results to `outputs/`

### Configuration

Key hyperparameters can be modified in `train_hierarchical_ensemble.py`:

```python
config = {
    'n_folds': 5,              # Number of CV folds
    'batch_size': 64,          # Batch size for router training
    'expert_batch_size': 32,   # Batch size for expert training
    'router_epochs': 30,       # Stage 1 epochs
    'expert_epochs': 80,       # Stage 2 epochs
    'joint_epochs': 100,       # Stage 3 epochs
    'router_lr': 2e-3,         # Router learning rate
    'expert_lr': 5e-4,         # Expert learning rate
    'joint_lr': 1e-4,          # Joint fine-tuning learning rate
    'focal_gamma': 3.5,        # Focal loss gamma
    'label_smoothing': 0.1,    # Label smoothing factor
    'grad_clip': 1.0,          # Gradient clipping threshold
}
```

## Results

### 5-Fold Cross-Validation Performance

| Metric | Mean | Std Dev |
|--------|------|---------|
| **Quadratic Weighted Kappa (QWK)** | 0.9998 | 0.00001 |
| **Score Accuracy** | 79.97% | 1.05% |
| **Shape Accuracy** | 98.51% | 0.29% |
| **Mean Absolute Error (MAE)** | 0.242 | 0.013 |
| **F1-Score (Macro)** | 0.570 | 0.037 |

### Output Files

For each fold, the following are generated in `outputs/fold_X/`:
- `training_curves.png` - Loss and accuracy curves
- `confusion_matrix_scores.png` - Score prediction confusion matrix
- `confusion_matrix_shapes.png` - Shape routing confusion matrix
- `per_score_metrics.png` - Precision, recall, F1 per score class
- `score_distribution.png` - Distribution comparison
- `metrics_report.txt` - Detailed metrics report

## Model Details

### ShapeRouter
- Backbone: MobileNetV3-Small (lightweight and efficient)
- Input: 224x224 RGB images
- Output: 8-class shape predictions
- Parameters: ~2.5M

### ShapeExpert
- Backbone: MobileNetV3-Large (higher capacity for scoring)
- Input: 224x224 RGB images
- Output: 6-class score predictions {0, 2, 3, 4, 5, 6}
- Parameters: ~5.4M per expert
- Total experts: 8 (one per shape)

### Loss Functions
- **Focal Loss**: Addresses severe class imbalance (gamma=3.5)
- **Label Smoothing**: Prevents overconfidence (epsilon=0.1)
- **Class Weights**: Dynamic weighting based on score distribution
- **Cross-Shape Distillation**: Knowledge transfer between experts

## Hardware Requirements

- **Recommended**: NVIDIA GPU with 8GB+ VRAM (CUDA support)
- **Alternative**: Apple Silicon with MPS support
- **Minimum**: CPU (training will be significantly slower)

The code automatically detects and uses the best available device (CUDA GPU > Apple MPS > CPU).
