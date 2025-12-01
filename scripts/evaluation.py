"""
Evaluation metrics and visualization for Hierarchical Ensemble
Includes QWK, accuracy, confusion matrix, and various plots
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, cohen_kappa_score,
    accuracy_score, f1_score, precision_recall_fscore_support,
    mean_absolute_error
)
import torch
import os
from collections import defaultdict


def quadratic_weighted_kappa(y_true, y_pred, num_classes=6):
    """
    Calculate Quadratic Weighted Kappa (QWK)
    QWK measures agreement between raters with quadratic weighting
    """
    # Create confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    # Create weight matrix (quadratic weighting)
    num_ratings = cm.shape[0]
    weights = np.zeros((num_ratings, num_ratings))

    for i in range(num_ratings):
        for j in range(num_ratings):
            weights[i, j] = ((i - j) ** 2) / ((num_ratings - 1) ** 2)

    # Normalize confusion matrix
    hist_true = np.sum(cm, axis=1)
    hist_pred = np.sum(cm, axis=0)

    expected = np.outer(hist_true, hist_pred)

    # Calculate QWK
    if np.sum(cm) > 0:
        expected = expected / np.sum(cm)
        cm_normalized = cm / np.sum(cm) if np.sum(cm) > 0 else cm

        numerator = np.sum(weights * cm_normalized)
        denominator = np.sum(weights * expected)

        if denominator != 0:
            qwk = 1 - (numerator / denominator)
        else:
            qwk = 0
    else:
        qwk = 0

    return qwk


def map_score_to_class(score):
    """Map actual score to class index"""
    score_to_class = {0: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}
    return score_to_class.get(score, score)


def map_class_to_score(class_idx):
    """Map class index back to actual score"""
    class_to_score = {0: 0, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6}
    return class_to_score.get(class_idx, class_idx)


def evaluate_model(model, dataloader, device, shape_names=None):
    """
    Comprehensive evaluation of the hierarchical ensemble

    Returns:
        metrics: Dictionary of evaluation metrics
        predictions: Dictionary of predictions and ground truth
    """
    model.eval()

    all_true_shapes = []
    all_pred_shapes = []
    all_true_scores = []
    all_pred_scores = []
    all_router_probs = []
    all_score_probs = []

    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            true_shapes = batch['shape'].cpu().numpy()
            true_scores = batch['score'].cpu().numpy()

            # Get predictions
            pred_shapes, pred_scores, router_probs, score_probs = model.predict(images)

            all_true_shapes.extend(true_shapes)
            all_pred_shapes.extend(pred_shapes.cpu().numpy())
            all_true_scores.extend(true_scores)
            all_pred_scores.extend(pred_scores.cpu().numpy())
            all_router_probs.append(router_probs.cpu().numpy())
            all_score_probs.append(score_probs.cpu().numpy())

    # Convert to numpy arrays
    all_true_shapes = np.array(all_true_shapes)
    all_pred_shapes = np.array(all_pred_shapes)
    all_true_scores = np.array(all_true_scores)
    all_pred_scores = np.array(all_pred_scores)
    all_router_probs = np.vstack(all_router_probs)
    all_score_probs = np.vstack(all_score_probs)

    # Map scores to class indices for classification metrics
    all_true_score_classes = np.array([map_score_to_class(s) for s in all_true_scores])
    all_pred_score_classes = np.array([map_score_to_class(s) for s in all_pred_scores])

    # Calculate metrics
    metrics = {}

    # Shape routing metrics
    metrics['shape_accuracy'] = accuracy_score(all_true_shapes, all_pred_shapes)

    # Score prediction metrics
    metrics['score_accuracy'] = accuracy_score(all_true_score_classes, all_pred_score_classes)
    metrics['qwk'] = quadratic_weighted_kappa(all_true_score_classes, all_pred_score_classes, num_classes=6)
    metrics['mae'] = mean_absolute_error(all_true_scores, all_pred_scores)

    # F1 scores
    f1_macro = f1_score(all_true_score_classes, all_pred_score_classes, average='macro', zero_division=0)
    f1_weighted = f1_score(all_true_score_classes, all_pred_score_classes, average='weighted', zero_division=0)
    metrics['f1_macro'] = f1_macro
    metrics['f1_weighted'] = f1_weighted

    # Per-class metrics for scores
    precision, recall, f1, support = precision_recall_fscore_support(
        all_true_score_classes,
        all_pred_score_classes,
        average=None,
        zero_division=0,
        labels=list(range(6))
    )

    metrics['score_precision'] = precision
    metrics['score_recall'] = recall
    metrics['score_f1'] = f1
    metrics['score_support'] = support

    # Per-shape metrics
    if shape_names is not None:
        shape_precision, shape_recall, shape_f1, shape_support = precision_recall_fscore_support(
            all_true_shapes,
            all_pred_shapes,
            average=None,
            zero_division=0,
            labels=list(range(len(shape_names)))
        )

        metrics['shape_precision'] = shape_precision
        metrics['shape_recall'] = shape_recall
        metrics['shape_f1'] = shape_f1
        metrics['shape_support'] = shape_support

    # Store predictions for later analysis
    predictions = {
        'true_shapes': all_true_shapes,
        'pred_shapes': all_pred_shapes,
        'true_scores': all_true_scores,
        'pred_scores': all_pred_scores,
        'router_probs': all_router_probs,
        'score_probs': all_score_probs
    }

    return metrics, predictions


def plot_confusion_matrix(y_true, y_pred, labels, title, save_path):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={'label': 'Count'}
    )
    plt.title(title, fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved confusion matrix to {save_path}")


def plot_training_curves(history, save_path):
    """
    Plot training and validation curves for loss and accuracy

    Args:
        history: Dictionary with keys 'train_loss', 'val_loss', 'train_acc', 'val_acc'
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Plot losses
    if 'train_loss' in history and len(history['train_loss']) > 0:
        epochs = range(1, len(history['train_loss']) + 1)

        # Overall loss
        axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        if 'val_loss' in history and len(history['val_loss']) > 0:
            axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        axes[0, 0].set_title('Overall Loss', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Score accuracy
        if 'train_score_acc' in history:
            axes[0, 1].plot(epochs, history['train_score_acc'], 'b-', label='Train Acc', linewidth=2)
        if 'val_score_acc' in history:
            axes[0, 1].plot(epochs, history['val_score_acc'], 'r-', label='Val Acc', linewidth=2)
        axes[0, 1].set_title('Score Prediction Accuracy', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # QWK
        if 'train_qwk' in history:
            axes[1, 0].plot(epochs, history['train_qwk'], 'b-', label='Train QWK', linewidth=2)
        if 'val_qwk' in history:
            axes[1, 0].plot(epochs, history['val_qwk'], 'r-', label='Val QWK', linewidth=2)
        axes[1, 0].set_title('Quadratic Weighted Kappa', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('QWK')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Shape routing accuracy
        if 'train_shape_acc' in history:
            axes[1, 1].plot(epochs, history['train_shape_acc'], 'b-', label='Train Acc', linewidth=2)
        if 'val_shape_acc' in history:
            axes[1, 1].plot(epochs, history['val_shape_acc'], 'r-', label='Val Acc', linewidth=2)
        axes[1, 1].set_title('Shape Routing Accuracy', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved training curves to {save_path}")


def plot_per_class_metrics(precision, recall, f1, support, class_labels, title, save_path):
    """Plot per-class precision, recall, and F1 score"""
    x = np.arange(len(class_labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    bars1 = ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
    bars2 = ax.bar(x, recall, width, label='Recall', alpha=0.8)
    bars3 = ax.bar(x + width, f1, width, label='F1-Score', alpha=0.8)

    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(class_labels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.0])

    # Add support counts as text
    for i, (p, r, f, s) in enumerate(zip(precision, recall, f1, support)):
        ax.text(i, -0.1, f'n={s}', ha='center', va='top', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved per-class metrics to {save_path}")


def plot_kfold_results(fold_metrics, save_path):
    """
    Plot box plots of metrics across k-folds

    Args:
        fold_metrics: List of metric dictionaries from each fold
        save_path: Path to save the plot
    """
    # Extract metrics across folds
    qwks = [m['qwk'] for m in fold_metrics]
    score_accs = [m['score_accuracy'] for m in fold_metrics]
    shape_accs = [m['shape_accuracy'] for m in fold_metrics]
    maes = [m['mae'] for m in fold_metrics]
    f1_macros = [m['f1_macro'] for m in fold_metrics]

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))

    metrics_data = [
        (qwks, 'QWK', 'Quadratic Weighted Kappa'),
        (score_accs, 'Score Accuracy', 'Score Prediction Accuracy'),
        (shape_accs, 'Shape Accuracy', 'Shape Routing Accuracy'),
        (maes, 'MAE', 'Mean Absolute Error'),
        (f1_macros, 'F1 (Macro)', 'F1 Score (Macro)')
    ]

    for idx, (data, label, title) in enumerate(metrics_data):
        ax = axes[idx]

        bp = ax.boxplot([data], labels=[label], patch_artist=True)
        bp['boxes'][0].set_facecolor('lightblue')

        # Add individual points
        y = data
        x = np.random.normal(1, 0.04, size=len(y))
        ax.plot(x, y, 'ro', alpha=0.6, markersize=8)

        # Add mean line
        mean_val = np.mean(data)
        ax.axhline(mean_val, color='green', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.3f}')

        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved k-fold results to {save_path}")


def plot_score_distribution(true_scores, pred_scores, save_path):
    """Plot distribution comparison between true and predicted scores"""
    score_labels = [0, 2, 3, 4, 5, 6]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # True distribution
    true_counts = [np.sum(true_scores == s) for s in score_labels]
    axes[0].bar(range(len(score_labels)), true_counts, alpha=0.7, color='blue')
    axes[0].set_xticks(range(len(score_labels)))
    axes[0].set_xticklabels(score_labels)
    axes[0].set_xlabel('Score')
    axes[0].set_ylabel('Count')
    axes[0].set_title('True Score Distribution', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')

    # Add percentage labels
    total_true = len(true_scores)
    for i, count in enumerate(true_counts):
        pct = 100 * count / total_true if total_true > 0 else 0
        axes[0].text(i, count, f'{pct:.1f}%', ha='center', va='bottom')

    # Predicted distribution
    pred_counts = [np.sum(pred_scores == s) for s in score_labels]
    axes[1].bar(range(len(score_labels)), pred_counts, alpha=0.7, color='red')
    axes[1].set_xticks(range(len(score_labels)))
    axes[1].set_xticklabels(score_labels)
    axes[1].set_xlabel('Score')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Predicted Score Distribution', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')

    # Add percentage labels
    total_pred = len(pred_scores)
    for i, count in enumerate(pred_counts):
        pct = 100 * count / total_pred if total_pred > 0 else 0
        axes[1].text(i, count, f'{pct:.1f}%', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved score distribution to {save_path}")


def save_metrics_report(metrics, predictions, shape_names, save_path):
    """Save detailed metrics report to text file"""
    with open(save_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("HIERARCHICAL ENSEMBLE EVALUATION REPORT\n")
        f.write("=" * 80 + "\n\n")

        # Overall metrics
        f.write("OVERALL METRICS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Shape Routing Accuracy: {metrics['shape_accuracy']:.4f}\n")
        f.write(f"Score Prediction Accuracy: {metrics['score_accuracy']:.4f}\n")
        f.write(f"Quadratic Weighted Kappa: {metrics['qwk']:.4f}\n")
        f.write(f"Mean Absolute Error: {metrics['mae']:.4f}\n")
        f.write(f"F1 Score (Macro): {metrics['f1_macro']:.4f}\n")
        f.write(f"F1 Score (Weighted): {metrics['f1_weighted']:.4f}\n\n")

        # Per-score metrics
        f.write("PER-SCORE METRICS\n")
        f.write("-" * 80 + "\n")
        score_labels = [0, 2, 3, 4, 5, 6]
        f.write(f"{'Score':<10}{'Precision':<15}{'Recall':<15}{'F1-Score':<15}{'Support':<10}\n")
        f.write("-" * 80 + "\n")

        for i, score in enumerate(score_labels):
            prec = metrics['score_precision'][i]
            rec = metrics['score_recall'][i]
            f1 = metrics['score_f1'][i]
            sup = metrics['score_support'][i]
            f.write(f"{score:<10}{prec:<15.4f}{rec:<15.4f}{f1:<15.4f}{sup:<10}\n")

        # Per-shape metrics
        if 'shape_precision' in metrics:
            f.write("\n" + "PER-SHAPE METRICS\n")
            f.write("-" * 80 + "\n")
            f.write(f"{'Shape':<25}{'Precision':<15}{'Recall':<15}{'F1-Score':<15}{'Support':<10}\n")
            f.write("-" * 80 + "\n")

            for i, shape_name in enumerate(shape_names):
                prec = metrics['shape_precision'][i]
                rec = metrics['shape_recall'][i]
                f1 = metrics['shape_f1'][i]
                sup = metrics['shape_support'][i]
                f.write(f"{shape_name:<25}{prec:<15.4f}{rec:<15.4f}{f1:<15.4f}{sup:<10}\n")

        f.write("\n" + "=" * 80 + "\n")

    print(f"Saved metrics report to {save_path}")


if __name__ == '__main__':
    print("Evaluation utilities loaded successfully!")
