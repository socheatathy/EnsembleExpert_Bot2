"""
Main training script for Hierarchical Shape-Specific Ensemble
Implements 3-stage training with 5-fold cross-validation:
    Stage 1: Train Shape Router
    Stage 2: Train Shape Experts independently
    Stage 3: Joint fine-tuning with knowledge distillation
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from data_preprocessing import (
    load_dataset, create_kfold_splits, get_dataloaders,
    get_shape_specific_dataloaders
)
from models import (
    ShapeRouter, ShapeExpert, HierarchicalEnsemble,
    FocalLoss, CrossShapeDistillationLoss, create_score_class_weights
)
from evaluation import (
    evaluate_model, plot_confusion_matrix, plot_training_curves,
    plot_per_class_metrics, plot_kfold_results, plot_score_distribution,
    save_metrics_report, map_score_to_class, map_class_to_score
)


class HierarchicalEnsembleTrainer:
    """Trainer for 3-stage hierarchical ensemble training"""

    def __init__(self, config):
        self.config = config

        # Device selection with fallback: CUDA GPU -> Apple MPS -> CPU
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
        elif torch.backends.mps.is_available():
            self.device = torch.device('mps')
        else:
            self.device = torch.device('cpu')

        print(f"Using device: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        elif torch.backends.mps.is_available():
            print(f"Apple MPS (Metal Performance Shaders) enabled")

        # Create output directories
        os.makedirs(config['output_dir'], exist_ok=True)
        os.makedirs(config['checkpoint_dir'], exist_ok=True)

        # Mixed precision training
        self.use_amp = config.get('use_amp', True)
        self.scaler = GradScaler() if self.use_amp else None

    def train_router(self, model, train_loader, val_loader, num_epochs, fold_idx):
        """
        Stage 1: Train shape router

        Args:
            model: ShapeRouter model
            train_loader: Training dataloader
            val_loader: Validation dataloader
            num_epochs: Number of epochs
            fold_idx: Current fold index

        Returns:
            history: Training history
        """
        print(f"\n{'='*80}")
        print(f"STAGE 1: Training Shape Router (Fold {fold_idx + 1})")
        print(f"{'='*80}")

        model = model.to(self.device)

        # Optimizer and scheduler
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config['router_lr'],
            weight_decay=self.config['weight_decay']
        )

        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=self.config['router_lr'] / 100
        )

        # Loss function
        criterion = nn.CrossEntropyLoss()

        history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }

        best_val_acc = 0.0

        for epoch in range(num_epochs):
            # Training
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
            for batch in pbar:
                images = batch['image'].to(self.device)
                shape_labels = batch['shape'].to(self.device)

                optimizer.zero_grad()

                if self.use_amp:
                    with autocast():
                        logits = model(images)
                        loss = criterion(logits, shape_labels)

                    self.scaler.scale(loss).backward()
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    logits = model(images)
                    loss = criterion(logits, shape_labels)

                    loss.backward()
                    optimizer.step()

                # Statistics
                train_loss += loss.item() * images.size(0)
                _, predicted = torch.max(logits, 1)
                train_total += shape_labels.size(0)
                train_correct += (predicted == shape_labels).sum().item()

                pbar.set_postfix({'loss': loss.item(), 'acc': 100 * train_correct / train_total})

            train_loss = train_loss / train_total
            train_acc = train_correct / train_total

            # Validation
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for batch in val_loader:
                    images = batch['image'].to(self.device)
                    shape_labels = batch['shape'].to(self.device)

                    logits = model(images)
                    loss = criterion(logits, shape_labels)

                    val_loss += loss.item() * images.size(0)
                    _, predicted = torch.max(logits, 1)
                    val_total += shape_labels.size(0)
                    val_correct += (predicted == shape_labels).sum().item()

            val_loss = val_loss / val_total
            val_acc = val_correct / val_total

            # Update history
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)

            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                checkpoint_path = os.path.join(
                    self.config['checkpoint_dir'],
                    f'router_fold{fold_idx}_best.pth'
                )
                torch.save(model.state_dict(), checkpoint_path)
                print(f"  -> Saved best router model (Val Acc: {val_acc:.4f})")

            scheduler.step()

        # Load best model
        checkpoint_path = os.path.join(
            self.config['checkpoint_dir'],
            f'router_fold{fold_idx}_best.pth'
        )
        model.load_state_dict(torch.load(checkpoint_path))

        return history

    def train_expert(self, expert, train_loader, val_loader, num_epochs, shape_name, fold_idx):
        """
        Stage 2: Train a single shape expert

        Args:
            expert: ShapeExpert model
            train_loader: Training dataloader for this shape
            val_loader: Validation dataloader for this shape
            num_epochs: Number of epochs
            shape_name: Name of the shape
            fold_idx: Current fold index

        Returns:
            history: Training history
        """
        print(f"\n{'='*80}")
        print(f"STAGE 2: Training Expert for {shape_name} (Fold {fold_idx + 1})")
        print(f"{'='*80}")

        expert = expert.to(self.device)

        # Optimizer
        optimizer = optim.AdamW(
            expert.parameters(),
            lr=self.config['expert_lr'],
            weight_decay=self.config['weight_decay']
        )

        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=self.config['expert_lr'] / 100
        )

        # Loss function with class weights
        # Get score labels from the dataset
        train_score_labels = train_loader.dataset.score_labels
        score_weights = create_score_class_weights(
            train_score_labels,
            device=self.device
        )

        criterion = FocalLoss(
            alpha=score_weights,
            gamma=self.config.get('focal_gamma', 3.5),
            label_smoothing=self.config.get('label_smoothing', 0.1)
        )

        history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }

        best_val_loss = float('inf')

        for epoch in range(num_epochs):
            # Training
            expert.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
            for batch in pbar:
                images = batch['image'].to(self.device)
                score_labels = batch['score'].to(self.device)

                # Map scores to class indices
                score_class_labels = torch.tensor(
                    [map_score_to_class(s.item()) for s in score_labels],
                    device=self.device,
                    dtype=torch.long
                )

                optimizer.zero_grad()

                if self.use_amp:
                    with autocast():
                        logits = expert(images)
                        loss = criterion(logits, score_class_labels)

                    self.scaler.scale(loss).backward()

                    # Gradient clipping
                    if self.config.get('grad_clip', 0) > 0:
                        self.scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(expert.parameters(), self.config['grad_clip'])

                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    logits = expert(images)
                    loss = criterion(logits, score_class_labels)

                    loss.backward()

                    # Gradient clipping
                    if self.config.get('grad_clip', 0) > 0:
                        torch.nn.utils.clip_grad_norm_(expert.parameters(), self.config['grad_clip'])

                    optimizer.step()

                # Statistics
                train_loss += loss.item() * images.size(0)
                _, predicted = torch.max(logits, 1)
                train_total += score_class_labels.size(0)
                train_correct += (predicted == score_class_labels).sum().item()

                pbar.set_postfix({'loss': loss.item(), 'acc': 100 * train_correct / train_total})

            train_loss = train_loss / train_total
            train_acc = train_correct / train_total

            # Validation
            if val_loader is not None:
                expert.eval()
                val_loss = 0.0
                val_correct = 0
                val_total = 0

                with torch.no_grad():
                    for batch in val_loader:
                        images = batch['image'].to(self.device)
                        score_labels = batch['score'].to(self.device)

                        score_class_labels = torch.tensor(
                            [map_score_to_class(s.item()) for s in score_labels],
                            device=self.device,
                            dtype=torch.long
                        )

                        logits = expert(images)
                        loss = criterion(logits, score_class_labels)

                        val_loss += loss.item() * images.size(0)
                        _, predicted = torch.max(logits, 1)
                        val_total += score_class_labels.size(0)
                        val_correct += (predicted == score_class_labels).sum().item()

                val_loss = val_loss / val_total
                val_acc = val_correct / val_total
            else:
                val_loss = train_loss
                val_acc = train_acc

            # Update history
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)

            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint_path = os.path.join(
                    self.config['checkpoint_dir'],
                    f'expert_{shape_name}_fold{fold_idx}_best.pth'
                )
                torch.save(expert.state_dict(), checkpoint_path)
                print(f"  -> Saved best expert model (Val Loss: {val_loss:.4f})")

            scheduler.step()

        # Load best model
        checkpoint_path = os.path.join(
            self.config['checkpoint_dir'],
            f'expert_{shape_name}_fold{fold_idx}_best.pth'
        )
        if os.path.exists(checkpoint_path):
            expert.load_state_dict(torch.load(checkpoint_path))

        return history

    def train_ensemble_joint(self, ensemble, train_loader, val_loader, num_epochs, fold_idx):
        """
        Stage 3: Joint fine-tuning with knowledge distillation

        Args:
            ensemble: Complete HierarchicalEnsemble model
            train_loader: Training dataloader
            val_loader: Validation dataloader
            num_epochs: Number of epochs
            fold_idx: Current fold index

        Returns:
            history: Training history
        """
        print(f"\n{'='*80}")
        print(f"STAGE 3: Joint Fine-tuning with Knowledge Distillation (Fold {fold_idx + 1})")
        print(f"{'='*80}")

        ensemble = ensemble.to(self.device)

        # Optimizer with different learning rates for router and experts
        optimizer = optim.AdamW([
            {'params': ensemble.router.parameters(), 'lr': self.config['joint_lr'] / 10},
            {'params': ensemble.experts.parameters(), 'lr': self.config['joint_lr']}
        ], weight_decay=self.config['weight_decay'])

        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=self.config['joint_lr'] / 100
        )

        # Loss functions
        router_criterion = nn.CrossEntropyLoss()

        score_weights = create_score_class_weights(
            [map_score_to_class(s) for s in train_loader.dataset.score_labels],
            device=self.device
        )
        score_criterion = FocalLoss(
            alpha=score_weights,
            gamma=self.config.get('focal_gamma', 3.5),
            label_smoothing=self.config.get('label_smoothing', 0.1)
        )

        distillation_criterion = CrossShapeDistillationLoss(
            temperature=self.config['distill_temp'],
            alpha=self.config['distill_alpha']
        )

        history = {
            'train_loss': [],
            'val_loss': [],
            'train_score_acc': [],
            'val_score_acc': [],
            'train_shape_acc': [],
            'val_shape_acc': [],
            'train_qwk': [],
            'val_qwk': []
        }

        best_val_qwk = 0.0

        for epoch in range(num_epochs):
            # Training
            ensemble.train()
            train_loss = 0.0
            train_router_correct = 0
            train_score_correct = 0
            train_total = 0
            all_train_true_scores = []
            all_train_pred_scores = []

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
            for batch in pbar:
                images = batch['image'].to(self.device)
                shape_labels = batch['shape'].to(self.device)
                score_labels = batch['score'].to(self.device)

                # Map scores to class indices
                score_class_labels = torch.tensor(
                    [map_score_to_class(s.item()) for s in score_labels],
                    device=self.device,
                    dtype=torch.long
                )

                optimizer.zero_grad()

                if self.use_amp:
                    with autocast():
                        outputs = ensemble(images, shape_labels=shape_labels, mode='train')

                        # Multi-task loss
                        router_loss = router_criterion(outputs['router_logits'], shape_labels)
                        score_loss = score_criterion(outputs['score_logits'], score_class_labels)

                        # Total loss (weighted combination)
                        loss = 0.2 * router_loss + 0.8 * score_loss

                    self.scaler.scale(loss).backward()

                    # Gradient clipping
                    if self.config.get('grad_clip', 0) > 0:
                        self.scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(ensemble.parameters(), self.config['grad_clip'])

                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    outputs = ensemble(images, shape_labels=shape_labels, mode='train')

                    router_loss = router_criterion(outputs['router_logits'], shape_labels)
                    score_loss = score_criterion(outputs['score_logits'], score_class_labels)

                    loss = 0.2 * router_loss + 0.8 * score_loss

                    loss.backward()

                    # Gradient clipping
                    if self.config.get('grad_clip', 0) > 0:
                        torch.nn.utils.clip_grad_norm_(ensemble.parameters(), self.config['grad_clip'])

                    optimizer.step()

                # Statistics
                train_loss += loss.item() * images.size(0)
                train_total += shape_labels.size(0)

                _, router_pred = torch.max(outputs['router_logits'], 1)
                train_router_correct += (router_pred == shape_labels).sum().item()

                _, score_pred = torch.max(outputs['score_logits'], 1)
                train_score_correct += (score_pred == score_class_labels).sum().item()

                all_train_true_scores.extend(score_class_labels.cpu().numpy())
                all_train_pred_scores.extend(score_pred.cpu().numpy())

                pbar.set_postfix({'loss': loss.item()})

            train_loss = train_loss / train_total
            train_shape_acc = train_router_correct / train_total
            train_score_acc = train_score_correct / train_total

            # Calculate QWK
            from evaluation import quadratic_weighted_kappa
            train_qwk = quadratic_weighted_kappa(
                np.array(all_train_true_scores),
                np.array(all_train_pred_scores),
                num_classes=6
            )

            # Validation
            metrics, predictions = evaluate_model(ensemble, val_loader, self.device, self.config['shape_names'])

            val_loss = train_loss  # Approximate (we don't recalculate exact val loss)
            val_shape_acc = metrics['shape_accuracy']
            val_score_acc = metrics['score_accuracy']
            val_qwk = metrics['qwk']

            # Update history
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_score_acc'].append(train_score_acc)
            history['val_score_acc'].append(val_score_acc)
            history['train_shape_acc'].append(train_shape_acc)
            history['val_shape_acc'].append(val_shape_acc)
            history['train_qwk'].append(train_qwk)
            history['val_qwk'].append(val_qwk)

            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {train_loss:.4f}, QWK: {train_qwk:.4f} - "
                  f"Val QWK: {val_qwk:.4f}, Score Acc: {val_score_acc:.4f}")

            # Save best model
            if val_qwk > best_val_qwk:
                best_val_qwk = val_qwk
                checkpoint_path = os.path.join(
                    self.config['checkpoint_dir'],
                    f'ensemble_fold{fold_idx}_best.pth'
                )
                torch.save(ensemble.state_dict(), checkpoint_path)
                print(f"  -> Saved best ensemble model (Val QWK: {val_qwk:.4f})")

            scheduler.step()

        # Load best model
        checkpoint_path = os.path.join(
            self.config['checkpoint_dir'],
            f'ensemble_fold{fold_idx}_best.pth'
        )
        ensemble.load_state_dict(torch.load(checkpoint_path))

        return history

    def train_fold(self, fold_data, fold_idx):
        """Train a single fold with all 3 stages"""

        print(f"\n{'#'*80}")
        print(f"#  TRAINING FOLD {fold_idx + 1} / {self.config['n_folds']}")
        print(f"{'#'*80}\n")

        # Create dataloaders
        train_loader, val_loader = get_dataloaders(
            fold_data,
            batch_size=self.config['batch_size'],
            num_workers=self.config['num_workers'],
            image_size=self.config['image_size']
        )

        # ============ STAGE 1: Train Router ============
        router = ShapeRouter(
            num_shapes=len(self.config['shape_names']),
            pretrained=True
        )

        router_history = self.train_router(
            router,
            train_loader,
            val_loader,
            num_epochs=self.config['router_epochs'],
            fold_idx=fold_idx
        )

        # ============ STAGE 2: Train Experts ============
        experts = {}
        expert_histories = {}

        for shape_idx, shape_name in enumerate(self.config['shape_names']):
            # Create shape-specific dataloaders
            shape_train_loader, shape_val_loader = get_shape_specific_dataloaders(
                fold_data,
                shape_idx=shape_idx,
                batch_size=self.config['expert_batch_size'],
                num_workers=self.config['num_workers'],
                image_size=self.config['image_size']
            )

            if shape_train_loader is None:
                print(f"\nSkipping {shape_name} - no training samples")
                continue

            expert = ShapeExpert(
                shape_name=shape_name,
                num_scores=6,
                pretrained=True
            )

            expert_history = self.train_expert(
                expert,
                shape_train_loader,
                shape_val_loader,
                num_epochs=self.config['expert_epochs'],
                shape_name=shape_name,
                fold_idx=fold_idx
            )

            experts[f'expert_{shape_idx}'] = expert
            expert_histories[shape_name] = expert_history

        # ============ STAGE 3: Create and Train Ensemble ============
        ensemble = HierarchicalEnsemble(
            num_shapes=len(self.config['shape_names']),
            shape_names=self.config['shape_names'],
            pretrained=False  # Load trained components
        )

        # Load trained router
        router_checkpoint = os.path.join(
            self.config['checkpoint_dir'],
            f'router_fold{fold_idx}_best.pth'
        )
        ensemble.router.load_state_dict(torch.load(router_checkpoint))

        # Load trained experts
        for shape_idx, shape_name in enumerate(self.config['shape_names']):
            expert_checkpoint = os.path.join(
                self.config['checkpoint_dir'],
                f'expert_{shape_name}_fold{fold_idx}_best.pth'
            )

            if os.path.exists(expert_checkpoint):
                ensemble.experts[f'expert_{shape_idx}'].load_state_dict(
                    torch.load(expert_checkpoint)
                )

        # Joint fine-tuning
        ensemble_history = self.train_ensemble_joint(
            ensemble,
            train_loader,
            val_loader,
            num_epochs=self.config['joint_epochs'],
            fold_idx=fold_idx
        )

        # Final evaluation
        final_metrics, final_predictions = evaluate_model(
            ensemble,
            val_loader,
            self.device,
            self.config['shape_names']
        )

        # Save plots for this fold
        fold_output_dir = os.path.join(self.config['output_dir'], f'fold_{fold_idx + 1}')
        os.makedirs(fold_output_dir, exist_ok=True)

        # Training curves
        plot_training_curves(
            ensemble_history,
            os.path.join(fold_output_dir, 'training_curves.png')
        )

        # Confusion matrices
        score_class_labels = [map_score_to_class(s) for s in final_predictions['true_scores']]
        pred_class_labels = [map_score_to_class(s) for s in final_predictions['pred_scores']]

        plot_confusion_matrix(
            score_class_labels,
            pred_class_labels,
            labels=[0, 2, 3, 4, 5, 6],
            title=f'Score Prediction Confusion Matrix - Fold {fold_idx + 1}',
            save_path=os.path.join(fold_output_dir, 'confusion_matrix_scores.png')
        )

        plot_confusion_matrix(
            final_predictions['true_shapes'],
            final_predictions['pred_shapes'],
            labels=self.config['shape_names'],
            title=f'Shape Routing Confusion Matrix - Fold {fold_idx + 1}',
            save_path=os.path.join(fold_output_dir, 'confusion_matrix_shapes.png')
        )

        # Per-class metrics
        plot_per_class_metrics(
            final_metrics['score_precision'],
            final_metrics['score_recall'],
            final_metrics['score_f1'],
            final_metrics['score_support'],
            class_labels=[0, 2, 3, 4, 5, 6],
            title=f'Per-Score Metrics - Fold {fold_idx + 1}',
            save_path=os.path.join(fold_output_dir, 'per_score_metrics.png')
        )

        # Score distribution
        plot_score_distribution(
            final_predictions['true_scores'],
            final_predictions['pred_scores'],
            save_path=os.path.join(fold_output_dir, 'score_distribution.png')
        )

        # Metrics report
        save_metrics_report(
            final_metrics,
            final_predictions,
            self.config['shape_names'],
            save_path=os.path.join(fold_output_dir, 'metrics_report.txt')
        )

        return final_metrics, ensemble_history

    def train_kfold(self):
        """Train with k-fold cross-validation"""

        # Load dataset
        image_paths, shape_labels, score_labels, shape_names = load_dataset(
            self.config['data_dir']
        )

        self.config['shape_names'] = shape_names

        # Create k-fold splits
        folds = create_kfold_splits(
            image_paths,
            shape_labels,
            score_labels,
            n_splits=self.config['n_folds'],
            random_state=self.config['random_state']
        )

        # Train each fold
        fold_metrics = []
        fold_histories = []

        for fold_idx, fold_data in enumerate(folds):
            metrics, history = self.train_fold(fold_data, fold_idx)
            fold_metrics.append(metrics)
            fold_histories.append(history)

            # Save fold results
            fold_results = {
                'metrics': {k: v.tolist() if isinstance(v, np.ndarray) else v
                           for k, v in metrics.items()},
                'history': history
            }

            with open(os.path.join(self.config['output_dir'], f'fold_{fold_idx + 1}_results.json'), 'w') as f:
                json.dump(fold_results, f, indent=4)

        # Aggregate results across folds
        print(f"\n{'='*80}")
        print("K-FOLD CROSS-VALIDATION RESULTS")
        print(f"{'='*80}\n")

        avg_metrics = {
            'qwk': np.mean([m['qwk'] for m in fold_metrics]),
            'score_accuracy': np.mean([m['score_accuracy'] for m in fold_metrics]),
            'shape_accuracy': np.mean([m['shape_accuracy'] for m in fold_metrics]),
            'mae': np.mean([m['mae'] for m in fold_metrics]),
            'f1_macro': np.mean([m['f1_macro'] for m in fold_metrics]),
        }

        std_metrics = {
            'qwk': np.std([m['qwk'] for m in fold_metrics]),
            'score_accuracy': np.std([m['score_accuracy'] for m in fold_metrics]),
            'shape_accuracy': np.std([m['shape_accuracy'] for m in fold_metrics]),
            'mae': np.std([m['mae'] for m in fold_metrics]),
            'f1_macro': np.std([m['f1_macro'] for m in fold_metrics]),
        }

        print(f"Quadratic Weighted Kappa: {avg_metrics['qwk']:.4f} +/- {std_metrics['qwk']:.4f}")
        print(f"Score Accuracy: {avg_metrics['score_accuracy']:.4f} +/- {std_metrics['score_accuracy']:.4f}")
        print(f"Shape Accuracy: {avg_metrics['shape_accuracy']:.4f} +/- {std_metrics['shape_accuracy']:.4f}")
        print(f"MAE: {avg_metrics['mae']:.4f} +/- {std_metrics['mae']:.4f}")
        print(f"F1 (Macro): {avg_metrics['f1_macro']:.4f} +/- {std_metrics['f1_macro']:.4f}")

        # Plot k-fold results
        plot_kfold_results(
            fold_metrics,
            save_path=os.path.join(self.config['output_dir'], 'kfold_results.png')
        )

        # Save final results
        final_results = {
            'avg_metrics': avg_metrics,
            'std_metrics': std_metrics,
            'fold_metrics': [{k: v.tolist() if isinstance(v, np.ndarray) else v
                             for k, v in m.items()} for m in fold_metrics]
        }

        with open(os.path.join(self.config['output_dir'], 'final_results.json'), 'w') as f:
            json.dump(final_results, f, indent=4)

        print(f"\nTraining completed! Results saved to: {self.config['output_dir']}")

        return avg_metrics, std_metrics, fold_metrics


def main():
    """Main training function"""

    # Configuration
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.join(script_dir, '..')

    config = {
        # Data
        'data_dir': os.path.join(base_dir, 'dataset'),
        'output_dir': os.path.join(base_dir, 'outputs'),
        'checkpoint_dir': os.path.join(base_dir, 'outputs', 'checkpoints'),

        # Training
        'n_folds': 5,
        'random_state': 42,
        'batch_size': 64,
        'expert_batch_size': 32,
        'num_workers': 4,
        'image_size': 224,

        # Epochs for each stage
        'router_epochs': 30,
        'expert_epochs': 80,
        'joint_epochs': 100,

        # Learning rates
        'router_lr': 2e-3,
        'expert_lr': 5e-4,
        'joint_lr': 1e-4,
        'weight_decay': 5e-5,

        # Focal loss gamma
        'focal_gamma': 3.5,

        # Label smoothing
        'label_smoothing': 0.1,

        # Gradient clipping
        'grad_clip': 1.0,

        # Knowledge distillation
        'distill_temp': 4.0,
        'distill_alpha': 0.2,

        # Early stopping
        'patience': 20,

        # Mixed precision
        'use_amp': True,
    }

    print("\nConfiguration:")
    print(json.dumps(config, indent=4))

    # Create trainer
    trainer = HierarchicalEnsembleTrainer(config)

    # Train with k-fold cross-validation
    avg_metrics, std_metrics, fold_metrics = trainer.train_kfold()

    print("\n" + "="*80)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*80)


if __name__ == '__main__':
    main()
