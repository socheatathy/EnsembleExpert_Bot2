"""
Data preprocessing and dataset classes for Hierarchical Ensemble
Handles imbalanced dataset with augmentation
"""

import os
import re
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedKFold
from collections import Counter
import pandas as pd


class BOTShapeDataset(Dataset):
    """Dataset for BOT-2 shape scoring with shape and score labels"""

    def __init__(self, image_paths, shape_labels, score_labels, transform=None, augment_minority=False):
        """
        Args:
            image_paths: List of paths to images
            shape_labels: List of shape labels (integers)
            score_labels: List of score labels (integers)
            transform: Albumentations transform
            augment_minority: Whether to apply heavy augmentation for minority classes
        """
        self.image_paths = image_paths
        self.shape_labels = shape_labels
        self.score_labels = score_labels
        self.transform = transform
        self.augment_minority = augment_minority

        # Define minority scores (< 5% of dataset)
        self.minority_scores = [0, 2]  # Scores with severe imbalance

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        shape_label = self.shape_labels[idx]
        score_label = self.score_labels[idx]

        # Apply transform
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        return {
            'image': image,
            'shape': torch.tensor(shape_label, dtype=torch.long),
            'score': torch.tensor(score_label, dtype=torch.long),
            'path': img_path
        }


def parse_filename(filename):
    """
    Parse shape and score from filename
    Examples:
        img1003-C-3(1011).png -> shape='C', score=3
        img2106-C-0.png -> shape='C', score=0
        img2839-C-2(1010).png -> shape='C', score=2
        img1002-p-4(1001111).png -> shape='p', score=4
    """
    # Extract shape code (letter(s) or lowercase after first dash)
    shape_match = re.search(r'-([A-Za-z]+)-', filename)
    if not shape_match:
        return None, None

    shape_code = shape_match.group(1).upper()  # Convert to uppercase for consistency

    # Extract score (number after shape code and before parenthesis or .png)
    score_match = re.search(r'-[A-Za-z]+-(\d+)', filename)
    if not score_match:
        return None, None

    score = int(score_match.group(1))

    return shape_code, score


def load_dataset(data_dir):
    """
    Load all images from dataset directory
    Returns:
        image_paths, shape_labels, score_labels, shape_names
    """
    # Shape mapping
    shape_folders = ['Circle', 'Diamond', 'Overlapped circle', 'Overlapped pencils',
                     'Square', 'Star', 'Triangle', 'Wave']

    shape_to_idx = {shape: idx for idx, shape in enumerate(shape_folders)}

    # Shape code mapping (from filenames)
    shape_code_map = {
        'C': 'Circle',
        'D': 'Diamond',
        'OC': 'Overlapped circle',
        'OP': 'Overlapped pencils',
        'P': 'Overlapped pencils',  # Alternative code
        'SQ': 'Square',
        'S': 'Square',  # 'S' maps to Square based on folder structure
        'ST': 'Star',
        'T': 'Triangle',
        'W': 'Wave'
    }

    image_paths = []
    shape_labels = []
    score_labels = []

    print("Loading dataset...")
    for shape_folder in shape_folders:
        folder_path = os.path.join(data_dir, shape_folder)
        if not os.path.exists(folder_path):
            print(f"Warning: {folder_path} does not exist")
            continue

        for filename in os.listdir(folder_path):
            if not filename.endswith('.png'):
                continue

            # Parse filename
            shape_code, score = parse_filename(filename)

            if shape_code is None or score is None:
                print(f"Warning: Could not parse {filename}")
                continue

            # Map shape code to folder name
            if shape_code in shape_code_map:
                detected_shape = shape_code_map[shape_code]
            else:
                # Fallback: use folder name
                detected_shape = shape_folder

            # Verify shape matches folder
            if detected_shape != shape_folder:
                print(f"Warning: Shape mismatch for {filename}: detected={detected_shape}, folder={shape_folder}")
                detected_shape = shape_folder  # Trust folder name

            image_paths.append(os.path.join(folder_path, filename))
            shape_labels.append(shape_to_idx[detected_shape])
            score_labels.append(score)

    print(f"Loaded {len(image_paths)} images")

    # Print statistics
    print("\nShape distribution:")
    shape_counter = Counter(shape_labels)
    for shape_idx, count in sorted(shape_counter.items()):
        print(f"  {shape_folders[shape_idx]}: {count}")

    print("\nScore distribution:")
    score_counter = Counter(score_labels)
    for score, count in sorted(score_counter.items()):
        percentage = 100 * count / len(score_labels)
        print(f"  Score {score}: {count} ({percentage:.1f}%)")

    return image_paths, shape_labels, score_labels, shape_folders


def get_augmentation_transforms(image_size=224, mode='train', heavy_augment=False):
    """
    Get augmentation transforms
    Args:
        image_size: Target image size
        mode: 'train' or 'val'
        heavy_augment: Use heavy augmentation for minority classes
    """
    if mode == 'train':
        if heavy_augment:
            # Heavy augmentation for minority classes (scores 0, 2, 3)
            return A.Compose([
                A.Resize(image_size, image_size),
                # Geometric transforms
                A.ShiftScaleRotate(
                    shift_limit=0.2,
                    scale_limit=0.3,
                    rotate_limit=30,
                    p=0.95
                ),
                # Elastic deformations
                A.OneOf([
                    A.ElasticTransform(alpha=150, sigma=150 * 0.05, p=0.8),
                    A.GridDistortion(num_steps=8, distort_limit=0.5, p=0.8),
                    A.OpticalDistortion(distort_limit=0.5, p=0.8),
                ], p=0.9),
                # Blur augmentation
                A.OneOf([
                    A.GaussianBlur(blur_limit=(5, 11), p=0.6),
                    A.MotionBlur(blur_limit=11, p=0.6),
                    A.MedianBlur(blur_limit=7, p=0.6),
                ], p=0.7),
                # Color augmentation
                A.OneOf([
                    A.RandomBrightnessContrast(
                        brightness_limit=0.4,
                        contrast_limit=0.4,
                        p=0.8
                    ),
                    A.HueSaturationValue(
                        hue_shift_limit=30,
                        sat_shift_limit=40,
                        val_shift_limit=30,
                        p=0.8
                    ),
                    A.ColorJitter(
                        brightness=0.4,
                        contrast=0.4,
                        saturation=0.4,
                        hue=0.2,
                        p=0.8
                    ),
                ], p=0.9),
                # Dropout
                A.CoarseDropout(
                    max_holes=12,
                    max_height=32,
                    max_width=32,
                    min_holes=4,
                    p=0.7
                ),
                # Noise
                A.GaussNoise(var_limit=(15.0, 60.0), p=0.6),
                # Add random grid shuffle
                A.RandomGridShuffle(grid=(3, 3), p=0.3),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            # Standard training augmentation
            return A.Compose([
                A.Resize(image_size, image_size),
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=0.15,
                    rotate_limit=15,
                    p=0.7
                ),
                A.OneOf([
                    A.ElasticTransform(alpha=100, sigma=100 * 0.05, p=0.4),
                    A.GridDistortion(p=0.4),
                    A.OpticalDistortion(distort_limit=0.2, p=0.4),
                ], p=0.5),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.GaussNoise(var_limit=(5.0, 30.0), p=0.3),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
    else:
        # Validation/test transform (no augmentation)
        return A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])


def create_balanced_sampler(score_labels, oversample_minority=True):
    """
    Create weighted sampler to handle class imbalance
    Args:
        score_labels: List of score labels
        oversample_minority: Whether to oversample minority classes
    Returns:
        WeightedRandomSampler
    """
    from torch.utils.data import WeightedRandomSampler

    # Count samples per class
    score_counter = Counter(score_labels)

    # Calculate weights
    if oversample_minority:
        # Inverse frequency weighting
        max_count = max(score_counter.values())
        class_weights = {score: max_count / count for score, count in score_counter.items()}
    else:
        # Equal weighting
        class_weights = {score: 1.0 for score in score_counter.keys()}

    # Assign weight to each sample
    sample_weights = [class_weights[score] for score in score_labels]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    return sampler


def create_kfold_splits(image_paths, shape_labels, score_labels, n_splits=5, random_state=42):
    """
    Create stratified k-fold splits based on shape and score
    We stratify on a combined label to ensure both shape and score distributions are preserved
    """
    # Create combined stratification labels (shape_score)
    stratify_labels = [f"{shape}_{score}" for shape, score in zip(shape_labels, score_labels)]

    # Convert to numpy arrays
    image_paths = np.array(image_paths)
    shape_labels = np.array(shape_labels)
    score_labels = np.array(score_labels)
    stratify_labels = np.array(stratify_labels)

    # Create stratified k-fold
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    folds = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(image_paths, stratify_labels)):
        fold_data = {
            'train_paths': image_paths[train_idx].tolist(),
            'train_shapes': shape_labels[train_idx].tolist(),
            'train_scores': score_labels[train_idx].tolist(),
            'val_paths': image_paths[val_idx].tolist(),
            'val_shapes': shape_labels[val_idx].tolist(),
            'val_scores': score_labels[val_idx].tolist(),
        }
        folds.append(fold_data)

        print(f"\nFold {fold_idx + 1}:")
        print(f"  Train: {len(train_idx)} samples")
        print(f"  Val: {len(val_idx)} samples")

    return folds


def get_dataloaders(fold_data, batch_size=32, num_workers=4, image_size=224):
    """
    Create train and validation dataloaders for a fold
    """
    # Create datasets
    train_dataset = BOTShapeDataset(
        image_paths=fold_data['train_paths'],
        shape_labels=fold_data['train_shapes'],
        score_labels=fold_data['train_scores'],
        transform=get_augmentation_transforms(image_size, mode='train', heavy_augment=False)
    )

    val_dataset = BOTShapeDataset(
        image_paths=fold_data['val_paths'],
        shape_labels=fold_data['val_shapes'],
        score_labels=fold_data['val_scores'],
        transform=get_augmentation_transforms(image_size, mode='val')
    )

    # Create balanced sampler for training
    train_sampler = create_balanced_sampler(fold_data['train_scores'], oversample_minority=True)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )

    return train_loader, val_loader


def get_shape_specific_dataloaders(fold_data, shape_idx, batch_size=16, num_workers=4, image_size=224):
    """
    Create dataloaders for a specific shape only (for training shape experts)
    """
    # Filter data for this shape
    train_indices = [i for i, s in enumerate(fold_data['train_shapes']) if s == shape_idx]
    val_indices = [i for i, s in enumerate(fold_data['val_shapes']) if s == shape_idx]

    if len(train_indices) == 0:
        return None, None

    train_paths = [fold_data['train_paths'][i] for i in train_indices]
    train_shapes = [fold_data['train_shapes'][i] for i in train_indices]
    train_scores = [fold_data['train_scores'][i] for i in train_indices]

    val_paths = [fold_data['val_paths'][i] for i in val_indices] if len(val_indices) > 0 else []
    val_shapes = [fold_data['val_shapes'][i] for i in val_indices] if len(val_indices) > 0 else []
    val_scores = [fold_data['val_scores'][i] for i in val_indices] if len(val_indices) > 0 else []

    # Create datasets
    train_dataset = BOTShapeDataset(
        image_paths=train_paths,
        shape_labels=train_shapes,
        score_labels=train_scores,
        transform=get_augmentation_transforms(image_size, mode='train', heavy_augment=True)
    )

    # Create dataloaders
    train_sampler = create_balanced_sampler(train_scores, oversample_minority=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )

    val_loader = None
    if len(val_paths) > 0:
        val_dataset = BOTShapeDataset(
            image_paths=val_paths,
            shape_labels=val_shapes,
            score_labels=val_scores,
            transform=get_augmentation_transforms(image_size, mode='val')
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False
        )

    return train_loader, val_loader


if __name__ == '__main__':
    # Test data loading
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'dataset')

    image_paths, shape_labels, score_labels, shape_names = load_dataset(data_dir)

    print(f"\nTotal samples: {len(image_paths)}")
    print(f"Unique shapes: {len(set(shape_labels))}")
    print(f"Unique scores: {sorted(set(score_labels))}")

    # Create k-fold splits
    folds = create_kfold_splits(image_paths, shape_labels, score_labels, n_splits=5)

    print("\nDataloaders created successfully!")
