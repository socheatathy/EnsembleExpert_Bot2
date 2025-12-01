"""
Model architectures for Hierarchical Shape-Specific Ensemble
- Shape Router (MobileNetV3)
- Shape-Specific Experts (MobileNetV3)
- Hierarchical Ensemble with Knowledge Distillation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class ShapeRouter(nn.Module):
    """Lightweight shape classifier using MobileNetV3"""

    def __init__(self, num_shapes=8, pretrained=True, dropout=0.3):
        super().__init__()
        self.num_shapes = num_shapes

        # MobileNetV3-Small for efficient routing
        self.backbone = timm.create_model(
            'mobilenetv3_small_100',
            pretrained=pretrained,
            num_classes=0,  # Remove classification head
            global_pool='avg'
        )

        # Get feature dimension dynamically
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            self.feature_dim = self.backbone(dummy_input).shape[1]

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_shapes)
        )

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

    def extract_features(self, x):
        """Extract features for visualization"""
        return self.backbone(x)


class ShapeExpert(nn.Module):
    """Expert model for scoring a specific shape"""

    def __init__(self, shape_name, num_scores, pretrained=True, dropout=0.4):
        """
        Args:
            shape_name: Name of the shape this expert handles
            num_scores: Number of score classes (max_score + 1)
            pretrained: Use pretrained weights
            dropout: Dropout rate
        """
        super().__init__()
        self.shape_name = shape_name
        self.num_scores = num_scores

        # MobileNetV3-Large backbone
        self.backbone = timm.create_model(
            'mobilenetv3_large_100',
            pretrained=pretrained,
            num_classes=0,
            global_pool='avg'
        )

        # Get feature dimension dynamically
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            self.feature_dim = self.backbone(dummy_input).shape[1]

        # Score classification head with ordinal-aware design
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 3),
            nn.Linear(256, num_scores)
        )

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

    def extract_features(self, x):
        """Extract features for knowledge distillation"""
        return self.backbone(x)


class HierarchicalEnsemble(nn.Module):
    """Complete hierarchical ensemble with shape routing and experts"""

    def __init__(self, num_shapes=8, shape_names=None, shape_max_scores=None, pretrained=True):
        """
        Args:
            num_shapes: Number of shape classes
            shape_names: List of shape names
            shape_max_scores: Dict mapping shape_idx to max_score for that shape
            pretrained: Use pretrained weights
        """
        super().__init__()
        self.num_shapes = num_shapes

        if shape_names is None:
            shape_names = [f'Shape_{i}' for i in range(num_shapes)]
        self.shape_names = shape_names

        # Default max scores (all shapes can have scores 0-6)
        if shape_max_scores is None:
            shape_max_scores = {i: 6 for i in range(num_shapes)}
        self.shape_max_scores = shape_max_scores

        # Shape router
        self.router = ShapeRouter(num_shapes=num_shapes, pretrained=pretrained)

        # Shape-specific experts
        self.experts = nn.ModuleDict()
        for shape_idx, shape_name in enumerate(shape_names):
            max_score = shape_max_scores.get(shape_idx, 6)
            # num_scores is max_score + 1 (to include 0)
            # But we need to handle the actual score values which might not be continuous
            # For BOT-2: scores are 0, 2, 3, 4, 5, 6 (no score 1)
            # We'll map them to class indices 0, 1, 2, 3, 4, 5
            num_score_classes = 6  # Fixed for all shapes (handles 0, 2, 3, 4, 5, 6)

            self.experts[f'expert_{shape_idx}'] = ShapeExpert(
                shape_name=shape_name,
                num_scores=num_score_classes,
                pretrained=pretrained
            )

        print(f"Initialized HierarchicalEnsemble with {num_shapes} shapes and {len(self.experts)} experts")

    def forward(self, x, shape_labels=None, mode='train'):
        """
        Forward pass through the hierarchical ensemble

        Args:
            x: Input images [B, 3, H, W]
            shape_labels: Ground truth shape labels [B] (used in training)
            mode: 'train' or 'test'

        Returns:
            Dictionary with:
                - router_logits: Shape classification logits [B, num_shapes]
                - score_logits: Score classification logits [B, num_scores]
                - predicted_shapes: Predicted shape indices [B] (test mode only)
        """
        batch_size = x.size(0)

        # Get shape predictions from router
        router_logits = self.router(x)

        if mode == 'train' and shape_labels is not None:
            # Training mode: use ground truth shapes to route to experts
            # Process in batches per shape to avoid BatchNorm issues
            score_logits = None  # Will be initialized with first expert output

            # Group samples by shape
            for shape_idx in range(self.num_shapes):
                expert_key = f'expert_{shape_idx}'
                if expert_key not in self.experts:
                    continue

                # Find all samples belonging to this shape
                shape_mask = (shape_labels == shape_idx)
                if shape_mask.sum() == 0:
                    continue

                # Get images for this shape
                shape_images = x[shape_mask]

                # Get expert predictions
                expert = self.experts[expert_key]

                # Handle single sample case (BatchNorm issue)
                if shape_images.size(0) == 1:
                    expert.eval()  # Temporarily set to eval mode
                    shape_logits = expert(shape_images)
                    expert.train()  # Set back to train mode
                else:
                    shape_logits = expert(shape_images)

                # Initialize score_logits with correct dtype (from first expert output)
                if score_logits is None:
                    score_logits = torch.zeros(
                        batch_size, 6,
                        device=x.device,
                        dtype=shape_logits.dtype  # Use expert output dtype
                    )

                # Assign back to the correct positions
                score_logits[shape_mask] = shape_logits

            # Handle edge case where no experts were called
            if score_logits is None:
                score_logits = torch.zeros(batch_size, 6, device=x.device)

            return {
                'router_logits': router_logits,
                'score_logits': score_logits
            }

        else:
            # Test mode: use router predictions to select expert
            router_probs = F.softmax(router_logits, dim=1)
            predicted_shapes = torch.argmax(router_probs, dim=1)

            score_logits = None  # Will be initialized with first expert output

            # Group samples by predicted shape
            for shape_idx in range(self.num_shapes):
                expert_key = f'expert_{shape_idx}'
                if expert_key not in self.experts:
                    continue

                # Find all samples predicted as this shape
                shape_mask = (predicted_shapes == shape_idx)
                if shape_mask.sum() == 0:
                    continue

                # Get images for this shape
                shape_images = x[shape_mask]

                # Get expert predictions (always in eval mode during test)
                expert = self.experts[expert_key]
                shape_logits = expert(shape_images)

                # Initialize score_logits with correct dtype (from first expert output)
                if score_logits is None:
                    score_logits = torch.zeros(
                        batch_size, 6,
                        device=x.device,
                        dtype=shape_logits.dtype  # Use expert output dtype
                    )

                # Assign back to the correct positions
                score_logits[shape_mask] = shape_logits

            # Handle edge case where no experts were called
            if score_logits is None:
                score_logits = torch.zeros(batch_size, 6, device=x.device)

            return {
                'router_logits': router_logits,
                'score_logits': score_logits,
                'predicted_shapes': predicted_shapes
            }

    def predict(self, x):
        """
        Make predictions on input images

        Args:
            x: Input images [B, 3, H, W]

        Returns:
            predicted_shapes: [B]
            predicted_scores: [B]
            shape_probs: [B, num_shapes]
            score_probs: [B, num_scores]
        """
        # Set all experts to eval mode for prediction
        self.eval()

        with torch.no_grad():
            outputs = self.forward(x, mode='test')

            router_probs = F.softmax(outputs['router_logits'], dim=1)
            score_probs = F.softmax(outputs['score_logits'], dim=1)

            predicted_shapes = outputs['predicted_shapes']
            predicted_scores = torch.argmax(score_probs, dim=1)

            # Map class indices back to actual score values
            # Class 0 -> Score 0, Class 1 -> Score 2, Class 2 -> Score 3, etc.
            score_mapping = torch.tensor([0, 2, 3, 4, 5, 6], device=x.device)
            predicted_scores = score_mapping[predicted_scores]

            return predicted_shapes, predicted_scores, router_probs, score_probs


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance with label smoothing"""

    def __init__(self, alpha=None, gamma=3.5, label_smoothing=0.1, reduction='mean'):
        """
        Args:
            alpha: Class weights [num_classes]
            gamma: Focusing parameter for hard examples
            label_smoothing: Label smoothing factor
            reduction: 'mean' or 'sum'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, logits, targets):
        """
        Args:
            logits: [B, C] unnormalized logits
            targets: [B] class indices
        """
        num_classes = logits.size(1)

        # Apply label smoothing if enabled
        if self.label_smoothing > 0:
            # Create smooth labels
            smooth_labels = torch.zeros_like(logits)
            smooth_labels.fill_(self.label_smoothing / (num_classes - 1))
            smooth_labels.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

            # Compute loss with smooth labels
            log_probs = F.log_softmax(logits, dim=1)
            ce_loss = -(smooth_labels * log_probs).sum(dim=1)

            # Get probability for true class (for focal weighting)
            probs = F.softmax(logits, dim=1)
            pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        else:
            # Standard focal loss
            ce_loss = F.cross_entropy(logits, targets, reduction='none', weight=self.alpha)
            pt = torch.exp(-ce_loss)

        # Focal weighting
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class CrossShapeDistillationLoss(nn.Module):
    """Knowledge distillation loss for transferring knowledge between shape experts"""

    def __init__(self, temperature=3.0, alpha=0.3):
        """
        Args:
            temperature: Temperature for softening probability distributions
            alpha: Weight for distillation loss (1-alpha for task loss)
        """
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha

    def forward(self, student_logits, teacher_logits, targets=None):
        """
        Args:
            student_logits: Logits from student model [B, C]
            teacher_logits: Logits from teacher model [B, C]
            targets: Ground truth labels [B] (optional, for combined loss)

        Returns:
            distillation_loss or (combined_loss, distill_loss, task_loss)
        """
        # Soften probabilities with temperature
        student_log_probs = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=1)

        # KL divergence loss
        kl_loss = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction='batchmean'
        ) * (self.temperature ** 2)

        if targets is not None:
            # Combined with task loss
            task_loss = F.cross_entropy(student_logits, targets)
            combined_loss = self.alpha * kl_loss + (1 - self.alpha) * task_loss
            return combined_loss, kl_loss, task_loss
        else:
            return kl_loss


class OrdinalRegressionLoss(nn.Module):
    """
    Ordinal regression loss treating scores as ordered classes
    Penalizes distant errors more than close errors
    """

    def __init__(self, num_classes=6):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, logits, targets):
        """
        Args:
            logits: [B, C]
            targets: [B]
        """
        batch_size = logits.size(0)

        # Create ordinal labels
        # For each sample, create binary labels for cumulative probabilities
        # Example: if target = 3, then labels = [1, 1, 1, 0, 0, 0] for thresholds
        levels = torch.zeros(batch_size, self.num_classes - 1, device=logits.device)

        for i in range(batch_size):
            if targets[i] > 0:
                levels[i, :targets[i]] = 1

        # Use separate binary classifiers for each threshold
        # Here we approximate by using the logits directly
        # A proper implementation would have num_classes-1 outputs

        # For simplicity, we'll use weighted cross-entropy with distance-based weights
        # Create weight matrix based on distance from true class
        weight_matrix = torch.zeros(batch_size, self.num_classes, device=logits.device)

        for i in range(batch_size):
            for j in range(self.num_classes):
                distance = abs(j - targets[i].item())
                # Quadratic penalty for distance
                weight_matrix[i, j] = (distance ** 2) + 1

        # Compute loss with distance weights
        log_probs = F.log_softmax(logits, dim=1)
        weighted_nll = -log_probs.gather(1, targets.unsqueeze(1)).squeeze()

        # Add penalty for predictions far from target
        probs = F.softmax(logits, dim=1)
        for i in range(batch_size):
            target_idx = targets[i].item()
            for j in range(self.num_classes):
                if j != target_idx:
                    distance_penalty = ((j - target_idx) ** 2) * probs[i, j]
                    weighted_nll[i] += distance_penalty

        return weighted_nll.mean()


def create_score_class_weights(score_labels, device='cpu', power=2.0):
    """
    Create class weights for imbalanced score distribution
    Score distribution: 5(45%), 4(31.6%), 6(14.3%), 3(7.8%), 0(1%), 2(0.4%)

    Args:
        score_labels: List of score labels
        device: Device to create tensor on (default: 'cpu')
        power: Exponent for inverse frequency weighting
    """
    from collections import Counter

    # Map actual scores to class indices
    score_to_class = {0: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}

    # Count occurrences
    class_labels = [score_to_class[score] for score in score_labels if score in score_to_class]
    class_counter = Counter(class_labels)

    # Calculate inverse frequency weights
    total_samples = len(class_labels)
    num_classes = 6

    weights = torch.zeros(num_classes, device=device)
    for class_idx in range(num_classes):
        if class_idx in class_counter:
            count = class_counter[class_idx]
            # Inverse frequency with power adjustment
            weights[class_idx] = (total_samples / (num_classes * count)) ** power
        else:
            weights[class_idx] = 1.0

    # Additional manual boost for underrepresented classes
    # Score 0 (class 0): 1% of data
    # Score 2 (class 1): 0.4% of data
    # Score 3 (class 2): 7.8% of data
    # Score 4 (class 3): 31.6%
    # Score 5 (class 4): 45%
    # Score 6 (class 5): 14.3%
    boost_factors = torch.tensor([
        10.0,  # Score 0
        15.0,  # Score 2
        3.0,   # Score 3
        2.5,   # Score 4
        0.7,   # Score 5
        1.5    # Score 6
    ], device=device)

    weights = weights * boost_factors

    # Normalize weights
    weights = weights / weights.sum() * num_classes

    print(f"Score class weights: {weights}")

    return weights


if __name__ == '__main__':
    # Test models
    print("Testing model architectures...")

    # Test router
    router = ShapeRouter(num_shapes=8)
    x = torch.randn(4, 3, 224, 224)
    router_out = router(x)
    print(f"Router output shape: {router_out.shape}")  # Should be [4, 8]

    # Test expert
    expert = ShapeExpert(shape_name='Circle', num_scores=6)
    expert_out = expert(x)
    print(f"Expert output shape: {expert_out.shape}")  # Should be [4, 6]

    # Test ensemble
    shape_names = ['Circle', 'Diamond', 'Overlapped circle', 'Overlapped pencils',
                   'Square', 'Star', 'Triangle', 'Wave']
    ensemble = HierarchicalEnsemble(num_shapes=8, shape_names=shape_names)

    # Test train mode
    shape_labels = torch.tensor([0, 1, 2, 3])
    outputs = ensemble(x, shape_labels=shape_labels, mode='train')
    print(f"Train mode - Router logits: {outputs['router_logits'].shape}")
    print(f"Train mode - Score logits: {outputs['score_logits'].shape}")

    # Test test mode
    outputs = ensemble(x, mode='test')
    print(f"Test mode - Router logits: {outputs['router_logits'].shape}")
    print(f"Test mode - Score logits: {outputs['score_logits'].shape}")
    print(f"Test mode - Predicted shapes: {outputs['predicted_shapes'].shape}")

    print("\nAll model tests passed!")
