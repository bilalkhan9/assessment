"""
Partial Cross Entropy Loss Implementation

This module implements the partial Cross Entropy loss function designed for
training segmentation models with sparse point annotations instead of full masks.
The loss combines focal loss with a mask that only considers labeled pixels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss implementation to address class imbalance.
    
    Focal Loss = -alpha * (1 - p_t)^gamma * log(p_t)
    where p_t is the predicted probability for the true class.
    """
    
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha: Weighting factor for rare class (default: 1.0)
            gamma: Focusing parameter (default: 2.0)
            reduction: Specifies the reduction to apply ('mean', 'sum', or 'none')
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Compute focal loss.
        
        Args:
            inputs: Predicted logits (B, C, H, W)
            targets: Ground truth labels (B, H, W) with class indices
            
        Returns:
            Focal loss value
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class PartialCrossEntropyLoss(nn.Module):
    """
    Partial Cross Entropy Loss for point annotation training.
    
    This loss function only considers pixels that have been labeled (annotated),
    allowing training with sparse point annotations instead of full masks.
    
    Formula: pfCE = Σ(Focal loss(pred, GT) × MASK_labeled) / ΣMASK_labeled
    """
    
    def __init__(self, alpha=1.0, gamma=2.0, eps=1e-8):
        """
        Args:
            alpha: Weighting factor for focal loss (default: 1.0)
            gamma: Focusing parameter for focal loss (default: 2.0)
            eps: Small epsilon to avoid division by zero (default: 1e-8)
        """
        super(PartialCrossEntropyLoss, self).__init__()
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma, reduction='none')
        self.eps = eps
    
    def forward(self, predictions, targets, annotation_mask):
        """
        Compute partial Cross Entropy loss.
        
        Args:
            predictions: Model predictions as logits (B, C, H, W)
            targets: Ground truth labels (B, H, W) with class indices
            annotation_mask: Binary mask indicating labeled pixels (B, H, W)
                            1 for labeled pixels, 0 for unlabeled
            
        Returns:
            Partial CE loss value (scalar tensor)
        """
        # Compute focal loss for all pixels
        focal_loss_map = self.focal_loss(predictions, targets)  # (B, H, W)
        
        # Apply annotation mask to only consider labeled pixels
        masked_loss = focal_loss_map * annotation_mask.float()
        
        # Sum of losses over labeled pixels
        numerator = masked_loss.sum()
        
        # Sum of labeled pixels (for normalization)
        denominator = annotation_mask.float().sum()
        
        # Avoid division by zero
        denominator = torch.clamp(denominator, min=self.eps)
        
        # Compute normalized partial CE loss
        partial_ce_loss = numerator / denominator
        
        return partial_ce_loss
    
    def __repr__(self):
        return f"PartialCrossEntropyLoss(alpha={self.focal_loss.alpha}, gamma={self.focal_loss.gamma})"

