"""
Experiments to Explore Factors Affecting Performance

This script runs experiments to investigate how different factors
affect the performance of segmentation with partial CE loss.
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import json
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt

from models import UNet
from losses import PartialCrossEntropyLoss
from data_utils import RemoteSensingDataset, create_synthetic_dataset
from torchvision import transforms


def train_and_evaluate(
    point_ratio,
    alpha,
    gamma,
    num_epochs=30,
    batch_size=8,
    lr=0.001,
    seed=42,
    device='cuda' if torch.cuda.is_available() else 'cpu'
):
    """
    Train a model with given hyperparameters and return metrics.
    
    Returns:
        Dictionary with training metrics
    """
    # Set seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create synthetic dataset
    data_path = Path('./data_experiments')
    data_path.mkdir(exist_ok=True)
    
    create_synthetic_dataset(
        num_samples=100,
        image_size=(256, 256),
        num_classes=2,
        save_dir=str(data_path)
    )
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Create dataset
    dataset = RemoteSensingDataset(
        image_dir=str(data_path / 'images'),
        mask_dir=str(data_path / 'masks'),
        transform=train_transform,
        point_annotation_ratio=point_ratio,
        seed=seed
    )
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Model
    model = UNet(n_channels=3, n_classes=2, bilinear=True).to(device)
    
    # Loss
    criterion = PartialCrossEntropyLoss(alpha=alpha, gamma=gamma).to(device)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Training
    train_losses = []
    val_losses = []
    val_ious = []
    
    for epoch in range(num_epochs):
        # Train
        model.train()
        epoch_train_loss = 0.0
        for batch in train_loader:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            ann_masks = batch['annotation_mask'].to(device)
            
            optimizer.zero_grad()
            predictions = model(images)
            loss = criterion(predictions, masks, ann_masks)
            loss.backward()
            optimizer.step()
            
            epoch_train_loss += loss.item()
        
        train_losses.append(epoch_train_loss / len(train_loader))
        
        # Validate
        model.eval()
        epoch_val_loss = 0.0
        correct = 0
        total = 0
        intersection_sum = 0
        union_sum = 0
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device)
                masks = batch['mask'].to(device)
                ann_masks = batch['annotation_mask'].to(device)
                
                predictions = model(images)
                loss = criterion(predictions, masks, ann_masks)
                epoch_val_loss += loss.item()
                
                # Metrics
                pred_classes = torch.argmax(torch.softmax(predictions, dim=1), dim=1)
                correct += (pred_classes == masks).sum().item()
                total += masks.numel()
                
                # IoU
                intersection = ((pred_classes == 1) & (masks == 1)).sum().item()
                union = ((pred_classes == 1) | (masks == 1)).sum().item()
                intersection_sum += intersection
                union_sum += union
        
        val_losses.append(epoch_val_loss / len(val_loader))
        accuracy = correct / total if total > 0 else 0.0
        iou = intersection_sum / union_sum if union_sum > 0 else 0.0
        val_ious.append(iou)
    
    return {
        'point_ratio': point_ratio,
        'alpha': alpha,
        'gamma': gamma,
        'final_train_loss': train_losses[-1],
        'final_val_loss': val_losses[-1],
        'final_val_iou': val_ious[-1],
        'final_accuracy': accuracy,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'val_ious': val_ious
    }


def experiment_point_annotation_ratio():
    """
    Experiment 1: Effect of point annotation ratio on performance.
    
    Hypothesis: Higher annotation ratios should lead to better performance,
    but even very low ratios (0.1-1%) should provide reasonable results.
    """
    print("=" * 60)
    print("Experiment 1: Effect of Point Annotation Ratio")
    print("=" * 60)
    
    point_ratios = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]
    results = []
    
    for ratio in tqdm(point_ratios, desc="Testing annotation ratios"):
        print(f"\nTesting point ratio: {ratio}")
        result = train_and_evaluate(
            point_ratio=ratio,
            alpha=1.0,
            gamma=2.0,
            num_epochs=30
        )
        results.append(result)
        print(f"Final IoU: {result['final_val_iou']:.4f}")
    
    # Save results
    results_dict = {str(r['point_ratio']): {
        'final_val_iou': r['final_val_iou'],
        'final_accuracy': r['final_accuracy'],
        'final_val_loss': r['final_val_loss']
    } for r in results}
    
    with open('experiment1_point_ratio_results.json', 'w') as f:
        json.dump(results_dict, f, indent=2)
    
    # Plot results
    ratios = [r['point_ratio'] for r in results]
    ious = [r['final_val_iou'] for r in results]
    
    plt.figure(figsize=(10, 6))
    plt.plot(ratios, ious, 'o-', linewidth=2, markersize=8)
    plt.xlabel('Point Annotation Ratio', fontsize=12)
    plt.ylabel('Validation IoU', fontsize=12)
    plt.title('Effect of Point Annotation Ratio on Segmentation Performance', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.xscale('log')
    plt.tight_layout()
    plt.savefig('experiment1_point_ratio.png', dpi=300, bbox_inches='tight')
    print("\nResults saved to experiment1_point_ratio_results.json")
    print("Plot saved to experiment1_point_ratio.png")
    
    return results


def experiment_focal_loss_parameters():
    """
    Experiment 2: Effect of focal loss parameters (alpha and gamma) on performance.
    
    Hypothesis: Different combinations of alpha and gamma will affect
    how well the model handles class imbalance and hard examples.
    """
    print("\n" + "=" * 60)
    print("Experiment 2: Effect of Focal Loss Parameters")
    print("=" * 60)
    
    alpha_values = [0.5, 1.0, 2.0]
    gamma_values = [1.0, 2.0, 3.0]
    results = []
    
    for alpha in alpha_values:
        for gamma in gamma_values:
            print(f"\nTesting alpha={alpha}, gamma={gamma}")
            result = train_and_evaluate(
                point_ratio=0.01,
                alpha=alpha,
                gamma=gamma,
                num_epochs=30
            )
            result['alpha'] = alpha
            result['gamma'] = gamma
            results.append(result)
            print(f"Final IoU: {result['final_val_iou']:.4f}")
    
    # Save results
    results_dict = {}
    for r in results:
        key = f"alpha_{r['alpha']}_gamma_{r['gamma']}"
        results_dict[key] = {
            'final_val_iou': r['final_val_iou'],
            'final_accuracy': r['final_accuracy'],
            'final_val_loss': r['final_val_loss']
        }
    
    with open('experiment2_focal_params_results.json', 'w') as f:
        json.dump(results_dict, f, indent=2)
    
    # Plot results
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Create heatmap data
    iou_matrix = np.zeros((len(alpha_values), len(gamma_values)))
    for r in results:
        alpha_idx = alpha_values.index(r['alpha'])
        gamma_idx = gamma_values.index(r['gamma'])
        iou_matrix[alpha_idx, gamma_idx] = r['final_val_iou']
    
    im = ax.imshow(iou_matrix, cmap='viridis', aspect='auto')
    ax.set_xticks(np.arange(len(gamma_values)))
    ax.set_yticks(np.arange(len(alpha_values)))
    ax.set_xticklabels(gamma_values)
    ax.set_yticklabels(alpha_values)
    ax.set_xlabel('Gamma', fontsize=12)
    ax.set_ylabel('Alpha', fontsize=12)
    ax.set_title('Effect of Focal Loss Parameters on Validation IoU', fontsize=14)
    
    # Add text annotations
    for i in range(len(alpha_values)):
        for j in range(len(gamma_values)):
            text = ax.text(j, i, f'{iou_matrix[i, j]:.3f}',
                          ha="center", va="center", color="white", fontweight='bold')
    
    plt.colorbar(im, ax=ax, label='Validation IoU')
    plt.tight_layout()
    plt.savefig('experiment2_focal_params.png', dpi=300, bbox_inches='tight')
    print("\nResults saved to experiment2_focal_params_results.json")
    print("Plot saved to experiment2_focal_params.png")
    
    return results


def main():
    """Run all experiments"""
    print("Starting Experiments...")
    print("This may take a while...\n")
    
    # Experiment 1: Point annotation ratio
    exp1_results = experiment_point_annotation_ratio()
    
    # Experiment 2: Focal loss parameters
    exp2_results = experiment_focal_loss_parameters()
    
    print("\n" + "=" * 60)
    print("All experiments completed!")
    print("=" * 60)
    
    # Summary
    print("\nExperiment 1 Summary:")
    print("Point Ratio -> Final IoU")
    for r in exp1_results:
        print(f"  {r['point_ratio']:.3f} -> {r['final_val_iou']:.4f}")
    
    print("\nExperiment 2 Summary:")
    print("Alpha, Gamma -> Final IoU")
    for r in exp2_results:
        print(f"  {r['alpha']}, {r['gamma']} -> {r['final_val_iou']:.4f}")
    
    best_exp1 = max(exp1_results, key=lambda x: x['final_val_iou'])
    best_exp2 = max(exp2_results, key=lambda x: x['final_val_iou'])
    
    print(f"\nBest point ratio: {best_exp1['point_ratio']} (IoU: {best_exp1['final_val_iou']:.4f})")
    print(f"Best focal params: alpha={best_exp2['alpha']}, gamma={best_exp2['gamma']} (IoU: {best_exp2['final_val_iou']:.4f})")


if __name__ == '__main__':
    main()

