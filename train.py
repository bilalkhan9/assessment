"""
Training Script for Segmentation with Partial Cross Entropy Loss

This script trains a U-Net model on remote sensing images using
sparse point annotations with the partial CE loss function.
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
from tqdm import tqdm
import argparse
from pathlib import Path

from models import UNet
from losses import PartialCrossEntropyLoss
from data_utils import RemoteSensingDataset, create_synthetic_dataset
from torchvision import transforms


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch in tqdm(dataloader, desc="Training"):
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        annotation_masks = batch['annotation_mask'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        predictions = model(images)
        
        # Compute loss only on annotated pixels
        loss = criterion(predictions, masks, annotation_masks)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            annotation_masks = batch['annotation_mask'].to(device)
            
            predictions = model(images)
            loss = criterion(predictions, masks, annotation_masks)
            
            total_loss += loss.item()
            num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def compute_metrics(model, dataloader, device):
    """Compute accuracy and IoU metrics"""
    model.eval()
    correct = 0
    total = 0
    iou_sum = 0.0
    num_samples = 0
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            predictions = model.predict(images)
            
            # Pixel accuracy
            correct += (predictions == masks).sum().item()
            total += masks.numel()
            
            # IoU for binary segmentation
            intersection = ((predictions == 1) & (masks == 1)).sum().item()
            union = ((predictions == 1) | (masks == 1)).sum().item()
            
            if union > 0:
                iou = intersection / union
                iou_sum += iou
                num_samples += 1
    
    accuracy = correct / total if total > 0 else 0.0
    mean_iou = iou_sum / num_samples if num_samples > 0 else 0.0
    
    return accuracy, mean_iou


def main():
    parser = argparse.ArgumentParser(description='Train segmentation model with partial CE loss')
    parser.add_argument('--data_dir', type=str, default='./data',
                       help='Directory containing images and masks')
    parser.add_argument('--image_dir', type=str, default=None,
                       help='Subdirectory for images (default: data_dir/images)')
    parser.add_argument('--mask_dir', type=str, default=None,
                       help='Subdirectory for masks (default: data_dir/masks)')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--point_ratio', type=float, default=0.01,
                       help='Ratio of pixels to use as point annotations')
    parser.add_argument('--alpha', type=float, default=1.0,
                       help='Alpha parameter for focal loss')
    parser.add_argument('--gamma', type=float, default=2.0,
                       help='Gamma parameter for focal loss')
    parser.add_argument('--synthetic', action='store_true',
                       help='Use synthetic dataset for testing')
    parser.add_argument('--num_synthetic', type=int, default=100,
                       help='Number of synthetic samples to generate')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                       help='Directory to save model checkpoints')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create synthetic dataset if requested
    if args.synthetic:
        print("Generating synthetic dataset...")
        data_path = Path(args.data_dir)
        data_path.mkdir(exist_ok=True)
        create_synthetic_dataset(
            num_samples=args.num_synthetic,
            image_size=(256, 256),
            num_classes=2,
            save_dir=str(data_path)
        )
        args.image_dir = str(data_path / 'images')
        args.mask_dir = str(data_path / 'masks')
    else:
        if args.image_dir is None:
            args.image_dir = os.path.join(args.data_dir, 'images')
        if args.mask_dir is None:
            args.mask_dir = os.path.join(args.data_dir, 'masks')
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = RemoteSensingDataset(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        transform=train_transform,
        point_annotation_ratio=args.point_ratio,
        seed=args.seed
    )
    
    # Split dataset (80% train, 20% val)
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                              shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, 
                           shuffle=False, num_workers=2)
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Model
    model = UNet(n_channels=3, n_classes=2, bilinear=True).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss function
    criterion = PartialCrossEntropyLoss(alpha=args.alpha, gamma=args.gamma).to(device)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # Training loop
    best_val_loss = float('inf')
    os.makedirs(args.save_dir, exist_ok=True)
    
    train_losses = []
    val_losses = []
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)
        
        # Validate
        val_loss = validate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        
        # Compute metrics
        train_acc, train_iou = compute_metrics(model, train_loader, device)
        val_acc, val_iou = compute_metrics(model, val_loader, device)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Train IoU: {train_iou:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val IoU: {val_iou:.4f}")
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_iou': val_iou,
            }, os.path.join(args.save_dir, 'best_model.pth'))
            print(f"Saved best model (Val Loss: {val_loss:.4f})")
    
    print("\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    
    return train_losses, val_losses


if __name__ == '__main__':
    main()

