"""
Data Utilities for Remote Sensing Image Segmentation

This module provides utilities for loading remote sensing datasets and
simulating sparse point annotations from full segmentation masks.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from typing import Tuple, Optional
import random


class RemoteSensingDataset(Dataset):
    """
    Dataset class for remote sensing image segmentation.
    
    Supports loading images and masks, and can simulate point annotations
    by randomly sampling pixels from full masks.
    """
    
    def __init__(
        self,
        image_dir: str,
        mask_dir: str,
        transform: Optional[transforms.Compose] = None,
        point_annotation_ratio: float = 0.01,
        seed: Optional[int] = None
    ):
        """
        Args:
            image_dir: Directory containing input images
            mask_dir: Directory containing segmentation masks
            transform: Optional torchvision transforms to apply
            point_annotation_ratio: Ratio of pixels to keep as annotations (0.0-1.0)
            seed: Random seed for reproducibility
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.point_annotation_ratio = point_annotation_ratio
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        # Get list of image files
        self.image_files = sorted([f for f in os.listdir(image_dir) 
                                   if f.endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))])
        
        # Verify corresponding mask files exist
        self.valid_pairs = []
        for img_file in self.image_files:
            mask_file = img_file  # Assuming same filename
            if os.path.exists(os.path.join(mask_dir, mask_file)):
                self.valid_pairs.append((img_file, mask_file))
    
    def __len__(self):
        return len(self.valid_pairs)
    
    def __getitem__(self, idx):
        img_file, mask_file = self.valid_pairs[idx]
        
        # Load image
        img_path = os.path.join(self.image_dir, img_file)
        image = Image.open(img_path).convert('RGB')
        
        # Load mask
        mask_path = os.path.join(self.mask_dir, mask_file)
        mask = Image.open(mask_path).convert('L')  # Grayscale mask
        
        # Convert to numpy arrays
        image = np.array(image)
        mask = np.array(mask)
        
        # Normalize mask to class indices (assuming binary segmentation)
        # Adjust threshold based on your mask format
        if mask.max() > 1:
            mask = (mask > 128).astype(np.uint8)
        else:
            mask = mask.astype(np.uint8)
        
        # Apply transforms if provided
        if self.transform:
            # Convert to PIL for transforms
            image_pil = Image.fromarray(image)
            mask_pil = Image.fromarray(mask)
            
            # Apply same transform to both
            image = self.transform(image_pil)
            mask = transforms.ToTensor()(mask_pil).squeeze(0).long()
        else:
            # Default: convert to tensors
            image = transforms.ToTensor()(Image.fromarray(image))
            mask = torch.from_numpy(mask).long()
        
        # Create point annotation mask (sparse annotations)
        annotation_mask = self._create_point_annotation_mask(mask)
        
        return {
            'image': image,
            'mask': mask,
            'annotation_mask': annotation_mask
        }
    
    def _create_point_annotation_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Create sparse point annotation mask by randomly sampling pixels.
        
        Args:
            mask: Full segmentation mask (H, W)
            
        Returns:
            Binary annotation mask (H, W) where 1 indicates labeled pixels
        """
        h, w = mask.shape
        total_pixels = h * w
        
        # Calculate number of pixels to sample
        num_samples = max(1, int(total_pixels * self.point_annotation_ratio))
        
        # Create annotation mask
        annotation_mask = torch.zeros_like(mask)
        
        # Get all pixel coordinates
        coords = torch.stack(torch.meshgrid(
            torch.arange(h), torch.arange(w), indexing='ij'
        ), dim=-1).reshape(-1, 2)
        
        # Randomly sample coordinates
        if num_samples < len(coords):
            sampled_indices = torch.randperm(len(coords))[:num_samples]
            sampled_coords = coords[sampled_indices]
            
            # Set sampled pixels to 1
            for coord in sampled_coords:
                annotation_mask[coord[0], coord[1]] = 1
        else:
            # If ratio is high, use all pixels
            annotation_mask.fill_(1)
        
        return annotation_mask


def create_synthetic_dataset(
    num_samples: int = 100,
    image_size: Tuple[int, int] = (256, 256),
    num_classes: int = 2,
    save_dir: Optional[str] = None
):
    """
    Create a synthetic remote sensing dataset for testing.
    
    This function generates synthetic images and masks that simulate
    remote sensing data (e.g., land cover segmentation).
    
    Args:
        num_samples: Number of image-mask pairs to generate
        image_size: Size of images (height, width)
        num_classes: Number of segmentation classes
        save_dir: Directory to save generated data (if None, returns in memory)
        
    Returns:
        List of (image, mask) tuples if save_dir is None
    """
    images = []
    masks = []
    
    for i in range(num_samples):
        # Generate synthetic image (simulating remote sensing)
        # Create texture-like patterns
        h, w = image_size
        image = np.random.rand(h, w, 3).astype(np.float32)
        
        # Add some structured patterns (simulating different land cover types)
        x = np.linspace(0, 4 * np.pi, w)
        y = np.linspace(0, 4 * np.pi, h)
        X, Y = np.meshgrid(x, y)
        
        # Add sinusoidal patterns for texture
        pattern1 = np.sin(X + i * 0.1) * np.cos(Y + i * 0.1)
        pattern2 = np.sin(2 * X) * np.cos(2 * Y)
        
        # Combine patterns with random colors
        for c in range(3):
            image[:, :, c] = (image[:, :, c] + 
                            0.3 * pattern1 + 
                            0.2 * pattern2 + 
                            np.random.rand() * 0.2)
        
        # Normalize to [0, 255]
        image = np.clip(image, 0, 1) * 255
        image = image.astype(np.uint8)
        
        # Generate corresponding mask
        # Create regions with different classes
        mask = np.zeros((h, w), dtype=np.uint8)
        
        # Create circular/elliptical regions for different classes
        center_x, center_y = w // 2, h // 2
        radius_x = w // 3 + np.random.randint(-w//6, w//6)
        radius_y = h // 3 + np.random.randint(-h//6, h//6)
        
        y_coords, x_coords = np.ogrid[:h, :w]
        dist_from_center = ((x_coords - center_x) / radius_x) ** 2 + \
                          ((y_coords - center_y) / radius_y) ** 2
        
        # Class 1: inside ellipse
        mask[dist_from_center <= 1] = 1
        
        # Add some noise
        noise = np.random.rand(h, w) < 0.05
        mask[noise] = 1 - mask[noise]
        
        images.append(image)
        masks.append(mask)
        
        # Save if directory provided
        if save_dir:
            os.makedirs(os.path.join(save_dir, 'images'), exist_ok=True)
            os.makedirs(os.path.join(save_dir, 'masks'), exist_ok=True)
            
            Image.fromarray(image).save(
                os.path.join(save_dir, 'images', f'image_{i:04d}.png')
            )
            Image.fromarray(mask * 255).save(
                os.path.join(save_dir, 'masks', f'image_{i:04d}.png')
            )
    
    if save_dir:
        print(f"Generated {num_samples} synthetic images and masks in {save_dir}")
        return None
    else:
        return list(zip(images, masks))

