"""
dataset.py — PyTorch Dataset for Lunar Surface Super-Resolution
Supports train/val split and data augmentation.
"""

import os
import random
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF


class LunarSRDataset(Dataset):
    """
    Dataset for 4x super-resolution of lunar surface images.

    - Loads images as grayscale
    - HR = original image resized to (480, 720)
    - LR = bicubic downscale by 4x → (120, 180)
    - Both normalized to [-1, 1]
    - Supports train/val split (80/20)
    - Supports data augmentation (random flips + rotation)
    """

    HR_HEIGHT = 480
    HR_WIDTH = 720
    SCALE_FACTOR = 4

    def __init__(self, root_dir, split='train', val_ratio=0.2, augment=True, seed=42):
        """
        Args:
            root_dir: Path to directory containing the image files
            split: 'train', 'val', or 'all' (no split)
            val_ratio: Fraction of data for validation (default 0.2)
            augment: Whether to apply data augmentation (only for train split)
            seed: Random seed for reproducible split
        """
        self.root_dir = root_dir
        self.split = split
        self.augment = augment and (split == 'train')

        # Get all image files
        all_files = sorted([
            f for f in os.listdir(root_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))
        ])

        if len(all_files) == 0:
            raise RuntimeError(f"No images found in {root_dir}")

        # Train/val split
        if split == 'all':
            self.image_files = all_files
        else:
            rng = random.Random(seed)
            indices = list(range(len(all_files)))
            rng.shuffle(indices)

            val_count = int(len(all_files) * val_ratio)
            val_indices = set(indices[:val_count])

            if split == 'val':
                self.image_files = [all_files[i] for i in sorted(val_indices)]
            else:  # train
                self.image_files = [all_files[i] for i in sorted(set(indices) - val_indices)]

        print(f"[Dataset] {split}: {len(self.image_files)} images from {root_dir}")

        # LR dimensions
        self.lr_height = self.HR_HEIGHT // self.SCALE_FACTOR  # 120
        self.lr_width = self.HR_WIDTH // self.SCALE_FACTOR    # 180

        # Transform: convert to tensor
        self.to_tensor = transforms.ToTensor()  # [0, 1]

    def __len__(self):
        return len(self.image_files)

    def _apply_augmentation(self, hr_image):
        """Apply identical augmentations to the HR image (before creating LR)."""
        # Random horizontal flip
        if random.random() > 0.5:
            hr_image = TF.hflip(hr_image)

        # Random vertical flip
        if random.random() > 0.5:
            hr_image = TF.vflip(hr_image)

        # Random 90° rotation (0, 90, 180, 270)
        angle = random.choice([0, 90, 180, 270])
        if angle != 0:
            hr_image = TF.rotate(hr_image, angle, expand=False)
            # After rotation, resize back to HR dimensions to maintain consistency
            hr_image = hr_image.resize(
                (self.HR_WIDTH, self.HR_HEIGHT),
                Image.BICUBIC
            )

        return hr_image

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.image_files[idx])

        # Load as grayscale
        image = Image.open(img_path).convert('L')

        # Resize to HR size (480 x 720)
        hr_image = image.resize(
            (self.HR_WIDTH, self.HR_HEIGHT),
            Image.BICUBIC
        )

        # Apply augmentation to HR (before downscaling)
        if self.augment:
            hr_image = self._apply_augmentation(hr_image)

        # Create LR by bicubic downscale (120 x 180)
        lr_image = hr_image.resize(
            (self.lr_width, self.lr_height),
            Image.BICUBIC
        )

        # Convert to tensors [0, 1] then normalize to [-1, 1]
        hr_tensor = self.to_tensor(hr_image) * 2.0 - 1.0  # (1, 480, 720)
        lr_tensor = self.to_tensor(lr_image) * 2.0 - 1.0  # (1, 120, 180)

        return lr_tensor, hr_tensor


if __name__ == '__main__':
    # Quick test
    print("=== Train Split ===")
    train_ds = LunarSRDataset(r'Dataset', split='train')
    lr, hr = train_ds[0]
    print(f"LR shape: {lr.shape}, range: [{lr.min():.2f}, {lr.max():.2f}]")
    print(f"HR shape: {hr.shape}, range: [{hr.min():.2f}, {hr.max():.2f}]")

    print("\n=== Val Split ===")
    val_ds = LunarSRDataset(r'Dataset', split='val')
    lr, hr = val_ds[0]
    print(f"LR shape: {lr.shape}, range: [{lr.min():.2f}, {lr.max():.2f}]")
    print(f"HR shape: {hr.shape}, range: [{hr.min():.2f}, {hr.max():.2f}]")

    print(f"\nTrain: {len(train_ds)}, Val: {len(val_ds)}, Total: {len(train_ds) + len(val_ds)}")
