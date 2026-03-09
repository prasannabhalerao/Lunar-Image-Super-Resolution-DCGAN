"""
utils.py — Utility functions for Lunar Super-Resolution DCGAN
Includes PSNR/SSIM computation, visualization, and post-processing.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import math


def denormalize(tensor):
    """Convert tensor from [-1, 1] to [0, 1] range."""
    return (tensor + 1.0) / 2.0


def tensor_to_numpy(tensor):
    """Convert a (1, H, W) or (H, W) tensor to a (H, W) numpy array in [0, 255]."""
    tensor = denormalize(tensor)
    if tensor.dim() == 3:
        tensor = tensor.squeeze(0)
    img = tensor.detach().cpu().clamp(0, 1).numpy()
    return (img * 255).astype(np.uint8)


def compute_psnr(sr, hr):
    """
    Compute Peak Signal-to-Noise Ratio between SR and HR tensors.

    Args:
        sr: Super-resolved tensor in [-1, 1] (B, 1, H, W) or (1, H, W)
        hr: Ground truth tensor in [-1, 1] (B, 1, H, W) or (1, H, W)
    Returns:
        PSNR value in dB (float)
    """
    # Denormalize to [0, 1]
    sr = denormalize(sr).clamp(0, 1)
    hr = denormalize(hr).clamp(0, 1)

    mse = torch.mean((sr - hr) ** 2).item()
    if mse < 1e-10:
        return 100.0  # Images are identical
    return 10.0 * math.log10(1.0 / mse)


def compute_ssim(sr, hr, window_size=11, C1=0.01**2, C2=0.03**2):
    """
    Compute Structural Similarity Index between SR and HR tensors.

    Simple implementation using mean, variance, and covariance over the full image.

    Args:
        sr: Super-resolved tensor in [-1, 1] (B, 1, H, W) or (1, H, W)
        hr: Ground truth tensor in [-1, 1] (B, 1, H, W) or (1, H, W)
    Returns:
        SSIM value (float, 0-1 range, higher is better)
    """
    # Denormalize to [0, 1]
    sr = denormalize(sr).clamp(0, 1)
    hr = denormalize(hr).clamp(0, 1)

    mu_sr = sr.mean()
    mu_hr = hr.mean()
    sigma_sr = sr.var()
    sigma_hr = hr.var()
    sigma_sr_hr = ((sr - mu_sr) * (hr - mu_hr)).mean()

    numerator = (2 * mu_sr * mu_hr + C1) * (2 * sigma_sr_hr + C2)
    denominator = (mu_sr**2 + mu_hr**2 + C1) * (sigma_sr + sigma_hr + C2)

    return (numerator / denominator).item()


def save_comparison(lr, bicubic, sr, hr, path, epoch=None, psnr_val=None, ssim_val=None):
    """
    Save a 4-panel comparison image with optional metrics overlay.

    Args:
        lr: Low-resolution tensor (1, H_lr, W_lr)
        bicubic: Bicubic upsampled tensor (1, H, W)
        sr: Super-resolved tensor (1, H, W)
        hr: Ground truth high-res tensor (1, H, W)
        path: File path to save the image
        epoch: Optional epoch number for the title
        psnr_val: Optional PSNR value to display
        ssim_val: Optional SSIM value to display
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    titles = ['LR Input', 'Bicubic Upsample', 'GAN Output', 'Ground Truth (HR)']
    images = [lr, bicubic, sr, hr]

    for ax, img, title in zip(axes, images, titles):
        img_np = tensor_to_numpy(img)
        ax.imshow(img_np, cmap='gray')
        ax.set_title(title, fontsize=12)
        ax.axis('off')

    # Build title
    title_parts = []
    if epoch is not None:
        title_parts.append(f'Epoch {epoch}')
    if psnr_val is not None:
        title_parts.append(f'PSNR: {psnr_val:.2f} dB')
    if ssim_val is not None:
        title_parts.append(f'SSIM: {ssim_val:.4f}')

    if title_parts:
        fig.suptitle(' | '.join(title_parts), fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def apply_contrast(image_np, factor):
    """
    Adjust contrast of a numpy image.

    Args:
        image_np: numpy array in [0, 255], dtype uint8
        factor: contrast factor (1.0 = no change)
    """
    mean = image_np.mean()
    adjusted = mean + factor * (image_np.astype(np.float32) - mean)
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def apply_gamma(image_np, gamma):
    """
    Apply gamma correction to a numpy image.

    Args:
        image_np: numpy array in [0, 255], dtype uint8
        gamma: gamma value (1.0 = no change, <1 = brighter, >1 = darker)
    """
    normalized = image_np.astype(np.float32) / 255.0
    corrected = np.power(normalized, gamma)
    return (corrected * 255).astype(np.uint8)
