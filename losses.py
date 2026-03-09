"""
losses.py — Loss functions for Lunar Super-Resolution DCGAN
Includes VGG-based perceptual loss for improved visual quality.
"""

import os
import torch
import torch.nn as nn
import torchvision.models as models

# ── Cache VGG weights in project directory instead of C:\Users\..\.cache ──
_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ['TORCH_HOME'] = os.path.join(_PROJECT_DIR, 'model_cache')


class VGGPerceptualLoss(nn.Module):
    """
    VGG-19 based perceptual loss for super-resolution.

    Computes L1 distance between VGG feature maps of the SR and HR images.
    Uses features from layers before the 2nd, 3rd, and 4th max-pooling layers
    (conv2_2, conv3_4, conv4_4) for multi-scale perceptual comparison.

    Since our images are grayscale (1 channel), we repeat them to 3 channels
    before passing through VGG.
    """

    def __init__(self, device='cpu'):
        super(VGGPerceptualLoss, self).__init__()

        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features

        # Extract features at specific layers:
        # conv2_2 (layer 8)  — low-level edges/textures
        # conv3_4 (layer 17) — mid-level patterns
        # conv4_4 (layer 26) — high-level structure
        self.slice1 = nn.Sequential(*list(vgg.children())[:9]).to(device).eval()
        self.slice2 = nn.Sequential(*list(vgg.children())[9:18]).to(device).eval()
        self.slice3 = nn.Sequential(*list(vgg.children())[18:27]).to(device).eval()

        # Freeze VGG weights
        for param in self.parameters():
            param.requires_grad = False

        # VGG normalization (ImageNet stats)
        self.register_buffer(
            'mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        )
        self.register_buffer(
            'std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
        )

        self.criterion = nn.L1Loss()

    def _normalize(self, x):
        """Convert from [-1, 1] to ImageNet-normalized RGB."""
        # [-1, 1] → [0, 1]
        x = (x + 1.0) / 2.0
        # Grayscale (1ch) → RGB (3ch)
        x = x.repeat(1, 3, 1, 1)
        # ImageNet normalization
        x = (x - self.mean) / self.std
        return x

    def forward(self, sr, hr):
        """
        Args:
            sr: Super-resolved image (B, 1, H, W) in [-1, 1]
            hr: Ground truth HR image (B, 1, H, W) in [-1, 1]
        Returns:
            Perceptual loss (scalar)
        """
        sr_rgb = self._normalize(sr)
        hr_rgb = self._normalize(hr)

        # Extract features at 3 levels
        sr_feat1 = self.slice1(sr_rgb)
        hr_feat1 = self.slice1(hr_rgb)
        loss = self.criterion(sr_feat1, hr_feat1)

        sr_feat2 = self.slice2(sr_feat1)
        hr_feat2 = self.slice2(hr_feat1)
        loss += self.criterion(sr_feat2, hr_feat2)

        sr_feat3 = self.slice3(sr_feat2)
        hr_feat3 = self.slice3(hr_feat2)
        loss += self.criterion(sr_feat3, hr_feat3)

        return loss


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Testing VGGPerceptualLoss on {device}...")

    loss_fn = VGGPerceptualLoss(device=device)

    sr = torch.randn(1, 1, 480, 720).to(device)
    hr = torch.randn(1, 1, 480, 720).to(device)

    loss = loss_fn(sr, hr)
    print(f"Perceptual loss: {loss.item():.4f}")
    print("✓ VGGPerceptualLoss works!")
