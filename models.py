"""
models.py — Generator and Discriminator for Conditional DCGAN Super-Resolution
"""

import torch
import torch.nn as nn


# ─────────────────────────────────────────────
#  Generator: Encoder-Decoder with Skip Connections
# ─────────────────────────────────────────────

class Generator(nn.Module):
    """
    Conditional DCGAN-style encoder-decoder generator for 4x super-resolution.
    
    Input:  (B, 1, 120, 180)  — LR image
    Output: (B, 1, 480, 720)  — SR image
    
    Architecture:
        Encoder: 4 downsampling blocks (Conv2d + BN + LeakyReLU)
        Decoder: 4 upsampling blocks (ConvTranspose2d + BN + ReLU) with skip connections
        Final:   Tanh activation
    """
    
    def __init__(self):
        super(Generator, self).__init__()
        
        # ── Encoder ──
        # Input: (1, 120, 180)
        self.enc1 = self._encoder_block(1, 32, batch_norm=False)   # (32, 60, 90)
        self.enc2 = self._encoder_block(32, 64)                     # (64, 30, 45)
        self.enc3 = self._encoder_block(64, 128)                    # (128, 15, 22) — note: 45//2 = 22
        self.enc4 = self._encoder_block(128, 256)                   # (256, 7, 11)  — note: 15//2 = 7, 22//2 = 11
        
        # ── Bottleneck ──
        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        
        # ── Decoder (with skip connections) ──
        # Each decoder block receives concatenated skip + decoded features
        self.dec4 = self._decoder_block(256, 128, kernel_size=4, stride=2, padding=1,
                                        output_padding=(1, 0))       # → (128, 15, 22)
        self.dec3 = self._decoder_block(128 + 128, 64, kernel_size=4, stride=2, padding=1,
                                        output_padding=(0, 1))       # → (64, 30, 45)
        self.dec2 = self._decoder_block(64 + 64, 32, kernel_size=4, stride=2, padding=1,
                                        output_padding=0)            # → (32, 60, 90)
        self.dec1 = self._decoder_block(32 + 32, 32, kernel_size=4, stride=2, padding=1,
                                        output_padding=0)            # → (32, 120, 180)
        
        # ── Upsample 4x: (32, 120, 180) → (1, 480, 720) ──
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(32 + 1, 64, kernel_size=4, stride=2, padding=1),  # → (64, 240, 360)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),      # → (32, 480, 720)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=3, stride=1, padding=1),                # → (1, 480, 720)
            nn.Tanh(),
        )
    
    def _encoder_block(self, in_ch, out_ch, batch_norm=True):
        layers = [nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)]
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        return nn.Sequential(*layers)
    
    def _decoder_block(self, in_ch, out_ch, kernel_size=4, stride=2, padding=1, output_padding=0):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=kernel_size,
                               stride=stride, padding=padding, output_padding=output_padding),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    
    def _match_size(self, x, target):
        """Crop or pad x to match target's spatial dimensions."""
        _, _, th, tw = target.shape
        _, _, xh, xw = x.shape
        # Crop if x is larger
        if xh > th:
            dh = (xh - th) // 2
            x = x[:, :, dh:dh+th, :]
        if xw > tw:
            dw = (xw - tw) // 2
            x = x[:, :, :, dw:dw+tw]
        # Pad if x is smaller
        _, _, xh, xw = x.shape
        pad_h = th - xh
        pad_w = tw - xw
        if pad_h > 0 or pad_w > 0:
            x = nn.functional.pad(x, [0, pad_w, 0, pad_h])
        return x
    
    def forward(self, lr):
        """
        Args:
            lr: (B, 1, 120, 180) low-resolution input
        Returns:
            sr: (B, 1, 480, 720) super-resolved output
        """
        # Encode
        e1 = self.enc1(lr)       # (B, 32, 60, 90)
        e2 = self.enc2(e1)       # (B, 64, 30, 45)
        e3 = self.enc3(e2)       # (B, 128, 15, 22)
        e4 = self.enc4(e3)       # (B, 256, 7, 11)
        
        # Bottleneck
        b = self.bottleneck(e4)  # (B, 256, 7, 11)
        
        # Decode with skip connections
        d4 = self.dec4(b)                                   # (B, 128, ?, ?)
        d4 = self._match_size(d4, e3)
        d4 = torch.cat([d4, e3], dim=1)                     # (B, 256, 15, 22)
        
        d3 = self.dec3(d4)                                   # (B, 64, ?, ?)
        d3 = self._match_size(d3, e2)
        d3 = torch.cat([d3, e2], dim=1)                     # (B, 128, 30, 45)
        
        d2 = self.dec2(d3)                                   # (B, 32, ?, ?)
        d2 = self._match_size(d2, e1)
        d2 = torch.cat([d2, e1], dim=1)                     # (B, 64, 60, 90)
        
        d1 = self.dec1(d2)                                   # (B, 32, ?, ?)
        d1 = self._match_size(d1, lr)
        d1 = torch.cat([d1, lr], dim=1)                     # (B, 33, 120, 180)
        
        # Final 4x upsample
        sr = self.upsample(d1)                               # (B, 1, 480, 720)
        
        return sr


# ─────────────────────────────────────────────
#  Discriminator: PatchGAN
# ─────────────────────────────────────────────

class PatchDiscriminator(nn.Module):
    """
    PatchGAN discriminator for super-resolution.

    Instead of outputting a single real/fake logit, outputs a spatial grid
    where each value corresponds to a local patch of the input image.
    This encourages the generator to produce sharper local textures.

    Input:  (B, 1, 480, 720) — HR or SR image
    Output: (B, 1, H', W')   — grid of patch-level logits
    """

    def __init__(self):
        super(PatchDiscriminator, self).__init__()

        self.model = nn.Sequential(
            # Block 1: (1, 480, 720) → (64, 240, 360)
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            # Block 2: (64, 240, 360) → (128, 120, 180)
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # Block 3: (128, 120, 180) → (256, 60, 90)
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            # Block 4: (256, 60, 90) → (512, 59, 89)  stride=1
            nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            # Output: (512, 59, 89) → (1, 58, 88)  patch logits
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x):
        """
        Args:
            x: (B, 1, 480, 720) image
        Returns:
            patch_logits: (B, 1, H', W') grid of real/fake logits
        """
        return self.model(x)


# Keep old name as alias for backward compatibility
Discriminator = PatchDiscriminator


# ─────────────────────────────────────────────
#  Weight Initialization
# ─────────────────────────────────────────────

def weights_init(m):
    """DCGAN-style weight initialization."""
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1 or classname.find('InstanceNorm') != -1:
        if hasattr(m, 'weight') and m.weight is not None:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
        if hasattr(m, 'bias') and m.bias is not None:
            nn.init.constant_(m.bias.data, 0)


if __name__ == '__main__':
    # Quick shape test
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    G = Generator().to(device)
    D = PatchDiscriminator().to(device)

    lr_test = torch.randn(1, 1, 120, 180).to(device)
    hr_test = torch.randn(1, 1, 480, 720).to(device)

    sr = G(lr_test)
    print(f"Generator: input {lr_test.shape} → output {sr.shape}")

    patch_out = D(hr_test)
    print(f"PatchDiscriminator: input {hr_test.shape} → output {patch_out.shape}")

    # Parameter count
    g_params = sum(p.numel() for p in G.parameters())
    d_params = sum(p.numel() for p in D.parameters())
    print(f"Generator params:     {g_params:,}")
    print(f"Discriminator params: {d_params:,}")
