"""
train.py — Improved Lunar Super-Resolution DCGAN Training
Features: VGG perceptual loss, PatchGAN, PSNR/SSIM validation, LR scheduling, resume support.
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

from dataset import LunarSRDataset
from models import Generator, PatchDiscriminator, weights_init
from losses import VGGPerceptualLoss
from utils import save_comparison, compute_psnr, compute_ssim


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
DATASET_DIR = 'Dataset'
CHECKPOINT_DIR = 'checkpoints'
RESULTS_DIR = 'results'

EPOCHS = 50
BATCH_SIZE = 4
LR = 2e-4
BETAS = (0.5, 0.999)
LAMBDA_L1 = 100
LAMBDA_PERCEPTUAL = 10
SAVE_EVERY = 5
PRINT_EVERY = 50

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def bicubic_upsample(lr_tensor, size):
    return nn.functional.interpolate(
        lr_tensor, size=size, mode='bicubic', align_corners=False
    )


def validate(generator, val_loader, device):
    """Run validation and compute average PSNR and SSIM."""
    generator.eval()
    total_psnr = 0.0
    total_ssim = 0.0
    count = 0

    with torch.no_grad():
        for lr_imgs, hr_imgs in val_loader:
            lr_imgs = lr_imgs.to(device)
            hr_imgs = hr_imgs.to(device)

            sr_imgs = generator(lr_imgs)

            # Compute metrics per image in batch
            for i in range(sr_imgs.size(0)):
                total_psnr += compute_psnr(sr_imgs[i:i+1], hr_imgs[i:i+1])
                total_ssim += compute_ssim(sr_imgs[i:i+1], hr_imgs[i:i+1])
                count += 1

    avg_psnr = total_psnr / max(count, 1)
    avg_ssim = total_ssim / max(count, 1)
    return avg_psnr, avg_ssim


def train():

    # ─────────────────────────────────────────────
    # Device Setup
    # ─────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Using device: {device}")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"[Train] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[Train] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ─────────────────────────────────────────────
    # Datasets (Train/Val Split)
    # ─────────────────────────────────────────────
    train_dataset = LunarSRDataset(DATASET_DIR, split='train', augment=True)
    val_dataset = LunarSRDataset(DATASET_DIR, split='val', augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False
    )

    print(f"[Train] Train: {len(train_dataset)} images, {len(train_loader)} batches")
    print(f"[Train] Val:   {len(val_dataset)} images, {len(val_loader)} batches")

    # ─────────────────────────────────────────────
    # Models
    # ─────────────────────────────────────────────
    generator = Generator().to(device)
    discriminator = PatchDiscriminator().to(device)

    generator.apply(weights_init)
    discriminator.apply(weights_init)

    g_params = sum(p.numel() for p in generator.parameters())
    d_params = sum(p.numel() for p in discriminator.parameters())
    print(f"[Train] Generator params:     {g_params:,}")
    print(f"[Train] Discriminator params: {d_params:,}")

    # ─────────────────────────────────────────────
    # Optimizers + Schedulers
    # ─────────────────────────────────────────────
    optimizer_G = optim.Adam(generator.parameters(), lr=LR, betas=BETAS)
    optimizer_D = optim.Adam(discriminator.parameters(), lr=LR, betas=BETAS)

    scheduler_G = optim.lr_scheduler.CosineAnnealingLR(optimizer_G, T_max=EPOCHS, eta_min=1e-6)
    scheduler_D = optim.lr_scheduler.CosineAnnealingLR(optimizer_D, T_max=EPOCHS, eta_min=1e-6)

    # ─────────────────────────────────────────────
    # Loss Functions
    # ─────────────────────────────────────────────
    criterion_adv = nn.MSELoss()  # LSGAN loss for PatchGAN (more stable than BCE)
    criterion_l1 = nn.L1Loss()
    criterion_perceptual = VGGPerceptualLoss(device=device)

    # ─────────────────────────────────────────────
    # Mixed Precision
    # ─────────────────────────────────────────────
    scaler_G = torch.amp.GradScaler('cuda')
    scaler_D = torch.amp.GradScaler('cuda')

    start_epoch = 1
    best_psnr = 0.0

    checkpoint_path = os.path.join(CHECKPOINT_DIR, "training_checkpoint.pth")

    # ─────────────────────────────────────────────
    # Resume Logic
    # ─────────────────────────────────────────────
    if os.path.exists(checkpoint_path):
        print("[Train] Loading existing checkpoint...")
        checkpoint = torch.load(checkpoint_path, map_location=device)

        # Load generator (always compatible)
        generator.load_state_dict(checkpoint["generator"])

        # Load discriminator — may fail if architecture changed (e.g. old→PatchGAN)
        try:
            discriminator.load_state_dict(checkpoint["discriminator"])
        except RuntimeError as e:
            print("[Train] WARNING: Discriminator checkpoint is incompatible (architecture changed).")
            print("[Train]          Starting discriminator from scratch. Generator weights preserved.")
            discriminator.apply(weights_init)

        # Restore optimizers and scalers
        try:
            optimizer_G.load_state_dict(checkpoint["optimizer_G"])
            optimizer_D.load_state_dict(checkpoint["optimizer_D"])
            scaler_G.load_state_dict(checkpoint["scaler_G"])
            scaler_D.load_state_dict(checkpoint["scaler_D"])
        except Exception:
            print("[Train] WARNING: Could not restore optimizer/scaler state. Starting fresh.")

        if "scheduler_G" in checkpoint:
            try:
                scheduler_G.load_state_dict(checkpoint["scheduler_G"])
                scheduler_D.load_state_dict(checkpoint["scheduler_D"])
            except Exception:
                pass

        start_epoch = checkpoint["epoch"] + 1
        best_psnr = checkpoint.get("best_psnr", 0.0)

        print(f"[Train] Resuming from epoch {start_epoch}, best PSNR: {best_psnr:.2f} dB")

    print("\n" + "=" * 60)
    print(f"  Starting training — {EPOCHS} epochs")
    print(f"  Losses: Adversarial (LSGAN) + L1 (λ={LAMBDA_L1}) + Perceptual (λ={LAMBDA_PERCEPTUAL})")
    print("=" * 60 + "\n")

    # ─────────────────────────────────────────────
    # Training Loop
    # ─────────────────────────────────────────────
    for epoch in range(start_epoch, EPOCHS + 1):

        generator.train()
        discriminator.train()

        epoch_d_loss = 0.0
        epoch_g_loss = 0.0
        epoch_l1_loss = 0.0

        start_time = time.time()

        for batch_idx, (lr_imgs, hr_imgs) in enumerate(train_loader, 1):

            lr_imgs = lr_imgs.to(device)
            hr_imgs = hr_imgs.to(device)

            # ─── Train Discriminator ───
            optimizer_D.zero_grad(set_to_none=True)

            with autocast():
                # Real
                real_preds = discriminator(hr_imgs)
                real_labels = torch.ones_like(real_preds, device=device)
                d_loss_real = criterion_adv(real_preds, real_labels)

                # Fake
                sr_imgs = generator(lr_imgs)
                fake_preds = discriminator(sr_imgs.detach())
                fake_labels = torch.zeros_like(fake_preds, device=device)
                d_loss_fake = criterion_adv(fake_preds, fake_labels)

                d_loss = (d_loss_real + d_loss_fake) * 0.5

            scaler_D.scale(d_loss).backward()
            scaler_D.step(optimizer_D)
            scaler_D.update()

            # ─── Train Generator ───
            optimizer_G.zero_grad(set_to_none=True)

            with autocast():
                sr_imgs = generator(lr_imgs)
                fake_preds = discriminator(sr_imgs)
                real_labels_g = torch.ones_like(fake_preds, device=device)

                g_adv = criterion_adv(fake_preds, real_labels_g)
                g_l1 = criterion_l1(sr_imgs, hr_imgs)

            # Perceptual loss outside autocast (VGG runs in fp32)
            g_perceptual = criterion_perceptual(sr_imgs.float(), hr_imgs.float())

            with autocast():
                g_loss = g_adv + LAMBDA_L1 * g_l1 + LAMBDA_PERCEPTUAL * g_perceptual

            scaler_G.scale(g_loss).backward()
            scaler_G.step(optimizer_G)
            scaler_G.update()

            epoch_d_loss += d_loss.item()
            epoch_g_loss += g_loss.item()
            epoch_l1_loss += g_l1.item()

            if batch_idx % PRINT_EVERY == 0:
                print(
                    f"  Epoch [{epoch}/{EPOCHS}] "
                    f"Batch [{batch_idx}/{len(train_loader)}] "
                    f"D: {d_loss.item():.4f}  "
                    f"G: {g_loss.item():.4f}  "
                    f"L1: {g_l1.item():.4f}  "
                    f"Perc: {g_perceptual.item():.4f}"
                )

        # ─── Epoch Summary ───
        num_batches = len(train_loader)
        avg_d = epoch_d_loss / num_batches
        avg_g = epoch_g_loss / num_batches
        avg_l1 = epoch_l1_loss / num_batches
        elapsed = time.time() - start_time

        print(f"\nEpoch {epoch}/{EPOCHS} — {elapsed:.0f}s")
        print(f"  Train  | D: {avg_d:.4f}  G: {avg_g:.4f}  L1: {avg_l1:.4f}")

        # ─── Validation ───
        val_psnr, val_ssim = validate(generator, val_loader, device)
        print(f"  Val    | PSNR: {val_psnr:.2f} dB  SSIM: {val_ssim:.4f}")

        # ─── Step LR Schedulers ───
        scheduler_G.step()
        scheduler_D.step()
        current_lr = optimizer_G.param_groups[0]['lr']
        print(f"  LR: {current_lr:.6f}")

        # ─── Save Best Generator (by PSNR) ───
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(generator.state_dict(), os.path.join(CHECKPOINT_DIR, "generator.pth"))
            print(f"  ✓ New best generator (PSNR: {val_psnr:.2f} dB)")

        # ─── Save Full Training Checkpoint ───
        torch.save({
            "epoch": epoch,
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "optimizer_G": optimizer_G.state_dict(),
            "optimizer_D": optimizer_D.state_dict(),
            "scaler_G": scaler_G.state_dict(),
            "scaler_D": scaler_D.state_dict(),
            "scheduler_G": scheduler_G.state_dict(),
            "scheduler_D": scheduler_D.state_dict(),
            "best_psnr": best_psnr
        }, checkpoint_path)
        print("  ✓ Saved training checkpoint")

        # ─── Save Comparison Image ───
        if epoch % SAVE_EVERY == 0 or epoch == 1:
            generator.eval()
            with torch.no_grad():
                sample_lr, sample_hr = val_dataset[0]
                sample_lr = sample_lr.unsqueeze(0).to(device)
                sample_hr = sample_hr.unsqueeze(0).to(device)

                hr_size = sample_hr.shape[-2:]
                sample_sr = generator(sample_lr)
                sample_bicubic = bicubic_upsample(sample_lr, hr_size)

                # Compute metrics for this sample
                sample_psnr = compute_psnr(sample_sr, sample_hr)
                sample_ssim = compute_ssim(sample_sr, sample_hr)

                save_comparison(
                    lr=sample_lr.squeeze(0).cpu(),
                    bicubic=sample_bicubic.squeeze(0).cpu(),
                    sr=sample_sr.squeeze(0).cpu(),
                    hr=sample_hr.squeeze(0).cpu(),
                    path=os.path.join(RESULTS_DIR, f"epoch_{epoch:03d}.png"),
                    epoch=epoch,
                    psnr_val=sample_psnr,
                    ssim_val=sample_ssim,
                )
                print(f"  ✓ Saved comparison → results/epoch_{epoch:03d}.png")

            generator.train()

        print()

    # ─── Final Summary ───
    print("=" * 60)
    print(f"  Training Complete!")
    print(f"  Best Validation PSNR: {best_psnr:.2f} dB")
    print(f"  Best generator saved to: {CHECKPOINT_DIR}/generator.pth")
    print("=" * 60)


if __name__ == "__main__":
    train()