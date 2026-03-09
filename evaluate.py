"""
evaluate.py — Run inference on 5 test images back to back.
Shows: LR Input → Bicubic → GAN Output → Ground Truth
Close each window to advance to the next image.

Controls (matplotlib toolbar):
  🔍 Zoom — draw a box to zoom into any panel
  🖐 Pan  — drag around when zoomed in
  🏠 Home — reset to original view

Usage:
    python evaluate.py
"""

import os
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from dataset import LunarSRDataset
from models import Generator
from utils import tensor_to_numpy, compute_psnr, compute_ssim


# ─── Config ───
CHECKPOINT_PATH = os.path.join('checkpoints', 'generator.pth')
DATASET_DIR     = 'Dataset'
NUM_IMAGES      = 5       # How many images to show back to back
SAVE_OUTPUT     = True    # Also save each result as PNG in results/



def run_evaluation():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Eval] Using device: {device}")

    # ─── Load Generator ───
    generator = Generator().to(device)

    if not os.path.exists(CHECKPOINT_PATH):
        print(f"[Eval] ERROR: No checkpoint found at '{CHECKPOINT_PATH}'.")
        print("[Eval] Please run 'python train.py' first.")
        return

    generator.load_state_dict(
        torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    )
    generator.eval()
    print(f"[Eval] Loaded generator from '{CHECKPOINT_PATH}'")

    # ─── Load Validation Dataset ───
    val_dataset = LunarSRDataset(DATASET_DIR, split='val', augment=False)
    print(f"[Eval] Val dataset: {len(val_dataset)} images")
    print(f"[Eval] Showing {NUM_IMAGES} images — close each window to see the next.\n")

    os.makedirs('results', exist_ok=True)

    # Pick NUM_IMAGES evenly spaced from val set
    step = max(1, len(val_dataset) // NUM_IMAGES)
    indices = [i * step for i in range(NUM_IMAGES)]

    for img_num, idx in enumerate(indices, 1):

        # ─── Run Inference ───
        with torch.no_grad():
            lr, hr = val_dataset[idx]
            lr_batch = lr.unsqueeze(0).to(device)
            hr_batch = hr.unsqueeze(0).to(device)

            sr_batch     = generator(lr_batch)
            bicubic_batch = F.interpolate(
                lr_batch, size=hr_batch.shape[-2:],
                mode='bicubic', align_corners=False
            )

        psnr = compute_psnr(sr_batch, hr_batch)
        ssim = compute_ssim(sr_batch, hr_batch)
        print(f"  [{img_num}/{NUM_IMAGES}] Image {idx:4d} → PSNR: {psnr:.2f} dB | SSIM: {ssim:.4f}")

        # Convert to numpy
        img_lr      = tensor_to_numpy(lr_batch.squeeze(0).cpu())
        img_bicubic = tensor_to_numpy(bicubic_batch.squeeze(0).cpu())
        img_sr      = tensor_to_numpy(sr_batch.squeeze(0).cpu())
        img_hr      = tensor_to_numpy(hr_batch.squeeze(0).cpu())

        # ─── Plot ───
        fig, axes = plt.subplots(1, 4, figsize=(22, 6))
        fig.patch.set_facecolor('#1a1a2e')
        fig.canvas.manager.set_window_title(
            f'Lunar SR — Image {img_num} of {NUM_IMAGES}  (close to see next)'
        )

        panels = [
            (img_lr,      'LR Input\n(120×180)',         '#aaaaaa', 'nearest'),
            (img_bicubic, 'Bicubic Upsample\n(480×720)', '#f0a500', None),
            (img_sr,      f'GAN Output\n(480×720)\nPSNR: {psnr:.2f} dB | SSIM: {ssim:.4f}', '#00d4ff', None),
            (img_hr,      'Ground Truth\n(480×720)',      '#7cfc00', None),
        ]

        for ax, (img, title, color, interp) in zip(axes, panels):
            kwargs = dict(cmap='gray', vmin=0, vmax=255)
            if interp:
                kwargs['interpolation'] = interp
            ax.imshow(img, **kwargs)
            ax.set_title(title, fontsize=11, fontweight='bold', color=color, pad=8)
            ax.axis('off')
            ax.set_facecolor('#1a1a2e')
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(2)
                spine.set_visible(True)

        fig.suptitle(
            f'Image {img_num} / {NUM_IMAGES}  —  Lunar Super-Resolution DCGAN\n'
            '💡 Toolbar: 🔍 Zoom  |  🖐 Pan  |  🏠 Reset  |  ✖ Close to see next',
            fontsize=12, fontweight='bold', color='white', y=1.02
        )

        plt.tight_layout(pad=1.5)

        if SAVE_OUTPUT:
            save_path = os.path.join('results', f'eval_{img_num:02d}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight',
                        facecolor=fig.get_facecolor())
            print(f"           Saved → '{save_path}'")

        plt.show()   # ← blocks here until user closes the window

    print("\n[Eval] All done!")



if __name__ == '__main__':
    run_evaluation()
