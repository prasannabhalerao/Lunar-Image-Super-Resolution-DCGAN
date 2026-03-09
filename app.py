"""
app.py — Streamlit UI for Lunar Super-Resolution using DCGAN
"""

import os
import torch
import numpy as np
import streamlit as st
from PIL import Image
import torch.nn.functional as F

from models import Generator
from utils import denormalize, tensor_to_numpy, apply_contrast, apply_gamma, compute_psnr, compute_ssim


# ─── Constants ───
CHECKPOINT_PATH = os.path.join('checkpoints', 'generator.pth')
LR_HEIGHT = 120
LR_WIDTH = 180
HR_HEIGHT = 480
HR_WIDTH = 720


@st.cache_resource
def load_generator():
    """Load the trained generator model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    generator = Generator().to(device)
    
    if os.path.exists(CHECKPOINT_PATH):
        state_dict = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
        generator.load_state_dict(state_dict)
        generator.eval()
        st.success(f"✅ Generator loaded from `{CHECKPOINT_PATH}` on **{device}**")
    else:
        st.warning(
            f"⚠️ No checkpoint found at `{CHECKPOINT_PATH}`. "
            "Please train the model first using `python train.py`."
        )
        generator.eval()
    
    return generator, device


def preprocess_image(uploaded_image):
    """
    Preprocess uploaded image:
    - Convert to grayscale
    - Resize to LR size (120 x 180)
    - Normalize to [-1, 1]
    - Return tensor (1, 1, H, W)
    """
    image = Image.open(uploaded_image).convert('L')
    image = image.resize((LR_WIDTH, LR_HEIGHT), Image.BICUBIC)
    
    # Convert to tensor and normalize to [-1, 1]
    img_array = np.array(image, dtype=np.float32) / 255.0
    img_tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    img_tensor = img_tensor * 2.0 - 1.0
    
    return img_tensor, image


def main():
    # ─── Page Config ───
    st.set_page_config(
        page_title="Lunar Super-Resolution using DCGAN",
        page_icon="🌙",
        layout="wide",
    )
    
    # ─── Custom CSS ───
    st.markdown("""
    <style>
        .main-title {
            text-align: center;
            color: #E8E8E8;
            font-size: 2.5rem;
            font-weight: bold;
            margin-bottom: 0.2rem;
        }
        .subtitle {
            text-align: center;
            color: #AAAAAA;
            font-size: 1.1rem;
            margin-bottom: 2rem;
        }
        .stImage > img {
            border-radius: 8px;
            border: 1px solid #333;
        }
    </style>
    """, unsafe_allow_html=True)
    
    # ─── Header ───
    st.markdown('<h1 class="main-title">🌙 Lunar Super-Resolution using DCGAN</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">4× Single-Image Super-Resolution for Lunar Surface Images</p>', unsafe_allow_html=True)
    
    # ─── Load Model ───
    generator, device = load_generator()
    
    # ─── Sidebar ───
    st.sidebar.header("⚙️ Settings")
    st.sidebar.markdown("---")
    
    # Image adjustments
    st.sidebar.subheader("🎨 Post-Processing")
    contrast = st.sidebar.slider(
        "Contrast Adjustment",
        min_value=0.5, max_value=2.0, value=1.0, step=0.05,
        help="Adjust contrast of the output image (1.0 = no change)"
    )
    gamma = st.sidebar.slider(
        "Gamma Correction",
        min_value=0.3, max_value=3.0, value=1.0, step=0.05,
        help="Gamma correction (1.0 = no change, <1 = brighter, >1 = darker)"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info(
        "**How to use:**\n"
        "1. Upload a grayscale lunar image\n"
        "2. The model will automatically super-resolve it by 4×\n"
        "3. Adjust contrast & gamma as needed"
    )
    
    # ─── Upload ───
    st.markdown("### 📤 Upload Image")
    uploaded_file = st.file_uploader(
        "Upload a grayscale lunar surface image",
        type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
        help="The image will be automatically converted to grayscale and resized."
    )
    
    if uploaded_file is not None:
        # Preprocess
        lr_tensor, lr_pil = preprocess_image(uploaded_file)
        lr_tensor = lr_tensor.to(device)
        
        # Inference
        with torch.no_grad():
            sr_tensor = generator(lr_tensor)
        
        # Bicubic upsample for comparison
        bicubic_tensor = F.interpolate(
            lr_tensor, size=(HR_HEIGHT, HR_WIDTH),
            mode='bicubic', align_corners=False
        )
        
        # Convert to numpy images
        lr_display = tensor_to_numpy(lr_tensor.squeeze(0).cpu())
        bicubic_display = tensor_to_numpy(bicubic_tensor.squeeze(0).cpu())
        sr_display = tensor_to_numpy(sr_tensor.squeeze(0).cpu())
        
        # Apply post-processing to GAN output
        sr_processed = apply_contrast(sr_display.copy(), contrast)
        sr_processed = apply_gamma(sr_processed, gamma)
        
        # Also apply to bicubic for fair comparison
        bicubic_processed = apply_contrast(bicubic_display.copy(), contrast)
        bicubic_processed = apply_gamma(bicubic_processed, gamma)
        
        # ─── Display Results ───
        st.markdown("---")
        st.markdown("### 🖼️ Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Input (LR)**")
            st.image(lr_display, caption=f"Low-Res ({LR_WIDTH}×{LR_HEIGHT})", use_container_width=True)
        
        with col2:
            st.markdown("**Bicubic Upsample**")
            st.image(bicubic_processed, caption=f"Bicubic ({HR_WIDTH}×{HR_HEIGHT})", use_container_width=True)
        
        with col3:
            st.markdown("**GAN Output (4× SR)**")
            st.image(sr_processed, caption=f"Super-Resolved ({HR_WIDTH}×{HR_HEIGHT})", use_container_width=True)
        
        # ─── Metrics ───
        st.markdown("---")
        st.markdown("### 📊 Quality Metrics")
        
        # Compute PSNR/SSIM: GAN vs Bicubic (using bicubic as reference baseline)
        gan_psnr = compute_psnr(sr_tensor.cpu(), bicubic_tensor.cpu())
        gan_ssim = compute_ssim(sr_tensor.cpu(), bicubic_tensor.cpu())
        
        mcol1, mcol2 = st.columns(2)
        with mcol1:
            st.metric("PSNR (GAN vs Bicubic)", f"{gan_psnr:.2f} dB")
        with mcol2:
            st.metric("SSIM (GAN vs Bicubic)", f"{gan_ssim:.4f}")
        
        st.caption("Higher PSNR and SSIM indicate the GAN output is closer to the bicubic baseline. "
                   "Values represent the similarity between GAN and Bicubic upsampled versions.")
        
        # ─── Download Button ───
        st.markdown("---")
        sr_pil = Image.fromarray(sr_processed, mode='L')
        
        from io import BytesIO
        buf = BytesIO()
        sr_pil.save(buf, format='PNG')
        buf.seek(0)
        
        st.download_button(
            label="📥 Download Super-Resolved Image",
            data=buf,
            file_name="lunar_sr_output.png",
            mime="image/png",
        )
    
    else:
        # Placeholder
        st.info("👆 Upload a lunar surface image to get started!")
        
        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.markdown("""
        This application uses a **Conditional DCGAN** (Deep Convolutional Generative Adversarial Network)
        trained on artificial lunar surface images to perform **4× single-image super-resolution**.
        
        - **Generator**: Encoder-decoder architecture with skip connections
        - **Discriminator**: DCGAN-style convolutional classifier
        - **Training**: Adversarial loss + L1 pixel loss
        - **Input**: 120×180 grayscale image → **Output**: 480×720 super-resolved image
        """)


if __name__ == '__main__':
    main()
