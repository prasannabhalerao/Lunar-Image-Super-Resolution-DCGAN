1. GitHub Repository Description


AI-powered lunar image super-resolution using DCGAN with Streamlit interface for enhancing low-resolution lunar surface images and evaluating results using PSNR and SSIM metrics.

2. README.md


# 🌙 Lunar Image Super-Resolution using DCGAN

This project implements an AI-based system for enhancing low-resolution lunar surface images using **Deep Convolutional Generative Adversarial Networks (DCGAN)**. The model reconstructs higher-resolution lunar images while preserving structural and texture details of the lunar terrain.

The application includes a **Streamlit-based interactive interface** where users can upload lunar images and visualize enhanced outputs along with quality evaluation metrics.

---

## 🚀 Project Overview

Satellite and rover missions often capture lunar images at limited resolution due to hardware and transmission constraints. This can make it difficult to accurately analyze surface features such as craters, rocks, and terrain patterns.

This project addresses this problem using **deep learning-based super-resolution techniques** that reconstruct high-resolution images from low-resolution inputs.

The system compares AI-generated results with traditional interpolation methods and evaluates image quality using standard metrics.

---

## 🧠 Key Features

- 4× Single Image Super-Resolution for lunar images
- DCGAN-based generator model for image reconstruction
- Streamlit web interface for easy interaction
- Real-time visualization of results
- Bicubic upscaling comparison
- Image quality evaluation using PSNR and SSIM
- Adjustable contrast and gamma correction

---

## 🏗️ System Architecture

The system follows the pipeline below:

1. Upload low-resolution lunar image
2. Preprocess and normalize image
3. Generate high-resolution image using DCGAN generator
4. Compare with bicubic interpolation output
5. Evaluate image quality using PSNR and SSIM metrics
6. Display results in the Streamlit interface

---

## 🧩 Project Structure


Lunar-Project
│
├── app.py # Streamlit interface
├── train.py # Model training script
├── evaluate.py # Evaluation and testing
├── models.py # GAN generator & discriminator architecture
├── dataset.py # Dataset loading and preprocessing
├── losses.py # GAN loss functions
├── utils.py # Helper functions
│
├── checkpoints/ # Saved trained models
│ └── generator.pth
│
├── Dataset/ # Training and validation images
│
├── evaluation_results.png
└── README.md


---

## ⚙️ Technologies Used

- Python
- PyTorch
- Streamlit
- NumPy
- OpenCV
- Pillow
- Matplotlib
- scikit-image

---

## 📊 Evaluation Metrics

The system evaluates generated images using:

### PSNR (Peak Signal-to-Noise Ratio)
Measures the reconstruction quality of the enhanced image compared to reference.

### SSIM (Structural Similarity Index)
Measures similarity between structures of images.

Higher values indicate better image quality.

---

## 💻 Installation

Clone the repository:

bash:-
git clone https://github.com/yourusername/lunar-image-super-resolution.git
cd lunar-image-super-resolution

Create virtual environment:

python -m venv lunar_env

Activate environment:

Windows:

lunar_env\Scripts\activate

Install dependencies:

pip install -r requirements.txt
▶️ Running the Application

Start the Streamlit app:

streamlit run app.py

Then open in browser:

http://localhost:8501

Upload a lunar image to see the enhanced result.

📷 Example Output

The application displays three outputs:

Input Low Resolution Image

Bicubic Upscaled Image

GAN Super-Resolved Image

It also displays PSNR and SSIM quality metrics.

🔮 Future Improvements

Possible future extensions:

Implement ESRGAN for higher perceptual quality

Add crater and boulder detection

Integrate terrain analysis for landing suitability

Extend system for Mars or asteroid imagery

👨‍💻 Author

Prasanna Bhalerao

Computer Engineering Student
