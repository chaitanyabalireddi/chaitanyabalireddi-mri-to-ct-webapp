# 🏥 Medical Image Translation: MRI to CT

Synthetic CT (sCT) generation from MRI has been a focused study field in the last few years due to cost effectiveness as well as for the objective of minimizing side‐effects of using more than one imaging modality for treatment simulation. This project implements a deep learning model for translating medical images from MRI to CT format using MONAI and PyTorch.

## Visual Results

Here are some examples of the model's translation results, where first column is input MRI image, 2nd column is exoected CT Scan Image, the 3rd image is the model generated CT Scan image:

### Example 1: MRI to CT Translation

![MRI to CT Translation Example 1](Img_Dir/mri_to_ct.png)


## Project Structure

```
.
├── Img_Dir/               # Directory for storing output images
│   └── mri_to_ct/        # Subdirectory for MRI to CT translation results
├── Models/               # Directory containing model training files
├── run.py               # Main training script
├── test.py              # Utility functions for image management
├── train.ipynb          # Jupyter notebook for training and experimentation
└── requirements.txt     # Project dependencies
```

## 🚀 Features
- High-quality image-to-image translation
- Conditional GAN architecture
- U-Net generator with skip connections
- PatchGAN discriminator



## Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended)
- pip (Python package manager)

## 🛠️ Installation

1. Clone the repository:
```bash
git clone https://github.com/Sudhanshu1304/SCMIA
cd SCMIA
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Training the model:
```bash
python run.py
```

2. Viewing results:
- Check the `Img_Dir/mri_to_ct/` directory for generated images
- Launch TensorBoard to view training metrics:
```bash
tensorboard --logdir=runs
```

## 🏗️ Model Architecture

The model uses a Pix2Pix architecture, a conditional GAN framework specifically designed for image-to-image translation tasks. Key components include:

- **Generator**: U-Net based architecture with:
  - Encoder-decoder structure with skip connections
  - 4 downsampling and 4 upsampling blocks
  - Batch normalization and LeakyReLU activations
  - Outputs synthetic CT images from MRI inputs

- **Discriminator**: PatchGAN classifier that:
  - Processes 70×70 image patches
  - Uses convolutional layers with striding
  - Provides per-patch real/fake classification
  - Helps guide the generator to produce realistic outputs

- **Loss Functions**:
  - Generator loss: Combination of adversarial loss and L1 loss
  - Discriminator loss: Standard GAN loss
  - λ parameter balancing L1 and adversarial components

- **Metrics**:
    - Structural similarity measure
    - Mutual Information
    - Mean absolute error
    - Root Mean Square Error.


