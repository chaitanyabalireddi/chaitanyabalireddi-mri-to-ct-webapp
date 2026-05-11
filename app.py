"""
MRI to CT Translation - Web Demo
Streamlit web interface for the SCMIA model demo.
"""

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io
import base64
import os
import sys

# Add Models to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import Models.pix2pix as Model

st.set_page_config(
    page_title="SCMIA - MRI to CT Translation",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .info-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the Pix2Pix model."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = Model.Pix2Pix(in_channels=1, out_channels=1, device=device, save_after=5)
    return model, device

def generate_synthetic_mri(size=256, seed=None):
    """Generate a synthetic MRI-like image."""
    if seed is not None:
        np.random.seed(seed)
    
    # Base noise
    mri = np.random.rand(size, size).astype(np.float32) * 0.3
    
    # Add structure (soft tissue-like)
    x, y = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
    structure = np.exp(-(x**2 + y**2) / 0.5) * 0.4
    
    # Add some "organs" (elliptical shapes)
    organ1 = np.exp(-((x-0.3)**2 + (y-0.2)**2) / 0.1) * 0.3
    organ2 = np.exp(-((x+0.2)**2 + (y-0.1)**2) / 0.15) * 0.25
    
    mri = mri + structure + organ1 + organ2
    mri = np.clip(mri, 0, 1)
    
    return mri

def generate_synthetic_ct(mri, size=256):
    """Generate a synthetic CT-like image from MRI structure."""
    x, y = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
    
    # CT has different contrast - more bone-like bright regions
    ct = mri * 0.8
    
    # Add bone structures
    bone_mask = (np.abs(x) < 0.15) & (np.abs(y) < 0.15)
    ct[bone_mask] += 0.5
    
    # Add spine-like structure
    spine = np.exp(-(x**2) / 0.02) * 0.4
    ct = ct + spine
    
    ct = np.clip(ct, 0, 1)
    return ct

def tensor_to_image(tensor):
    """Convert tensor to PIL Image."""
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu().numpy()
    if len(tensor.shape) == 4:
        tensor = tensor[0, 0]
    elif len(tensor.shape) == 3:
        tensor = tensor[0]
    
    img_array = (tensor * 255).astype(np.uint8)
    return Image.fromarray(img_array, mode='L')

def image_to_tensor(image, device='cpu'):
    """Convert PIL Image to tensor."""
    img_array = np.array(image.convert('L')) / 255.0
    tensor = torch.from_numpy(img_array).float().unsqueeze(0).unsqueeze(0)
    return tensor.to(device)

def create_comparison_figure(mri, ct_true, ct_pred, device='cpu'):
    """Create a side-by-side comparison figure."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Convert tensors to numpy if needed
    if isinstance(mri, torch.Tensor):
        mri = mri.detach().cpu().numpy()
    if isinstance(ct_true, torch.Tensor):
        ct_true = ct_true.detach().cpu().numpy()
    if isinstance(ct_pred, torch.Tensor):
        ct_pred = ct_pred.detach().cpu().numpy()
    
    # Handle batch dimension
    if len(mri.shape) == 4:
        mri = mri[0, 0]
        ct_true = ct_true[0, 0]
        ct_pred = ct_pred[0, 0]
    elif len(mri.shape) == 3:
        mri = mri[0]
        ct_true = ct_true[0]
        ct_pred = ct_pred[0]
    
    axes[0].imshow(mri, cmap='gray')
    axes[0].set_title('Input MRI', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(ct_true, cmap='gray')
    axes[1].set_title('Target CT', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    axes[2].imshow(ct_pred, cmap='gray')
    axes[2].set_title('Predicted CT', fontsize=14, fontweight='bold', color='#1f77b4')
    axes[2].axis('off')
    
    plt.tight_layout()
    return fig

def main():
    # Header
    st.markdown('<div class="main-header">🏥 SCMIA</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Medical Image Translation: MRI to CT using Conditional GAN</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model info
        st.subheader("Model Status")
        model, device = load_model()
        st.success(f"✅ Model loaded on {device.upper()}")
        
        # Parameters
        st.subheader("Generation Parameters")
        image_size = st.select_slider("Image Size", options=[128, 256], value=256)
        random_seed = st.number_input("Random Seed", min_value=0, max_value=1000, value=42)
        
        st.subheader("About")
        st.markdown("""
        **SCMIA** uses a Pix2Pix conditional GAN architecture:
        - **Generator**: U-Net with skip connections
        - **Discriminator**: PatchGAN
        - **Loss**: Adversarial + L1 reconstruction
        """)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("🔄 Image Translation Demo")
        
        # Generate button
        if st.button("🎲 Generate New Sample", type="primary", use_container_width=True):
            st.session_state['generate'] = True
        
        if 'generate' not in st.session_state:
            st.session_state['generate'] = True
        
        if st.session_state['generate']:
            with st.spinner("Generating synthetic medical images..."):
                # Generate synthetic data
                mri_np = generate_synthetic_mri(size=image_size, seed=random_seed)
                ct_true_np = generate_synthetic_ct(mri_np, size=image_size)
                
                # Convert to tensors
                mri_tensor = torch.from_numpy(mri_np).float().unsqueeze(0).unsqueeze(0).to(device)
                ct_true_tensor = torch.from_numpy(ct_true_np).float().unsqueeze(0).unsqueeze(0).to(device)
                
                # Model inference
                model.generator.eval()
                with torch.no_grad():
                    ct_pred_tensor = model.generator(mri_tensor)
                
                # Calculate metrics
                l1_loss = nn.L1Loss()(ct_pred_tensor, ct_true_tensor).item()
                mse_loss = nn.MSELoss()(ct_pred_tensor, ct_true_tensor).item()
                
                # Store in session state
                st.session_state['mri'] = mri_tensor
                st.session_state['ct_true'] = ct_true_tensor
                st.session_state['ct_pred'] = ct_pred_tensor
                st.session_state['l1_loss'] = l1_loss
                st.session_state['mse_loss'] = mse_loss
        
        # Display results if available
        if 'mri' in st.session_state:
            # Create comparison figure
            fig = create_comparison_figure(
                st.session_state['mri'],
                st.session_state['ct_true'],
                st.session_state['ct_pred'],
                device
            )
            st.pyplot(fig)
            
            # Download button
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
            buf.seek(0)
            st.download_button(
                label="📥 Download Comparison Image",
                data=buf,
                file_name="mri_to_ct_comparison.png",
                mime="image/png",
                use_container_width=True
            )
    
    with col2:
        st.header("📊 Metrics")
        
        if 'l1_loss' in st.session_state:
            # Metric cards
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("L1 Loss (MAE)", f"{st.session_state['l1_loss']:.4f}")
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("MSE Loss", f"{st.session_state['mse_loss']:.4f}")
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Model architecture info
            st.markdown('<div class="info-box">', unsafe_allow_html=True)
            st.subheader("🧠 Model Info")
            st.markdown(f"""
            - **Input Channels**: 1
            - **Output Channels**: 1
            - **Device**: {device.upper()}
            - **Architecture**: Pix2Pix (cGAN)
            """)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("Click 'Generate New Sample' to see metrics")
    
    # Architecture section
    st.header("🏗️ Model Architecture")
    
    arch_col1, arch_col2, arch_col3 = st.columns(3)
    
    with arch_col1:
        st.subheader("Generator (U-Net)")
        st.markdown("""
        - Encoder-decoder structure
        - Skip connections
        - 4 downsampling blocks
        - 4 upsampling blocks
        - Outputs synthetic CT
        """)
    
    with arch_col2:
        st.subheader("Discriminator (PatchGAN)")
        st.markdown("""
        - 70×70 patch classifier
        - Convolutional layers
        - Strided convolutions
        - Per-patch real/fake
        """)
    
    with arch_col3:
        st.subheader("Loss Functions")
        st.markdown("""
        - Adversarial loss (BCE)
        - L1 reconstruction loss
        - Weighted combination
        - λ = 100 for L1
        """)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<center>Made with ❤️ for medical imaging research | "
        "<a href='https://github.com/Sudhanshu1304/SCMIA'>GitHub</a></center>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
