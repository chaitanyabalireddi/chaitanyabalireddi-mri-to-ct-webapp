"""
Training script for high-accuracy MRI to CT translation.
Uses the improved model with attention gates, perceptual loss, and SSIM.
"""

import torch
from torch.utils.data import DataLoader
from monai.data import Dataset
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

from Models.accurate_pix2pix import AccuratePix2Pix


class MedicalImageDataset(Dataset):
    """
    Dataset for MRI-CT paired images.
    Replace this with your actual data loading.
    Expected data format: dict with 'MR' and 'CT' keys
    """
    
    def __init__(self, data_path=None, num_samples=1000, img_size=256):
        self.img_size = img_size
        self.num_samples = num_samples
        self.data_path = data_path
        
        # TODO: Replace with actual data loading
        # For now, generates realistic synthetic medical images
        
    def __len__(self):
        return self.num_samples
    
    def generate_realistic_mri(self, seed):
        """Generate realistic MRI-like images with anatomical structures."""
        np.random.seed(seed)
        size = self.img_size
        
        # Base tissue contrast
        mri = np.random.rand(size, size).astype(np.float32) * 0.1
        
        x, y = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
        
        # Head/Brain shape (ellipse)
        head_mask = (x**2/0.8 + y**2/0.9) < 1
        mri[~head_mask] *= 0.3  # Darker outside
        
        # Gray matter (outer ring)
        gray_matter = ((x**2 + y**2) < 0.7) & ((x**2 + y**2) > 0.4)
        mri[gray_matter] += 0.4 + np.random.rand(gray_matter.sum()) * 0.2
        
        # White matter (inner)
        white_matter = (x**2 + y**2) < 0.4
        mri[white_matter] += 0.6 + np.random.rand(white_matter.sum()) * 0.2
        
        # Ventricles (dark regions)
        ventricles = (np.abs(x) < 0.15) & (np.abs(y - 0.1) < 0.2)
        mri[ventricles] *= 0.3
        
        # Add texture
        noise = np.random.randn(size, size) * 0.05
        mri += noise
        
        return np.clip(mri, 0, 1)
    
    def generate_realistic_ct(self, mri, seed):
        """Generate CT from MRI structure with proper Hounsfield units."""
        np.random.seed(seed + 1000)
        size = self.img_size
        
        x, y = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
        
        # Start with MRI structure but modify intensities
        ct = mri * 0.5
        
        # Bone (skull) - very bright in CT
        skull = ((x**2/0.85 + y**2/0.95) < 1) & ((x**2/0.75 + y**2/0.85) > 1)
        ct[skull] += 0.8
        
        # Dense bone (spine-like)
        spine = (np.abs(x) < 0.05) & (y < 0.3)
        ct[spine] += 0.9
        
        # Ventricles (dark - fluid)
        ventricles = (np.abs(x) < 0.15) & (np.abs(y - 0.1) < 0.2)
        ct[ventricles] = 0.05
        
        # Soft tissue
        soft_tissue = (x**2 + y**2) < 0.75
        ct[soft_tissue] += 0.1
        
        # Add CT-specific noise (different than MRI)
        ct += np.random.randn(size, size) * 0.02
        
        return np.clip(ct, 0, 1)
    
    def __getitem__(self, idx):
        mri = self.generate_realistic_mri(idx)
        ct = self.generate_realistic_ct(mri, idx)
        
        return {
            'MR': torch.from_numpy(mri).float().unsqueeze(0),
            'CT': torch.from_numpy(ct).float().unsqueeze(0)
        }


def train_model(epochs=100, batch_size=4, device='cpu', save_dir='checkpoints'):
    """
    Train the accurate MRI to CT model.
    
    Args:
        epochs: Number of training epochs
        batch_size: Batch size
        device: 'cuda' or 'cpu'
        save_dir: Directory to save checkpoints
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Initialize model
    print("Initializing AccuratePix2Pix model...")
    print("Features: Attention U-Net + Multi-scale Discriminator")
    print("Losses: Adversarial + L1 + SSIM + Perceptual")
    
    model = AccuratePix2Pix(
        in_channels=1,
        out_channels=1,
        device=device,
        use_deep=True,  # Use DeepResUNet for best accuracy
        lambda_perceptual=10,
        lambda_ssim=5,
        lambda_l1=100
    )
    
    # Dataset
    train_dataset = MedicalImageDataset(num_samples=500, img_size=256)
    val_dataset = MedicalImageDataset(num_samples=50, img_size=256)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"\nTraining on {len(train_dataset)} samples")
    print(f"Validation on {len(val_dataset)} samples")
    print(f"Device: {device}\n")
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # Training
        model.generator.train()
        model.discriminator.train()
        
        train_losses = {'g': [], 'd': [], 'l1': [], 'ssim': [], 'perceptual': []}
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            mri = batch['MR'].to(device)
            ct = batch['CT'].to(device)
            
            losses = model.training_step(mri, ct)
            
            train_losses['g'].append(losses['g_loss'])
            train_losses['d'].append(losses['d_loss'])
            train_losses['l1'].append(losses['l1'])
            train_losses['ssim'].append(losses['ssim'])
            train_losses['perceptual'].append(losses['perceptual'])
            
            pbar.set_postfix({
                'G': f"{losses['g_loss']:.3f}",
                'D': f"{losses['d_loss']:.3f}",
                'L1': f"{losses['l1']:.3f}"
            })
        
        # Validation
        model.generator.eval()
        val_l1, val_ssim, val_mse = [], [], []
        
        with torch.no_grad():
            for batch in val_loader:
                mri = batch['MR'].to(device)
                ct = batch['CT'].to(device)
                
                _, metrics = model.evaluate(mri, ct)
                val_l1.append(metrics['l1'])
                val_ssim.append(metrics['ssim'])
                val_mse.append(metrics['mse'])
        
        # Print epoch summary
        avg_train_g = np.mean(train_losses['g'])
        avg_train_d = np.mean(train_losses['d'])
        avg_train_l1 = np.mean(train_losses['l1'])
        avg_val_l1 = np.mean(val_l1)
        avg_val_ssim = np.mean(val_ssim)
        avg_val_mse = np.mean(val_mse)
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train - G: {avg_train_g:.4f}, D: {avg_train_d:.4f}, L1: {avg_train_l1:.4f}")
        print(f"  Val   - L1: {avg_val_l1:.4f}, SSIM: {avg_val_ssim:.4f}, MSE: {avg_val_mse:.4f}")
        
        # Save checkpoint
        if avg_val_l1 < best_val_loss:
            best_val_loss = avg_val_l1
            checkpoint_path = os.path.join(save_dir, 'best_model.pth')
            model.save_checkpoint(checkpoint_path, epoch)
            print(f"  ✓ Saved best model (val L1: {avg_val_l1:.4f})")
        
        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(save_dir, f'epoch_{epoch+1}.pth')
            model.save_checkpoint(checkpoint_path, epoch)
    
    print("\nTraining complete!")
    return model


def visualize_results(model, device, num_samples=3):
    """Visualize model predictions."""
    dataset = MedicalImageDataset(num_samples=num_samples, img_size=256)
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4*num_samples))
    
    model.generator.eval()
    with torch.no_grad():
        for i in range(num_samples):
            sample = dataset[i]
            mri = sample['MR'].unsqueeze(0).to(device)
            ct_true = sample['CT'].unsqueeze(0).to(device)
            
            ct_pred = model.generator(mri)
            
            # Calculate metrics
            l1 = torch.nn.L1Loss()(ct_pred, ct_true).item()
            
            mri_np = mri[0, 0].cpu().numpy()
            ct_true_np = ct_true[0, 0].cpu().numpy()
            ct_pred_np = ct_pred[0, 0].cpu().numpy()
            
            axes[i, 0].imshow(mri_np, cmap='gray')
            axes[i, 0].set_title('MRI Input')
            axes[i, 0].axis('off')
            
            axes[i, 1].imshow(ct_true_np, cmap='gray')
            axes[i, 1].set_title('CT Ground Truth')
            axes[i, 1].axis('off')
            
            axes[i, 2].imshow(ct_pred_np, cmap='gray')
            axes[i, 2].set_title(f'CT Predicted (L1: {l1:.4f})')
            axes[i, 2].axis('off')
    
    plt.tight_layout()
    os.makedirs('Img_Dir', exist_ok=True)
    plt.savefig('Img_Dir/accurate_model_results.png', dpi=150, bbox_inches='tight')
    print("Results saved to Img_Dir/accurate_model_results.png")
    plt.show()


if __name__ == '__main__':
    # Configuration
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    EPOCHS = 50
    BATCH_SIZE = 2 if DEVICE == 'cpu' else 4
    
    # Train
    model = train_model(
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        device=DEVICE,
        save_dir='checkpoints'
    )
    
    # Visualize
    print("\nGenerating visualizations...")
    visualize_results(model, DEVICE)
