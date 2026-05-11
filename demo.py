"""
Demo script for MRI to CT translation using synthetic data.
This runs the Pix2Pix model without requiring the actual medical dataset.
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from monai.data import Dataset, DataLoader
import numpy as np
import os

# Create synthetic MRI-like and CT-like image pairs
class SyntheticMedicalDataset(Dataset):
    def __init__(self, num_samples=100, img_size=256):
        self.num_samples = num_samples
        self.img_size = img_size
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Generate synthetic MRI image (grayscale with soft tissue contrast)
        np.random.seed(idx)
        mri = np.random.rand(1, self.img_size, self.img_size).astype(np.float32)
        # Add some structure to make it look like medical images
        x, y = np.meshgrid(np.linspace(-1, 1, self.img_size), np.linspace(-1, 1, self.img_size))
        structure = np.exp(-(x**2 + y**2) / 0.5) * 0.3
        mri[0] += structure
        mri = np.clip(mri, 0, 1)
        
        # Generate synthetic CT image (different contrast, sharper edges)
        ct = np.random.rand(1, self.img_size, self.img_size).astype(np.float32) * 0.8
        ct[0] += structure * 0.8  # Similar structure but different intensity
        # Add bone-like bright regions
        bone_mask = (np.abs(x) < 0.1) & (np.abs(y) < 0.1)
        ct[0][bone_mask] += 0.4
        ct = np.clip(ct, 0, 1)
        
        return {'MR': torch.from_numpy(mri), 'CT': torch.from_numpy(ct)}


def show_images(mri, ct, pred_ct=None, title=""):
    """Display MRI, CT, and predicted CT images."""
    has_pred = pred_ct is not None
    fig, axes = plt.subplots(1, 3 if has_pred else 2, figsize=(12 if has_pred else 8, 4))
    
    axes[0].imshow(mri[0, 0].cpu().numpy(), cmap='gray')
    axes[0].set_title('Input MRI')
    axes[0].axis('off')
    
    axes[1].imshow(ct[0, 0].cpu().numpy(), cmap='gray')
    axes[1].set_title('Target CT')
    axes[1].axis('off')
    
    if has_pred:
        axes[2].imshow(pred_ct[0, 0].cpu().detach().numpy(), cmap='gray')
        axes[2].set_title('Predicted CT')
        axes[2].axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    
    # Save to Img_Dir
    os.makedirs('Img_Dir', exist_ok=True)
    existing = [f for f in os.listdir('Img_Dir') if f.endswith('.png') and f[0].isdigit()]
    next_idx = len(existing)
    plt.savefig(f'Img_Dir/{next_idx}.png', dpi=100, bbox_inches='tight')
    print(f"Saved visualization to Img_Dir/{next_idx}.png")
    plt.show()


def main():
    print("=" * 60)
    print("MRI to CT Translation - Demo with Synthetic Data")
    print("=" * 60)
    
    # Device setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    # Import Pix2Pix model
    import Models.pix2pix as Model
    print("\nInitializing Pix2Pix model...")
    model = Model.Pix2Pix(in_channels=1, out_channels=1, device=device, save_after=5)
    print(f"Model initialized on {device}")
    
    # Create synthetic dataset
    print("\nCreating synthetic medical image dataset...")
    dataset = SyntheticMedicalDataset(num_samples=50, img_size=128)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    print(f"Dataset: {len(dataset)} samples, batch size: 4")
    
    # Show sample images
    sample = dataset[0]
    print(f"\nSample data shapes: MRI={sample['MR'].shape}, CT={sample['CT'].shape}")
    
    # Run inference on one batch before training
    print("\n" + "=" * 60)
    print("Running inference (before training)...")
    print("=" * 60)
    
    model.generator.eval()
    model.discriminator.eval()
    with torch.no_grad():
        batch = next(iter(dataloader))
        mri = batch['MR'].to(device).float()
        ct = batch['CT'].to(device).float()
        pred_ct = model.generator(mri)
        
        # Calculate initial loss
        l1_loss = nn.L1Loss()(pred_ct, ct)
        print(f"Initial L1 Loss (untrained model): {l1_loss.item():.4f}")
        
        show_images(mri[0:1], ct[0:1], pred_ct[0:1], "Before Training")
    
    # Run a few training steps as demo
    print("\n" + "=" * 60)
    print("Running demo training (3 epochs)...")
    print("=" * 60)
    
    model.generator.train()
    model.discriminator.train()
    num_epochs = 3
    
    for epoch in range(num_epochs):
        epoch_g_loss = 0
        epoch_d_loss = 0
        num_batches = 0
        
        for batch in dataloader:
            mri = batch['MR'].to(device).float()
            ct = batch['CT'].to(device).float()
            
            # Training step (simplified)
            batch_size = mri.size(0)
            real_target = torch.ones(batch_size, 1, 14, 14).to(device)
            fake_target = torch.zeros(batch_size, 1, 14, 14).to(device)
            
            # Train discriminator
            model.disc_opt.zero_grad()
            fake_images = model.generator(mri)
            
            pred_fake = model.discriminator(fake_images.detach(), ct)
            fake_loss = model.adversarial_criterion(pred_fake, fake_target)
            
            pred_real = model.discriminator(mri, ct)
            real_loss = model.adversarial_criterion(pred_real, real_target)
            
            d_loss = (fake_loss + real_loss) / 2
            d_loss.backward()
            model.disc_opt.step()
            
            # Train generator
            model.gen_opt.zero_grad()
            fake_images = model.generator(mri)
            pred_fake = model.discriminator(fake_images, ct)
            
            g_adv_loss = model.adversarial_criterion(pred_fake, real_target)
            g_recon_loss = model.recon_criterion(fake_images, ct)
            g_loss = g_adv_loss + 100 * g_recon_loss
            
            g_loss.backward()
            model.gen_opt.step()
            
            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss.item()
            num_batches += 1
            
        avg_g_loss = epoch_g_loss / num_batches
        avg_d_loss = epoch_d_loss / num_batches
        print(f"Epoch {epoch+1}/{num_epochs} - Generator Loss: {avg_g_loss:.4f}, Discriminator Loss: {avg_d_loss:.4f}")
    
    # Run inference after training
    print("\n" + "=" * 60)
    print("Running inference (after demo training)...")
    print("=" * 60)
    
    model.generator.eval()
    model.discriminator.eval()
    with torch.no_grad():
        batch = next(iter(dataloader))
        mri = batch['MR'].to(device).float()
        ct = batch['CT'].to(device).float()
        pred_ct = model.generator(mri)
        
        l1_loss = nn.L1Loss()(pred_ct, ct)
        print(f"Final L1 Loss (after 3 epochs): {l1_loss.item():.4f}")
        
        show_images(mri[0:1], ct[0:1], pred_ct[0:1], "After Demo Training")
    
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)
    print("\nNote: This demo used synthetic data for demonstration.")
    print("For actual MRI to CT translation, provide real medical imaging data.")
    print("\nGenerated images saved to Img_Dir/")


if __name__ == '__main__':
    main()
