"""
Fast training - 5 epochs for quick demo model.
"""
import torch
from torch.utils.data import DataLoader
from train_accurate import MedicalImageDataset
from Models.accurate_pix2pix import AccuratePix2Pix
import os

print('='*60)
print('FAST TRAINING - Quick Demo Model (5 epochs)')
print('='*60)

EPOCHS = 5
BATCH_SIZE = 4  # Larger batch for speed
DEVICE = 'cpu'

os.makedirs('checkpoints', exist_ok=True)

print('\nInitializing model...')
model = AccuratePix2Pix(
    in_channels=1,
    out_channels=1,
    device=DEVICE,
    use_deep=False,  # Use simpler AttentionUNet for speed
    lambda_perceptual=5,
    lambda_ssim=3,
    lambda_l1=50
)

# Smaller dataset for speed
train_dataset = MedicalImageDataset(num_samples=100, img_size=256)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

print(f'\nTraining on {len(train_dataset)} samples for {EPOCHS} epochs')
print('Estimated time: ~3-5 minutes...')
print('='*60)

for epoch in range(EPOCHS):
    model.generator.train()
    model.discriminator.train()
    
    epoch_losses = []
    for batch in train_loader:
        mri = batch['MR'].to(DEVICE)
        ct = batch['CT'].to(DEVICE)
        losses = model.training_step(mri, ct)
        epoch_losses.append(losses['g_loss'])
    
    avg_loss = sum(epoch_losses) / len(epoch_losses)
    print(f'Epoch {epoch+1}/{EPOCHS} complete - Loss: {avg_loss:.4f}')

# Save model
model.save_checkpoint('checkpoints/best_model.pth', EPOCHS-1)
print('\n' + '='*60)
print('Model saved to checkpoints/best_model.pth!')
print('Restart the web app to use the trained model.')
print('='*60)
