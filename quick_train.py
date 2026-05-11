"""
Quick training script to create a pretrained model.
Trains for 20 epochs on synthetic data.
"""
import torch
from torch.utils.data import DataLoader
from train_accurate import MedicalImageDataset
from Models.accurate_pix2pix import AccuratePix2Pix
import os

print('='*60)
print('QUICK TRAINING - MRI to CT Model')
print('='*60)

# Quick training config (20 epochs for speed)
EPOCHS = 20
BATCH_SIZE = 2
DEVICE = 'cpu'

os.makedirs('checkpoints', exist_ok=True)

# Initialize model
print('\nInitializing AccuratePix2Pix model...')
model = AccuratePix2Pix(
    in_channels=1,
    out_channels=1,
    device=DEVICE,
    use_deep=True,
    lambda_perceptual=10,
    lambda_ssim=5,
    lambda_l1=100
)

# Dataset
train_dataset = MedicalImageDataset(num_samples=200, img_size=256)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

print(f'\nTraining on {len(train_dataset)} samples for {EPOCHS} epochs')
print('This will take approximately 10-15 minutes on CPU...')
print('='*60)

# Train
for epoch in range(EPOCHS):
    model.generator.train()
    model.discriminator.train()
    
    epoch_losses = []
    for i, batch in enumerate(train_loader):
        mri = batch['MR'].to(DEVICE)
        ct = batch['CT'].to(DEVICE)
        
        losses = model.training_step(mri, ct)
        epoch_losses.append(losses['g_loss'])
        
        if i % 25 == 0:
            print(f'Epoch {epoch+1}/{EPOCHS}, Batch {i}/{len(train_loader)}, Loss: {losses["g_loss"]:.4f}')
    
    avg_loss = sum(epoch_losses) / len(epoch_losses)
    print(f'Epoch {epoch+1} complete - Avg Loss: {avg_loss:.4f}')
    
    # Save every 5 epochs
    if (epoch + 1) % 5 == 0:
        model.save_checkpoint(f'checkpoints/epoch_{epoch+1}.pth', epoch)
        print(f'  Saved checkpoint: epoch_{epoch+1}.pth')

# Save final model
model.save_checkpoint('checkpoints/best_model.pth', EPOCHS-1)
print('\n' + '='*60)
print('Training complete! Model saved to checkpoints/best_model.pth')
print('Restart the web app to use the trained model.')
print('='*60)
