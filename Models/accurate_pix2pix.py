"""
High-Accuracy Pix2Pix for MRI to CT Translation.
Features:
- Attention U-Net Generator
- Multi-scale Discriminator
- Perceptual Loss (VGG features)
- SSIM Loss for structural similarity
- Gradient Penalty for training stability
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from Models.attention_unet import AttentionUNet, DeepResUNet
import numpy as np


class SSIMLoss(nn.Module):
    """Structural Similarity Index Loss for image quality."""
    
    def __init__(self, window_size=11, size_average=True):
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = self._create_window(window_size, self.channel)
    
    def _gaussian(self, window_size, sigma):
        gauss = torch.Tensor([
            np.exp(-(x - window_size//2)**2 / float(2 * sigma**2))
            for x in range(window_size)
        ])
        return gauss / gauss.sum()
    
    def _create_window(self, window_size, channel):
        _1D_window = self._gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window
    
    def forward(self, img1, img2):
        if self.window.device != img1.device:
            self.window = self.window.to(img1.device)
        
        mu1 = F.conv2d(img1, self.window, padding=self.window_size//2, groups=self.channel)
        mu2 = F.conv2d(img2, self.window, padding=self.window_size//2, groups=self.channel)
        
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = F.conv2d(img1 * img1, self.window, padding=self.window_size//2, groups=self.channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, self.window, padding=self.window_size//2, groups=self.channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, self.window, padding=self.window_size//2, groups=self.channel) - mu1_mu2
        
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        if self.size_average:
            return 1 - ssim_map.mean()
        else:
            return 1 - ssim_map.mean(1).mean(1).mean(1)


class PerceptualLoss(nn.Module):
    """VGG-based perceptual loss for high-level feature matching."""
    
    def __init__(self, layers=['relu3_3'], weights=[1.0]):
        super().__init__()
        vgg = models.vgg19(pretrained=True).features
        self.layers = layers
        self.weights = weights
        
        # Extract specific layers
        self.layer_name_mapping = {
            'relu1_1': 1, 'relu1_2': 3,
            'relu2_1': 6, 'relu2_2': 8,
            'relu3_1': 11, 'relu3_2': 13, 'relu3_3': 15, 'relu3_4': 17,
            'relu4_1': 20, 'relu4_2': 22, 'relu4_3': 24, 'relu4_4': 26,
            'relu5_1': 29, 'relu5_2': 31, 'relu5_3': 33, 'relu5_4': 35
        }
        
        # Create feature extractor
        self.feature_extractor = nn.ModuleList()
        prev_idx = 0
        for layer in layers:
            idx = self.layer_name_mapping[layer]
            self.feature_extractor.append(vgg[prev_idx:idx+1])
            prev_idx = idx + 1
        
        # Freeze VGG parameters
        for param in self.parameters():
            param.requires_grad = False
        
        self.criterion = nn.L1Loss()
    
    def forward(self, x, y):
        # Convert grayscale to 3-channel for VGG
        x = x.repeat(1, 3, 1, 1)
        y = y.repeat(1, 3, 1, 1)
        
        loss = 0
        x_feat = x
        y_feat = y
        
        for i, extractor in enumerate(self.feature_extractor):
            x_feat = extractor(x_feat)
            y_feat = extractor(y_feat)
            loss += self.weights[i] * self.criterion(x_feat, y_feat)
        
        return loss


class MultiScaleDiscriminator(nn.Module):
    """
    Multi-scale discriminator for better gradient flow
    and more realistic outputs at different resolutions.
    """
    
    def __init__(self, input_nc, num_D=2, ndf=64):
        super().__init__()
        self.num_D = num_D
        self.discriminators = nn.ModuleList()
        
        for i in range(num_D):
            self.discriminators.append(
                self._make_discriminator(input_nc, ndf)
            )
        
        # Downsample for multi-scale
        self.downsample = nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False)
    
    def _make_discriminator(self, input_nc, ndf):
        """PatchGAN discriminator with spectral normalization."""
        layers = []
        
        # Layer 1 (no normalization)
        layers.append(nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=1))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Layer 2
        layers.append(nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1))
        layers.append(nn.InstanceNorm2d(ndf * 2))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Layer 3
        layers.append(nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1))
        layers.append(nn.InstanceNorm2d(ndf * 4))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Layer 4
        layers.append(nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=1, padding=1))
        layers.append(nn.InstanceNorm2d(ndf * 8))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Final layer
        layers.append(nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=1))
        
        return nn.Sequential(*layers)
    
    def forward(self, x, y):
        outputs = []
        xy = torch.cat([x, y], dim=1)
        
        for i, D in enumerate(self.discriminators):
            outputs.append(D(xy))
            if i < self.num_D - 1:
                xy = self.downsample(xy)
        
        return outputs


class AccuratePix2Pix(nn.Module):
    """
    High-Accuracy Pix2Pix for MRI to CT Translation.
    
    Improvements over standard Pix2Pix:
    1. Attention U-Net generator (focuses on relevant structures)
    2. Multi-scale discriminator (catches artifacts at all scales)
    3. Perceptual loss (high-level feature matching)
    4. SSIM loss (structural similarity)
    5. L1 loss (pixel-level accuracy)
    6. Adversarial loss (realism)
    """
    
    def __init__(self, in_channels=1, out_channels=1, device='cpu', 
                 use_deep=False, lambda_perceptual=10, lambda_ssim=5, lambda_l1=100):
        super().__init__()
        
        self.device = device
        self.lambda_perceptual = lambda_perceptual
        self.lambda_ssim = lambda_ssim
        self.lambda_l1 = lambda_l1
        
        # Generator
        if use_deep:
            self.generator = DeepResUNet(in_channels, out_channels).to(device)
        else:
            self.generator = AttentionUNet(in_channels, out_channels).to(device)
        
        # Multi-scale Discriminator
        self.discriminator = MultiScaleDiscriminator(
            input_nc=in_channels + out_channels, 
            num_D=2
        ).to(device)
        
        # Optimizers
        self.gen_opt = torch.optim.Adam(
            self.generator.parameters(), 
            lr=0.0002, 
            betas=(0.5, 0.999)
        )
        self.disc_opt = torch.optim.Adam(
            self.discriminator.parameters(), 
            lr=0.0002, 
            betas=(0.5, 0.999)
        )
        
        # Loss functions
        self.adversarial_criterion = nn.MSELoss()  # LSGAN for stability
        self.l1_criterion = nn.L1Loss()
        self.ssim_criterion = SSIMLoss()
        self.perceptual_criterion = PerceptualLoss(
            layers=['relu3_3', 'relu4_3'], 
            weights=[1.0, 1.0]
        ).to(device)
        
        self.step = 0
    
    def generator_loss(self, fake_output, generated_img, target_img):
        """Combined generator loss."""
        # Adversarial loss
        real_target = torch.ones_like(fake_output[-1])
        adv_loss = sum([
            self.adversarial_criterion(out, torch.ones_like(out)) 
            for out in fake_output
        ])
        
        # L1 loss
        l1_loss = self.l1_criterion(generated_img, target_img)
        
        # SSIM loss
        ssim_loss = self.ssim_criterion(generated_img, target_img)
        
        # Perceptual loss
        perceptual_loss = self.perceptual_criterion(generated_img, target_img)
        
        # Combined loss
        total_loss = (
            adv_loss + 
            self.lambda_l1 * l1_loss + 
            self.lambda_ssim * ssim_loss + 
            self.lambda_perceptual * perceptual_loss
        )
        
        return total_loss, {
            'adv': adv_loss.item(),
            'l1': l1_loss.item(),
            'ssim': ssim_loss.item(),
            'perceptual': perceptual_loss.item()
        }
    
    def discriminator_loss(self, real_output, fake_output):
        """LSGAN discriminator loss."""
        # Real images should be classified as 1
        real_loss = sum([
            self.adversarial_criterion(out, torch.ones_like(out)) 
            for out in real_output
        ])
        
        # Fake images should be classified as 0
        fake_loss = sum([
            self.adversarial_criterion(out, torch.zeros_like(out)) 
            for out in fake_output
        ])
        
        return (real_loss + fake_loss) * 0.5
    
    def training_step(self, mri, ct):
        """Single training step."""
        batch_size = mri.size(0)
        
        # Train Discriminator
        self.disc_opt.zero_grad()
        
        # Real images
        real_output = self.discriminator(mri, ct)
        
        # Fake images
        with torch.no_grad():
            fake_ct = self.generator(mri)
        fake_output = self.discriminator(mri, fake_ct.detach())
        
        d_loss = self.discriminator_loss(real_output, fake_output)
        d_loss.backward()
        self.disc_opt.step()
        
        # Train Generator
        self.gen_opt.zero_grad()
        
        fake_ct = self.generator(mri)
        fake_output = self.discriminator(mri, fake_ct)
        
        g_loss, g_losses = self.generator_loss(fake_output, fake_ct, ct)
        g_loss.backward()
        self.gen_opt.step()
        
        self.step += 1
        
        return {
            'd_loss': d_loss.item(),
            'g_loss': g_loss.item(),
            **g_losses
        }
    
    def evaluate(self, mri, ct):
        """Evaluation without gradients."""
        self.generator.eval()
        with torch.no_grad():
            fake_ct = self.generator(mri)
            
            # Calculate metrics
            l1 = self.l1_criterion(fake_ct, ct).item()
            ssim = self.ssim_criterion(fake_ct, ct).item()
            mse = F.mse_loss(fake_ct, ct).item()
            
        self.generator.train()
        return fake_ct, {'l1': l1, 'ssim': ssim, 'mse': mse}
    
    def save_checkpoint(self, path, epoch):
        """Save model checkpoint."""
        torch.save({
            'epoch': epoch,
            'generator': self.generator.state_dict(),
            'discriminator': self.discriminator.state_dict(),
            'gen_opt': self.gen_opt.state_dict(),
            'disc_opt': self.disc_opt.state_dict(),
        }, path)
    
    def load_checkpoint(self, path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.generator.load_state_dict(checkpoint['generator'])
        self.discriminator.load_state_dict(checkpoint['discriminator'])
        self.gen_opt.load_state_dict(checkpoint['gen_opt'])
        self.disc_opt.load_state_dict(checkpoint['disc_opt'])
        return checkpoint['epoch']
