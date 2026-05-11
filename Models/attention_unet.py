"""
Attention U-Net for accurate MRI to CT translation.
Incorporates attention gates, residual connections, and instance normalization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionGate(nn.Module):
    """Attention Gate to focus on relevant anatomical structures."""
    
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g, x):
        # g: gating signal from coarser scale
        # x: skip connection feature map
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class ConvBlock(nn.Module):
    """Double convolution with residual connection."""
    
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
    
    def forward(self, x):
        return self.conv(x) + self.skip(x)


class AttentionUNet(nn.Module):
    """
    Attention U-Net Generator for MRI to CT translation.
    More accurate than basic U-Net due to attention mechanisms.
    """
    
    def __init__(self, in_channels=1, out_channels=1, features=[64, 128, 256, 512, 1024]):
        super().__init__()
        
        self.encoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Encoder
        for feature in features:
            self.encoder.append(ConvBlock(in_channels, feature))
            in_channels = feature
        
        # Bottleneck
        self.bottleneck = ConvBlock(features[-1], features[-1] * 2)
        
        # Decoder with attention gates
        self.upconvs = nn.ModuleList()
        self.attention_gates = nn.ModuleList()
        self.decoders = nn.ModuleList()
        
        for feature in reversed(features):
            self.upconvs.append(
                nn.ConvTranspose2d(feature * 2, feature, kernel_size=4, stride=2, padding=1)
            )
            self.attention_gates.append(
                AttentionGate(F_g=feature, F_l=feature, F_int=feature // 2)
            )
            self.decoders.append(ConvBlock(feature * 2, feature))
        
        # Output
        self.final_conv = nn.Sequential(
            nn.Conv2d(features[0], out_channels, kernel_size=3, padding=1),
            nn.Tanh()  # Better for CT HU values
        )
    
    def forward(self, x):
        skip_connections = []
        
        # Encoder
        for down in self.encoder:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder with attention
        skip_connections = skip_connections[::-1]
        for idx in range(len(self.upconvs)):
            x = self.upconvs[idx](x)
            skip = skip_connections[idx]
            
            # Attention gating
            skip = self.attention_gates[idx](g=x, x=skip)
            
            # Concatenate
            x = torch.cat([skip, x], dim=1)
            x = self.decoders[idx](x)
        
        return self.final_conv(x)


class ResidualBlock(nn.Module):
    """Residual block for deeper networks."""
    
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.InstanceNorm2d(channels)
        )
    
    def forward(self, x):
        return F.relu(x + self.conv(x), inplace=True)


class DeepResUNet(nn.Module):
    """
    Deep Residual U-Net with attention for highest accuracy.
    Uses 1024 feature maps and 9 residual blocks in bottleneck.
    """
    
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        
        # Initial
        self.init_conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Encoder
        self.enc1 = self._make_encoder_block(64, 128)
        self.enc2 = self._make_encoder_block(128, 256)
        self.enc3 = self._make_encoder_block(256, 512)
        self.enc4 = self._make_encoder_block(512, 1024)
        
        # Bottleneck with residual blocks
        self.bottleneck = nn.Sequential(
            *[ResidualBlock(1024) for _ in range(9)]
        )
        
        # Decoder
        self.dec4 = self._make_decoder_block(1024, 512)
        self.dec3 = self._make_decoder_block(512, 256)
        self.dec2 = self._make_decoder_block(256, 128)
        self.dec1 = self._make_decoder_block(128, 64)
        
        # Attention gates
        self.att4 = AttentionGate(512, 512, 256)
        self.att3 = AttentionGate(256, 256, 128)
        self.att2 = AttentionGate(128, 128, 64)
        self.att1 = AttentionGate(64, 64, 32)
        
        # Output
        self.out = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.InstanceNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, 3, padding=1),
            nn.Tanh()
        )
    
    def _make_encoder_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(0.2),
            ResidualBlock(out_ch),
            ResidualBlock(out_ch)
        )
    
    def _make_decoder_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True),
            ResidualBlock(out_ch),
            ResidualBlock(out_ch)
        )
    
    def forward(self, x):
        # Initial
        x0 = self.init_conv(x)
        
        # Encoder
        x1 = self.enc1(x0)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)
        
        # Bottleneck
        x = self.bottleneck(x4)
        
        # Decoder with attention
        x = self.dec4(x)
        x3 = self.att4(g=x, x=x3)
        x = x + x3
        
        x = self.dec3(x)
        x2 = self.att3(g=x, x=x2)
        x = x + x2
        
        x = self.dec2(x)
        x1 = self.att2(g=x, x=x1)
        x = x + x1
        
        x = self.dec1(x)
        x0 = self.att1(g=x, x=x0)
        x = x + x0
        
        return self.out(x)
