"""
JNDS Adaptive Network - JNDS architecture with GlobalSummary for adaptive sampling.

Based on JNDS Kernel Predictor but modified for single-output use as a sampler network.
Adds GlobalSummary at bottleneck for global context aggregation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gsummary_mixed import GlobalSummary


class JNDSAdaptiveNet(nn.Module):
    """
    JNDS architecture adapted for adaptive sampling prediction.

    Differences from JNDSKernelPredictor:
    - GlobalSummary module at bottleneck
    - Single output tensor instead of multi-scale kernels

    Input: [B, in_channels, H, W] at native resolution
    Output: [B, out_channels, H, W] at native resolution
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: str = 'relu',
    ):
        """
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels (e.g., 1 + temporal_features).
            activation: Activation function ('relu' or 'elu')
        """
        super().__init__()

        if activation == 'relu':
            self.act = F.relu
        elif activation == 'elu':
            self.act = F.elu
        else:
            raise ValueError(f"Unknown activation: {activation}. Use 'relu' or 'elu'.")

        # ===================
        # INPUT BLOCK
        # Operates at native resolution, outputs at sub-native (H/2 x W/2)
        # ===================
        self.input_proj = nn.Conv2d(in_channels, 32, kernel_size=1)
        self.input_conv = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.input_pool = nn.AvgPool2d(kernel_size=2, stride=2)

        # ===================
        # ENCODER
        # Channel progression: 32 -> 64 -> 64 -> 96 -> 128 -> 256
        # ===================
        self.enc0_conv1 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.enc0_conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.enc0_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc1_conv1 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.enc1_conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.enc1_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2_conv1 = nn.Conv2d(64, 96, kernel_size=3, padding=1)
        self.enc2_conv2 = nn.Conv2d(96, 96, kernel_size=3, padding=1)
        self.enc2_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc3_conv1 = nn.Conv2d(96, 128, kernel_size=3, padding=1)
        self.enc3_conv2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.enc3_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc4_conv1 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.enc4_conv2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)

        # ===================
        # GLOBAL SUMMARY AT BOTTLENECK
        # GlobalSummary doubles channels: 256 -> 512
        # Then project back: 512 -> 256
        # ===================
        self.summary = GlobalSummary(256)
        self.bottleneck_proj = nn.Conv2d(512, 256, kernel_size=1)

        # ===================
        # DECODER
        # ===================
        self.dec3_conv1 = nn.Conv2d(256 + 128, 128, kernel_size=3, padding=1)
        self.dec3_conv2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)

        self.dec2_conv1 = nn.Conv2d(128 + 96, 96, kernel_size=3, padding=1)
        self.dec2_conv2 = nn.Conv2d(96, 96, kernel_size=3, padding=1)

        self.dec1_conv1 = nn.Conv2d(96 + 64, 64, kernel_size=3, padding=1)
        self.dec1_conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)

        self.dec0_conv1 = nn.Conv2d(64 + 64, 64, kernel_size=3, padding=1)
        self.dec0_conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)

        # ===================
        # OUTPUT BLOCK
        # Operates at native resolution
        # ===================
        self.output_conv1 = nn.Conv2d(64 + 32, 32, kernel_size=3, padding=1)
        self.output_conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.output_conv = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: Input tensor [B, in_channels, H, W]

        Returns:
            Output tensor [B, out_channels, H, W]
        """
        # ===================
        # INPUT BLOCK
        # ===================
        input_feat = self.act(self.input_proj(x))
        input_feat = self.act(self.input_conv(input_feat))
        skip_native = input_feat
        input_feat = self.input_pool(input_feat)

        # ===================
        # ENCODER
        # ===================
        enc0 = self.act(self.enc0_conv1(input_feat))
        enc0 = self.act(self.enc0_conv2(enc0))
        skip0 = enc0
        enc0 = self.enc0_pool(enc0)

        enc1 = self.act(self.enc1_conv1(enc0))
        enc1 = self.act(self.enc1_conv2(enc1))
        skip1 = enc1
        enc1 = self.enc1_pool(enc1)

        enc2 = self.act(self.enc2_conv1(enc1))
        enc2 = self.act(self.enc2_conv2(enc2))
        skip2 = enc2
        enc2 = self.enc2_pool(enc2)

        enc3 = self.act(self.enc3_conv1(enc2))
        enc3 = self.act(self.enc3_conv2(enc3))
        skip3 = enc3
        enc3 = self.enc3_pool(enc3)

        enc4 = self.act(self.enc4_conv1(enc3))
        enc4 = self.act(self.enc4_conv2(enc4))

        # ===================
        # GLOBAL SUMMARY AT BOTTLENECK
        # ===================
        enc4 = self.summary(enc4)  # 256 -> 512
        enc4 = self.act(self.bottleneck_proj(enc4))  # 512 -> 256

        # ===================
        # DECODER
        # ===================
        dec3 = F.interpolate(enc4, scale_factor=2, mode='bilinear', align_corners=False)
        dec3 = torch.cat([dec3, skip3], dim=1)
        dec3 = self.act(self.dec3_conv1(dec3))
        dec3 = self.act(self.dec3_conv2(dec3))

        dec2 = F.interpolate(dec3, scale_factor=2, mode='bilinear', align_corners=False)
        dec2 = torch.cat([dec2, skip2], dim=1)
        dec2 = self.act(self.dec2_conv1(dec2))
        dec2 = self.act(self.dec2_conv2(dec2))

        dec1 = F.interpolate(dec2, scale_factor=2, mode='bilinear', align_corners=False)
        dec1 = torch.cat([dec1, skip1], dim=1)
        dec1 = self.act(self.dec1_conv1(dec1))
        dec1 = self.act(self.dec1_conv2(dec1))

        dec0 = F.interpolate(dec1, scale_factor=2, mode='bilinear', align_corners=False)
        dec0 = torch.cat([dec0, skip0], dim=1)
        dec0 = self.act(self.dec0_conv1(dec0))
        dec0 = self.act(self.dec0_conv2(dec0))

        # ===================
        # OUTPUT BLOCK
        # ===================
        out = F.interpolate(dec0, scale_factor=2, mode='bilinear', align_corners=False)
        out = torch.cat([out, skip_native], dim=1)
        out = self.act(self.output_conv1(out))
        out = self.act(self.output_conv2(out))
        out = self.output_conv(out)

        return out
