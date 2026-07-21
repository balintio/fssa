"""
JNDS Kernel Predictor - Weight prediction network.

Paper: "Temporally Stable Real-Time Joint Neural Denoising and Supersampling"
Authors: Thomas et al. (Intel/UCSC), HPG 2022
DOI: 10.1145/3543870
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class JNDSKernelPredictor(nn.Module):
    """
    Predicts hierarchical kernel weights for JNDS filtering.

    Input: [B, in_channels, H, W] at native resolution
    Output:
        - kernels: list of kernel weights at 6 resolution levels
        - out_feat: features for upsample block [B, 32, H, W]

    Architecture from Section 3.2 and Figure 3 of paper.
    """

    def __init__(
        self,
        in_channels: int = 16,
        kernel_channels: list[int] = [28, 18, 18, 18, 18, 9],
        activation: str = 'relu',
    ):
        """
        Args:
            in_channels: Number of input channels.
            kernel_channels: Kernel output channels per level, fine-to-coarse.
                             [native, level1, level2, level3, level4, level5]
                             Pass 0 to suppress a kernel head.
            activation: Activation function ('relu' or 'elu')
        """
        super().__init__()

        if activation == 'relu':
            self.act = F.relu
        elif activation == 'elu':
            self.act = F.elu
        else:
            raise ValueError(f"Unknown activation: {activation}. Use 'relu' or 'elu'.")

        K = kernel_channels
        assert len(K) == 6, "kernel_channels must have 6 elements"
        self.kernel_channels = K

        # ===================
        # INPUT BLOCK (Section 3.2.1)
        # Operates at native resolution, outputs at sub-native (H/2 x W/2)
        # ===================
        self.input_proj = nn.Conv2d(in_channels, 32, kernel_size=1)
        self.input_conv = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.input_pool = nn.AvgPool2d(kernel_size=2, stride=2)

        # ===================
        # FEATURE EXTRACTOR - ENCODER (Section 3.2.2)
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
        # FEATURE EXTRACTOR - DECODER (Section 3.2.2)
        # ===================
        self.bottleneck_kernel = nn.Conv2d(256, K[5], kernel_size=1) if K[5] > 0 else None

        self.dec3_conv1 = nn.Conv2d(256 + 128, 128, kernel_size=3, padding=1)
        self.dec3_conv2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.dec3_kernel = nn.Conv2d(128, K[4], kernel_size=1) if K[4] > 0 else None

        self.dec2_conv1 = nn.Conv2d(128 + 96, 96, kernel_size=3, padding=1)
        self.dec2_conv2 = nn.Conv2d(96, 96, kernel_size=3, padding=1)
        self.dec2_kernel = nn.Conv2d(96, K[3], kernel_size=1) if K[3] > 0 else None

        self.dec1_conv1 = nn.Conv2d(96 + 64, 64, kernel_size=3, padding=1)
        self.dec1_conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.dec1_kernel = nn.Conv2d(64, K[2], kernel_size=1) if K[2] > 0 else None

        self.dec0_conv1 = nn.Conv2d(64 + 64, 64, kernel_size=3, padding=1)
        self.dec0_conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.dec0_kernel = nn.Conv2d(64, K[1], kernel_size=1) if K[1] > 0 else None

        # ===================
        # OUTPUT BLOCK (Section 3.2.3)
        # Operates at native resolution
        # ===================
        self.output_conv1 = nn.Conv2d(64 + 32, 32, kernel_size=3, padding=1)
        self.output_conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.output_kernel = nn.Conv2d(32, K[0], kernel_size=1) if K[0] > 0 else None

    def forward(self, x):
        """
        Args:
            x: Concatenated inputs [B, in_channels, H, W]
               Caller is responsible for warping temporal data and concatenating.

        Returns:
            kernels: List of kernel weights, fine-to-coarse (matches kernel_channels order)
                     [native, level0, level1, level2, level3, level4]
                     Shapes: [B,K,H,W], [B,K,H/2,W/2], ..., [B,K,H/32,W/32]
                     None for levels with kernel_channels=0
            out_feat: Output block features [B, 32, H, W] for upsample block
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

        # Bottleneck kernel
        k4 = self.bottleneck_kernel(enc4) if self.bottleneck_kernel is not None else None

        # ===================
        # DECODER
        # ===================
        dec3 = F.interpolate(enc4, scale_factor=2, mode='bilinear', align_corners=False)
        dec3 = torch.cat([dec3, skip3], dim=1)
        dec3 = self.act(self.dec3_conv1(dec3))
        dec3 = self.act(self.dec3_conv2(dec3))
        k3 = self.dec3_kernel(dec3) if self.dec3_kernel is not None else None

        dec2 = F.interpolate(dec3, scale_factor=2, mode='bilinear', align_corners=False)
        dec2 = torch.cat([dec2, skip2], dim=1)
        dec2 = self.act(self.dec2_conv1(dec2))
        dec2 = self.act(self.dec2_conv2(dec2))
        k2 = self.dec2_kernel(dec2) if self.dec2_kernel is not None else None

        dec1 = F.interpolate(dec2, scale_factor=2, mode='bilinear', align_corners=False)
        dec1 = torch.cat([dec1, skip1], dim=1)
        dec1 = self.act(self.dec1_conv1(dec1))
        dec1 = self.act(self.dec1_conv2(dec1))
        k1 = self.dec1_kernel(dec1) if self.dec1_kernel is not None else None

        dec0 = F.interpolate(dec1, scale_factor=2, mode='bilinear', align_corners=False)
        dec0 = torch.cat([dec0, skip0], dim=1)
        dec0 = self.act(self.dec0_conv1(dec0))
        dec0 = self.act(self.dec0_conv2(dec0))
        k0 = self.dec0_kernel(dec0) if self.dec0_kernel is not None else None

        # ===================
        # OUTPUT BLOCK
        # ===================
        out_feat = F.interpolate(dec0, scale_factor=2, mode='bilinear', align_corners=False)
        out_feat = torch.cat([out_feat, skip_native], dim=1)
        out_feat = self.act(self.output_conv1(out_feat))
        out_feat = self.act(self.output_conv2(out_feat))
        k_native = self.output_kernel(out_feat) if self.output_kernel is not None else None

        # Fine-to-coarse, matching kernel_channels order
        kernels = [k_native, k0, k1, k2, k3, k4]

        return kernels, out_feat
