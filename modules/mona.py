"""
MONA (Multi-cognitive Visual Adapter) Implementation

This module contains the MONA adapter implementation for parameter-efficient fine-tuning
of pretrained vision models. MONA uses gated residual connections and multi-scale
depthwise convolutions to efficiently adapt pretrained features to downstream tasks.

References:
    - Mona: 5%>100%: Breaking Performance Shackles of Full Fine-Tuning
      on Visual Recognition Tasks (arXiv:2408.08345)
"""

import torch
import torch.nn as nn


class MonaOp2d(nn.Module):
    """
    Multi-scale depthwise convolution operator for CNN features (BCHW format).

    This module applies three parallel depthwise convolutions with different kernel sizes
    (3x3, 5x5, 7x7) to capture multi-scale spatial information, inspired by human visual
    cognition that processes information at multiple scales simultaneously.

    Attributes:
        conv3 (nn.Conv2d): 3x3 depthwise convolution for local details.
        conv5 (nn.Conv2d): 5x5 depthwise convolution for medium receptive field.
        conv7 (nn.Conv2d): 7x7 depthwise convolution for larger context.
        projector (nn.Conv2d): 1x1 convolution for channel mixing.
    """

    def __init__(self, channels: int):
        """
        Initialize MonaOp2d.

        Args:
            channels (int): Number of input/output channels.
        """
        super().__init__()
        # Multi-scale depthwise convolutions
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.conv5 = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False)
        self.conv7 = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=False)
        # 1x1 projector for channel interaction
        self.projector = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with multi-scale feature extraction.

        Args:
            x (torch.Tensor): Input tensor of shape (B, C, H, W).

        Returns:
            (torch.Tensor): Output tensor with multi-scale features.
        """
        identity = x
        # Average multi-scale features and add residual
        x = (self.conv3(x) + self.conv5(x) + self.conv7(x)) / 3.0 + identity
        identity = x
        # Project and add residual
        x = self.projector(x)
        return identity + x


class Mona2dBN(nn.Module):
    """
    Multi-cognitive Visual Adapter with BatchNorm2d for CNN features.

    This is a variant of Mona2d that uses BatchNorm2d instead of LayerNorm2d
    for better compatibility with ResNet-style backbones that use BatchNorm.

    The BatchNorm2d version avoids potential normalization conflicts when
    inserting Mona into BN-based architectures like ResNet.

    Key features:
    - Uses BatchNorm2d instead of LayerNorm2d
    - Better statistical compatibility with ResNet's BN layers
    - Gated residual mechanism for stable fine-tuning
    - Bottleneck structure for parameter efficiency

    Args:
        c1 (int): Input channels.
        c2 (int): Output channels (must equal c1 for residual connection).
        hidden_dim (int): Hidden dimension for bottleneck. Default: 64.
        gamma_init (float): Initial value for gamma. Default: 1e-4 (larger for faster opening).
        gammax_init (float): Initial value for gammax. Default: 1.0.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        hidden_dim: int = 64,
        gamma_init: float = 1e-4,
        gammax_init: float = 1.0,
    ):
        """
        Initialize Mona2dBN adapter.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels (should equal c1).
            hidden_dim (int): Hidden dimension for bottleneck.
            gamma_init (float): Initial value for gamma (normalized branch scale).
            gammax_init (float): Initial value for gammax (identity branch scale).
        """
        super().__init__()
        if c1 != c2:
            raise ValueError(f"Mona2dBN requires c1 == c2 for stable residual, got c1={c1}, c2={c2}")

        # BatchNorm2d for compatibility with ResNet's BN layers
        self.norm = nn.BatchNorm2d(c1)

        # Learnable gating parameters
        # gamma_init is larger (1e-4 vs 1e-8) for faster opening
        self.gamma = nn.Parameter(torch.ones(1, c1, 1, 1) * gamma_init)
        self.gammax = nn.Parameter(torch.ones(1, c1, 1, 1) * gammax_init)

        # Bottleneck: reduce -> multi-scale op -> expand
        self.reduce = nn.Conv2d(c1, hidden_dim, kernel_size=1, bias=False)
        self.op = MonaOp2d(hidden_dim)
        self.act = nn.GELU()
        self.expand = nn.Conv2d(hidden_dim, c2, kernel_size=1, bias=False)

        # Initialize expand layer to small values for stable start
        nn.init.zeros_(self.expand.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with gated multi-cognitive feature enhancement.

        Args:
            x (torch.Tensor): Input tensor of shape (B, C, H, W).

        Returns:
            (torch.Tensor): Enhanced output tensor of shape (B, C, H, W).
        """
        identity = x

        # Gated input: blend normalized and original features
        x = self.norm(x) * self.gamma + x * self.gammax

        # Bottleneck processing
        x = self.reduce(x)
        x = self.op(x)
        x = self.act(x)
        x = self.expand(x)

        # Residual connection
        return identity + x
