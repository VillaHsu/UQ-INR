"""
Baselines for comparison (newly added methods only).

Contract (must match eval/eval_focal expectations):
  - fixed:  Tensor[B, 1, H, W]
  - moving: Tensor[B, 1, H, W]
  - returns: (aligned_moving, drift)
      aligned_moving: Tensor[B, 1, H, W]
      drift:          Tensor[B, H, W, 2]  (sampling-grid displacement in normalized coords)
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# --- VoxelMorph ---
class VoxelMorph2D(nn.Module):
    """Lightweight 2D UNet: (fixed, moving) -> (dx, dy)."""

    def __init__(self, in_channels: int = 2, out_channels: int = 2, base_channels: int = 32):
        super().__init__()
        self.enc1 = self._block(in_channels, base_channels)
        self.enc2 = self._block(base_channels, base_channels * 2)
        self.enc3 = self._block(base_channels * 2, base_channels * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = self._block(base_channels * 4, base_channels * 8)
        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 2, stride=2)
        self.dec3 = self._block(base_channels * 8, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.dec2 = self._block(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.dec1 = self._block(base_channels * 2, base_channels)
        self.out = nn.Conv2d(base_channels, out_channels, 1)

    @staticmethod
    def _block(in_c: int, out_c: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.up3(b)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        return self.out(d1)


def align_voxelmorph(
    fixed: torch.Tensor,
    moving: torch.Tensor,
    *,
    model_path: str | None = None,
    **_unused,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    VoxelMorph baseline: UNet predicts displacement field, warp moving with grid_sample.
    Requires trained weights: --voxelmorph_model_path <path>.
    """
    B, C, H, W = fixed.shape
    device = fixed.device
    if not model_path:
        raise ValueError(
            "VoxelMorph requires trained weights. "
            "Use --voxelmorph_model_path <path> with --alignment_method voxelmorph."
        )
    net = VoxelMorph2D(in_channels=2, out_channels=2).to(device)
    state = torch.load(model_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    net.load_state_dict(state, strict=False)
    net.eval()

    with torch.no_grad():
        inp = torch.cat([fixed, moving], dim=1)
        flow = net(inp)
        flow_xy = flow.permute(0, 2, 3, 1)
        scale_x, scale_y = 2.0 / W, 2.0 / H
        drift = torch.zeros_like(flow_xy)
        drift[..., 0] = flow_xy[..., 0] * scale_x
        drift[..., 1] = flow_xy[..., 1] * scale_y
        y = torch.linspace(-1, 1, H, device=device)
        x = torch.linspace(-1, 1, W, device=device)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
        sampling_grid = base_grid + drift
        aligned_moving = F.grid_sample(
            moving, sampling_grid, align_corners=True, padding_mode="reflection"
        )
    return aligned_moving, drift
