"""
IDIR-style deformable alignment (2D) baseline:
- Siren [2,256,256,256,2] with IDIR/SIREN init
- Global NCC (stable std backward)
- Full 2D bending energy (Hessian of displacement)

This is intended to be called from eval.py with --alignment_method idir (or other wrappers).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class _StableStd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: Tensor) -> Tensor:
        assert tensor.numel() > 1
        ctx.tensor = tensor.detach()
        res = torch.std(tensor).detach()
        ctx.result = res.detach()
        return res

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:
        tensor = ctx.tensor.detach()
        result = ctx.result.detach()
        e = 1e-6
        assert tensor.numel() > 1
        return (
            (2.0 / (tensor.numel() - 1.0))
            * (grad_output.detach() / (result.detach() * 2 + e))
            * (tensor.detach() - tensor.mean().detach())
        )


class GlobalNCC(nn.Module):
    """Minimize negative NCC over a batch of intensity pairs (IDIR-style)."""

    def forward(self, fixed: Tensor, warped: Tensor, eps: float = 1e-10) -> Tensor:
        assert fixed.shape == warped.shape, "fixed and warped must match"
        cc = ((fixed - fixed.mean()) * (warped - warped.mean())).mean()
        std = _StableStd.apply(fixed) * _StableStd.apply(warped)
        ncc = cc / (std + eps)
        return (-ncc).mean()


class IDIRSiren(nn.Module):
    """
    IDIR Siren: hidden layers sin(omega * Wx), last layer linear.
    layers: e.g. [2,256,256,256,2], omega=32.
    """

    def __init__(self, layers: list[int], omega: float = 32.0, weight_init: bool = True):
        super().__init__()
        self.omega = omega
        self.layers = nn.ModuleList(
            nn.Linear(layers[i], layers[i + 1]) for i in range(len(layers) - 1)
        )
        if weight_init:
            with torch.no_grad():
                for i, lin in enumerate(self.layers):
                    in_f = layers[i]
                    if i == 0:
                        lin.weight.uniform_(-1.0 / in_f, 1.0 / in_f)
                    else:
                        lin.weight.uniform_(
                            -math.sqrt(6.0 / in_f) / self.omega,
                            math.sqrt(6.0 / in_f) / self.omega,
                        )
                    if lin.bias is not None:
                        lin.bias.zero_()
                self.layers[-1].weight.uniform_(-1e-5, 1e-5)
                self.layers[-1].bias.zero_()

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers[:-1]:
            x = torch.sin(self.omega * layer(x))
        return self.layers[-1](x)


def _jacobian_disp_wrt_coord(coord: Tensor, disp: Tensor) -> Tensor:
    """disp, coord: [N,2]. Returns J[i,j] = d(disp_i)/d(coord_j), shape [N,2,2]."""
    n = coord.shape[0]
    out = torch.zeros(n, 2, 2, device=coord.device, dtype=coord.dtype)
    for i in range(2):
        row = torch.autograd.grad(
            disp[:, i].sum(),
            coord,
            create_graph=True,
            retain_graph=True,
        )[0]
        out[:, i, :] = row
    return out


def compute_bending_energy_2d(coord: Tensor, disp: Tensor, batch_size: int | None = None) -> Tensor:
    """
    Full 2D bending: mean squared Frobenius norm of the Hessian of displacement.
    """
    n = coord.shape[0]
    bs = float(batch_size if batch_size is not None else n)
    jacobian_matrix = _jacobian_disp_wrt_coord(coord, disp)

    dx_xy = torch.zeros(n, 2, 2, device=coord.device, dtype=coord.dtype)
    dy_xy = torch.zeros(n, 2, 2, device=coord.device, dtype=coord.dtype)
    for i in range(2):
        dx_xy[:, i, :] = torch.autograd.grad(
            jacobian_matrix[:, i, 0].sum(),
            coord,
            create_graph=True,
            retain_graph=True,
        )[0]
        dy_xy[:, i, :] = torch.autograd.grad(
            jacobian_matrix[:, i, 1].sum(),
            coord,
            create_graph=True,
            retain_graph=True,
        )[0]

    hess_sq = torch.square(dx_xy) + torch.square(dy_xy)
    loss = hess_sq.mean()
    return loss / bs


def optimize_alignment_idir(
    fixed_img: Tensor,
    moving_img: Tensor,
    steps: int = 2500,
    lr: float = 1e-5,
    alpha_bending: float = 10.0,
    coord_batch_size: int = 10000,
    omega: float = 32.0,
    return_drift: bool = False,
    seed: int | None = None,
):
    """
    IDIR-style: stochastic coordinate batches, global NCC, Siren displacement, 2D bending.
    fixed_img, moving_img: [1,1,H,W]
    """
    assert fixed_img.shape[0] == 1 and moving_img.shape[0] == 1
    device = fixed_img.device
    dtype = fixed_img.dtype
    _, _, H, W = fixed_img.shape
    hw = H * W
    batch_coords = min(int(coord_batch_size), hw)

    y = torch.linspace(-1, 1, H, device=device, dtype=dtype)
    x = torch.linspace(-1, 1, W, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
    base_flat = base_grid.view(1, -1, 2).squeeze(0)

    net = IDIRSiren([2, 256, 256, 256, 2], omega=float(omega), weight_init=True).to(
        device=device, dtype=dtype
    )
    opt = torch.optim.Adam(net.parameters(), lr=float(lr))
    ncc = GlobalNCC().to(device=device, dtype=dtype)

    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(int(seed))

    net.train()
    with torch.enable_grad():
        for i in range(int(steps)):
            idx = torch.randint(0, hw, (batch_coords,), device=device, generator=gen)
            coord = base_flat[idx].clone().detach().requires_grad_(True)
            disp = net(coord)
            warped_coord = (coord + disp).clamp(-1.0, 1.0)

            g_w = warped_coord.view(1, 1, -1, 2)
            g_f = coord.view(1, 1, -1, 2)
            i_m = F.grid_sample(
                moving_img, g_w, align_corners=True, padding_mode="reflection"
            ).reshape(-1)
            i_f = F.grid_sample(
                fixed_img, g_f, align_corners=True, padding_mode="reflection"
            ).reshape(-1)

            loss_ncc = ncc(i_f, i_m)
            loss_bend = float(alpha_bending) * compute_bending_energy_2d(coord, disp, batch_coords)
            loss = loss_ncc + loss_bend

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            if (i + 1) % 20 == 0 or i == 0:
                rho = i / max(int(steps) - 1, 1)
                print(
                    f"[IDIR] Step {i+1}/{steps} | ρ:{rho:.2f} | "
                    f"GNCC:{loss_ncc.item():.4f} Bend:{loss_bend.item():.4e} | Total:{loss.item():.4f}"
                )

    net.eval()
    coords_flat = base_flat.unsqueeze(0)
    with torch.no_grad():
        drift_flat = net(coords_flat)
        drift_grid = drift_flat.view(1, H, W, 2)
        sampling_grid = (base_grid + drift_grid).clamp(-1.0, 1.0)
        warped = F.grid_sample(
            moving_img, sampling_grid, align_corners=True, padding_mode="reflection"
        )

    if return_drift:
        return warped, drift_grid
    return warped

