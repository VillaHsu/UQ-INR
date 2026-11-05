import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import List, Optional


class GaussianSmoothing(nn.Module):
    def __init__(self, channels, kernel_size=21, sigma=3.0, device='cpu'):
        super().__init__()
        self.padding = kernel_size // 2
        
        # Create 1D Gaussian Kernel
        x = torch.arange(kernel_size, device=device).float() - self.padding
        kernel_1d = torch.exp(-x**2 / (2 * sigma**2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        
        # Create 2D Kernel (outer product)
        kernel_2d = kernel_1d.unsqueeze(1) @ kernel_1d.unsqueeze(0)
        kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0) # [1, 1, K, K]
       
        # Register buffer (not a learnable parameter)
        self.register_buffer('weight', kernel_2d)

    def forward(self, x):
        return F.conv2d(x, self.weight, padding=self.padding, groups=1)


# --- 1. LOSS FUNCTION (LNCC) ---
class LocalNormalizedCrossCorrelation(nn.Module):
    def __init__(self, window_size=9, eps=1e-5):
        super().__init__()
        self.win = window_size
        self.eps = eps
        self.filter = torch.ones(1, 1, window_size, window_size) / (window_size ** 2)

    def forward(self, I, J, return_map=False):
        # Ensure filter is on correct device
        if self.filter.device != I.device:
            self.filter = self.filter.to(I.device)

        I_mean = F.conv2d(I, self.filter, padding=self.win//2)
        J_mean = F.conv2d(J, self.filter, padding=self.win//2)

        I_var = F.conv2d(I**2, self.filter, padding=self.win//2) - I_mean**2
        J_var = F.conv2d(J**2, self.filter, padding=self.win//2) - J_mean**2

        IJ_cov = F.conv2d(I * J, self.filter, padding=self.win//2) - I_mean * J_mean

        cc = IJ_cov / (torch.sqrt(I_var) * torch.sqrt(J_var) + self.eps)
        
        if return_map:
            # Return the full 2D map of correlation scores
            return torch.abs(cc)
        else:
            # Standard scalar loss
            return -torch.mean(torch.abs(cc))


class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.linear.in_features, 
                                             1 / self.linear.in_features)
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.linear.in_features) / self.omega_0, 
                                             np.sqrt(6 / self.linear.in_features) / self.omega_0)

    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))


class SIREN_Deform(nn.Module):
    def __init__(self, in_features=2, out_features=2, hidden_dim=64, num_layers=5):
        super().__init__()
        self.net = []
        self.net.append(SineLayer(in_features, hidden_dim, is_first=True))
        for _ in range(num_layers - 2):
            self.net.append(SineLayer(hidden_dim, hidden_dim))
        
        final_layer = nn.Linear(hidden_dim, out_features)
        with torch.no_grad():
            final_layer.weight.uniform_(-1e-5, 1e-5)
            final_layer.bias.zero_()

        self.net.append(final_layer)
        self.net = nn.Sequential(*self.net)

    def forward(self, coords):
        return self.net(coords)


# --- IDIR-style baseline inside registration.py (B + C + Step4 stochastic GNCC + bending) ---
class _StableStd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
        assert tensor.numel() > 1
        ctx.tensor = tensor.detach()
        res = torch.std(tensor).detach()
        ctx.result = res.detach()
        return res

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        tensor = ctx.tensor.detach()
        result = ctx.result.detach()
        e = 1e-6
        assert tensor.numel() > 1
        return (
            (2.0 / (tensor.numel() - 1.0))
            * (grad_output.detach() / (result.detach() * 2 + e))
            * (tensor.detach() - tensor.mean().detach())
        )


class _GlobalNCC(nn.Module):
    """Minimize negative global NCC over a batch of samples (IDIR-style)."""

    def forward(self, fixed: torch.Tensor, warped: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
        assert fixed.shape == warped.shape
        cc = ((fixed - fixed.mean()) * (warped - warped.mean())).mean()
        std = _StableStd.apply(fixed) * _StableStd.apply(warped)
        ncc = cc / (std + eps)
        return (-ncc).mean()


class _IDIRSiren(nn.Module):
    """
    IDIR Siren: hidden layers sin(omega * Wx), last layer linear.
    layers: [2,256,256,256,2], omega=32.
    """

    def __init__(self, layers: List[int], omega: float = 32.0, weight_init: bool = True):
        super().__init__()
        self.omega = float(omega)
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = torch.sin(self.omega * layer(x))
        return self.layers[-1](x)


def _jacobian_disp_wrt_coord_strict(coord: torch.Tensor, disp: torch.Tensor) -> torch.Tensor:
    """disp, coord: [N,2]. Returns J [N,2,2] with strict autograd."""
    rows = []
    for i in range(2):
        row = torch.autograd.grad(
            disp[:, i].sum(),
            coord,
            create_graph=True,
            retain_graph=True,
        )[0]
        rows.append(row)
    return torch.stack(rows, dim=1)  # [N,2,2]


def compute_bending_energy_2d_strict(
    coord: torch.Tensor, disp: torch.Tensor, batch_size: Optional[int] = None
) -> torch.Tensor:
    """
    Strict 2D bending: mean squared Frobenius norm of Hessian of displacement.
    No allow_unused / fallback.
    """
    n = coord.shape[0]
    bs = float(batch_size if batch_size is not None else n)
    jac = _jacobian_disp_wrt_coord_strict(coord, disp)  # [N,2,2]

    dx_xy = []
    dy_xy = []
    for i in range(2):
        dx = torch.autograd.grad(
            jac[:, i, 0].sum(),
            coord,
            create_graph=True,
            retain_graph=True,
        )[0]
        dy = torch.autograd.grad(
            jac[:, i, 1].sum(),
            coord,
            create_graph=True,
            retain_graph=True,
        )[0]
        dx_xy.append(dx)
        dy_xy.append(dy)

    dx_xy = torch.stack(dx_xy, dim=1)  # [N,2,2]
    dy_xy = torch.stack(dy_xy, dim=1)  # [N,2,2]
    hess_sq = torch.square(dx_xy) + torch.square(dy_xy)
    return hess_sq.mean() / bs


def optimize_alignment_new_lncc_idir_style(
    fixed_img: torch.Tensor,
    moving_img: torch.Tensor,
    *,
    steps: int = 2500,
    lr: float = 1e-5,
    alpha_bending: float = 10.0,
    coord_batch_size: int = 10000,
    omega: float = 32.0,
    return_drift: bool = False,
    seed: Optional[int] = None,
):
    """
    New baseline: B + C + Step4 (IDIR dynamics), implemented locally.
    - (B) no blur schedule (always raw intensities)
    - (C) IDIR Siren [2,256,256,256,2] with omega=32 init
    - Step4: stochastic coordinate batches, stochastic global NCC, strict 2D bending on same batch
    - No LNCC / smooth / fold losses

    fixed_img, moving_img: [1,1,H,W]
    """
    assert fixed_img.shape == moving_img.shape
    assert fixed_img.shape[0] == 1 and fixed_img.shape[1] == 1, "expects [1,1,H,W]"
    device = fixed_img.device
    dtype = fixed_img.dtype
    _, _, H, W = fixed_img.shape
    hw = H * W
    batch_coords = min(int(coord_batch_size), int(hw))

    y = torch.linspace(-1, 1, H, device=device, dtype=dtype)
    x = torch.linspace(-1, 1, W, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # [1,H,W,2]
    base_flat = base_grid.view(1, -1, 2).squeeze(0)  # [HW,2]

    net = _IDIRSiren([2, 256, 256, 256, 2], omega=float(omega), weight_init=True).to(
        device=device, dtype=dtype
    )
    opt = torch.optim.Adam(net.parameters(), lr=float(lr))
    ncc = _GlobalNCC().to(device=device, dtype=dtype)

    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(int(seed))

    net.train()
    with torch.enable_grad():
        for i in range(int(steps)):
            idx = torch.randint(0, hw, (batch_coords,), device=device, generator=gen)
            coord = base_flat[idx].clone().detach().requires_grad_(True)  # [N,2]
            disp = net(coord)  # [N,2]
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
            loss_bend = float(alpha_bending) * compute_bending_energy_2d_strict(
                coord, disp, batch_coords
            )
            loss = loss_ncc + loss_bend

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            if (i + 1) % 20 == 0 or i == 0:
                rho = i / max(int(steps) - 1, 1)
                print(
                    f"[NewLNCCIDIR] Step {i+1}/{steps} | ρ:{rho:.2f} | "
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


def compute_jacobian_matrix(input_coords, output):
    """Compute J = I + gradient(drift)"""
    # Requires output to have grad_fn
    grad_x = torch.autograd.grad(output[..., 0].sum(), input_coords, create_graph=True)[0]
    grad_y = torch.autograd.grad(output[..., 1].sum(), input_coords, create_graph=True)[0]
    
    # J = [[1+dx/dx, dx/dy], [dy/dx, 1+dy/dy]]
    # input_coords are normalized [-1, 1], we usually want pixel scale but normalized works for constraint
    J00 = 1.0 + grad_x[..., 0]
    J01 = grad_x[..., 1]
    J10 = grad_y[..., 0]
    J11 = 1.0 + grad_y[..., 1]
    
    return J00, J01, J10, J11


def compute_elastic_loss(input_coords, output):
    J00, J01, J10, J11 = compute_jacobian_matrix(input_coords, output)
    
    # 1. Determinant (Topology) - Must be > 0 to prevent folding
    detJ = J00 * J11 - J01 * J10
    # Penalize negative determinant heavily (Folding)
    loss_fold = torch.mean(F.relu(0.1 - detJ)) # Barrier at 0.1

    loss_stretch = torch.mean(F.relu(detJ - 5.0)) * 0.1
    
    # 2. Smoothness (Dirichlet Energy on deformation)
    # Penalize large gradients in the drift field
    # (dx/dx)^2 + (dx/dy)^2 + ...
    # We subtract 1 from diagonals because drift derivatives are (J - I)
    loss_smooth = torch.mean((J00-1)**2 + J01**2 + J10**2 + (J11-1)**2)
    
    loss_topology = loss_fold + loss_stretch

    return loss_smooth, loss_topology


# --- Prediction-map consistency alignment (objectness + UQ trust) ---
def _entropy_map(p, eps=1e-6):
    """Binary entropy H(p) for probability map [B,H,W,1]. Used for UQ trust."""
    p = p.clamp(eps, 1.0 - eps)
    return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))


def _kl_bern_bern(p, q, eps=1e-6):
    """KL(Bern(p) || Bern(q)) = p*log(p/q) + (1-p)*log((1-p)/(1-q)). [B,H,W,1]."""
    p = p.clamp(eps, 1.0 - eps)
    q = q.clamp(eps, 1.0 - eps)
    return p * (torch.log(p) - torch.log(q)) + (1.0 - p) * (torch.log(1.0 - p) - torch.log(1.0 - q))


def _edge_weight_map(image, device):
    """Sobel-based edge weight map (same as in optimize_alignment)."""
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device).float().view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=device).float().view(1, 1, 3, 3)
    grad_x = F.conv2d(image, sobel_x, padding=1)
    grad_y = F.conv2d(image, sobel_y, padding=1)
    edge_map = torch.sqrt(grad_x ** 2 + grad_y ** 2)
    w_map = F.avg_pool2d(edge_map, kernel_size=15, stride=1, padding=7)
    w_map = w_map / (w_map.mean() + 1e-8)
    return w_map.detach()


# --- SAHI: slice image into overlapping patches; patch output cell = s*s pixels in full image, s = 4*P/1024 ---
def _sahi_slice_patches(image, patch_size, overlap_ratio, model_input_size=1024):
    """
    Slice [1, C, H, W] into overlapping PxP patches. Each patch is resized to model_input_size for model.
    Returns list of (y_start, x_start, patch_tensor [1, C, model_input_size, model_input_size]).
    """
    _, C, H, W = image.shape
    stride = max(1, int(patch_size * (1.0 - overlap_ratio)))
    patches = []
    for y in range(0, H - patch_size + 1, stride):
        for x in range(0, W - patch_size + 1, stride):
            crop = image[:, :, y : y + patch_size, x : x + patch_size].clone()
            if patch_size != model_input_size:
                crop = F.interpolate(crop, size=(model_input_size, model_input_size), mode="bilinear", align_corners=False)
            patches.append((y, x, crop))
    return patches


def _compute_sahi_variance_map(patches_with_cls, full_size, patch_size, output_size=256, model_input_size=1024, device=None):
    """
    patches_with_cls: list of (y_start, x_start, cls_map) where cls_map [1, H_out, W_out, 1] (e.g. 256x256).
    full_size: full image side (1024).
    Returns U_var [1, output_size, output_size, 1], same grid as full-image prediction map (match H_U layout).
    Vectorized: O(num_patches * output_size^2) instead of O(output_size^4 * num_patches).
    """
    s = 4.0 * patch_size / model_input_size  # patch output cell side in full-image pixels
    num_patches = len(patches_with_cls)
    dtype = patches_with_cls[0][2].dtype
    sum_p = torch.zeros(output_size, output_size, num_patches, device=device, dtype=dtype)
    count_p = torch.zeros(output_size, output_size, num_patches, device=device, dtype=torch.long)
    for p, (y_start, x_start, cls_map) in enumerate(patches_with_cls):
        cls = cls_map[0, :, :, 0]  # [H_out, W_out]
        Hp, Wp = cls.shape[0], cls.shape[1]
        for iy in range(Hp):
            for ix in range(Wp):
                i = int((y_start + iy * s) // 4)
                j = int((x_start + ix * s) // 4)
                if 0 <= i < output_size and 0 <= j < output_size:
                    sum_p[i, j, p] += cls[iy, ix]
                    count_p[i, j, p] += 1
    # p_k[i,j,p] = sum_p/count_p where count_p>0; then variance over p for each (i,j)
    valid = count_p > 0
    count_p = count_p.clamp(min=1)
    p_k = sum_p / count_p.float()  # [output_size, output_size, num_patches]
    n_count = valid.sum(dim=2, keepdim=True).float()  # [O, O, 1], number of patches with data
    n_valid = n_count.clamp(min=1)
    mean_p = (p_k * valid.float()).sum(dim=2, keepdim=True) / n_valid
    var_p = ((p_k - mean_p) ** 2 * valid.float()).sum(dim=2, keepdim=True) / n_valid  # [O, O, 1]
    var_p[n_count <= 1] = 0.0
    U_var = var_p.unsqueeze(0)  # [1, O, O, 1]
    return U_var


def optimize_alignment_prediction_consistency(
    fixed_img,
    moving_img,
    model_under,
    model_over,
    steps=150,
    lr=1e-4,
    beta=1.0,
    tau=0.02,
    lambda_img_start=1.0,
    lambda_img_end=0.1,
    lambda_pred_start=0.1,
    lambda_pred_end=1.0,
    lambda_smooth=0.1,
    lambda_smooth_start=0.02,
    lambda_fold=100.0,
    use_sahi=False,
    patch_size=512,
    overlap_ratio=0.25,
    beta_v=10.0,
    return_drift=False,
    return_entropy=False,
    return_joint_uq=False,
):
    """
    Two-stage coarse→fine: linear schedule ρ(t)=t/(steps-1).
    Early: λ_img large, λ_pred small (LNCC coarse alignment).
    Late: λ_img small, λ_pred large (prediction consistency fine alignment).
    total_loss = λ_img(t)*L_img + λ_pred(t)*L_pred + λ_smooth*L_smooth + λ_fold*L_fold.

    return_joint_uq returns U_joint = beta*H_U + beta_v*U_var (SAHI required), shape [1,h,w,1] on detection grid.
    """
    B, C, H, W = fixed_img.shape
    device = fixed_img.device

    # ----- Precompute p_U; trust mask; LNCC setup (same as optimize_alignment) -----
    model_under.eval()
    model_over.eval()
    for p in model_under.parameters():
        p.requires_grad_(False)
    for p in model_over.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        img_U = torch.cat([fixed_img, fixed_img, fixed_img], dim=1)
        cls_U, _, _ = model_under(img_U)
        p_U = cls_U.detach()
        H_U = _entropy_map(p_U)
        U_var_ret = None
        if use_sahi:
            patches = _sahi_slice_patches(fixed_img, patch_size, overlap_ratio, model_input_size=1024)
            patches_with_cls = []
            for y_st, x_st, patch_crop in patches:
                patch_3ch = torch.cat([patch_crop, patch_crop, patch_crop], dim=1).to(device)
                cls_p, _, _ = model_under(patch_3ch)
                patches_with_cls.append((y_st, x_st, cls_p.detach()))
            out_h, out_w = cls_U.shape[1], cls_U.shape[2]
            U_var = _compute_sahi_variance_map(
                patches_with_cls, full_size=W, patch_size=patch_size,
                output_size=out_h, model_input_size=1024, device=device,
            )
            U_var_ret = U_var.detach()
            w_U = ((p_U > tau).float() * torch.exp(-beta * H_U - beta_v * U_var)).detach()
            if w_U.sum() < 1.0:
                w_U = torch.exp(-beta * H_U).detach()
        else:
            w_U = ((p_U > tau).float() * torch.exp(-beta * H_U)).detach()
            if w_U.sum() < 1.0:
                w_U = torch.exp(-beta * H_U).detach()

    if return_joint_uq and not use_sahi:
        raise ValueError("return_joint_uq requires use_sahi=True (needs U_var)")

    weight_map_sharp = _edge_weight_map(fixed_img, device)
    criterion_lncc_sharp = LocalNormalizedCrossCorrelation(window_size=9).to(device)
    criterion_lncc_blur = LocalNormalizedCrossCorrelation(window_size=41).to(device)
    max_sigma = 10.0
    min_sigma = 0.0

    aligner = SIREN_Deform(in_features=2, out_features=2).to(device)
    optimizer = torch.optim.Adam(aligner.parameters(), lr=lr)
    y = torch.linspace(-1, 1, H, device=device)
    x = torch.linspace(-1, 1, W, device=device)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
    coords_flat = base_grid.view(1, -1, 2)

    aligner.train()
    with torch.enable_grad():
        for i in range(steps):
            optimizer.zero_grad()
            drift_flat = aligner(coords_flat)
            drift_grid = drift_flat.view(1, H, W, 2)
            sampling_grid = base_grid + drift_grid
            warped_moving = F.grid_sample(
                moving_img, sampling_grid, align_corners=True, padding_mode="reflection"
            )

            # L_img: LNCC with blur→sharp (same schedule as optimize_alignment)
            progress_sigma = min(1.0, i / (steps * 0.7))
            current_sigma = max_sigma + (min_sigma - max_sigma) * progress_sigma
            if current_sigma > 0.5:
                smoother = GaussianSmoothing(1, kernel_size=41, sigma=current_sigma, device=device)
                curr_fixed = smoother(fixed_img)
                curr_warped = smoother(warped_moving)
                cc_map = criterion_lncc_blur(curr_fixed, curr_warped, return_map=True)
                weight_map_curr = _edge_weight_map(curr_fixed, device)
            else:
                curr_fixed = fixed_img
                curr_warped = warped_moving
                cc_map = criterion_lncc_sharp(curr_fixed, curr_warped, return_map=True)
                weight_map_curr = weight_map_sharp
            loss_img = -torch.mean(cc_map * weight_map_curr)

            # L_pred: prediction consistency (fine)
            img_O = torch.cat([warped_moving, warped_moving, warped_moving], dim=1)
            cls_O, _, _ = model_over(img_O)
            p_O = cls_O
            H_O = _entropy_map(p_O)
            w = w_U * torch.exp(-beta * H_O.detach())
            kl_per_pixel = _kl_bern_bern(p_U, p_O)
            w_sum = w.sum() + 1e-8
            loss_pred = (w * kl_per_pixel).sum() / w_sum

            # SIREN regularization
            idx = torch.randperm(H * W, device=device)[:2048]
            coords_subset = coords_flat[:, idx, :].clone().detach().requires_grad_(True)
            drift_subset = aligner(coords_subset)
            loss_smooth, loss_fold = compute_elastic_loss(coords_subset, drift_subset)

            # Linear schedule ρ(t) = t / (steps-1)
            rho = i / max(steps - 1, 1)
            lam_img = (1.0 - rho) * lambda_img_start + rho * lambda_img_end
            lam_pred = (1.0 - rho) * lambda_pred_start + rho * lambda_pred_end
            lambda_smooth_current = lambda_smooth_start + (lambda_smooth - lambda_smooth_start) * rho

            total_loss = lam_img * loss_img + lam_pred * loss_pred + lambda_smooth_current * loss_smooth + lambda_fold * loss_fold
            total_loss.backward()
            optimizer.step()

            if (i + 1) % 20 == 0 or i == 0:
                print(
                    f"[PredConsist] Step {i+1}/{steps} | σ:{current_sigma:.1f} ρ:{rho:.2f} | λimg:{lam_img:.2f} λpred:{lam_pred:.2f} | "
                    f"L_img:{loss_img.item():.4f} L_pred:{loss_pred.item():.4f} | Smooth:{loss_smooth.item():.4f}"
                )

    with torch.no_grad():
        final_drift = aligner(coords_flat).view(1, H, W, 2)
        final_grid = base_grid + final_drift
        final_warped = F.grid_sample(
            moving_img, final_grid, align_corners=True, padding_mode="reflection"
        )
        H_O_final = None
        if return_entropy:
            img_O_final = torch.cat([final_warped, final_warped, final_warped], dim=1)
            cls_O_final, _, _ = model_over(img_O_final)
            H_O_final = _entropy_map(cls_O_final)

        U_joint = None
        if return_joint_uq:
            # U_var_ret is set when use_sahi=True
            U_joint = beta * H_U + beta_v * U_var_ret

        if not return_drift and not return_entropy and not return_joint_uq:
            return final_warped

        parts = [final_warped]
        if return_drift:
            parts.append(final_drift)
        if return_entropy:
            parts.extend([H_U, H_O_final])
        if return_joint_uq:
            parts.append(U_joint)
        return tuple(parts)


def optimize_alignment_prediction_consistency_idir_step4(
    fixed_img,
    moving_img,
    model_under,
    model_over,
    steps=150,
    lr=1e-4,
    beta=1.0,
    tau=0.02,
    lambda_img_start=1.0,
    lambda_img_end=0.1,
    lambda_pred_start=0.1,
    lambda_pred_end=1.0,
    use_sahi=False,
    patch_size=512,
    overlap_ratio=0.25,
    beta_v=10.0,
    return_drift=False,
    return_entropy=False,
    return_joint_uq=False,
    *,
    alpha_bending: float = 10.0,
    coord_batch_size: int = 10000,
    omega: float = 32.0,
    seed: Optional[int] = None,
):
    """
    Same trust / SAHI precompute as optimize_alignment_prediction_consistency, but the training loop
    follows IDIR Step4-style dynamics on a coordinate batch:
    - stochastic global NCC on sampled intensities (no blur schedule)
    - strict 2D bending on the same batch
    - plus loss_pred (KL) with the same linear schedules as prediction_consistency

    No elastic (smooth/fold) regularizer — bending only, matching the main IDIR table setup.
    """
    B, C, H, W = fixed_img.shape
    device = fixed_img.device
    dtype = fixed_img.dtype

    model_under.eval()
    model_over.eval()
    for p in model_under.parameters():
        p.requires_grad_(False)
    for p in model_over.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        img_U = torch.cat([fixed_img, fixed_img, fixed_img], dim=1)
        cls_U, _, _ = model_under(img_U)
        p_U = cls_U.detach()
        H_U = _entropy_map(p_U)
        U_var_ret = None
        if use_sahi:
            patches = _sahi_slice_patches(
                fixed_img, patch_size, overlap_ratio, model_input_size=1024
            )
            patches_with_cls = []
            for y_st, x_st, patch_crop in patches:
                patch_3ch = torch.cat([patch_crop, patch_crop, patch_crop], dim=1).to(device)
                cls_p, _, _ = model_under(patch_3ch)
                patches_with_cls.append((y_st, x_st, cls_p.detach()))
            out_h, out_w = cls_U.shape[1], cls_U.shape[2]
            U_var = _compute_sahi_variance_map(
                patches_with_cls,
                full_size=W,
                patch_size=patch_size,
                output_size=out_h,
                model_input_size=1024,
                device=device,
            )
            U_var_ret = U_var.detach()
            w_U = ((p_U > tau).float() * torch.exp(-beta * H_U - beta_v * U_var)).detach()
            if w_U.sum() < 1.0:
                w_U = torch.exp(-beta * H_U).detach()
        else:
            w_U = ((p_U > tau).float() * torch.exp(-beta * H_U)).detach()
            if w_U.sum() < 1.0:
                w_U = torch.exp(-beta * H_U).detach()

    if return_joint_uq and not use_sahi:
        raise ValueError("return_joint_uq requires use_sahi=True (needs U_var)")

    hw = H * W
    batch_coords = min(int(coord_batch_size), int(hw))

    y = torch.linspace(-1, 1, H, device=device, dtype=dtype)
    x = torch.linspace(-1, 1, W, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
    base_flat = base_grid.view(1, -1, 2).squeeze(0)

    net = _IDIRSiren([2, 256, 256, 256, 2], omega=float(omega), weight_init=True).to(
        device=device, dtype=dtype
    )
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    ncc = _GlobalNCC().to(device=device, dtype=dtype)

    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(int(seed))

    net.train()
    with torch.enable_grad():
        for i in range(steps):
            optimizer.zero_grad(set_to_none=True)

            drift_flat = net(base_flat.unsqueeze(0)).view(1, H, W, 2)
            sampling_grid = (base_grid + drift_flat).clamp(-1.0, 1.0)
            warped_moving = F.grid_sample(
                moving_img, sampling_grid, align_corners=True, padding_mode="reflection"
            )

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
            loss_img = ncc(i_f, i_m)
            loss_bend = float(alpha_bending) * compute_bending_energy_2d_strict(
                coord, disp, batch_coords
            )

            img_O = torch.cat([warped_moving, warped_moving, warped_moving], dim=1)
            cls_O, _, _ = model_over(img_O)
            p_O = cls_O
            H_O = _entropy_map(p_O)
            w = w_U * torch.exp(-beta * H_O.detach())
            kl_per_pixel = _kl_bern_bern(p_U, p_O)
            w_sum = w.sum() + 1e-8
            loss_pred = (w * kl_per_pixel).sum() / w_sum

            rho = i / max(steps - 1, 1)
            lam_img = (1.0 - rho) * lambda_img_start + rho * lambda_img_end
            lam_pred = (1.0 - rho) * lambda_pred_start + rho * lambda_pred_end
            total_loss = lam_img * (loss_img + loss_bend) + lam_pred * loss_pred
            total_loss.backward()
            optimizer.step()

            if (i + 1) % 20 == 0 or i == 0:
                print(
                    f"[PredConsistIDIR] Step {i+1}/{steps} | ρ:{rho:.2f} | λimg:{lam_img:.2f} λpred:{lam_pred:.2f} | "
                    f"GNCC:{loss_img.item():.4f} Bend:{loss_bend.item():.4e} L_pred:{loss_pred.item():.4f}"
                )

    net.eval()
    with torch.no_grad():
        drift_flat = net(base_flat.unsqueeze(0)).view(1, H, W, 2)
        final_drift = drift_flat
        final_grid = (base_grid + final_drift).clamp(-1.0, 1.0)
        final_warped = F.grid_sample(
            moving_img, final_grid, align_corners=True, padding_mode="reflection"
        )
        H_O_final = None
        if return_entropy:
            img_O_final = torch.cat([final_warped, final_warped, final_warped], dim=1)
            cls_O_final, _, _ = model_over(img_O_final)
            H_O_final = _entropy_map(cls_O_final)

        U_joint = None
        if return_joint_uq:
            U_joint = beta * H_U + beta_v * U_var_ret

        if not return_drift and not return_entropy and not return_joint_uq:
            return final_warped

        parts = [final_warped]
        if return_drift:
            parts.append(final_drift)
        if return_entropy:
            parts.extend([H_U, H_O_final])
        if return_joint_uq:
            parts.append(U_joint)
        return tuple(parts)


def optimize_alignment(fixed_img, moving_img, steps=100, lr=1e-4, lambda_smooth=0.1, lambda_smooth_start=0.02, lambda_fold=100.0, return_drift=False):
    """
    LNCC-based alignment. Smooth/fold weights use the same schedule as
    optimize_alignment_prediction_consistency for fair comparison: rho = t/(steps-1),
    lambda_smooth_current = lambda_smooth_start + (lambda_smooth - lambda_smooth_start) * rho.
    """
    B, C, H, W = fixed_img.shape
    device = fixed_img.device

    # Use Sobel filters to find edges in the Fixed Image
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device).float().view(1,1,3,3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=device).float().view(1,1,3,3)

    def get_weight_map(image):
            grad_x = F.conv2d(image, sobel_x, padding=1)
            grad_y = F.conv2d(image, sobel_y, padding=1)
            edge_map = torch.sqrt(grad_x**2 + grad_y**2)
            w_map = F.avg_pool2d(edge_map, kernel_size=15, stride=1, padding=7)
            w_map = w_map / (w_map.mean() + 1e-8)
            return w_map.detach()

    weight_map_sharp = get_weight_map(fixed_img)

    criterion_blur = LocalNormalizedCrossCorrelation(window_size=41).to(device)
    criterion_sharp = LocalNormalizedCrossCorrelation(window_size=9).to(device)

    aligner = SIREN_Deform(in_features=2, out_features=2).to(device)
    optimizer = torch.optim.Adam(aligner.parameters(), lr=lr)
    #criterion = LocalNormalizedCrossCorrelation(window_size=21).to(device)

    # Grid Setup
    y = torch.linspace(-1, 1, H, device=device)
    x = torch.linspace(-1, 1, W, device=device)
    grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
    base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
    coords_flat = base_grid.view(1, -1, 2)

    max_sigma = 10.0  # Start very blurry
    min_sigma = 0.0   # End sharp

    aligner.train()
    with torch.enable_grad():
        for i in range(steps):
            optimizer.zero_grad()
            progress = min(1.0, i / (steps * 0.7))
            current_sigma = max_sigma + (min_sigma - max_sigma) * progress

            if current_sigma > 0.5:
                # 1. Blur the images
                smoother = GaussianSmoothing(1, kernel_size=41, sigma=current_sigma, device=device)
                curr_fixed = smoother(fixed_img)
                curr_moving = smoother(moving_img)

                curr_weight_map = get_weight_map(curr_fixed)

                criterion = criterion_blur
            else:
                # Sharp Phase
                curr_fixed = fixed_img
                curr_moving = moving_img

                curr_weight_map = weight_map_sharp

                criterion = criterion_sharp
                           
            # A. Warp Full Image (Pixel LNCC)
            drift_flat = aligner(coords_flat)
            drift_grid = drift_flat.view(1, H, W, 2)
            sampling_grid = base_grid + drift_grid
            
            # Grid sample expects (x, y), check if meshgrid is (y, x) or (x, y)
            # Using [..., [1, 0]] flips last dim if needed. 
            warped_moving = F.grid_sample(curr_moving, sampling_grid,
                                          align_corners=True,
                                          padding_mode='reflection')
            
            cc_map = criterion(curr_fixed, warped_moving, return_map=True)
            loss_lncc = -torch.mean(cc_map * curr_weight_map)

            #loss_lncc = criterion(fixed_img, warped_moving)
            
            # B. Regularization (Random Subset)
            idx = torch.randperm(H*W, device=device)[:2048]
            coords_subset = coords_flat[:, idx, :].clone().detach().requires_grad_(True)
            drift_subset = aligner(coords_subset)

            loss_smooth, loss_fold = compute_elastic_loss(coords_subset, drift_subset)
            # Same schedule as prediction_consistency: rho = t/(steps-1), smooth ramps from start to end
            rho = i / max(steps - 1, 1)
            lambda_smooth_current = lambda_smooth_start + (lambda_smooth - lambda_smooth_start) * rho

            total_loss = loss_lncc + lambda_smooth_current * loss_smooth + lambda_fold * loss_fold
            '''
            grad_drift = torch.autograd.grad(drift_subset, coords_subset, 
                                             grad_outputs=torch.ones_like(drift_subset), 
                                             create_graph=True)[0]

            loss_reg = torch.mean(grad_drift**2)

            # Total Loss
            total_loss = loss_lncc + 10 * loss_reg
            '''
            total_loss.backward()
            optimizer.step()

            if (i + 1) % 10 == 0 or i == 0:
                # Convert LNCC loss back to Correlation (0 to 1) for readability
                correlation = -loss_lncc.item()
                '''
                print(f"[Align] Step {i+1}/{steps} | Total: {total_loss.item():.4f} | "
                      f"Corr: {correlation:.4f} | Reg: {loss_reg.item():.6f}")
                '''
                print(f"[Align] Step {i+1}/{steps} | Sig: {current_sigma:.1f} | "
                      f"Corr: {-loss_lncc.item():.4f} | λ_smooth: {lambda_smooth_current:.3f} | Fold: {loss_fold.item():.6f}")

    # Final Inference
    with torch.no_grad():
        final_drift = aligner(coords_flat).view(1, H, W, 2)
        final_grid = base_grid + final_drift
        final_warped = F.grid_sample(moving_img, final_grid, align_corners=True, padding_mode='reflection')
    if return_drift:
        return (final_warped, final_drift)
    return final_warped

