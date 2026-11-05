"""
Train VoxelMorph2D for baseline alignment. Uses same composite data as eval (fixed=ch1, moving=ch2).
Loss: MSE(fixed, warp(moving)) + optional smoothness on flow. Saves checkpoint for --voxelmorph_model_path.

Usage (run from src/):
  python train_voxelmorph.py --data_dir ../data/composite --imgsz 1024 --epochs 50 --out ../logs/voxelmorph.pth
  python train_voxelmorph.py --data_dir ../data/focal/composite_misaligned --imgsz 1024 --epochs 30 --out ../logs/voxelmorph_focal.pth
"""
import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, ToTensor, Normalize, Resize

from dataset import CavityDataset
from utils import compute_mean_std
from baselines import VoxelMorph2D


def custom_collate(batch):
    images = torch.stack([b[0] for b in batch])
    _targets = [b[1] for b in batch]
    return images, _targets


def smoothness_loss(flow: torch.Tensor) -> torch.Tensor:
    """L1 on flow gradients to encourage smooth field."""
    dx = flow[:, :, :, 1:] - flow[:, :, :, :-1]
    dy = flow[:, :, 1:, :] - flow[:, :, :-1, :]
    return dx.abs().mean() + dy.abs().mean()


def main():
    p = argparse.ArgumentParser(description="Train VoxelMorph2D for alignment baseline")
    p.add_argument("--data_dir", type=str, required=True,
                   help="Composite dataset root (e.g. ../data/composite or ../data/focal/composite_misaligned)")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lambda_smooth", type=float, default=0.01, help="Weight for flow smoothness")
    p.add_argument("--out", type=str, default="../logs/voxelmorph.pth", help="Output checkpoint path")
    p.add_argument("--num_workers", type=int, default=4)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_image_dir = Path(args.data_dir) / "train" / "images"
    train_label_dir = Path(args.data_dir) / "train" / "labels"
    if not train_image_dir.exists():
        raise FileNotFoundError(f"Train images not found: {train_image_dir}")
    mean, std = compute_mean_std(str(train_image_dir))
    transform = Compose([
        Resize(args.imgsz),
        ToTensor(),
        Normalize(mean=[0, mean[1], mean[2]], std=[1, std[1], std[2]]),
    ])
    dataset = CavityDataset(
        str(train_image_dir),
        str(train_label_dir),
        transform=transform,
        output_size=256,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=custom_collate,
    )

    net = VoxelMorph2D(in_channels=2, out_channels=2).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for epoch in range(args.epochs):
        net.train()
        total_loss = 0.0
        n_batches = 0
        for images, _ in loader:
            images = images.to(device)
            fixed = images[:, 1:2]
            moving = images[:, 2:3]
            B, _, H, W = fixed.shape
            opt.zero_grad()
            flow = net(torch.cat([fixed, moving], dim=1))
            scale_x, scale_y = 2.0 / W, 2.0 / H
            drift = torch.zeros(B, H, W, 2, device=device)
            drift[..., 0] = flow[:, 0] * scale_x
            drift[..., 1] = flow[:, 1] * scale_y
            y = torch.linspace(-1, 1, H, device=device)
            x = torch.linspace(-1, 1, W, device=device)
            grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
            base = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
            grid = base + drift
            warped = F.grid_sample(moving, grid, align_corners=True, padding_mode="reflection")
            loss_mse = F.mse_loss(fixed, warped)
            loss_smooth = smoothness_loss(flow)
            loss = loss_mse + args.lambda_smooth * loss_smooth
            loss.backward()
            opt.step()
            total_loss += loss.item()
            n_batches += 1
        avg = total_loss / max(n_batches, 1)
        print(f"Epoch {epoch+1}/{args.epochs}  loss={avg:.6f}")
    torch.save({"model_state_dict": net.state_dict()}, args.out)
    print(f"Saved -> {args.out}")
    print("Then run eval with: --alignment_method voxelmorph --voxelmorph_model_path", args.out)


if __name__ == "__main__":
    main()
