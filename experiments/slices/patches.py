"""
Spatial tokens: a grid of small intensity decoders per slice.

Each slice is split into grid x grid patches over its two in-plane axes
(np.array_split, so patch sizes differ by at most a voxel), and every patch
gets its own narrow decoder (decoder width slices.patch_width) fitted on that
patch's pixels only. Patches keep the slice's own coordinates -- the frozen
encoder sees exactly the points it sees for the whole-slice decoder -- and
every patch decoder starts from one shared initial decoder, so all tokens
live in one weight space. The patch's place in the slice reaches the learner
through its (row, col) position, not through its weights.

All patch decoders of a volume are fitted together: the encoder features are
computed once, the decoders run batched (torch.func.vmap over run_head), and
the loss is the sum of each patch's own mean squared error, so with Adam(W)
every decoder follows exactly the steps it would take alone. Each step uses
all of a patch's pixels (patches are small). Steps, optimizer and scheduler
are those of the slice decoders.

Cached per (case, modality) in <cache>/patch_decoders_g<grid>_w<width>/:
{"ks": slice indices, "tokens": (n_slices, grid^2, numel), "psnr": volume PSNR}.
"""
import os
from pathlib import Path

import numpy as np
import torch

from experiments.hypernet.model import encode, run_head
from sdf.coordinates import get_3d_coordinates
from training.train_loop import build_optimizer, build_scheduler


def patch_indices(shape: tuple, axis: int, grid: int) -> list:
    """grid^2 flat (C-order over shape) index tensors, row-major over the two
    in-plane axes of a slice of shape (size 1 along axis)."""
    in_plane = [a for a in range(3) if a != axis]
    flat = np.arange(int(np.prod(shape))).reshape(shape)
    flat = np.moveaxis(flat, (in_plane[0], in_plane[1], axis), (0, 1, 2))[..., 0]
    out = []
    for rows in np.array_split(np.arange(flat.shape[0]), grid):
        for cols in np.array_split(np.arange(flat.shape[1]), grid):
            if not len(rows) or not len(cols):
                raise SystemExit(f"A slice of shape {shape} is too small for a {grid} x {grid} patch grid.")
            out.append(torch.from_numpy(flat[np.ix_(rows, cols)].ravel()))
    return out


def grid_positions(grid: int) -> torch.Tensor:
    """(grid^2, 2) relative (row, col) of each patch in [0, 1], row-major."""
    r = torch.arange(grid, dtype=torch.float32) / max(grid - 1, 1)
    return torch.stack(torch.meshgrid(r, r, indexing="ij"), dim=-1).reshape(-1, 2)


def fit_patch_decoders(model, init: list, features: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor,
                       steps: int, optimizer_cfg: dict, scheduler_cfg: dict) -> tuple:
    """
    Fit B decoders of model.decoder[0]'s shape at once.
    init: starting parameters (HeadLayout order); features (B, n, F) encoder
    outputs; targets (B, n, C); mask (B, n) True at real points (patches are
    padded to n). Returns ((B, numel) flat decoders, (B,) final MSE).
    """
    head = model.decoder[0]
    params = [p.detach().to(features.device).unsqueeze(0).repeat(len(features), *[1] * p.ndim)
              .requires_grad_(True) for p in init]
    optimizer = build_optimizer(params, optimizer_cfg)
    scheduler = build_scheduler(optimizer, scheduler_cfg, steps)
    batched = torch.func.vmap(lambda ps, x: run_head(head, ps, x))
    weight = mask.float() / mask.sum(1, keepdim=True)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        err = ((batched(params, features) - targets) ** 2).mean(-1)
        (err * weight).sum().backward()                # sum over decoders of each one's mean
        optimizer.step()
        scheduler.step()
    with torch.no_grad():
        mse = (((batched(params, features) - targets) ** 2).mean(-1) * weight).sum(1)
    return torch.cat([p.detach().reshape(len(features), -1) for p in params], 1).cpu(), mse.cpu()


def volume_patch_tokens(model, init: list, case: dict, m: int, axis: int, grid: int, spacing_mm: tuple,
                        steps: int, optimizer_cfg: dict, scheduler_cfg: dict, device) -> dict:
    """Fit every slice's patch decoders for modality m of one loaded slice case
    -> {"ks", "tokens" (n_slices, grid^2, numel), "psnr"}."""
    ks = sorted(case["slices"])
    feats, targets, sizes = [], [], []
    with torch.no_grad():
        for k in ks:
            sl = case["slices"][k]
            f = encode(model, get_3d_coordinates(sl["shape"], spacing_mm, device).coords)
            image = sl["image"][:, m:m + 1].float().to(device)
            for idx in patch_indices(sl["shape"], axis, grid):
                idx = idx.to(device)
                feats.append(f[idx])
                targets.append(image[idx])
                sizes.append(len(idx))
    n = max(sizes)
    pad = lambda xs: torch.stack([torch.cat([x, x.new_zeros(n - len(x), x.shape[1])]) for x in xs])
    mask = torch.arange(n, device=device)[None] < torch.tensor(sizes, device=device)[:, None]
    flat, mse = fit_patch_decoders(model, init, pad(feats), pad(targets), mask, steps, optimizer_cfg,
                                   scheduler_cfg)
    image = torch.cat([case["slices"][k]["image"][:, m] for k in ks]).float()
    total_mse = float((mse * torch.tensor(sizes)).sum() / sum(sizes))
    psnr = float(10 * np.log10(float(image.max() - image.min()) ** 2 / max(total_mse, 1e-12)))
    return {"ks": ks, "tokens": flat.reshape(len(ks), grid * grid, -1), "psnr": psnr}


def cached_patch_tokens(directory: Path, key: str, ks: list, fit) -> dict:
    """The saved patch tokens under key if they cover slices ks, else fit()'s,
    saved. A file that cannot be read (e.g. cut short by a killed job) is
    refitted. Saves go to a temporary file renamed into place, so an
    interrupted save never leaves a partial file under the real name."""
    path = Path(directory) / f"patches_{key.replace('/', '__')}.pt"
    if path.exists():
        try:
            saved = torch.load(path, map_location="cpu", weights_only=False)
            if set(ks) <= set(saved["ks"]):
                return saved
        except Exception as error:
            print(f"  {path.name} is unreadable ({type(error).__name__}: {error}); refitting it")
    saved = fit()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(saved, partial)
    os.replace(partial, path)
    return saved
