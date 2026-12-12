"""
Overlays of predicted and ground-truth masks on the original images.

Reads the masks a slice-pilot run saved with --save_masks (experiments/slices/
run_slices.py): for each scored test input, the predicted masks on the
original label file's grid -- the masks the native Dice scored -- written with
that file's header. Each is shown over the original MSD image with the
original annotation:

  ground truth  green outline
  prediction    magenta outline        (--fill also shades both)

Per input, one PNG: a row of slices along --axis through the structure, image
alone on top and with the outlines below, titled with the native Dice per
label (recomputed from these masks, so it matches results.csv). Also an
overview.png of every input, worst first, and overlays.csv of the Dice values.

For a viewer, per input <name>_overlay.nii.gz: one label map comparing the two,
on the original label file's grid and header (same spacing, orientation and
origin as imagesTr / labelsTr), with per structure
  missed (ground truth only)  green
  extra (prediction only)     magenta
  agree (both)                yellow
and overlay_labels.txt naming and colouring those labels. In ITK-SNAP: open
imagesTr/<case>.nii.gz as the main image, Segmentation > Open Segmentation the
_overlay file, then Segmentation > Import Label Descriptions overlay_labels.txt.
The predicted masks alone (masks/<point>/<method>/) open the same way.

Usage:
  python -m experiments.slices.run_slices ... --out_dir results/slices/vis --save_masks
  python -m experiments.visualize_overlays --run results/slices/vis --method transformer \\
      [--point cases1_stride1] [--slices 8] [--fill] [--cases hippocampus_004 ...]
"""
import argparse
import csv
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np

GT_COLOR, PRED_COLOR = "#00e676", "#ff40ff"          # green / magenta: distinct for most colour vision


def mask_name(input_id: str) -> str:
    return input_id.replace("/", "__")


def write_masks(directory: Path, input_id: str, native_masks: np.ndarray, sdf_case: dict) -> None:
    """Save one input's predicted (D, H, W, K) masks on the original label grid,
    with the original label file's header: a label map (<name>.nii.gz, label
    ids for single-label groups, else k + 1) and, when groups are not single
    labels (so a label map cannot hold overlaps), every channel
    (<name>_channels.nii.gz)."""
    from experiments.visualize_sdf_fit import save_nifti
    from training.sdf_fit import group_label_values, masks_to_label_map

    header, groups = sdf_case["native"]["header"], sdf_case["groups"]
    name = mask_name(input_id)
    save_nifti(masks_to_label_map(native_masks, group_label_values(groups)), None,
               Path(directory) / f"{name}.nii.gz", header=header)
    if any(len(g) > 1 for g in groups):
        save_nifti(native_masks.astype(np.uint8), None, Path(directory) / f"{name}_channels.nii.gz",
                   header=header)


def predicted_channels(path: Path, groups: list) -> np.ndarray:
    """(D, H, W, K) bool from write_masks' files."""
    if any(len(g) > 1 for g in groups):
        return np.asarray(nib.load(str(path).replace(".nii.gz", "_channels.nii.gz")).dataobj) > 0
    label_map = np.rint(np.asarray(nib.load(str(path)).dataobj)).astype(np.int64)
    return np.stack([label_map == g[0] for g in groups], axis=-1)


def pick_slices(region: np.ndarray, axis: int, n: int) -> list:
    """n indices along axis, spread evenly over the slices region touches
    (the middle n if it is empty)."""
    other = tuple(a for a in range(3) if a != axis)
    hit = np.flatnonzero(region.any(axis=other))
    size = region.shape[axis]
    lo, hi = (hit[0], hit[-1]) if len(hit) else (max(size // 2 - n // 2, 0), min(size // 2 + n // 2, size - 1))
    return sorted({int(round(v)) for v in np.linspace(lo, hi, min(n, hi - lo + 1))})


def plane(volume: np.ndarray, axis: int, k: int) -> np.ndarray:
    """The 2D slice, transposed for imshow(origin="lower")."""
    return np.take(volume, k, axis=axis).T


def draw(ax, image, gt, pred, window, aspect, fill, outline=True):
    """Image with ground-truth and predicted outlines (and shading) per channel."""
    from matplotlib.colors import to_rgba

    ax.imshow(image, cmap="gray", vmin=window[0], vmax=window[1], origin="lower",
              interpolation="nearest", aspect=aspect)
    if outline:
        for masks, color in ((gt, GT_COLOR), (pred, PRED_COLOR)):
            for k in range(masks.shape[-1]):
                m = masks[..., k]
                if fill and m.any():
                    shade = np.zeros(m.shape + (4,))
                    shade[m] = to_rgba(color, 0.3)
                    ax.imshow(shade, origin="lower", interpolation="nearest", aspect=aspect)
                if m.any() and not m.all():
                    ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=1.1)
    ax.set_xticks([])
    ax.set_yticks([])


OVERLAY_KINDS = (("missed (ground truth only)", (0, 230, 118)),
                 ("extra (prediction only)", (255, 64, 255)),
                 ("agree", (255, 214, 0)))


def overlay_map(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """(D, H, W, K) bool pair -> (D, H, W) uint8: structure k is 3k + 1 where
    only the ground truth has it, 3k + 2 where only the prediction does, 3k + 3
    where both do. Later structures paint over earlier ones where they overlap."""
    out = np.zeros(gt.shape[:3], dtype=np.uint8)
    for k in range(gt.shape[-1]):
        g, p = gt[..., k], pred[..., k]
        out[g & ~p], out[p & ~g], out[g & p] = 3 * k + 1, 3 * k + 2, 3 * k + 3
    return out


def write_label_descriptions(path: Path, names: list) -> None:
    """ITK-SNAP label description file for overlay_map's values; structures
    after the first get darker shades."""
    lines = ['0 0 0 0 0 0 0 "Clear Label"']
    for k, name in enumerate(names):
        shade = 1.0 / (1 + 0.6 * k)
        for i, (kind, rgb) in enumerate(OVERLAY_KINDS):
            r, g, b = (int(round(c * shade)) for c in rgb)
            lines.append(f'{3 * k + i + 1} {r} {g} {b} 1 1 1 "{name} {kind}"')
    Path(path).write_text("\n".join(lines) + "\n")


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """NaN when the label is absent from the ground truth, as in results.csv."""
    from utils.metrics import dice_score
    return float("nan") if not gt.any() else dice_score(pred, gt)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, help="A slice-pilot --out_dir run with --save_masks")
    parser.add_argument("--method", default="transformer")
    parser.add_argument("--point", default=None, help="Default: the run's only point with masks of --method")
    parser.add_argument("--data_root", default=None, help="Override the run's data.root")
    parser.add_argument("--axis", type=int, default=2, help="Array axis of the original image to slice")
    parser.add_argument("--slices", type=int, default=8, help="Slices per input")
    parser.add_argument("--fill", action="store_true", help="Shade the masks as well as outlining them")
    parser.add_argument("--cases", nargs="+", default=None, help="Only inputs whose id contains one of these")
    parser.add_argument("--out", default=None, help="Default: <run>/overlays/<point>/<method>")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from data.msd import load_tasks, resolve_label_groups
    from experiments.visualize_sdf_fit import save_nifti
    from sdf.targets import build_channel_masks
    from training.sdf_fit import group_names

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    data_cfg = {**cfg["data"], **({"root": args.data_root} if args.data_root else {})}
    points = sorted(p.parent.name for p in (run / "masks").glob(f"*/{args.method}") if p.is_dir())
    if not points:
        raise SystemExit(f"No masks of {args.method!r} in {run / 'masks'}; run run_slices.py with --save_masks.")
    point = args.point or (points[0] if len(points) == 1 else None)
    if point not in points:
        raise SystemExit(f"Choose --point from {points}.")
    mask_dir = run / "masks" / point / args.method
    out = Path(args.out) if args.out else run / "overlays" / point / args.method
    out.mkdir(parents=True, exist_ok=True)

    tasks = {t.name: t for t in load_tasks(data_cfg)}
    entries = {c["case_id"]: c for t in tasks.values() for c in t.cases}
    files = sorted(f for f in mask_dir.glob("*.nii.gz") if not f.name.endswith("_channels.nii.gz"))
    if args.cases:
        files = [f for f in files if any(c in f.name for c in args.cases)]
    legend = [Line2D([], [], color=GT_COLOR, lw=2, label="ground truth"),
              Line2D([], [], color=PRED_COLOR, lw=2, label=f"prediction ({args.method})")]

    rows, tiles = [], []
    for n, path in enumerate(files, 1):
        parts = path.name[:-len(".nii.gz")].split("__")
        case_id, modality = "/".join(parts[:2]), (parts[2] if len(parts) > 2 else None)
        entry, task = entries[case_id], tasks[case_id.split("/")[0]]
        groups = resolve_label_groups(cfg["sdf"]["label_groups"], task)
        names = group_names(groups, task.labels)

        image_file, label_file = nib.load(entry["image"]), nib.load(entry["mask"])
        image = np.asarray(image_file.dataobj, dtype=np.float32)
        if image.ndim == 4:
            image = image[..., task.modalities.index(modality) if modality in task.modalities else 0]
        gt = build_channel_masks(np.asarray(label_file.dataobj), groups)
        pred = predicted_channels(path, groups)
        if not (image.shape == gt.shape[:3] == pred.shape[:3]):
            raise SystemExit(f"{path.name}: image {image.shape}, label {gt.shape[:3]} and prediction "
                             f"{pred.shape[:3]} grids differ.")
        if not np.allclose(image_file.affine, label_file.affine, atol=1e-3):
            print(f"  warning: {case_id} image and label headers place voxels differently; "
                  f"the overlay follows the label file, as the prediction does.")
        save_nifti(overlay_map(gt, pred), None, out / f"{path.name[:-len('.nii.gz')]}_overlay.nii.gz",
                   header=label_file.header)
        if n == 1:
            write_label_descriptions(out / "overlay_labels.txt", names)
        scores = {name: dice(pred[..., k], gt[..., k]) for k, name in enumerate(names)}
        valid = [v for v in scores.values() if not math.isnan(v)]
        mean = float(np.mean(valid)) if valid else float("nan")
        rows.append({"input": path.name[:-len(".nii.gz")].replace("__", "/"), "mean_dice": mean,
                     **{f"dice_{k}": v for k, v in scores.items()}})

        zooms = label_file.header.get_zooms()[:3]
        in_plane = [a for a in range(3) if a != args.axis]
        aspect = zooms[in_plane[1]] / zooms[in_plane[0]]
        window = tuple(np.percentile(image, (1, 99)))
        ks = pick_slices(gt.any(-1) | pred.any(-1), args.axis, args.slices)

        fig, axes = plt.subplots(2, len(ks), figsize=(1.9 * len(ks), 4.6), squeeze=False)
        for j, k in enumerate(ks):
            img = plane(image, args.axis, k)
            g = np.stack([plane(gt[..., c], args.axis, k) for c in range(gt.shape[-1])], -1)
            p = np.stack([plane(pred[..., c], args.axis, k) for c in range(pred.shape[-1])], -1)
            draw(axes[0, j], img, g, p, window, aspect, args.fill, outline=False)
            draw(axes[1, j], img, g, p, window, aspect, args.fill)
            axes[0, j].set_title(f"slice {k}", fontsize=8)
        summary = ", ".join(f"{k} {v:.3f}" for k, v in scores.items())
        fig.suptitle(f"{rows[-1]['input']}   native Dice: {summary}", fontsize=9)
        fig.legend(handles=legend, loc="lower center", ncol=2, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.05, 1, 0.95))
        fig.savefig(out / f"{path.name[:-len('.nii.gz')]}.png", dpi=150)
        plt.close(fig)

        mid = ks[len(ks) // 2]
        tiles.append((mean, rows[-1]["input"], plane(image, args.axis, mid), window, aspect,
                      np.stack([plane(gt[..., c], args.axis, mid) for c in range(gt.shape[-1])], -1),
                      np.stack([plane(pred[..., c], args.axis, mid) for c in range(pred.shape[-1])], -1)))
        print(f"  [{n}/{len(files)}] {rows[-1]['input']}: {summary}")

    if not rows:
        raise SystemExit("No inputs matched.")
    tiles.sort(key=lambda t: (math.isnan(t[0]), t[0]))
    cols = min(7, len(tiles))
    fig, axes = plt.subplots(math.ceil(len(tiles) / cols), cols, squeeze=False,
                             figsize=(2.1 * cols, 2.3 * math.ceil(len(tiles) / cols)))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (mean, name, img, window, aspect, g, p) in zip(axes.flat, tiles):
        draw(ax, img, g, p, window, aspect, args.fill)
        ax.set_title(f"{name.split('/')[1]}  {mean:.3f}", fontsize=7)
    where = args.method if point == args.method else f"{args.method} at {point}"
    fig.suptitle(f"{where}: middle slice of each input, lowest mean native Dice first",
                 fontsize=10)
    fig.legend(handles=legend, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out / "overview.png", dpi=150)
    plt.close(fig)

    with open(out / "overlays.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["mean_dice"]))
    print(f"\nWrote {len(rows)} overlay PNGs and _overlay.nii.gz volumes, overview.png, overlays.csv "
          f"and overlay_labels.txt to {out}")


if __name__ == "__main__":
    main()
