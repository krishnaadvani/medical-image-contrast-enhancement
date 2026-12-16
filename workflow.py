"""A small preprocessing workflow for greyscale medical images.

It joins up the methods from my B.Tech Medical Imaging practicals (2025) into one pipeline:

    1. Inspect    intensity statistics and histogram                  (Practical 1)
    2. Denoise    mean, Gaussian and median filters, 5 x 5            (Practical 3)
    3. Enhance    global histogram equalisation and CLAHE             (Practical 2)
    4. Tune       CLAHE clip limit and tile size                      (clip 2 in class, wider sweep added here)
    5. Measure    contrast, detail and noise for every output

Step 5 adds a question the practicals did not ask: what does each method do to noise?

Usage:
    python workflow.py images/chest-xray-pa.png
    python workflow.py images/hand-xray-dorsoplantar.png --out results/hand
    python workflow.py your-image.png --clip 3 --tiles 8

Everything is written to the output folder (default: results/<image name>).
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GREEN = "#28644F"


# ---------------------------------------------------------------- 1. inspect
def load_grey(path: Path, max_side: int) -> np.ndarray:
    """Read any image as 8-bit greyscale and shrink it so the longest side is at most max_side."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"Could not read {path}")
    h, w = img.shape
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def describe(img: np.ndarray) -> dict:
    return {"shape": list(img.shape), "mean": round(float(img.mean()), 2), "std": round(float(img.std()), 2),
            "min": int(img.min()), "max": int(img.max())}


# ---------------------------------------------------------------- 2. denoise
def denoise(img: np.ndarray) -> dict:
    """The three 5 x 5 smoothing filters from Practical 3."""
    return {
        "mean": cv2.blur(img, (5, 5)),
        "gaussian": cv2.GaussianBlur(img, (5, 5), 0),
        "median": cv2.medianBlur(img, 5),
    }


# ---------------------------------------------------------------- 3. enhance
def global_he(img: np.ndarray) -> np.ndarray:
    """Spread the whole-image histogram across 0 to 255."""
    return cv2.equalizeHist(img)


def clahe(img: np.ndarray, clip: float, tiles: int) -> np.ndarray:
    """Equalise each tile separately, cap how far any grey level can be boosted, then blend the tiles."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(img)


# ---------------------------------------------------------------- 5. measure
def flat_mask(img: np.ndarray, fraction: float = 0.2) -> np.ndarray:
    """Pixels in the flattest 20% of the ORIGINAL image (lowest local gradient).

    Measuring noise in the same pixels for every output makes the numbers comparable.
    """
    g = cv2.GaussianBlur(img, (5, 5), 0).astype(np.float64)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_64F, 1, 0), cv2.Sobel(g, cv2.CV_64F, 0, 1))
    return grad <= np.quantile(grad, fraction)


def metrics(img: np.ndarray, mask: np.ndarray) -> dict:
    """Reference-free measures. They describe an image. They do not say which one is clinically better."""
    f = img.astype(np.float64) / 255.0
    hist = np.bincount(img.ravel(), minlength=256) / img.size
    nz = hist[hist > 0]
    residual = img.astype(np.float64) - cv2.medianBlur(img, 3).astype(np.float64)
    return {
        "rms_contrast": round(float(f.std()), 4),
        "entropy_bits": round(float(-(nz * np.log2(nz)).sum()), 3),
        "laplacian_variance": round(float(cv2.Laplacian(img, cv2.CV_64F).var()), 1),
        "noise_in_flat_regions": round(float(residual[mask].std()), 2),
    }


# ---------------------------------------------------------------- figures
def show(ax, img, title):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def fig_inspect(img, out):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1, 1.3]})
    show(ax[0], img, "Original")
    ax[1].hist(img.ravel(), bins=256, range=(0, 255), color=GREEN)
    ax[1].set_xlabel("grey level"); ax[1].set_yticks([]); ax[1].set_title("Histogram", fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def fig_grid(images: dict, out, hist=True):
    n = len(images)
    rows = 2 if hist else 1
    fig, axes = plt.subplots(rows, n, figsize=(3.6 * n, 6.6 if hist else 4),
                             gridspec_kw={"height_ratios": [3, 1.1]} if hist else None, squeeze=False)
    for c, (name, im) in enumerate(images.items()):
        show(axes[0, c], im, name)
        if hist:
            axes[1, c].hist(im.ravel(), bins=256, range=(0, 255), color=GREEN)
            axes[1, c].set_yticks([]); axes[1, c].set_xlabel("grey level", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=100); plt.close(fig)


def fig_zoom(images: dict, box, out):
    """Same crop from every image, so noise and halos are visible."""
    y0, y1, x0, x1 = box
    fig, axes = plt.subplots(1, len(images), figsize=(3.2 * len(images), 3.4))
    for ax, (name, im) in zip(axes, images.items()):
        show(ax, im[y0:y1, x0:x1], name)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def busiest_box(img, size=160):
    """A crop that contains both flat and detailed tissue: the window with the highest local variance of gradients."""
    h, w = img.shape
    size = min(size, h // 2, w // 2)
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(img, (5, 5), 0), cv2.CV_64F))
    best, box = -1, (0, size, 0, size)
    for y in range(0, h - size, size // 2):
        for x in range(0, w - size, size // 2):
            v = lap[y:y + size, x:x + size].mean()
            if v > best:
                best, box = v, (y, y + size, x, x + size)
    return box


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--clip", type=float, default=2.0, help="CLAHE clip limit for the main comparison (default 2.0)")
    ap.add_argument("--tiles", type=int, default=8, help="CLAHE tiles per side (default 8)")
    ap.add_argument("--max-side", type=int, default=1024)
    args = ap.parse_args()
    out = args.out or Path("results") / args.image.stem
    out.mkdir(parents=True, exist_ok=True)

    # 1. inspect
    img = load_grey(args.image, args.max_side)
    stats = describe(img)
    fig_inspect(img, out / "1_inspect.png")

    # 2. denoise
    smooth = denoise(img)
    fig_grid({"Original": img, "Mean 5x5": smooth["mean"], "Gaussian 5x5": smooth["gaussian"],
              "Median 5x5": smooth["median"]}, out / "2_denoise.png", hist=False)

    # 3. enhance
    he = global_he(img)
    cl = clahe(img, args.clip, args.tiles)
    cl5 = clahe(img, 5.0, args.tiles)
    med_cl = clahe(smooth["median"], args.clip, args.tiles)
    fig_grid({"Original": img, "Global equalisation": he, f"CLAHE clip {args.clip:g}": cl}, out / "3_enhance.png")

    # 4. tune
    clips = [1.0, 2.0, 5.0, 10.0]
    fig_grid({f"clip {c:g}": clahe(img, c, args.tiles) for c in clips}, out / "4_clip_sweep.png", hist=False)
    fig_grid({f"{t}x{t} tiles": clahe(img, args.clip, t) for t in (2, 8, 16)}, out / "4_tile_sweep.png", hist=False)

    # 5. measure
    mask = flat_mask(img)
    outputs = {
        "Original": img,
        "Global equalisation": he,
        f"CLAHE clip {args.clip:g}": cl,
        "CLAHE clip 5": cl5,
        f"Median 5x5, then CLAHE clip {args.clip:g}": med_cl,
    }
    rows = [{"image": k, **metrics(v, mask)} for k, v in outputs.items()]
    with open(out / "5_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    box = busiest_box(img)
    fig_zoom({"Original": img, "Global eq.": he, f"CLAHE {args.clip:g}": cl, "CLAHE 5": cl5,
              f"Median + CLAHE {args.clip:g}": med_cl}, box, out / "5_zoom.png")

    for fname, im in [("original.png", img), ("global_he.png", he), ("clahe.png", cl), ("clahe_clip5.png", cl5),
                      ("median_then_clahe.png", med_cl)]:
        cv2.imwrite(str(out / fname), im)
    hists = {k: np.bincount(v.ravel(), minlength=256).tolist() for k, v in outputs.items()}
    (out / "summary.json").write_text(json.dumps({"input": args.image.name, "stats": stats, "clip": args.clip,
                                                   "tiles": args.tiles, "zoom_box": box, "metrics": rows,
                                                   "histograms": hists}, indent=1))
    print("stats", stats)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
