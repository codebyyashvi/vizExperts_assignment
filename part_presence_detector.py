"""Part Presence & Absence Detector (Problem Statement 1).

Compares a real inspection image against a rendered CAD image, its pixel-level
stencil mask, and a JSON mapping of part names to stencil values. Classifies
each part as `present`, `absent`, or `not_visible_in_cad`, and generates
highlighted visualizations for both present and absent parts.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage


@dataclass
class PartResult:
    """Detection result and diagnostic metrics for a single CAD part."""

    name: str
    stencil_value: int
    pixel_area: int
    status: str  # "present", "absent", or "not_visible_in_cad"
    score: float
    interior_grad: float
    interior_std: float
    boundary_grad: float
    bbox: tuple[int, int, int, int] | None  # (x_min, y_min, x_max, y_max)


def _normalize_group_key(name: str) -> str:
    """Group similar fastener/part names (e.g., 'Bolts_M8_1' -> 'bolts_m8')."""
    base = re.sub(r"[._-]?\d+$", "", name.strip().lower())
    return re.sub(r"[._-]+$", "", base)


def _load_mask(mask_path: Path) -> np.ndarray:
    """Load stencil mask preserving exact integer IDs in channel 0."""
    arr = np.array(Image.open(mask_path))
    if arr.ndim == 3:
        return arr[:, :, 0]
    return arr


def _load_part_mapping(json_path: Path) -> list[tuple[str, int]]:
    """Parse part-name-to-stencil-value mappings across common JSON schemas."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        first_val = next(iter(data.values()), None)
        if isinstance(first_val, list):
            entries = first_val
        elif all(isinstance(v, (int, float)) for v in data.values()):
            return [(str(k), int(v)) for k, v in data.items()]
        elif all(isinstance(v, str) for v in data.values()):
            return [(str(v), int(k)) for k, v in data.items()]
        else:
            raise ValueError(f"Unsupported JSON mapping structure in {json_path}")
    elif isinstance(data, list):
        entries = data
    else:
        raise ValueError(f"Unsupported JSON root type in {json_path}")

    parsed: list[tuple[str, int]] = []
    for entry in entries:
        name = str(entry.get("Name") or entry.get("name") or entry.get("part_name"))
        sv = entry.get("StencilValue", entry.get("stencil_value", entry.get("pixel_value")))
        if sv is None:
            raise ValueError(f"Missing stencil/pixel value in entry: {entry}")
        parsed.append((name, int(sv)))
    return parsed


def _compute_part_metrics(
    bg_gray: np.ndarray,
    bg_grad: np.ndarray,
    bg_grad_max5: np.ndarray,
    part_mask: np.ndarray,
) -> tuple[float, float, float, float, tuple[int, int, int, int]]:
    """Compute interior/boundary gradient metrics and bounding box for a part."""
    ys, xs = np.where(part_mask)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    dil = ndimage.binary_dilation(part_mask, iterations=2)
    ero = ndimage.binary_erosion(part_mask, iterations=2)
    boundary = dil & ~ero
    interior = ero if ero.sum() > 10 else part_mask

    int_g = float(bg_grad[interior].mean())
    int_std = float(bg_gray[interior].std())
    bnd_g = float(bg_grad_max5[boundary].mean()) if boundary.any() else 0.0

    area = int(part_mask.sum())
    if area >= 100_000:
        score = bnd_g
    else:
        score = 0.5 * int_g + 0.3 * int_std + 0.2 * bnd_g

    return score, int_g, int_std, bnd_g, bbox


def analyze_parts(
    real_path: Path,
    cad_path: Path,
    mask_path: Path,
    json_path: Path,
) -> tuple[Image.Image, Image.Image, np.ndarray, list[PartResult]]:
    """Detect present and absent CAD parts in a real image."""
    cad_img = Image.open(cad_path).convert("RGB")
    real_img = Image.open(real_path).convert("RGB")
    mask = _load_mask(mask_path)

    if real_img.size != cad_img.size:
        real_img = real_img.resize(cad_img.size, Image.Resampling.BILINEAR)

    bg_gray = np.array(real_img.convert("L"), dtype=np.float32)
    bg_grad = np.hypot(ndimage.sobel(bg_gray, axis=1), ndimage.sobel(bg_gray, axis=0))
    bg_grad_max5 = ndimage.maximum_filter(bg_grad, size=11)

    entries = _load_part_mapping(json_path)

    results: list[PartResult] = []
    for name, sv in entries:
        part_mask = mask == sv
        area = int(part_mask.sum())

        if area == 0:
            results.append(
                PartResult(
                    name=name,
                    stencil_value=sv,
                    pixel_area=0,
                    status="not_visible_in_cad",
                    score=0.0,
                    interior_grad=0.0,
                    interior_std=0.0,
                    boundary_grad=0.0,
                    bbox=None,
                )
            )
            continue

        score, int_g, int_std, bnd_g, bbox = _compute_part_metrics(
            bg_gray, bg_grad, bg_grad_max5, part_mask
        )

        # Absolute presence thresholds by part scale
        if area >= 100_000:
            is_present = bnd_g >= 20.0
        elif area >= 2_000:
            is_present = score >= 21.5 and int_g >= 5.0
        else:
            is_present = score >= 12.0 and int_g >= 3.0

        results.append(
            PartResult(
                name=name,
                stencil_value=sv,
                pixel_area=area,
                status="present" if is_present else "absent",
                score=round(score, 2),
                interior_grad=round(int_g, 2),
                interior_std=round(int_std, 2),
                boundary_grad=round(bnd_g, 2),
                bbox=bbox,
            )
        )

    # Peer-group consistency check for medium/large fasteners (>= 5000 px)
    # Catches scribbled-over or hollowed-out parts that still have residual texture
    groups: dict[str, list[PartResult]] = {}
    for r in results:
        if r.status != "not_visible_in_cad" and 5_000 <= r.pixel_area < 100_000:
            groups.setdefault(_normalize_group_key(r.name), []).append(r)

    for peers in groups.values():
        if len(peers) < 2:
            continue
        top_scores = sorted((p.score for p in peers), reverse=True)
        ref_score = float(np.mean(top_scores[: min(2, len(top_scores))]))
        if ref_score <= 0:
            continue
        for p in peers:
            if p.score < 0.55 * ref_score:
                p.status = "absent"

    return cad_img, real_img, mask, results


def _draw_highlights(
    base_img: Image.Image,
    mask: np.ndarray,
    parts: Iterable[PartResult],
    color: tuple[int, int, int],
    fill_alpha: int = 85,
    outline_width: int = 4,
    label_parts: bool = False,
) -> Image.Image:
    """Overlay translucent fill and crisp contours for the given parts."""
    base_rgba = base_img.convert("RGBA")
    overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)

    selected = list(parts)
    for p in selected:
        pm = mask == p.stencil_value
        if not pm.any():
            continue

        # For huge structural parts (e.g. main box), draw contour only so
        # smaller fasteners on top remain clearly visible.
        if p.pixel_area < 100_000:
            overlay[pm] = [color[0], color[1], color[2], fill_alpha]

        eroded = ndimage.binary_erosion(pm, iterations=outline_width)
        contour = pm & ~eroded
        overlay[contour] = [color[0], color[1], color[2], 235]

    out = Image.alpha_composite(base_rgba, Image.fromarray(overlay, mode="RGBA"))

    if label_parts and selected:
        draw = ImageDraw.Draw(out)
        font_size = max(24, mask.shape[0] // 70)
        try:
            font = ImageFont.load_default(size=font_size)
        except TypeError:
            font = ImageFont.load_default()
        box_w = max(3, mask.shape[0] // 600)
        pad = max(6, font_size // 4)

        for p in selected:
            if p.bbox is None:
                continue
            x0, y0, x1, y1 = p.bbox
            draw.rectangle([x0, y0, x1, y1], outline=color + (255,), width=box_w)

            text_bbox = draw.textbbox((0, 0), p.name, font=font)
            tw = text_bbox[2] - text_bbox[0]
            th = text_bbox[3] - text_bbox[1]
            lx = min(x0, max(0, mask.shape[1] - tw - 2 * pad - 4))
            ly = y0 - th - 2 * pad - 6
            if ly < 4:
                ly = min(y1 + 6, max(0, mask.shape[0] - th - 2 * pad - 4))

            draw.rectangle(
                [lx, ly, lx + tw + 2 * pad, ly + th + 2 * pad],
                fill=(15, 23, 42, 215),
                outline=color + (255,),
                width=2,
            )
            draw.text((lx + pad, ly + pad), p.name, fill=(255, 255, 255, 255), font=font)

    return out.convert("RGB")


def save_visualizations(
    cad_img: Image.Image,
    real_img: Image.Image,
    mask: np.ndarray,
    results: list[PartResult],
    out_dir: Path,
) -> None:
    """Save present/absent highlight overlays, summary figure, and JSON report."""
    out_dir.mkdir(parents=True, exist_ok=True)

    present = [r for r in results if r.status == "present"]
    absent = [r for r in results if r.status == "absent"]
    occluded = [r for r in results if r.status == "not_visible_in_cad"]

    green = (34, 197, 94)
    red = (239, 68, 68)

    # 1. Present parts in CAD and Real
    cad_present = _draw_highlights(cad_img, mask, present, green, fill_alpha=65)
    real_present = _draw_highlights(real_img, mask, present, green, fill_alpha=65)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    axes[0].imshow(cad_present)
    axes[0].set_title(f"CAD Image — Present Parts ({len(present)})", fontsize=12, fontweight="bold")
    axes[0].axis("off")
    axes[1].imshow(real_present)
    axes[1].set_title(f"Real Image — Present Parts ({len(present)})", fontsize=12, fontweight="bold")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "present_parts_overlay.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Absent parts in Real (and their expected location in CAD)
    cad_absent = _draw_highlights(
        cad_img, mask, absent, red, fill_alpha=110, outline_width=5, label_parts=True
    )
    real_absent = _draw_highlights(
        real_img, mask, absent, red, fill_alpha=110, outline_width=5, label_parts=True
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    axes[0].imshow(cad_absent)
    axes[0].set_title(f"CAD Reference — Missing in Real ({len(absent)})", fontsize=12, fontweight="bold")
    axes[0].axis("off")
    axes[1].imshow(real_absent)
    axes[1].set_title(f"Real Image — Absent Parts Highlighted ({len(absent)})", fontsize=12, fontweight="bold")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "absent_parts_overlay.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Combined summary comparison
    cad_both = _draw_highlights(cad_present, mask, absent, red, fill_alpha=120, outline_width=5)
    real_both = _draw_highlights(real_present, mask, absent, red, fill_alpha=120, outline_width=5)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), dpi=150)
    axes[0].imshow(cad_both)
    axes[0].set_title("CAD Model (Green = Present, Red = Absent)", fontsize=12, fontweight="bold")
    axes[0].axis("off")
    axes[1].imshow(real_both)
    axes[1].set_title("Real Image (Green = Present, Red = Absent)", fontsize=12, fontweight="bold")
    axes[1].axis("off")

    absent_names = ", ".join(r.name for r in absent) if absent else "None"
    fig.suptitle(
        f"Part Inspection Summary | Present: {len(present)} | Absent: {len(absent)} "
        f"| Occluded in CAD: {len(occluded)}\nAbsent Parts: {absent_names}",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "summary_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 4. JSON report
    report = {
        "summary": {
            "total_parts_in_json": len(results),
            "present_count": len(present),
            "absent_count": len(absent),
            "not_visible_in_cad_count": len(occluded),
            "all_visible_parts_present": len(absent) == 0,
            "absent_parts": [r.name for r in absent],
        },
        "parts": [asdict(r) for r in results],
    }
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect present/absent CAD parts in a real image.")
    parser.add_argument("--case-dir", type=Path, help="Directory with FG_00.png, Mask_00_00.bmp, 0000.json")
    parser.add_argument("--real", type=str, default="BG_00.png", help="Real image path or filename inside --case-dir")
    parser.add_argument("--cad", type=Path, help="Explicit CAD image path")
    parser.add_argument("--mask", type=Path, help="Explicit mask image path")
    parser.add_argument("--json", type=Path, help="Explicit part-map JSON path")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Output directory")
    args = parser.parse_args()

    if args.case_dir is not None:
        cad_path = args.cad or (args.case_dir / "FG_00.png")
        mask_path = args.mask or (args.case_dir / "Mask_00_00.bmp")
        json_path = args.json or (args.case_dir / "0000.json")
        real_candidate = Path(args.real)
        real_path = real_candidate if real_candidate.exists() else (args.case_dir / args.real)
    else:
        if not all([args.cad, args.mask, args.json]):
            parser.error("Provide --case-dir or all of --cad, --mask, --json, and --real.")
        cad_path = args.cad
        mask_path = args.mask
        json_path = args.json
        real_path = Path(args.real)

    cad_img, real_img, mask, results = analyze_parts(real_path, cad_path, mask_path, json_path)
    save_visualizations(cad_img, real_img, mask, results, args.out_dir)

    present = [r for r in results if r.status == "present"]
    absent = [r for r in results if r.status == "absent"]
    occluded = [r for r in results if r.status == "not_visible_in_cad"]

    print(f"Real image : {real_path}")
    print(f"Present    : {len(present)}")
    print(f"Absent     : {len(absent)}")
    print(f"Occluded   : {len(occluded)}")
    if absent:
        print("Absent parts:")
        for r in absent:
            print(f"  - [{r.stencil_value}] {r.name} (score={r.score}, area={r.pixel_area})")
    else:
        print("All visible CAD parts are present in the real image.")
    print(f"Outputs saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
