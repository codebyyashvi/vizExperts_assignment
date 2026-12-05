# CAD-to-Real Part Presence & Absence Detection (Problem Statement 1)

A Python computer-vision pipeline that compares a real inspection photograph against a rendered CAD model, its pixel-level stencil mask, and a part-to-stencil JSON mapping to determine which CAD parts are **present** or **absent** in the real image, and highlights both visually.

---

## Approach

1. **Exact Stencil Mask & Occlusion Filtering**
   - Loads `Mask_00_00.bmp` (reading channel 0 directly to preserve exact integer `StencilValue` IDs from `0000.json`, avoiding grayscale conversion scaling).
   - Parts with `0` pixels in the mask are classified as `not_visible_in_cad` (occluded from the current camera viewpoint) rather than falsely reported as missing.

2. **Multi-Signal Structural Presence Scoring**
   - Converts the real image to grayscale and computes Sobel gradient magnitudes (`interior_grad`), local intensity standard deviation (`interior_std`), and a local-maximum boundary gradient (`boundary_grad` within a 5 px radius using a `maximum_filter` to tolerate slight camera/part alignment offsets).
   - **Scale-aware classification**:
     - **Large structural parts** (`area >= 100,000 px`, e.g., `box`, `Side cover-1`): verified via boundary silhouette contrast (`boundary_grad`), since large flat metal surfaces naturally have low interior texture.
     - **Medium & small parts** (`area < 100,000 px`, e.g., bolts, nuts, washers, plates): scored using a weighted combination of interior gradient, interior intensity variation, and boundary edge support:
       $$\text{score} = 0.5 \cdot \text{interior\_grad} + 0.3 \cdot \text{interior\_std} + 0.2 \cdot \text{boundary\_grad}$$

3. **Peer-Group Consistency Check**
   - Groups similar fasteners by normalized name prefix (e.g., `Bolts_M8_*`, `hex nut style 1 ...`) for visible parts with `5,000 <= area < 100,000 px`.
   - Flags any peer whose score falls below `55%` of the top-2 peer average, catching both **scribbled/edited-over parts** and **empty bolt holes** that still retain residual rim edges.

4. **Visual Highlighting & Reporting**
   - **Present parts**: highlighted in green on both the CAD and Real images (contours only for large structural plates so fasteners on top remain clearly visible).
   - **Absent parts**: highlighted in red with bounding boxes and part-name labels on both the CAD reference and the Real image.

---

## Project Structure

- [part_presence_detector.py](part_presence_detector.py) — Main CLI script for detection, visualization, and JSON reporting (Problem Statement 1)
- [ARCHITECTURE.md](ARCHITECTURE.md) — High-level system architecture for part location & dimensional verification (Problem Statement 2)
- [requirements.txt](requirements.txt) — Python dependencies (`numpy`, `pillow`, `scipy`, `matplotlib`)
- [AI_sample_CAD/](AI_sample_CAD) — Sample CAD/Real datasets (`Case 1` and `TestCase2`)
- `outputs/` — Generated overlays and `report.json` files

---

## Setup

Install dependencies (Python 3.10+):

```powershell
pip install -r requirements.txt
```

---

## Run Instructions

### 1. Run on the Provided Sample Cases

Use `--case-dir` for directories containing `FG_00.png`, `Mask_00_00.bmp`, and `0000.json`:

```powershell
# Case 1 — Baseline (all visible parts present)
python part_presence_detector.py --case-dir AI_sample_CAD --real BG_00.png --out-dir outputs/case1_baseline

# Case 1 — TestImage (top-right bolt & washer removed)
python part_presence_detector.py --case-dir AI_sample_CAD --real BG_00_TestImage.png --out-dir outputs/case1_test1

# Case 1 — TestImage3 (top-left bolt removed)
python part_presence_detector.py --case-dir AI_sample_CAD --real BG_00_TestImage3.png --out-dir outputs/case1_test3

# Case 2 — TestCase2 (top two bolts missing)
python part_presence_detector.py --case-dir AI_sample_CAD/TestCase2 --real BG_00.png --out-dir outputs/case2
```

### 2. Run on Custom Files

For datasets using `<>_Real.jpeg`, `<>_CAD.png`, `<>_Mask.png`, and `<>_PartNamesToPixelMap.json`:

```powershell
python part_presence_detector.py `
  --real path/to/sample_Real.jpeg `
  --cad path/to/sample_CAD.png `
  --mask path/to/sample_Mask.png `
  --json path/to/sample_PartNamesToPixelMap.json `
  --out-dir outputs/custom_run
```

---

## Outputs

Each run writes 4 files to `--out-dir`:

- `present_parts_overlay.png` — Side-by-side CAD and Real images with present parts highlighted in green
- `absent_parts_overlay.png` — Side-by-side CAD and Real images with absent parts highlighted in red, bounding boxes, and part names
- `summary_comparison.png` — Combined green/red overlay with summary counts
- `report.json` — Machine-readable per-part status (`present`, `absent`, `not_visible_in_cad`) and diagnostic metrics

---

## Verified Sample Results

| Test Case | Present | Absent | Occluded in CAD | Detected Absent Parts |
| :--- | :---: | :---: | :---: | :--- |
| `AI_sample_CAD/BG_00.png` | 29 | 0 | 3 | None |
| `AI_sample_CAD/BG_00_TestImage.png` | 27 | 2 | 3 | `large_washer_1`, `hex nut style 1 gradeab_iso-7_BRep_1.021` |
| `AI_sample_CAD/BG_00_TestImage3.png` | 28 | 1 | 3 | `hex nut style 1 gradeab_iso-7_BRep_1.017` |
| `AI_sample_CAD/TestCase2/BG_00.png` | 20 | 2 | 10 | `Bolts_M8_2`, `Bolts_M8_1` |
