# High-Level Architecture: Part Location & Dimensional Verification (Problem Statement 2)

This document proposes a high-level system architecture to extend **Problem Statement 1** (part presence/absence) to verify whether detected parts are at the **correct location** and have the **correct physical dimensions** compared to the CAD model.

---

## 1. Why 2D Pixel Masks Alone Are Not Enough

A single uncalibrated 2D photo cannot directly verify physical location or dimensions because of:
- **Scale ambiguity**: A part closer to the camera appears larger in pixels even if its physical dimensions are identical.
- **Camera pose variation**: Small shifts/rotations of the camera or part move every pixel in the image, mixing global alignment error with actual part misplacement.
- **Perspective foreshortening**: Angled surfaces (e.g., side walls or slanted plates) project with distorted 2D aspect ratios.

To separate **global camera pose** from **part-level location/dimension defects**, the pipeline introduces calibration, 6-DoF alignment, part-level segmentation, and metric tolerance evaluation.

---

## 2. System Architecture

```mermaid
flowchart TD
    A["Inputs: Real Image (+ Depth/Stereo optional), CAD 3D Model, Camera Intrinsics K"] --> B["1. Calibration & Scale Recovery"]
    B --> C["2. Global 6-DoF CAD-to-Real Pose Alignment"]
    C --> D["Re-projected CAD Part Masks & Nominal 3D Geometry"]
    D --> E["3. Per-Part Segmentation & Sub-Pixel Edge Fitting"]
    E --> F["4. Location Verification (Centroid / 3D Pose Delta)"]
    E --> G["5. Dimensional Verification (Metric Size vs CAD Tolerance)"]
    F --> H["6. Tolerance Decision Engine & Visual/JSON Report"]
    G --> H
```

---

## 3. Pipeline Stages

### Stage 1: Camera Calibration & Metric Scale Recovery
- **Intrinsic Calibration**: Pre-compute camera matrix $K$ (focal length, principal point) and lens distortion coefficients using a ChArUco/chessboard target, and undistort incoming real images.
- **Scale Recovery**: Convert pixel measurements to millimeters using one of:
  - **Known-dimension CAD anchor (Monocular)**: Estimate 6-DoF pose of the main assembly (e.g., `box`) via PnP against known CAD 3D keypoints.
  - **Depth / Stereo / Structured Light (Recommended for metrology)**: Directly obtain metric $(X, Y, Z)$ per pixel.
  - **Fiducial / Reference Gauge**: Place a calibrated scale marker (e.g., AprilTag) in the inspection fixture.

### Stage 2: Global 6-DoF CAD-to-Real Pose Alignment
- **Coarse Alignment**: Match 2D/3D features between the real scene and CAD model (e.g., RANSAC-PnP on rendered CAD views, or RGB-D pose estimation such as FoundationPose).
- **Fine Refinement**: Refine the rigid transform $T_{\text{CAD}\rightarrow\text{Cam}} \in SE(3)$ using edge-based Gauss-Newton alignment (2D-3D) or Iterative Closest Point (ICP on depth).
- **Re-projection**: Render the aligned CAD part masks and 3D bounding boxes into the real camera frame. Any remaining discrepancy is now attributable to **part-level defects** rather than camera movement.

### Stage 3: Per-Part Segmentation & Geometric Fitting
- **Prompted Instance Segmentation**: Use the aligned CAD part bounding boxes/masks as spatial prompts for an instance segmenter (e.g., SAM 2 / fine-tuned Mask R-CNN) to extract the *actual* pixel silhouette of each part in the real image—even if it is shifted or resized.
- **Sub-Pixel Feature Extraction**: Fit geometric primitives where applicable (e.g., sub-pixel Canny + circle/ellipse fitting for washers and holes, hexagon fitting for bolt heads, oriented bounding boxes for plates).
- **Instance Matching**: Associate detected real parts to CAD parts using Hungarian matching over IoU and centroid distance.

### Stage 4: Location Verification
For each matched `(CAD_part, Real_part)` pair:
- **2D Image-Plane Metrics**:
  - Mask IoU and Dice score
  - Centroid offset $(\Delta u, \Delta v)$ in pixels and Chamfer distance between contours
- **3D Metric Offset** (using depth $Z$ or back-projection via $K^{-1}$):
  - Translation error $\Delta \mathbf{p} = \|\mathbf{p}_{\text{real}} - \mathbf{p}_{\text{CAD}}\|_2$ in mm (in-plane $\Delta X, \Delta Y$ and out-of-plane $\Delta Z$)
  - Orientation error $\Delta \theta$ (degrees)
- **Example**: In `AI_sample_CAD/BG_00_TestImage2.png`, the top-right bolt/washer is present but shifted relative to the CAD mask—this stage flags it as `MISPLACED` with a displacement vector.

### Stage 5: Dimensional Verification
Back-project the segmented real part into metric space using $K^{-1}$ and depth $Z$:
- **Linear / Area Dimensions**: Oriented bounding box $(L, W)$, aspect ratio, and surface area ($\text{mm}^2$).
- **Feature-Specific Metrology**: Outer/inner diameter for washers, across-flats width for hex nuts/bolts, slot width/length.
- **3D Surface Check** (when depth/point cloud is available): Point-to-CAD-mesh signed distance (captures thickness, protrusion height, or warpage).

### Stage 6: Tolerance Decision Engine & Reporting
Compare measured errors against CAD engineering tolerances ($\tau_{\text{loc}}, \tau_{\text{dim}}$):
- `PASS`: Present, $|\Delta \mathbf{p}| \le \tau_{\text{loc}}$, and $|\Delta d| \le \tau_{\text{dim}}$
- `MISPLACED`: Present, $|\Delta \mathbf{p}| > \tau_{\text{loc}}$ (rendered in amber with a displacement arrow)
- `OUT_OF_SPEC`: Present, $|\Delta d| > \tau_{\text{dim}}$ (rendered in orange with measured vs. nominal dimensions)
- `ABSENT`: Missing in real image (rendered in red, as in Problem Statement 1)

Outputs include an annotated inspection overlay and a structured JSON report for downstream QA/MES logging.

---

## 4. Sensor & Deployment Trade-offs

| Setup | Expected Accuracy | Best For | Key Limitation |
| :--- | :---: | :--- | :--- |
| **Monocular Calibrated Camera + CAD PnP** | ~1–3 mm (in-plane) | Presence + 2D fastener/hole shift detection | Weak out-of-plane ($\Delta Z$) & thickness accuracy |
| **Industrial Stereo / RGB-D Camera** | ~0.5–1.5 mm | Assembly verification on shop-floor fixtures | Sensitive to reflective/shiny bare metal |
| **Structured Light / Laser Profiler** | ~0.02–0.1 mm | Tight GD&T dimensional metrology | Higher hardware cost & slower capture |
