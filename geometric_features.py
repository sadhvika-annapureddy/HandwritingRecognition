"""
geometric_features.py
---------------------
STAGE 2 — Geometric Feature Extraction

Extracts 4 families of structural features from a grayscale image:
  1. Stroke Width   — distribution of local stroke thickness (via distance transform)
  2. Slant Angle    — dominant orientation of strokes (via Hough lines)
  3. Contour Shape  — Hu moments encoding curvature / loop structure
  4. Connected Comp — topological counts (components, holes/endpoints)

All features are concatenated into a single fixed-length vector (GEOM_FEATURE_DIM)
which is then fed into the geometric encoder branch of the dual-stream model.

Why each feature matters (from the slides):
  • Stroke Width  → reveals pen pressure & writing instrument
  • Slant Angle   → writer-specific tilt, very discriminative
  • Contour Shape → curvature and loop structures per character
  • Connected Comp→ holes, endpoints, junctions disambiguate similar chars
"""

import cv2
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

import config


# ──────────────────────────────────────────────────────────────────────────────
# 1. Stroke Width Features  (6 values)
# ──────────────────────────────────────────────────────────────────────────────

def stroke_width_features(binary: np.ndarray) -> np.ndarray:
    """
    Use the Distance Transform on the binary (ink) mask.
    Each foreground pixel's distance to nearest background pixel ≈ local half-width.
    Returns [mean, std, min, max, 25th-pct, 75th-pct] of stroke widths × 2.
    """
    ink = (binary < 128).astype(np.uint8)          # ink pixels = 1
    if ink.sum() == 0:
        return np.zeros(6, dtype=np.float32)

    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    widths = dist[dist > 0] * 2                    # diameter = 2 × radius
    feats = np.array([
        widths.mean(),
        widths.std(),
        widths.min(),
        widths.max(),
        np.percentile(widths, 25),
        np.percentile(widths, 75),
    ], dtype=np.float32)
    return np.nan_to_num(feats)


# ──────────────────────────────────────────────────────────────────────────────
# 2. Slant Angle Features  (4 values)
# ──────────────────────────────────────────────────────────────────────────────

def slant_angle_features(binary: np.ndarray) -> np.ndarray:
    """
    Detect stroke orientations via Probabilistic Hough Lines.
    Returns [mean_angle, std_angle, dominant_angle, angle_range] in degrees.
    """
    edges = cv2.Canny(binary, 50, 150)
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180,
        threshold=20, minLineLength=10, maxLineGap=5
    )
    if lines is None:
        return np.zeros(4, dtype=np.float32)

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        angles.append(angle)

    angles = np.array(angles)
    feats = np.array([
        angles.mean(),
        angles.std(),
        float(np.bincount(
            np.clip(angles.astype(int) + 90, 0, 179)
        ).argmax()) - 90,
        angles.max() - angles.min(),
    ], dtype=np.float32)
    return np.nan_to_num(feats)


# ──────────────────────────────────────────────────────────────────────────────
# 3. Contour Shape Features  (7 values — Hu moments)
# ──────────────────────────────────────────────────────────────────────────────

def contour_shape_features(binary: np.ndarray) -> np.ndarray:
    """
    Compute Hu Moments on the entire image mask.
    Hu moments are scale/rotation/translation invariant → capture overall shape.
    Log-transform applied for numerical stability.
    Returns 7 values.
    """
    ink = (binary < 128).astype(np.uint8) * 255
    moments = cv2.moments(ink)
    hu = cv2.HuMoments(moments).flatten()
    # Log-transform: sign(x) * log(|x| + 1e-10)
    hu = np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
    return hu.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# 4. Connected Component / Topological Features  (9 values)
# ──────────────────────────────────────────────────────────────────────────────

def topology_features(binary: np.ndarray) -> np.ndarray:
    """
    Connected component analysis:
      • number of components
      • mean / std / max component area
      • mean / std component aspect ratio
    Plus skeleton-based endpoint & junction counts.
    Returns 9 values.
    """
    ink = (binary < 128).astype(np.uint8)
    if ink.sum() == 0:
        return np.zeros(9, dtype=np.float32)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    # stats columns: [x, y, w, h, area]; skip background (label 0)
    areas  = stats[1:, cv2.CC_STAT_AREA].astype(np.float32)
    widths = stats[1:, cv2.CC_STAT_WIDTH].astype(np.float32)
    heights= stats[1:, cv2.CC_STAT_HEIGHT].astype(np.float32)
    aspect = np.where(heights > 0, widths / (heights + 1e-5), 0)

    n_comp     = float(n_labels - 1)
    area_mean  = areas.mean()  if len(areas)  else 0.0
    area_std   = areas.std()   if len(areas)  else 0.0
    area_max   = areas.max()   if len(areas)  else 0.0
    asp_mean   = aspect.mean() if len(aspect) else 0.0
    asp_std    = aspect.std()  if len(aspect) else 0.0

    # Skeleton → count endpoints (1 neighbour) and junctions (≥3 neighbours)
    skeleton = _skeletonize(ink)
    endpoints, junctions = _count_skeleton_nodes(skeleton)

    feats = np.array([
        n_comp, area_mean, area_std, area_max,
        asp_mean, asp_std,
        float(endpoints), float(junctions),
        float(endpoints + junctions),       # total nodes
    ], dtype=np.float32)
    return np.nan_to_num(feats)


def _skeletonize(ink: np.ndarray) -> np.ndarray:
    """Morphological thinning (Zhang-Suen approximation via iterative erosion)."""
    skel = np.zeros_like(ink)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    temp = ink.copy()
    while True:
        eroded   = cv2.erode(temp, element)
        dilated  = cv2.dilate(eroded, element)
        diff     = cv2.subtract(temp, dilated)
        skel     = cv2.bitwise_or(skel, diff)
        temp     = eroded.copy()
        if cv2.countNonZero(temp) == 0:
            break
    return skel


def _count_skeleton_nodes(skel: np.ndarray) -> tuple[int, int]:
    """Count endpoints (1 neighbour) and junctions (≥3 neighbours) in skeleton."""
    kernel = np.ones((3, 3), np.uint8)
    kernel[1, 1] = 0
    neighbour_count = cv2.filter2D(skel.astype(np.float32), -1, kernel.astype(np.float32))
    neighbour_count = (neighbour_count * skel).astype(int)
    endpoints  = int((neighbour_count == 1).sum())
    junctions  = int((neighbour_count >= 3).sum())
    return endpoints, junctions


# ──────────────────────────────────────────────────────────────────────────────
# Combined extractor
# ──────────────────────────────────────────────────────────────────────────────

# Total: 6 + 4 + 7 + 9 = 26 raw features → projected to GEOM_FEATURE_DIM by encoder
RAW_GEOM_DIM = 26


def extract_geometric_features(img_tensor: torch.Tensor) -> np.ndarray:
    """
    img_tensor : (1, H, W) float32 in [0, 1] — same format as data_loader output.
    Returns    : (RAW_GEOM_DIM,) float32 numpy array.
    """
    # Convert back to uint8 grayscale for OpenCV (uninvert: ink=dark)
    img_np = ((1.0 - img_tensor.squeeze().numpy()) * 255).astype(np.uint8)

    f1 = stroke_width_features(img_np)    # 6
    f2 = slant_angle_features(img_np)     # 4
    f3 = contour_shape_features(img_np)   # 7
    f4 = topology_features(img_np)        # 9

    features = np.concatenate([f1, f2, f3, f4])   # 26
    return features


def extract_batch_features(images: torch.Tensor) -> torch.Tensor:
    """
    Batch version.
    images : (B, 1, H, W) float32 tensor
    Returns: (B, RAW_GEOM_DIM) float32 tensor
    """
    batch_feats = []
    for i in range(images.shape[0]):
        feats = extract_geometric_features(images[i])
        batch_feats.append(feats)
    arr = np.stack(batch_feats, axis=0)                    # (B, 26)
    return torch.tensor(arr, dtype=torch.float32)


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    dummy = torch.rand(1, 1, config.IMG_HEIGHT, config.IMG_WIDTH)
    feats = extract_batch_features(dummy)
    print(f"Geometric feature shape : {feats.shape}")       # (1, 26)
    print(f"Feature values (first 10): {feats[0, :10]}")
    print(f"RAW_GEOM_DIM = {RAW_GEOM_DIM}  →  will be projected to {config.GEOM_EMBED_DIM}")
    print("\n✅  geometric_features.py OK")
