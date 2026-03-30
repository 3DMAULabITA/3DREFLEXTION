# =============================================================================
# ransac_cylinder.py — RANSAC circle fitting for column detection (WF-16)
#
# Pipeline:
#   Input:  LAS pre-filtered by CloudCompare (dip 65-90° AND curvature > threshold)
#           → contains mainly cylindrical surface points (columns, pillars)
#
#   Algorithm:
#     1. Spatial clustering via DBSCAN to isolate individual column regions
#     2. For each cluster (and for the whole cloud if clustering yields nothing):
#        a. Project to XY plane
#        b. RANSAC Circle fit (pyransac3d.Circle)
#        c. Validate: radius in [min_r, max_r], inliers >= threshold,
#           arc coverage >= 60°, radial compactness <= 0.4
#        d. Accept: label inliers with column_id, remove from working set
#     3. Save LAS with column_id scalar field
#
# Two-stage architecture:
#   CloudCompare CLI  → pre-filter (dip + curvature) → LAS with column candidates
#   Python RANSAC     → geometric circle fitting      → labelled LAS
#
# The curvature pre-filter in CloudCompare is ESSENTIAL: it removes flat walls
# (curvature ≈ 0) before RANSAC runs, so that RANSAC only sees cylindrical points.
# Without it, RANSAC tries to fit circles on wall fragments with unpredictable results.
#
# Dependencies: pyransac3d, laspy, numpy, scikit-learn (optional, for DBSCAN)
# =============================================================================

import logging
import warnings
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import pyransac3d as pyrsc
    import laspy
    RANSAC_AVAILABLE = True
except ImportError as e:
    RANSAC_AVAILABLE = False
    _IMPORT_ERROR    = str(e)

try:
    from sklearn.cluster import DBSCAN
    DBSCAN_AVAILABLE = True
except ImportError:
    DBSCAN_AVAILABLE = False


# ─── Data structures ──────────────────────────────────────────────────────────

@dataclass
class DetectedCylinder:
    column_id:    int
    centre_x:     float
    centre_y:     float
    radius:       float
    inlier_count: int
    inlier_ratio: float
    height_min:   float
    height_max:   float

    @property
    def diameter(self): return self.radius * 2.0
    @property
    def height(self):   return self.height_max - self.height_min

    def to_dict(self):
        return {
            "column_id":    self.column_id,
            "centre_x":     round(self.centre_x, 4),
            "centre_y":     round(self.centre_y, 4),
            "radius_m":     round(self.radius, 4),
            "diameter_m":   round(self.diameter, 4),
            "height_m":     round(self.height, 4),
            "inlier_count": self.inlier_count,
            "inlier_ratio": round(self.inlier_ratio, 4),
        }


@dataclass
class RansacResult:
    success:          bool
    input_file:       str
    output_file:      str
    cylinders:        list = field(default_factory=list)
    total_input_pts:  int  = 0
    total_labelled:   int  = 0
    unlabelled_pts:   int  = 0
    error_message:    Optional[str] = None

    @property
    def n_columns(self):      return len(self.cylinders)
    @property
    def labelling_ratio(self):
        return self.total_labelled / self.total_input_pts if self.total_input_pts else 0.0

    def summary(self):
        if not self.success:
            return f"RANSAC failed: {self.error_message}"
        lines = [
            f"Colonne rilevate : {self.n_columns}",
            f"Punti input      : {self.total_input_pts:,}",
            f"Punti labellati  : {self.total_labelled:,} ({self.labelling_ratio:.1%})",
            f"Non labellati    : {self.unlabelled_pts:,}",
            "",
        ]
        for c in self.cylinders:
            lines.append(
                f"  Colonna {c.column_id:02d}: "
                f"r={c.radius*100:.1f} cm  "
                f"d={c.diameter*100:.0f} cm  "
                f"h={c.height:.2f} m  "
                f"centro=({c.centre_x:.3f}, {c.centre_y:.3f})  "
                f"inliers={c.inlier_count}"
            )
        return "\n".join(lines)


# ─── Geometric helpers ────────────────────────────────────────────────────────

def _arc_coverage_deg(pts_xy: np.ndarray, cx: float, cy: float) -> float:
    """Angular arc coverage around (cx, cy). Full ring = 360°."""
    dx = pts_xy[:, 0] - cx
    dy = pts_xy[:, 1] - cy
    angles = np.sort(np.degrees(np.arctan2(dy, dx)) % 360.0)
    if len(angles) < 3:
        return 0.0
    gaps     = np.diff(angles)
    wrap_gap = 360.0 - (angles[-1] - angles[0])
    return 360.0 - max(gaps.max(), wrap_gap)


def _radial_compactness(pts_xy: np.ndarray, cx: float, cy: float, r: float) -> float:
    """
    Ratio std(distances) / r. 
    A perfect circle → 0.0. A wall fragment → >> 0.4.
    Low compactness = tight ring, high compactness = dispersed / wall-like.
    """
    dist = np.sqrt((pts_xy[:, 0] - cx)**2 + (pts_xy[:, 1] - cy)**2)
    return float(np.std(dist) / (r + 1e-9))


def _fit_circle_on_cluster(pts: np.ndarray,
                            ransac_threshold: float,
                            max_iterations: int,
                            min_inliers: int,
                            min_radius: float,
                            max_radius: float,
                            min_arc: float,
                            max_compactness: float) -> tuple:
    """
    Attempt RANSAC circle fit on a point cluster.

    Returns (cx, cy, radius, global_inlier_indices, reject_reason)
    reject_reason is None on success, a string describing the failure otherwise.
    """
    n = len(pts)
    xy_as_3d = np.column_stack([pts[:, 0], pts[:, 1], np.zeros(n)])

    try:
        circ = pyrsc.Circle()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            centre_pt, _normal, radius, inlier_idx = circ.fit(
                xy_as_3d, thresh=ransac_threshold, maxIteration=max_iterations
            )
    except Exception as e:
        return None, None, None, None, f"fit error: {e}"

    n_inl = len(inlier_idx)
    cx, cy = float(centre_pt[0]), float(centre_pt[1])
    r      = float(radius)

    if n_inl < min_inliers:
        return None, None, None, None, f"inliers {n_inl} < {min_inliers}"
    if not (min_radius <= r <= max_radius):
        return None, None, None, None, f"radius {r:.3f}m out of [{min_radius},{max_radius}]"

    inlier_xy = pts[inlier_idx, :2]
    arc = _arc_coverage_deg(inlier_xy, cx, cy)
    if arc < min_arc:
        return None, None, None, None, f"arc {arc:.0f}° < {min_arc}°"

    compact = _radial_compactness(inlier_xy, cx, cy, r)
    if compact > max_compactness:
        return None, None, None, None, f"compactness {compact:.3f} > {max_compactness}"

    return cx, cy, r, inlier_idx, None


# ─── Main function ────────────────────────────────────────────────────────────

def fit_cylinders_ransac(
    input_las_path:   str,
    output_las_path:  str,
    ransac_threshold: float = 0.03,
    min_inliers:      int   = 80,
    max_columns:      int   = 30,
    max_iterations:   int   = 1000,
    min_radius:       float = 0.05,
    max_radius:       float = 1.50,   # walls always >> 10m, columns < 1.5m
    min_arc_coverage: float = 45.0,   # walls < 10°, columns > 45°
    max_compactness:  float = 0.35,
    # DBSCAN pre-clustering
    dbscan_eps:       float = 0.60,
    dbscan_min_pts:   int   = 20,
) -> RansacResult:
    """
    Iterative RANSAC circle fitting for column detection.

    Input cloud: pre-filtered by CloudCompare for vertical surfaces (dip 65-90°).
    May contain both walls and columns — RANSAC discriminates using:
      - max_radius: walls produce radius >> 10m; columns < 1.5m  [primary filter]
      - min_arc_coverage: wall arcs < 10°; column arcs > 45°     [secondary filter]
      - max_compactness: edge case guard

    The curvature pre-filter is NOT required in CloudCompare because max_radius
    is sufficient to exclude wall fragments from RANSAC results.
    """
    if not RANSAC_AVAILABLE:
        return RansacResult(False, input_las_path, "",
                            error_message=f"pyransac3d/laspy not installed: {_IMPORT_ERROR}")
    try:
        # ── Load ─────────────────────────────────────────────────────────────
        logger.info(f"RANSAC col: loading '{input_las_path}'")
        las  = laspy.read(input_las_path)
        pts  = np.vstack([las.x, las.y, las.z]).T.astype(np.float64)
        n_total = len(pts)
        logger.info(f"RANSAC col: {n_total:,} input points, "
                    f"DBSCAN={'on' if DBSCAN_AVAILABLE else 'off'}")

        if n_total < min_inliers * 2:
            return RansacResult(False, input_las_path, "",
                                error_message=f"Troppi pochi punti ({n_total}).",
                                total_input_pts=n_total)

        column_ids   = np.zeros(n_total, dtype=np.int32)
        working_mask = np.ones(n_total, dtype=bool)
        cylinders    = []
        col_id       = 1

        # ── Strategy A: DBSCAN clustering on XY then per-cluster RANSAC ──────
        if DBSCAN_AVAILABLE:
            xy = pts[:, :2]
            labels = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_pts,
                            n_jobs=-1).fit_predict(xy)
            unique_labels = sorted(set(labels) - {-1})
            logger.info(f"RANSAC col: DBSCAN found {len(unique_labels)} clusters "
                        f"(noise={int((labels==-1).sum())})")

            for lbl in unique_labels:
                if col_id > max_columns:
                    break
                cluster_mask   = labels == lbl
                cluster_pts    = pts[cluster_mask]
                cluster_global = np.where(cluster_mask)[0]

                if len(cluster_pts) < min_inliers:
                    continue

                cx, cy, r, inlier_local, reason = _fit_circle_on_cluster(
                    cluster_pts, ransac_threshold, max_iterations,
                    min_inliers, min_radius, max_radius,
                    min_arc_coverage, max_compactness
                )

                if reason:
                    logger.debug(f"  Cluster {lbl}: rejected — {reason}")
                    continue

                global_inlier_idx = cluster_global[inlier_local]
                # Skip if already labelled by a previous iteration
                if (column_ids[global_inlier_idx] > 0).any():
                    continue

                column_ids[global_inlier_idx] = col_id
                working_mask[global_inlier_idx] = False
                col_pts = pts[global_inlier_idx]

                cyl = DetectedCylinder(
                    column_id    = col_id,
                    centre_x     = cx,
                    centre_y     = cy,
                    radius       = r,
                    inlier_count = len(inlier_local),
                    inlier_ratio = len(inlier_local) / len(cluster_pts),
                    height_min   = float(col_pts[:, 2].min()),
                    height_max   = float(col_pts[:, 2].max()),
                )
                cylinders.append(cyl)
                logger.info(
                    f"RANSAC col {col_id} [DBSCAN cluster {lbl}]: "
                    f"r={r*100:.1f}cm, h={cyl.height:.2f}m, "
                    f"inliers={cyl.inlier_count}"
                )
                col_id += 1

        # ── Strategy B: global iterative RANSAC (fallback or complement) ─────
        # Run on remaining unlabelled points (catches columns missed by DBSCAN
        # due to merged clusters or insufficient point density)
        while col_id <= max_columns:
            working_pts = pts[working_mask]
            n_working   = len(working_pts)

            if n_working < min_inliers * 2:
                break

            cx, cy, r, inlier_local, reason = _fit_circle_on_cluster(
                working_pts, ransac_threshold, max_iterations,
                min_inliers, min_radius, max_radius,
                min_arc_coverage, max_compactness
            )

            working_indices   = np.where(working_mask)[0]
            global_inlier_idx = working_indices[inlier_local] if inlier_local is not None else []
            working_mask[global_inlier_idx] = False   # always remove from pool

            if reason:
                logger.info(f"RANSAC col {col_id} [global]: rejected — {reason}")
                # If no valid circle can be found, stop
                if inlier_local is None or len(inlier_local) < min_inliers // 2:
                    break
                continue

            column_ids[global_inlier_idx] = col_id
            col_pts = pts[global_inlier_idx]

            cyl = DetectedCylinder(
                column_id    = col_id,
                centre_x     = cx,
                centre_y     = cy,
                radius       = r,
                inlier_count = len(inlier_local),
                inlier_ratio = len(inlier_local) / n_working,
                height_min   = float(col_pts[:, 2].min()),
                height_max   = float(col_pts[:, 2].max()),
            )
            cylinders.append(cyl)
            logger.info(
                f"RANSAC col {col_id} [global]: "
                f"r={r*100:.1f}cm, h={cyl.height:.2f}m, "
                f"inliers={cyl.inlier_count}"
            )
            col_id += 1

        # ── Save output LAS ───────────────────────────────────────────────────
        total_labelled   = int((column_ids > 0).sum())
        total_unlabelled = n_total - total_labelled
        save_mask        = column_ids > 0 if total_labelled > 0 else np.ones(n_total, bool)

        hdr     = laspy.LasHeader(point_format=las.header.point_format,
                                   version=las.header.version)
        out_las = laspy.LasData(header=hdr)
        out_las.x = las.x[save_mask]
        out_las.y = las.y[save_mask]
        out_las.z = las.z[save_mask]

        for attr in ('red', 'green', 'blue', 'intensity'):
            try:
                setattr(out_las, attr, getattr(las, attr)[save_mask])
            except Exception:
                pass

        out_las.add_extra_dim(laspy.ExtraBytesParams(name="column_id", type=np.int32))
        out_las.column_id = column_ids[save_mask]

        Path(output_las_path).parent.mkdir(parents=True, exist_ok=True)
        out_las.write(output_las_path)
        logger.info(f"RANSAC col: salvato '{output_las_path}' ({total_labelled:,} pts)")

        return RansacResult(
            success         = True,
            input_file      = input_las_path,
            output_file     = output_las_path,
            cylinders       = cylinders,
            total_input_pts = n_total,
            total_labelled  = total_labelled,
            unlabelled_pts  = total_unlabelled,
        )

    except Exception as e:
        logger.error(f"RANSAC col failed: {e}", exc_info=True)
        return RansacResult(False, input_las_path, "", error_message=str(e))
