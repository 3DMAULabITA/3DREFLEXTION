# =============================================================================
# ransac_vault.py  —  RANSAC geometric fitting for vaults and domes (WF-17)
#
# Two complementary strategies cover the main typologies of curved overhead
# architectural surfaces:
#
#   RANSAC Sphere   → domes, apsidal vaults, hemispherical crowns
#     pyransac3d.Sphere — 4 degrees of freedom (cx, cy, cz, r)
#     Acceptance criteria: radius in [r_min, r_max], inlier ratio >= min_ratio,
#     hemisphere fraction (z >= cz) >= 0.30 to reject random spheres.
#
#   RANSAC Circle XY (barrel vault detector)
#     A barrel vault is a cylinder, but its axis is *horizontal* not vertical.
#     We project the cloud onto a vertical cross-section plane (XZ or YZ),
#     fit circles in 2D, then accept if the arc spans an angular range >= 45°
#     in the upper semicircle (z >= arc centre).
#     Uses pyransac3d.Circle on the XZ projection.
#
# Output: LAS file with scalar field  vault_id  (0 = unlabelled, >0 = element)
# The shape_type field encodes the geometry: 1 = sphere/dome, 2 = barrel vault.
#
# Dependencies: pyransac3d, laspy, numpy
# =============================================================================

import os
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
    RANSAC_VAULT_AVAILABLE = True
except ImportError as e:
    RANSAC_VAULT_AVAILABLE = False
    _IMPORT_ERROR = str(e)


# ─── Data structures ──────────────────────────────────────────────────────────

@dataclass
class DetectedVaultElement:
    """Geometric parameters of one detected vault or dome element."""
    element_id:   int
    shape_type:   str         # "dome" | "barrel_vault"
    # Shared
    inlier_count: int
    inlier_ratio: float
    # Dome specific
    centre_x:     float = 0.0
    centre_y:     float = 0.0
    centre_z:     float = 0.0
    radius:       float = 0.0
    # Barrel vault specific (2D circle in XZ plane)
    arc_centre_x: float = 0.0
    arc_centre_z: float = 0.0
    arc_radius:   float = 0.0
    arc_span_deg: float = 0.0

    @property
    def diameter(self): return self.radius * 2.0

    def to_dict(self):
        d = {
            "element_id":   self.element_id,
            "shape_type":   self.shape_type,
            "inlier_count": self.inlier_count,
            "inlier_ratio": round(self.inlier_ratio, 4),
        }
        if self.shape_type == "dome":
            d.update({
                "centre_x": round(self.centre_x, 4),
                "centre_y": round(self.centre_y, 4),
                "centre_z": round(self.centre_z, 4),
                "radius_m": round(self.radius, 4),
                "diameter_m": round(self.diameter, 4),
            })
        else:
            d.update({
                "arc_centre_x": round(self.arc_centre_x, 4),
                "arc_centre_z": round(self.arc_centre_z, 4),
                "arc_radius_m": round(self.arc_radius, 4),
                "arc_span_deg": round(self.arc_span_deg, 1),
            })
        return d


@dataclass
class RansacVaultResult:
    success:          bool
    input_file:       str
    output_file:      str
    elements:         list = field(default_factory=list)
    total_input_pts:  int  = 0
    total_labelled:   int  = 0
    error_message:    Optional[str] = None

    @property
    def n_elements(self):      return len(self.elements)
    @property
    def n_domes(self):         return sum(1 for e in self.elements if e.shape_type == "dome")
    @property
    def n_barrel_vaults(self): return sum(1 for e in self.elements if e.shape_type == "barrel_vault")
    @property
    def labelling_ratio(self):
        return self.total_labelled / self.total_input_pts if self.total_input_pts else 0.0

    def summary(self):
        if not self.success:
            return f"RANSAC vault failed: {self.error_message}"
        lines = [
            f"Vault elements detected : {self.n_elements}",
            f"  Domes          : {self.n_domes}",
            f"  Barrel vaults  : {self.n_barrel_vaults}",
            f"Input points     : {self.total_input_pts:,}",
            f"Labelled points  : {self.total_labelled:,} ({self.labelling_ratio:.1%})",
            "",
        ]
        for e in self.elements:
            if e.shape_type == "dome":
                lines.append(
                    f"  Element {e.element_id:02d} [DOME]: "
                    f"r={e.radius:.2f}m  "
                    f"centre=({e.centre_x:.2f}, {e.centre_y:.2f}, {e.centre_z:.2f})  "
                    f"inliers={e.inlier_count}"
                )
            else:
                lines.append(
                    f"  Element {e.element_id:02d} [BARREL]: "
                    f"r={e.arc_radius:.2f}m  "
                    f"arc={e.arc_span_deg:.0f}°  "
                    f"inliers={e.inlier_count}"
                )
        return "\n".join(lines)


# ─── Arc coverage helpers ─────────────────────────────────────────────────────

def _arc_coverage_upper(pts: np.ndarray, cx: float, cz: float) -> tuple[float, float]:
    """
    Returns (total_arc_deg, upper_arc_deg) for a 2D point set around (cx, cz).
    upper_arc_deg covers only angles where z >= cz (upper semicircle).
    """
    dx = pts[:, 0] - cx
    dz = pts[:, 1] - cz
    angles = np.degrees(np.arctan2(dz, dx)) % 360.0

    if len(angles) < 3:
        return 0.0, 0.0

    # Total arc coverage
    sorted_a = np.sort(angles)
    gaps      = np.diff(sorted_a)
    wrap_gap  = 360.0 - (sorted_a[-1] - sorted_a[0])
    total_arc = 360.0 - max(gaps.max(), wrap_gap)

    # Upper semicircle coverage (angles in [0, 180] = z >= cz)
    upper_mask = (angles >= 0) & (angles <= 180)
    upper_angles = np.sort(angles[upper_mask])
    if len(upper_angles) < 3:
        upper_arc = 0.0
    else:
        up_gaps    = np.diff(upper_angles)
        upper_arc  = upper_angles[-1] - upper_angles[0] - (up_gaps.max() if len(up_gaps) else 0)
        upper_arc  = max(0.0, upper_arc)

    return total_arc, upper_arc


# ─── Main fitting function ────────────────────────────────────────────────────

def fit_vaults_ransac(
    input_las_path:    str,
    output_las_path:   str,
    ransac_threshold:  float = 0.05,   # metres — relaxed vs columns
    min_inliers:       int   = 150,    # vaults are larger surfaces
    max_elements:      int   = 20,
    max_iterations:    int   = 800,
    # Sphere (dome) constraints
    dome_min_radius:   float = 0.50,   # metres
    dome_max_radius:   float = 15.0,   # metres
    dome_min_hemi:     float = 0.30,   # fraction of inliers in upper hemisphere
    # Barrel vault constraints
    barrel_min_radius: float = 0.50,
    barrel_max_radius: float = 15.0,
    barrel_min_arc:    float = 45.0,   # degrees in upper semicircle
    # Strategy order
    try_domes:         bool  = True,
    try_barrels:       bool  = True,
) -> RansacVaultResult:
    """
    Iterative RANSAC fitting for vaults and domes.

    Strategy:
      1. Try RANSAC Sphere on the full 3D cloud  → domes
      2. Try RANSAC Circle on the XZ projection  → barrel vaults
      Both strategies alternate until no more elements are found.
    """
    if not RANSAC_VAULT_AVAILABLE:
        return RansacVaultResult(
            False, input_las_path, "",
            error_message=f"pyransac3d/laspy not installed: {_IMPORT_ERROR}"
        )

    try:
        # ── Load ─────────────────────────────────────────────────────────────
        logger.info(f"RANSAC vault: loading '{input_las_path}'")
        las  = laspy.read(input_las_path)
        pts  = np.vstack([las.x, las.y, las.z]).T.astype(np.float64)
        n_total = len(pts)
        logger.info(f"RANSAC vault: {n_total:,} input points")

        if n_total < min_inliers * 2:
            return RansacVaultResult(
                False, input_las_path, "",
                error_message=f"Too few input points ({n_total}).",
                total_input_pts=n_total
            )

        # ── Iterative fitting ─────────────────────────────────────────────────
        vault_ids   = np.zeros(n_total, dtype=np.int32)
        shape_types = np.zeros(n_total, dtype=np.int32)  # 1=dome, 2=barrel
        working_mask = np.ones(n_total, dtype=bool)
        elements: list[DetectedVaultElement] = []
        el_id = 1

        while el_id <= max_elements:
            working_pts = pts[working_mask]
            n_working   = len(working_pts)

            if n_working < min_inliers * 2:
                logger.info(f"RANSAC vault: stopping — {n_working} points remain")
                break

            best_element    = None
            best_inlier_idx = None
            best_inlier_n   = 0

            # ── Try Sphere (dome) ─────────────────────────────────────────────
            if try_domes:
                try:
                    sph_model = pyrsc.Sphere()
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        centre_pt, radius, inlier_idx = sph_model.fit(
                            working_pts, thresh=ransac_threshold,
                            maxIteration=max_iterations
                        )
                    n_inl = len(inlier_idx)
                    cx, cy, cz = float(centre_pt[0]), float(centre_pt[1]), float(centre_pt[2])
                    r = float(radius)

                    if (n_inl >= min_inliers
                            and dome_min_radius <= r <= dome_max_radius):
                        # Fraction of inliers in upper hemisphere (z >= cz)
                        inlier_pts = working_pts[inlier_idx]
                        hemi_frac  = float((inlier_pts[:, 2] >= cz).mean())
                        if hemi_frac >= dome_min_hemi and n_inl > best_inlier_n:
                            best_inlier_n   = n_inl
                            best_inlier_idx = inlier_idx
                            best_element    = DetectedVaultElement(
                                element_id   = el_id,
                                shape_type   = "dome",
                                inlier_count = n_inl,
                                inlier_ratio = n_inl / n_working,
                                centre_x = cx, centre_y = cy, centre_z = cz,
                                radius   = r,
                            )
                except Exception as e:
                    logger.debug(f"Sphere RANSAC iter {el_id}: {e}")

            # ── Try Circle on XZ (barrel vault) ──────────────────────────────
            if try_barrels:
                try:
                    # Project to XZ plane
                    xz_as_3d = np.column_stack([
                        working_pts[:, 0],
                        working_pts[:, 2],
                        np.zeros(n_working)
                    ])
                    circ_model = pyrsc.Circle()
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        centre_pt, _normal, radius, inlier_idx = circ_model.fit(
                            xz_as_3d, thresh=ransac_threshold,
                            maxIteration=max_iterations
                        )
                    n_inl = len(inlier_idx)
                    cx_arc = float(centre_pt[0])
                    cz_arc = float(centre_pt[1])
                    r_arc  = float(radius)

                    if (n_inl >= min_inliers
                            and barrel_min_radius <= r_arc <= barrel_max_radius):
                        inlier_xz = working_pts[inlier_idx, :][:, [0, 2]]
                        _, upper_arc = _arc_coverage_upper(inlier_xz, cx_arc, cz_arc)

                        if upper_arc >= barrel_min_arc and n_inl > best_inlier_n:
                            best_inlier_n   = n_inl
                            best_inlier_idx = inlier_idx
                            best_element    = DetectedVaultElement(
                                element_id   = el_id,
                                shape_type   = "barrel_vault",
                                inlier_count = n_inl,
                                inlier_ratio = n_inl / n_working,
                                arc_centre_x = cx_arc,
                                arc_centre_z = cz_arc,
                                arc_radius   = r_arc,
                                arc_span_deg = upper_arc,
                            )
                except Exception as e:
                    logger.debug(f"Circle/barrel RANSAC iter {el_id}: {e}")

            # ── Accept or stop ────────────────────────────────────────────────
            if best_element is None or best_inlier_idx is None:
                logger.info(f"RANSAC vault: no more elements found at iter {el_id}")
                break

            working_indices     = np.where(working_mask)[0]
            global_inlier_idx   = working_indices[best_inlier_idx]
            working_mask[global_inlier_idx] = False
            vault_ids[global_inlier_idx]    = el_id
            shape_types[global_inlier_idx]  = 1 if best_element.shape_type == "dome" else 2

            elements.append(best_element)
            logger.info(
                f"RANSAC vault: element {el_id} [{best_element.shape_type}] — "
                f"r={best_element.radius if best_element.shape_type=='dome' else best_element.arc_radius:.2f}m, "
                f"inliers={best_inlier_n} ({best_inlier_n/n_working:.1%})"
            )
            el_id += 1

        # ── Save output LAS ───────────────────────────────────────────────────
        total_labelled   = int((vault_ids > 0).sum())
        save_mask        = vault_ids > 0 if total_labelled > 0 else np.ones(n_total, bool)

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

        out_las.add_extra_dim(laspy.ExtraBytesParams(name="vault_id",   type=np.int32))
        out_las.add_extra_dim(laspy.ExtraBytesParams(name="shape_type", type=np.int32))
        out_las.vault_id   = vault_ids[save_mask]
        out_las.shape_type = shape_types[save_mask]

        Path(output_las_path).parent.mkdir(parents=True, exist_ok=True)
        out_las.write(output_las_path)
        logger.info(f"RANSAC vault: saved '{output_las_path}' ({total_labelled:,} pts)")

        return RansacVaultResult(
            success         = True,
            input_file      = input_las_path,
            output_file     = output_las_path,
            elements        = elements,
            total_input_pts = n_total,
            total_labelled  = total_labelled,
        )

    except Exception as e:
        logger.error(f"RANSAC vault failed: {e}", exc_info=True)
        return RansacVaultResult(False, input_las_path, "", error_message=str(e))
