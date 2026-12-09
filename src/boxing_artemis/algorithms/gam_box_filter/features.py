"""Extract the GAM features from aligned sample arrays and box geometry."""

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt


def signed_distance(mask):
    """Calculate signed pixel distance with a periodic circumferential axis."""
    tiled = np.concatenate([mask] * 3, axis=0)
    distance = distance_transform_edt(~tiled) - distance_transform_edt(tiled)
    return distance[mask.shape[0] : 2 * mask.shape[0]]


def read_fusion(path):
    """Read a Fusion CSV and validate its axial and circumferential axes."""
    frame = pd.read_csv(path, index_col=0)
    image = frame.to_numpy(dtype=float)
    axial = frame.columns.to_numpy(dtype=float)
    circ = frame.index.to_numpy(dtype=float)
    if not len(axial) or not len(circ) or not np.isfinite(axial).all() or not np.isfinite(circ).all():
        raise ValueError(f"{path}: invalid Fusion coordinates")
    if not np.all(np.diff(axial) > 0) or not np.all(np.diff(circ) > 0):
        raise ValueError(f"{path}: coordinates must be strictly increasing")
    return image, axial, circ


def extract_sample(image, axial, circ, mfl, cf, ro, boxes):  # noqa: PLR0913
    """Extract features for eligible boxes in one aligned Fusion window."""
    if any(array.shape != image.shape for array in (mfl, cf, ro)):
        raise ValueError("Fusion, MFLA, CF mask and RO mask must share a grid")
    if not cf.any():
        raise ValueError("CF mask is empty")
    with np.errstate(all="ignore"):
        fusion_deb = image - np.nanmedian(image, axis=0, keepdims=True)
        cf_level = float(np.nanmedian(image[cf]))
        mfl_deb = mfl - np.nanmedian(mfl, axis=0, keepdims=True)
        spread = max(1.4826 * float(np.nanmedian(np.abs(mfl_deb - np.nanmedian(mfl_deb)))), 1e-4)
        mfl_z = mfl_deb / spread
    if not np.isfinite(cf_level) or not np.isfinite(spread):
        raise ValueError("Invalid Fusion CF background or MFLA normalization")
    sd_cf, sd_ro = signed_distance(cf), signed_distance(ro)
    n_circ, n_ax = image.shape
    rows = []
    for box in boxes.itertuples(index=False):
        a0 = int(np.argmin(np.abs(axial - max(box.DISTANCE, axial.min()))))
        a1 = int(np.argmin(np.abs(axial - min(box.x1, axial.max()))))
        c0 = int(np.argmin(np.abs(circ - box.ANGLE % 360)))
        width = min(n_circ, round(box.WIDTH / (360.0 / n_circ)) + 1)
        circ_idx = np.arange(c0, c0 + width) % n_circ
        ax_idx = np.arange(a0, a1 + 1)
        sl = np.ix_(circ_idx, ax_idx)
        patch = image[sl]
        if np.isnan(patch).all() or not ro[sl].any():
            continue
        pc, pa = np.unravel_index(np.nanargmax(patch), patch.shape)
        peak, mean = float(np.nanmax(patch)), float(np.nanmean(patch))
        ring_c = np.arange(c0 - 10, c0 + width + 10) % n_circ
        ring_a = np.arange(max(a0 - 10, 0), min(a1 + 10, n_ax - 1) + 1)
        inner = np.isin(ring_c, circ_idx)[:, None] & np.isin(ring_a, ax_idx)[None, :]
        ring = image[np.ix_(ring_c, ring_a)].copy()
        mring = np.abs(mfl_z[np.ix_(ring_c, ring_a)])
        ring[inner], mring[inner] = np.nan, np.nan
        with np.errstate(all="ignore"):
            ring_std = float(np.nanstd(ring))
            mpatch = mfl_z[sl]
            rows.append(
                {
                    "box_id": box.ID,
                    "peak": peak,
                    "mean": mean,
                    "sd_cf_peak": float(sd_cf[circ_idx[pc], ax_idx[pa]]),
                    "sd_ro_peak": float(sd_ro[circ_idx[pc], ax_idx[pa]]),
                    "cf_frac": float(cf[sl].mean()),
                    "ro_frac": float(ro[sl].mean()),
                    "area": patch.size,
                    "n_axial": len(ax_idx),
                    "n_width": width,
                    "peak_over_mean": peak / mean if mean > 0 else np.nan,
                    "peak_deb": float(np.nanmax(fusion_deb[sl])),
                    "mean_deb": float(np.nanmean(fusion_deb[sl])),
                    "ring_z": (peak - float(np.nanmedian(ring))) / ring_std if ring_std > 0 else np.nan,
                    "peak_minus_cf": peak - cf_level,
                    "mfl_max_z": float(np.nanmax(mpatch)),
                    "mfl_min_z": float(np.nanmin(mpatch)),
                    "mfl_range_z": float(np.nanmax(mpatch) - np.nanmin(mpatch)),
                    "mfl_std_z": float(np.nanstd(mpatch)),
                    "mfl_ring_z": float(np.nanmax(np.abs(mpatch)) - np.nanmedian(mring)),
                }
            )
    return rows
