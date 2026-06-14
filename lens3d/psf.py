from __future__ import annotations

from typing import List
import numpy as np

from .system import TraceResult3D


def sensor_hits(results: List[TraceResult3D]) -> np.ndarray:
    pts = []
    for r in results:
        if r.hit_sensor is not None:
            pts.append((r.hit_sensor.y, r.hit_sensor.z))
    if not pts:
        return np.zeros((0, 2), dtype=float)
    return np.asarray(pts, dtype=float)


def hits_to_psf(
    hits_yz: np.ndarray,
    sensor_half_width_y: float,
    sensor_half_width_z: float,
    image_shape: tuple[int, int] = (129, 129),
    normalize: bool = True,
) -> np.ndarray:
    h, w = image_shape
    psf = np.zeros((h, w), dtype=float)
    if len(hits_yz) == 0:
        return psf

    y = hits_yz[:, 0]
    z = hits_yz[:, 1]

    # 映射到像素坐标：z 对应行，y 对应列
    cols = (y + sensor_half_width_y) / (2 * sensor_half_width_y) * (w - 1)
    rows = (z + sensor_half_width_z) / (2 * sensor_half_width_z) * (h - 1)

    rows_i = np.clip(np.rint(rows).astype(int), 0, h - 1)
    cols_i = np.clip(np.rint(cols).astype(int), 0, w - 1)

    for r, c in zip(rows_i, cols_i):
        psf[r, c] += 1.0

    if normalize and psf.sum() > 0:
        psf /= psf.sum()
    return psf


def crop_psf_center(psf: np.ndarray, crop_shape: tuple[int, int] = (65, 65)) -> np.ndarray:
    h, w = psf.shape
    ch, cw = crop_shape
    cy, cx = h // 2, w // 2
    y0 = max(0, cy - ch // 2)
    x0 = max(0, cx - cw // 2)
    return psf[y0:y0 + ch, x0:x0 + cw]
