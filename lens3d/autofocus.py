from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List
import math
import numpy as np

from .geometry import Vec3
from .sampling import generate_object_rays_via_stop_3d
from .system import LensSystem3D, TraceResult3D


@dataclass
class FocusScanResult:
    sensor_x: float
    rms_radius: float
    hit_count: int


def surface_rear_extent_x(lens: LensSystem3D) -> float:
    rear_x = lens.stop.x
    for surface in lens.surfaces:
        if surface.is_plane:
            rear_x = max(rear_x, surface.x_vertex)
            continue

        radius_abs = abs(surface.radius)
        aperture = min(surface.aperture_radius, radius_abs)
        sag_root = math.sqrt(max(0.0, radius_abs * radius_abs - aperture * aperture))
        branch_a = surface.center.x - sag_root
        branch_b = surface.center.x + sag_root
        aperture_edge_x = (
            branch_a
            if abs(branch_a - surface.x_vertex) <= abs(branch_b - surface.x_vertex)
            else branch_b
        )
        rear_x = max(rear_x, surface.x_vertex, aperture_edge_x)
    return rear_x


def minimum_sensor_x(lens: LensSystem3D, clearance: float = 0.1) -> float:
    return surface_rear_extent_x(lens) + clearance


def sensor_hits(results: List[TraceResult3D]) -> np.ndarray:
    pts = []
    for r in results:
        if r.hit_sensor is not None:
            pts.append((r.hit_sensor.y, r.hit_sensor.z))
    if not pts:
        return np.zeros((0, 2), dtype=float)
    return np.asarray(pts, dtype=float)


def spot_rms_radius(results: List[TraceResult3D]) -> float:
    hits = sensor_hits(results)
    if len(hits) == 0:
        return float("inf")
    center = hits.mean(axis=0)
    rr = np.sum((hits - center) ** 2, axis=1)
    return float(np.sqrt(rr.mean()))


def trace_object_point_for_focus(
    lens: LensSystem3D,
    object_point: Vec3,
    radial_steps: int = 7,
    angular_steps: int = 18,
    fill_ratio: float = 0.98,
    sampling_mode: str = "random",
    random_samples: int = 400,
    seed: int = 0,
) -> List[TraceResult3D]:
    rays = generate_object_rays_via_stop_3d(
        object_point=object_point,
        stop_x=lens.stop.x,
        stop_radius=lens.stop.radius,
        radial_steps=radial_steps,
        angular_steps=angular_steps,
        fill_ratio=fill_ratio,
        mode=sampling_mode,
        random_samples=random_samples,
        seed=seed,
    )
    return lens.trace_rays(rays)


def scan_best_sensor_x(
    lens: LensSystem3D,
    object_point: Vec3,
    sensor_x_values: Iterable[float],
    radial_steps: int = 7,
    angular_steps: int = 18,
    fill_ratio: float = 0.98,
    sampling_mode: str = "random",
    random_samples: int = 400,
    seed: int = 0,
    min_sensor_x: float | None = None,
) -> tuple[float, List[FocusScanResult]]:
    original_x = lens.sensor.x
    min_x = minimum_sensor_x(lens) if min_sensor_x is None else float(min_sensor_x)
    curve: List[FocusScanResult] = []

    for sx in sensor_x_values:
        if float(sx) < min_x:
            curve.append(FocusScanResult(float(sx), float("inf"), 0))
            continue

        lens.sensor.x = float(sx)
        results = trace_object_point_for_focus(
            lens=lens,
            object_point=object_point,
            radial_steps=radial_steps,
            angular_steps=angular_steps,
            fill_ratio=fill_ratio,
            sampling_mode=sampling_mode,
            random_samples=random_samples,
            seed=seed,
        )
        hits = sensor_hits(results)
        curve.append(
            FocusScanResult(
                sensor_x=float(sx),
                rms_radius=spot_rms_radius(results),
                hit_count=len(hits),
            )
        )

    lens.sensor.x = original_x
    valid_curve = [item for item in curve if np.isfinite(item.rms_radius) and item.hit_count > 0]
    if not valid_curve:
        raise ValueError(f"No valid sensor positions at or behind x={min_x:.3f} mm")

    best = min(valid_curve, key=lambda r: (r.rms_radius, -r.hit_count))
    return best.sensor_x, curve


def analyze_focus_curve(curve: List[FocusScanResult]) -> dict:
    valid = [
        (idx, item)
        for idx, item in enumerate(curve)
        if np.isfinite(item.rms_radius) and item.hit_count > 0
    ]
    if not valid:
        return {
            "focus_found": False,
            "reason": "no_valid_sensor_positions",
        }

    best_index, best = min(valid, key=lambda pair: (pair[1].rms_radius, -pair[1].hit_count))
    valid_indices = [idx for idx, _ in valid]
    at_lower_boundary = best_index == min(valid_indices)
    at_upper_boundary = best_index == max(valid_indices)
    focus_found = not at_lower_boundary and not at_upper_boundary

    reason = "interior_minimum"
    if at_lower_boundary:
        reason = "best_at_lower_boundary"
    elif at_upper_boundary:
        reason = "best_at_upper_boundary"

    return {
        "focus_found": focus_found,
        "reason": reason,
        "best_sensor_x_mm": float(best.sensor_x),
        "best_rms_radius_mm": float(best.rms_radius),
        "best_hit_count": int(best.hit_count),
        "valid_sensor_min_mm": float(curve[min(valid_indices)].sensor_x),
        "valid_sensor_max_mm": float(curve[max(valid_indices)].sensor_x),
    }
