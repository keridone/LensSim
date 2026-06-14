from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .geometry import Vec3
from .ray import Ray3D
from .optics import refract_at_surface
from .surfaces import SphericalSurface3D, ApertureStop3D, SensorPlane3D


LENS_MODES = {
    "biconvex": "Simple biconvex demonstration lens",
    "double_gauss": "Symmetric Double Gauss demonstration lens",
}


@dataclass
class RaySegment3D:
    start: Vec3
    end: Vec3


@dataclass
class TraceResult3D:
    segments: List[RaySegment3D]
    hit_sensor: Optional[Vec3]
    terminated_reason: Optional[str]


@dataclass
class LensSystem3D:
    surfaces: List[SphericalSurface3D]
    stop: ApertureStop3D
    sensor: SensorPlane3D
    name: str = "LensSystem3D"

    def trace_ray(self, ray: Ray3D) -> TraceResult3D:
        work_ray = Ray3D(ray.origin, ray.direction, ray.wavelength_nm)
        segments: List[RaySegment3D] = []

        elements: List[Tuple[str, object, float]] = []
        for s in self.surfaces:
            elements.append(("surface", s, s.x_vertex))
        elements.append(("stop", self.stop, self.stop.x))
        elements.sort(key=lambda item: item[2])

        for kind, element, _ in elements:
            hit = element.intersect(work_ray)
            if hit is None:
                return TraceResult3D(segments, None, f"未命中 {getattr(element, 'label', kind)}")

            point, _ = hit
            segments.append(RaySegment3D(work_ray.origin, point))

            if kind == "stop":
                work_ray = Ray3D(point, work_ray.direction, work_ray.wavelength_nm)
                continue

            surface = element
            assert isinstance(surface, SphericalSurface3D)
            refracted = refract_at_surface(
                incident=work_ray.direction,
                normal_geom=surface.surface_normal(point),
                n1=surface.n_left,
                n2=surface.n_right,
            )
            if refracted is None:
                return TraceResult3D(segments, None, f"在 {surface.label or 'surface'} 发生全反射")

            work_ray = Ray3D(point, refracted, work_ray.wavelength_nm)

        hit_sensor = self.sensor.intersect(work_ray)
        if hit_sensor is None:
            return TraceResult3D(segments, None, "未命中像面")

        sensor_point, _ = hit_sensor
        segments.append(RaySegment3D(work_ray.origin, sensor_point))
        return TraceResult3D(segments, sensor_point, None)

    def trace_rays(self, rays: List[Ray3D]) -> List[TraceResult3D]:
        return [self.trace_ray(ray) for ray in rays]


def build_biconvex_lens_3d(sensor_x: float = 82.0, stop_radius: float = 7.0) -> LensSystem3D:
    air = 1.0
    glass = 1.5168

    surfaces = [
        SphericalSurface3D(0.0, 50.0, 12.0, air, glass, "front_convex"),
        SphericalSurface3D(8.0, -50.0, 12.0, glass, air, "rear_convex"),
    ]
    stop = ApertureStop3D(x=4.0, radius=stop_radius, label="aperture_stop")
    sensor = SensorPlane3D(x=sensor_x, half_width_y=18.0, half_width_z=18.0, label="sensor")
    return LensSystem3D(surfaces, stop, sensor, "BiconvexDemo3D")


def build_double_gauss_lens_3d(sensor_x: float = 82.0, stop_radius: float = 7.0) -> LensSystem3D:
    air = 1.0
    crown = 1.5168
    flint = 1.6200

    surfaces = [
        SphericalSurface3D(0.0, 80.0, 15.0, air, crown, "dg_front_positive_1"),
        SphericalSurface3D(3.0, -80.0, 15.0, crown, air, "dg_front_positive_2"),
        SphericalSurface3D(5.0, -120.0, 13.0, air, flint, "dg_front_negative_1"),
        SphericalSurface3D(8.0, -240.0, 13.0, flint, air, "dg_front_negative_2"),
        SphericalSurface3D(16.0, 240.0, 13.0, air, flint, "dg_rear_negative_1"),
        SphericalSurface3D(19.0, 120.0, 13.0, flint, air, "dg_rear_negative_2"),
        SphericalSurface3D(21.0, 80.0, 15.0, air, crown, "dg_rear_positive_1"),
        SphericalSurface3D(24.0, -80.0, 15.0, crown, air, "dg_rear_positive_2"),
    ]
    stop = ApertureStop3D(x=12.0, radius=stop_radius, label="aperture_stop")
    sensor = SensorPlane3D(x=sensor_x, half_width_y=18.0, half_width_z=18.0, label="sensor")
    return LensSystem3D(surfaces, stop, sensor, "DoubleGaussDemo3D")


def build_lens_system_3d(
    mode: str = "biconvex",
    sensor_x: float = 82.0,
    stop_radius: float = 7.0,
) -> LensSystem3D:
    normalized_mode = (mode or "biconvex").strip().lower().replace("-", "_")
    aliases = {
        "simple": "biconvex",
        "planar": "biconvex",
        "planar_style": "biconvex",
        "doublegauss": "double_gauss",
        "gauss": "double_gauss",
    }
    normalized_mode = aliases.get(normalized_mode, normalized_mode)

    if normalized_mode == "biconvex":
        return build_biconvex_lens_3d(sensor_x=sensor_x, stop_radius=stop_radius)
    if normalized_mode == "double_gauss":
        return build_double_gauss_lens_3d(sensor_x=sensor_x, stop_radius=stop_radius)

    valid = ", ".join(sorted(LENS_MODES))
    raise ValueError(f"Unknown lens mode '{mode}'. Valid modes: {valid}")


def build_planar_style_lens_3d(sensor_x: float = 82.0, stop_radius: float = 7.0) -> LensSystem3D:
    return build_biconvex_lens_3d(sensor_x=sensor_x, stop_radius=stop_radius)
