from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import math

from .geometry import Vec3
from .ray import Ray3D

EPS = 1e-9
INF_RADIUS = 1e12


@dataclass
class SphericalSurface3D:
    x_vertex: float
    radius: float
    aperture_radius: float
    n_left: float
    n_right: float
    label: str = ""

    @property
    def is_plane(self) -> bool:
        return abs(self.radius) > INF_RADIUS

    @property
    def center(self) -> Vec3:
        if self.is_plane:
            return Vec3(float("inf"), 0.0, 0.0)
        return Vec3(self.x_vertex + self.radius, 0.0, 0.0)

    def intersect(self, ray: Ray3D) -> Optional[Tuple[Vec3, float]]:
        if self.is_plane:
            if abs(ray.direction.x) < EPS:
                return None
            t = (self.x_vertex - ray.origin.x) / ray.direction.x
            if t <= EPS:
                return None
            p = ray.point_at(t)
            if p.y * p.y + p.z * p.z > self.aperture_radius * self.aperture_radius + EPS:
                return None
            return p, t

        c = self.center
        oc = ray.origin - c
        d = ray.direction

        a = d.dot(d)
        b = 2.0 * oc.dot(d)
        cc = oc.dot(oc) - self.radius * self.radius
        disc = b * b - 4.0 * a * cc
        if disc < 0:
            return None

        sqrt_disc = math.sqrt(disc)
        t1 = (-b - sqrt_disc) / (2.0 * a)
        t2 = (-b + sqrt_disc) / (2.0 * a)
        candidates = [t for t in (t1, t2) if t > EPS]
        if not candidates:
            return None

        candidates.sort()
        for t in candidates:
            p = ray.point_at(t)
            if p.y * p.y + p.z * p.z <= self.aperture_radius * self.aperture_radius + EPS:
                return p, t
        return None

    def surface_normal(self, point: Vec3) -> Vec3:
        if self.is_plane:
            return Vec3(1.0, 0.0, 0.0)
        return (point - self.center).normalized()


@dataclass
class ApertureStop3D:
    x: float
    radius: float
    label: str = "stop"

    def intersect(self, ray: Ray3D) -> Optional[Tuple[Vec3, float]]:
        if abs(ray.direction.x) < EPS:
            return None
        t = (self.x - ray.origin.x) / ray.direction.x
        if t <= EPS:
            return None
        p = ray.point_at(t)
        if p.y * p.y + p.z * p.z > self.radius * self.radius + EPS:
            return None
        return p, t


@dataclass
class SensorPlane3D:
    x: float
    half_width_y: float
    half_width_z: float
    label: str = "sensor"

    def intersect(self, ray: Ray3D) -> Optional[Tuple[Vec3, float]]:
        if abs(ray.direction.x) < EPS:
            return None
        t = (self.x - ray.origin.x) / ray.direction.x
        if t <= EPS:
            return None
        p = ray.point_at(t)
        if abs(p.y) > self.half_width_y + EPS or abs(p.z) > self.half_width_z + EPS:
            return None
        return p, t
