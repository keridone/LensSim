from __future__ import annotations

from typing import List
import math
import numpy as np

from .geometry import Vec3
from .ray import Ray3D


def concentric_disk_samples(radius: float, radial_steps: int = 5, angular_steps: int = 20) -> List[tuple[float, float]]:
    samples: List[tuple[float, float]] = [(0.0, 0.0)]
    for i in range(1, radial_steps + 1):
        r = radius * i / radial_steps
        count = max(8, angular_steps * i)
        for j in range(count):
            theta = 2.0 * math.pi * j / count
            y = r * math.cos(theta)
            z = r * math.sin(theta)
            samples.append((y, z))
    return samples


def random_disk_samples(radius: float, n: int = 200, seed: int = 0) -> List[tuple[float, float]]:
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    v = rng.random(n)
    r = radius * np.sqrt(u)
    theta = 2.0 * math.pi * v
    y = r * np.cos(theta)
    z = r * np.sin(theta)
    return list(zip(y.tolist(), z.tolist()))


def generate_object_rays_via_stop_3d(
    object_point: Vec3,
    stop_x: float,
    stop_radius: float,
    radial_steps: int = 5,
    angular_steps: int = 12,
    fill_ratio: float = 0.95,
    mode: str = "rings",
    random_samples: int = 200,
    seed: int = 0,
) -> List[Ray3D]:
    pupil_radius = stop_radius * fill_ratio
    if mode == "rings":
        targets = concentric_disk_samples(pupil_radius, radial_steps=radial_steps, angular_steps=angular_steps)
    elif mode == "random":
        targets = random_disk_samples(pupil_radius, n=random_samples, seed=seed)
    else:
        raise ValueError("mode must be 'rings' or 'random'")

    rays: List[Ray3D] = []
    for y, z in targets:
        target = Vec3(stop_x, y, z)
        direction = (target - object_point).normalized()
        rays.append(Ray3D(object_point, direction))
    return rays
