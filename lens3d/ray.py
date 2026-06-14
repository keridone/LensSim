from __future__ import annotations

from dataclasses import dataclass
from .geometry import Vec3


@dataclass
class Ray3D:
    origin: Vec3
    direction: Vec3
    wavelength_nm: float = 550.0

    def __post_init__(self) -> None:
        self.direction = self.direction.normalized()

    def point_at(self, t: float) -> Vec3:
        return self.origin + self.direction * t
