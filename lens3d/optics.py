from __future__ import annotations

import math
from typing import Optional
from .geometry import Vec3


def refract_at_surface(incident: Vec3, normal_geom: Vec3, n1: float, n2: float) -> Optional[Vec3]:
    i = incident.normalized()
    n = normal_geom.normalized()

    # 让法线朝向入射介质
    if i.dot(n) > 0:
        n = Vec3(-n.x, -n.y, -n.z)

    eta = n1 / n2
    cos_i = -i.dot(n)
    sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i)
    if sin2_t > 1.0:
        return None

    cos_t = math.sqrt(max(0.0, 1.0 - sin2_t))
    t = i * eta + n * (eta * cos_i - cos_t)
    return t.normalized()
