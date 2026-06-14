from __future__ import annotations

from pathlib import Path

import numpy as np


def _parse_index(token: str, vertex_count: int) -> int:
    value = int(token.split("/")[0])
    if value < 0:
        return vertex_count + value
    return value - 1


def _sample_segment(p0: np.ndarray, p1: np.ndarray, count: int) -> list[np.ndarray]:
    return [(1.0 - t) * p0 + t * p1 for t in np.linspace(0.0, 1.0, count)]


def _normalize_points(
    points: np.ndarray,
    object_distance: float,
    target_span: float,
) -> np.ndarray:
    center = points.mean(axis=0)
    centered = points - center
    span = np.ptp(centered, axis=0)
    scale = target_span / max(float(span.max()), 1e-9)
    normalized = centered * scale

    # OBJ model coordinates are mapped to optical coordinates as:
    # model z -> optical x(depth), model x -> optical y, model y -> optical z.
    optical = np.column_stack(
        [
            -object_distance + normalized[:, 2],
            normalized[:, 0],
            normalized[:, 1],
        ]
    )
    return optical


def load_obj_as_target_points(
    path: str | Path,
    object_distance: float = 200.0,
    target_span: float = 56.0,
    edge_samples: int = 18,
    max_points: int = 420,
) -> np.ndarray:
    path = Path(path)
    vertices: list[list[float]] = []
    edges: set[tuple[int, int]] = set()

    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "v" and len(parts) >= 4:
            vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif parts[0] == "l" and len(parts) >= 3:
            indices = [_parse_index(token, len(vertices)) for token in parts[1:]]
            for a, b in zip(indices, indices[1:]):
                edges.add(tuple(sorted((a, b))))
        elif parts[0] == "f" and len(parts) >= 4:
            indices = [_parse_index(token, len(vertices)) for token in parts[1:]]
            for a, b in zip(indices, indices[1:] + indices[:1]):
                edges.add(tuple(sorted((a, b))))

    if not vertices:
        raise ValueError(f"No vertices found in OBJ model: {path}")

    verts = np.asarray(vertices, dtype=float)
    samples: list[np.ndarray] = [vertex for vertex in verts]
    for a, b in sorted(edges):
        if 0 <= a < len(verts) and 0 <= b < len(verts):
            samples.extend(_sample_segment(verts[a], verts[b], edge_samples))

    sample_array = np.asarray(samples, dtype=float)
    if len(sample_array) > max_points:
        indices = np.linspace(0, len(sample_array) - 1, max_points).astype(int)
        sample_array = sample_array[indices]

    optical_points = _normalize_points(sample_array, object_distance, target_span)
    z = optical_points[:, 2]
    if np.ptp(z) > 1e-9:
        intensity = 0.55 + 0.45 * (z - z.min()) / np.ptp(z)
    else:
        intensity = np.ones(len(optical_points), dtype=float)
    return np.column_stack([optical_points, intensity])
