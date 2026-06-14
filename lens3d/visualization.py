from __future__ import annotations

from pathlib import Path
from typing import List, Optional
import math

import matplotlib.pyplot as plt
import numpy as np

from .autofocus import FocusScanResult
from .geometry import Vec3
from .system import LensSystem3D, TraceResult3D


plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "SimSun",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def _finish_figure(save_path: Optional[str] = None) -> None:
    if save_path is None:
        plt.show()
        return

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_three_views(
    lens: LensSystem3D,
    results: List[TraceResult3D],
    object_point: Optional[Vec3] = None,
    title: str = "3D Lens Demo",
    show_failed: bool = True,
    save_path: Optional[str] = None,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    ax_xy, ax_xz, ax_yz = axes

    ax_xy.axhline(0.0, linewidth=1.0)
    ax_xz.axhline(0.0, linewidth=1.0)
    ax_yz.axhline(0.0, linewidth=1.0)
    ax_yz.axvline(0.0, linewidth=1.0)

    y = np.linspace(-18, 18, 300)
    for s in lens.surfaces:
        r = s.aperture_radius
        ys = y[np.abs(y) <= r]
        if s.is_plane:
            xs = np.full_like(ys, s.x_vertex)
        else:
            cx = s.center.x
            rr = s.radius * s.radius
            xs = []
            for yy in ys:
                val = rr - yy * yy
                if val < 0:
                    xs.append(np.nan)
                    continue
                root = math.sqrt(val)
                x1 = cx - root
                x2 = cx + root
                xs.append(x1 if abs(x1 - s.x_vertex) < abs(x2 - s.x_vertex) else x2)
            xs = np.array(xs)
        ax_xy.plot(xs, ys, linewidth=2)
        ax_xz.plot(xs, ys, linewidth=2)

    ax_xy.plot([lens.stop.x, lens.stop.x], [-lens.stop.radius, lens.stop.radius], linewidth=3)
    ax_xz.plot([lens.stop.x, lens.stop.x], [-lens.stop.radius, lens.stop.radius], linewidth=3)
    ax_xy.plot([lens.sensor.x, lens.sensor.x], [-lens.sensor.half_width_y, lens.sensor.half_width_y], linewidth=3)
    ax_xz.plot([lens.sensor.x, lens.sensor.x], [-lens.sensor.half_width_z, lens.sensor.half_width_z], linewidth=3)

    if object_point is not None:
        ax_xy.scatter([object_point.x], [object_point.y], s=30)
        ax_xz.scatter([object_point.x], [object_point.z], s=30)
        ax_xy.text(object_point.x - 5, object_point.y + 1.0, "Object")
        ax_xz.text(object_point.x - 5, object_point.z + 1.0, "Object")

    hits_y = []
    hits_z = []
    x_all = [lens.stop.x, lens.sensor.x]
    y_all = [-lens.sensor.half_width_y, lens.sensor.half_width_y]
    z_all = [-lens.sensor.half_width_z, lens.sensor.half_width_z]

    for result in results:
        style = {"linewidth": 1.0}
        if result.hit_sensor is None and show_failed:
            style = {"linewidth": 0.9, "linestyle": ":"}
        elif result.hit_sensor is None:
            continue

        for seg in result.segments:
            ax_xy.plot([seg.start.x, seg.end.x], [seg.start.y, seg.end.y], **style)
            ax_xz.plot([seg.start.x, seg.end.x], [seg.start.z, seg.end.z], **style)
            x_all.extend([seg.start.x, seg.end.x])
            y_all.extend([seg.start.y, seg.end.y])
            z_all.extend([seg.start.z, seg.end.z])

        if result.hit_sensor is not None:
            hits_y.append(result.hit_sensor.y)
            hits_z.append(result.hit_sensor.z)

    if hits_y:
        ax_yz.scatter(hits_y, hits_z, s=12)

    ax_xy.set_title("X-Y 视图")
    ax_xz.set_title("X-Z 视图")
    ax_yz.set_title("Sensor Y-Z 命中图")

    ax_xy.set_xlabel("x / mm")
    ax_xy.set_ylabel("y / mm")
    ax_xz.set_xlabel("x / mm")
    ax_xz.set_ylabel("z / mm")
    ax_yz.set_xlabel("y / mm")
    ax_yz.set_ylabel("z / mm")

    for ax in axes:
        ax.grid(True, alpha=0.25)
        ax.set_aspect("equal", adjustable="box")

    x_pad = max(10.0, 0.05 * (max(x_all) - min(x_all) + 1.0))
    y_pad = max(5.0, 0.10 * (max(y_all) - min(y_all) + 1.0))
    z_pad = max(5.0, 0.10 * (max(z_all) - min(z_all) + 1.0))
    ax_xy.set_xlim(min(x_all) - x_pad, max(x_all) + x_pad)
    ax_xy.set_ylim(min(y_all) - y_pad, max(y_all) + y_pad)
    ax_xz.set_xlim(min(x_all) - x_pad, max(x_all) + x_pad)
    ax_xz.set_ylim(min(z_all) - z_pad, max(z_all) + z_pad)
    ax_yz.set_xlim(-lens.sensor.half_width_y - 2, lens.sensor.half_width_y + 2)
    ax_yz.set_ylim(-lens.sensor.half_width_z - 2, lens.sensor.half_width_z + 2)

    fig.suptitle(title)
    plt.tight_layout()
    _finish_figure(save_path)


def plot_focus_curve(
    curve: List[FocusScanResult],
    best_sensor_x: float,
    save_path: Optional[str] = None,
) -> None:
    xs = [p.sensor_x for p in curve]
    ys = [p.rms_radius for p in curve]
    plt.figure(figsize=(6, 4))
    plt.plot(xs, ys, marker="o")
    plt.axvline(best_sensor_x, linestyle="--")
    plt.xlabel("sensor_x / mm")
    plt.ylabel("RMS spot radius / mm")
    plt.title("Autofocus Scan")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    _finish_figure(save_path)


def plot_psf_and_image(
    scene: np.ndarray,
    psf: np.ndarray,
    image: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(scene, cmap="gray", origin="lower")
    axes[0].set_title("Input Scene")
    axes[1].imshow(psf, cmap="gray", origin="lower")
    axes[1].set_title("PSF")
    axes[2].imshow(image, cmap="gray", origin="lower")
    axes[2].set_title("Gray CMOS First Step")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    _finish_figure(save_path)


def _image_bbox(image: np.ndarray, threshold: float = 0.02) -> tuple[int, int, int, int]:
    coords = np.argwhere(image > threshold * image.max())
    if len(coords) == 0:
        return 0, image.shape[0], 0, image.shape[1]

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    pad = max(6, int(0.12 * max(y1 - y0, x1 - x0)))
    y0 = max(0, y0 - pad)
    x0 = max(0, x0 - pad)
    y1 = min(image.shape[0], y1 + pad)
    x1 = min(image.shape[1], x1 + pad)
    return y0, y1, x0, x1


def plot_object_and_sensor_image(
    object_points: np.ndarray,
    object_intensities: np.ndarray,
    sensor_image: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    fig = plt.figure(figsize=(15, 4.5))
    ax_object = fig.add_subplot(1, 3, 1, projection="3d")
    ax_full = fig.add_subplot(1, 3, 2)
    ax_crop = fig.add_subplot(1, 3, 3)

    scatter = ax_object.scatter(
        object_points[:, 0],
        object_points[:, 1],
        object_points[:, 2],
        c=object_intensities,
        cmap="gray",
        s=16,
        vmin=0.0,
        vmax=1.0,
    )
    scatter.set_edgecolor("none")
    ax_object.set_title("3D Object")
    ax_object.set_xlabel("x / mm")
    ax_object.set_ylabel("y / mm")
    ax_object.set_zlabel("z / mm")
    ax_object.view_init(elev=22, azim=-58)
    ax_object.grid(True, alpha=0.25)

    ax_full.imshow(sensor_image, cmap="gray", origin="lower")
    ax_full.set_title("Sensor Full Frame")
    ax_full.set_xticks([])
    ax_full.set_yticks([])

    y0, y1, x0, x1 = _image_bbox(sensor_image)
    ax_crop.imshow(sensor_image[y0:y1, x0:x1], cmap="gray", origin="lower")
    ax_crop.set_title("Sensor Crop")
    ax_crop.set_xticks([])
    ax_crop.set_yticks([])

    plt.tight_layout()
    _finish_figure(save_path)


def plot_event_camera_results(
    frames: np.ndarray,
    event_count_image: np.ndarray,
    event_polarity_image: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))

    frame_indices = [0, len(frames) // 2, len(frames) - 1]
    for ax, idx in zip(axes[0], frame_indices):
        ax.imshow(frames[idx], cmap="gray", origin="lower", vmin=0.0, vmax=1.0)
        ax.set_title(f"Frame {idx:02d}")
        ax.set_xticks([])
        ax.set_yticks([])

    count_ax, polarity_ax, histogram_ax = axes[1]
    count_ax.imshow(np.log1p(event_count_image), cmap="magma", origin="lower")
    count_ax.set_title("log(1 + event count)")
    count_ax.set_xticks([])
    count_ax.set_yticks([])

    vmax = max(1.0, float(np.max(np.abs(event_polarity_image))))
    polarity_ax.imshow(event_polarity_image, cmap="coolwarm", origin="lower", vmin=-vmax, vmax=vmax)
    polarity_ax.set_title("polarity balance")
    polarity_ax.set_xticks([])
    polarity_ax.set_yticks([])

    counts = event_count_image[event_count_image > 0]
    if len(counts):
        histogram_ax.hist(counts, bins=40, color="#3fd0b5", edgecolor="none")
    histogram_ax.set_title("events per active pixel")
    histogram_ax.set_xlabel("count")
    histogram_ax.set_ylabel("pixels")
    histogram_ax.grid(True, alpha=0.25)

    plt.tight_layout()
    _finish_figure(save_path)


def plot_event_video_strip(
    frames: np.ndarray,
    save_path: Optional[str] = None,
    max_frames: int = 9,
) -> None:
    if len(frames) == 0:
        return

    indices = np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).astype(int)
    fig, axes = plt.subplots(1, len(indices), figsize=(1.8 * len(indices), 2.0))
    if len(indices) == 1:
        axes = [axes]
    for ax, idx in zip(axes, indices):
        ax.imshow(frames[idx], cmap="gray", origin="lower", vmin=0.0, vmax=1.0)
        ax.set_title(f"{idx:02d}")
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    _finish_figure(save_path)
