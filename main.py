from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from lens3d.autofocus import (
    analyze_focus_curve,
    minimum_sensor_x,
    scan_best_sensor_x,
    trace_object_point_for_focus,
)
from lens3d.event_camera import EventCameraConfig, simulate_event_camera_from_frames
from lens3d.geometry import Vec3
from lens3d.imaging import synthetic_scene, simulate_gray_cmos_first_step
from lens3d.model_target import load_obj_as_target_points
from lens3d.psf import crop_psf_center, hits_to_psf, sensor_hits
from lens3d.system import LENS_MODES, build_lens_system_3d
from lens3d.visualization import (
    plot_event_camera_results,
    plot_event_video_strip,
    plot_focus_curve,
    plot_object_and_sensor_image,
    plot_psf_and_image,
    plot_three_views,
)

ACTIVE_MODEL_PATH = Path("models") / "active_model.obj"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the LensSim 3D optical simulation.")
    parser.add_argument(
        "--lens-mode",
        choices=sorted(LENS_MODES),
        default="biconvex",
        help="Lens prescription to use for this run.",
    )
    return parser.parse_args()


def print_summary(results) -> None:
    for idx, result in enumerate(results[:12]):
        if result.hit_sensor is not None:
            p = result.hit_sensor
            print(f"Ray {idx:03d}: hit sensor at (x={p.x:.3f}, y={p.y:.3f}, z={p.z:.3f})")
        else:
            print(f"Ray {idx:03d}: fail -> {result.terminated_reason}")
    if len(results) > 12:
        print(f"... remaining {len(results) - 12} rays omitted")
    print(f"\nTotal rays: {len(results)}")


def _sample_segment(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    count: int,
    intensity: float,
) -> list[tuple[float, float, float, float]]:
    points = []
    for t in np.linspace(0.0, 1.0, count):
        x = (1.0 - t) * p0[0] + t * p1[0]
        y = (1.0 - t) * p0[1] + t * p1[1]
        z = (1.0 - t) * p0[2] + t * p1[2]
        points.append((float(x), float(y), float(z), float(intensity)))
    return points


def build_3d_wire_target(
    object_distance: float,
    half_size: float = 11.0,
    half_depth: float = 28.0,
    tilt_y_deg: float = 18.0,
    tilt_z_deg: float = -10.0,
) -> np.ndarray:
    points: list[tuple[float, float, float, float]] = []
    x_far = -object_distance - half_depth
    x_near = -object_distance + half_depth
    ys = (-half_size, half_size)
    zs = (-half_size, half_size)

    corners = {
        (x, y, z): (x, y, z)
        for x in (x_far, x_near)
        for y in ys
        for z in zs
    }

    # Cube edges: near face is brighter, far face is dimmer, depth edges are mid-gray.
    for x in (x_far, x_near):
        intensity = 0.55 if x == x_far else 1.0
        for z in zs:
            points.extend(_sample_segment(corners[(x, -half_size, z)], corners[(x, half_size, z)], 17, intensity))
        for y in ys:
            points.extend(_sample_segment(corners[(x, y, -half_size)], corners[(x, y, half_size)], 17, intensity))

    for y in ys:
        for z in zs:
            points.extend(_sample_segment(corners[(x_far, y, z)], corners[(x_near, y, z)], 19, 0.75))

    # Diagonal braces make depth ordering visible in the 2D sensor projection.
    points.extend(_sample_segment(corners[(x_far, -half_size, -half_size)], corners[(x_near, half_size, half_size)], 25, 0.95))
    points.extend(_sample_segment(corners[(x_far, half_size, -half_size)], corners[(x_near, -half_size, half_size)], 25, 0.85))

    # A small helix through the box adds a curved 3D feature with intentional defocus.
    for t in np.linspace(0.0, 1.0, 72):
        x = x_far + t * (x_near - x_far)
        angle = 4.0 * np.pi * t
        y = 0.45 * half_size * np.cos(angle)
        z = 0.45 * half_size * np.sin(angle)
        points.append((float(x), float(y), float(z), 1.0))

    target = np.asarray(points, dtype=float)
    center = np.array([-object_distance, 0.0, 0.0], dtype=float)
    coords = target[:, :3] - center

    theta_y = np.deg2rad(tilt_y_deg)
    theta_z = np.deg2rad(tilt_z_deg)
    rot_y = np.array(
        [
            [np.cos(theta_y), 0.0, np.sin(theta_y)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta_y), 0.0, np.cos(theta_y)],
        ],
        dtype=float,
    )
    rot_z = np.array(
        [
            [np.cos(theta_z), -np.sin(theta_z), 0.0],
            [np.sin(theta_z), np.cos(theta_z), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    target[:, :3] = coords @ (rot_z @ rot_y).T + center

    rounded = np.round(target, decimals=6)
    return np.unique(rounded, axis=0)


def trace_object_target(
    lens,
    object_points: np.ndarray,
    random_samples_per_point: int = 120,
    seed_base: int = 1000,
) -> tuple[np.ndarray, np.ndarray, int]:
    weighted_hits: list[tuple[float, float, float]] = []
    total_rays = 0

    for idx, (x, y, z, intensity) in enumerate(object_points):
        results = trace_object_point_for_focus(
            lens=lens,
            object_point=Vec3(float(x), float(y), float(z)),
            sampling_mode="random",
            random_samples=random_samples_per_point,
            seed=seed_base + idx,
        )
        total_rays += len(results)
        hits = sensor_hits(results)
        if len(hits) == 0:
            continue
        weights = np.full((len(hits), 1), float(intensity) / random_samples_per_point)
        weighted_hits.extend(np.hstack([hits, weights]).tolist())

    if not weighted_hits:
        return np.zeros((0, 2), dtype=float), np.zeros((0,), dtype=float), total_rays

    data = np.asarray(weighted_hits, dtype=float)
    return data[:, :2], data[:, 2], total_rays


def shifted_object_points(
    object_points: np.ndarray,
    shift_y: float,
    shift_z: float,
) -> np.ndarray:
    shifted = np.array(object_points, dtype=float, copy=True)
    shifted[:, 1] += shift_y
    shifted[:, 2] += shift_z
    return shifted


def trace_physical_motion_frames(
    lens,
    object_points: np.ndarray,
    config: EventCameraConfig,
    object_shift_mm_yz: tuple[float, float] = (-7.0, 5.0),
    random_samples_per_point: int = 32,
    image_shape: tuple[int, int] = (256, 256),
) -> dict:
    frames = []
    hit_counts = []
    total_rays = []
    times = np.linspace(0.0, config.duration_s, config.frame_count)

    for frame_index, _ in enumerate(times):
        alpha = frame_index / max(1, config.frame_count - 1)
        shift_y = object_shift_mm_yz[0] * alpha
        shift_z = object_shift_mm_yz[1] * alpha
        frame_points = shifted_object_points(object_points, shift_y=shift_y, shift_z=shift_z)
        hits, weights, ray_count = trace_object_target(
            lens=lens,
            object_points=frame_points,
            random_samples_per_point=random_samples_per_point,
            seed_base=5000,
        )
        frame = hits_to_sensor_image(
            hits,
            weights,
            sensor_half_width_y=lens.sensor.half_width_y,
            sensor_half_width_z=lens.sensor.half_width_z,
            image_shape=image_shape,
        )
        frames.append(frame)
        hit_counts.append(len(hits))
        total_rays.append(ray_count)
        print(
            f"Physical motion frame {frame_index + 1:02d}/{config.frame_count}: "
            f"shift_y={shift_y:.2f} mm, shift_z={shift_z:.2f} mm, hits={len(hits)}"
        )

    frames_array = np.asarray(frames, dtype=float)
    if frames_array.max() > 0:
        frames_array = frames_array / frames_array.max()

    return {
        "frames": frames_array,
        "times": times,
        "hit_counts": np.asarray(hit_counts, dtype=int),
        "total_rays": np.asarray(total_rays, dtype=int),
        "object_shift_mm_yz": object_shift_mm_yz,
        "random_samples_per_point": random_samples_per_point,
    }


def hits_to_sensor_image(
    hits_yz: np.ndarray,
    weights: np.ndarray,
    sensor_half_width_y: float,
    sensor_half_width_z: float,
    image_shape: tuple[int, int] = (256, 256),
) -> np.ndarray:
    h, w = image_shape
    image = np.zeros((h, w), dtype=float)
    if len(hits_yz) == 0:
        return image

    cols = (hits_yz[:, 0] + sensor_half_width_y) / (2 * sensor_half_width_y) * (w - 1)
    rows = (hits_yz[:, 1] + sensor_half_width_z) / (2 * sensor_half_width_z) * (h - 1)
    rows_i = np.clip(np.rint(rows).astype(int), 0, h - 1)
    cols_i = np.clip(np.rint(cols).astype(int), 0, w - 1)
    np.add.at(image, (rows_i, cols_i), weights)
    if image.max() > 0:
        image /= image.max()
    return image


def write_simulation_outputs(
    output_dir: Path,
    *,
    lens_mode: str,
    lens_name: str,
    object_distance: float,
    object_height_y: float,
    object_height_z: float,
    initial_sensor_x: float,
    stop_radius: float,
    best_sensor_x: float,
    min_sensor_x: float,
    focus_analysis: dict,
    curve,
    results,
    hits: np.ndarray,
    psf: np.ndarray,
    psf_crop: np.ndarray,
    scene: np.ndarray,
    image: np.ndarray,
    object_points: np.ndarray,
    object_sensor_hits: np.ndarray,
    object_sensor_weights: np.ndarray,
    object_sensor_image: np.ndarray,
    object_total_rays: int,
    object_source: str,
    event_camera_data: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    focus_curve = np.asarray(
        [[item.sensor_x, item.rms_radius, item.hit_count] for item in curve],
        dtype=float,
    )
    np.savetxt(
        output_dir / "focus_curve.csv",
        focus_curve,
        delimiter=",",
        header="sensor_x_mm,rms_radius_mm,hit_count",
        comments="",
    )
    np.savetxt(
        output_dir / "sensor_hits_yz.csv",
        hits,
        delimiter=",",
        header="y_mm,z_mm",
        comments="",
    )
    np.savetxt(
        output_dir / "object_points.csv",
        object_points,
        delimiter=",",
        header="x_mm,y_mm,z_mm,intensity",
        comments="",
    )
    object_hit_data = np.column_stack([object_sensor_hits, object_sensor_weights])
    np.savetxt(
        output_dir / "object_sensor_hits.csv",
        object_hit_data,
        delimiter=",",
        header="y_mm,z_mm,weight",
        comments="",
    )
    events = event_camera_data["events"]
    np.savetxt(
        output_dir / "event_stream.csv",
        events,
        delimiter=",",
        header="time_s,row,col,polarity",
        comments="",
    )
    np.savez_compressed(
        output_dir / "simulation_data.npz",
        focus_curve=focus_curve,
        sensor_hits_yz=hits,
        psf=psf,
        psf_crop=psf_crop,
        scene=scene,
        image=image,
        object_points=object_points,
        object_sensor_hits_yz=object_sensor_hits,
        object_sensor_weights=object_sensor_weights,
        object_sensor_image=object_sensor_image,
        event_frames=event_camera_data["frames"],
        event_times=event_camera_data["times"],
        event_stream=events,
        event_count_image=event_camera_data["event_count_image"],
        event_polarity_image=event_camera_data["event_polarity_image"],
        event_frame_hit_counts=event_camera_data["physical_frame_hit_counts"],
        event_frame_total_rays=event_camera_data["physical_frame_total_rays"],
        event_motion_total_shift_pixels_yx=np.asarray(
            event_camera_data["motion"]["total_shift_pixels_yx"],
            dtype=float,
        ),
        event_motion_object_shift_mm_yz=np.asarray(
            event_camera_data["motion"]["object_shift_mm_yz"],
            dtype=float,
        ),
    )

    terminated_reasons = Counter(
        result.terminated_reason or "hit_sensor"
        for result in results
    )
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "parameters": {
            "lens_mode": lens_mode,
            "lens_name": lens_name,
            "object_distance_mm": object_distance,
            "object_height_y_mm": object_height_y,
            "object_height_z_mm": object_height_z,
            "initial_sensor_x_mm": initial_sensor_x,
            "stop_radius_mm": stop_radius,
            "minimum_sensor_x_mm": min_sensor_x,
            "focus_scan_min_mm": float(focus_curve[:, 0].min()),
            "focus_scan_max_mm": float(focus_curve[:, 0].max()),
            "focus_scan_count": int(len(focus_curve)),
            "focus_scan_random_samples": 600,
            "final_trace_random_samples": len(results),
            "object_source": object_source,
        },
        "results": {
            "best_sensor_x_mm": float(best_sensor_x),
            "total_rays": int(len(results)),
            "sensor_hit_count": int(len(hits)),
            "sensor_hit_rate": float(len(hits) / len(results)) if results else 0.0,
            "psf_shape": list(psf.shape),
            "psf_crop_shape": list(psf_crop.shape),
            "psf_sum": float(psf.sum()),
            "psf_crop_sum": float(psf_crop.sum()),
            "scene_shape": list(scene.shape),
            "image_shape": list(image.shape),
            "image_min": float(image.min()),
            "image_max": float(image.max()),
            "object_point_count": int(len(object_points)),
            "object_total_rays": int(object_total_rays),
            "object_sensor_hit_count": int(len(object_sensor_hits)),
            "object_sensor_hit_rate": (
                float(len(object_sensor_hits) / object_total_rays)
                if object_total_rays
                else 0.0
            ),
            "object_sensor_image_shape": list(object_sensor_image.shape),
            "object_sensor_image_max": float(object_sensor_image.max()),
            "event_camera": {
                "frame_count": int(len(event_camera_data["frames"])),
                "duration_s": float(event_camera_data["times"][-1]) if len(event_camera_data["times"]) else 0.0,
                "contrast_threshold": float(event_camera_data["config"].contrast_threshold),
                "motion": {
                    "total_shift_pixels_yx": [
                        float(v) for v in event_camera_data["motion"]["total_shift_pixels_yx"]
                    ],
                    "object_shift_mm_yz": [
                        float(v) for v in event_camera_data["motion"]["object_shift_mm_yz"]
                    ],
                    "frame_source": event_camera_data["motion"]["frame_source"],
                },
                "physical_frame_trace_random_samples": int(
                    event_camera_data["physical_frame_trace_random_samples"]
                ),
                "physical_frame_hit_counts": [
                    int(v) for v in event_camera_data["physical_frame_hit_counts"]
                ],
                "physical_frame_total_rays": [
                    int(v) for v in event_camera_data["physical_frame_total_rays"]
                ],
                "event_count": int(len(events)),
                "positive_event_count": int(np.sum(events[:, 3] > 0)) if len(events) else 0,
                "negative_event_count": int(np.sum(events[:, 3] < 0)) if len(events) else 0,
                "active_pixel_count": int(np.count_nonzero(event_camera_data["event_count_image"])),
                "max_events_per_pixel": float(event_camera_data["event_count_image"].max())
                if event_camera_data["event_count_image"].size
                else 0.0,
            },
            "object_x_range_mm": [
                float(object_points[:, 0].min()),
                float(object_points[:, 0].max()),
            ],
            "object_y_range_mm": [
                float(object_points[:, 1].min()),
                float(object_points[:, 1].max()),
            ],
            "object_z_range_mm": [
                float(object_points[:, 2].min()),
                float(object_points[:, 2].max()),
            ],
            "termination_counts": dict(terminated_reasons),
            "focus_analysis": focus_analysis,
        },
        "files": {
            "focus_curve_image": "focus_curve.png",
            "ray_trace_image": "ray_trace_three_views.png",
            "psf_and_image": "psf_and_image.png",
            "object_sensor_image": "object_sensor_image.png",
            "object_sensor_full_frame": "object_sensor_full_frame.png",
            "event_camera_summary": "event_camera_summary.png",
            "event_video_strip": "event_video_strip.png",
            "event_stream_csv": "event_stream.csv",
            "focus_curve_csv": "focus_curve.csv",
            "sensor_hits_csv": "sensor_hits_yz.csv",
            "object_points_csv": "object_points.csv",
            "object_sensor_hits_csv": "object_sensor_hits.csv",
            "array_data": "simulation_data.npz",
        },
    }
    (output_dir / "simulation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main(lens_mode: str = "biconvex") -> None:
    object_distance = 200.0
    object_height_y = 0.0
    object_height_z = 0.0
    initial_sensor_x = 82.0
    stop_radius = 7.0

    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    output_dir = Path("outputs") / run_name

    lens = build_lens_system_3d(
        mode=lens_mode,
        sensor_x=initial_sensor_x,
        stop_radius=stop_radius,
    )
    print(f"Lens mode: {lens_mode} ({lens.name})")
    object_point = Vec3(-object_distance, object_height_y, object_height_z)

    min_sensor_x = minimum_sensor_x(lens, clearance=0.1)
    sensor_scan = np.linspace(min_sensor_x, 120.0, 120)
    best_sensor_x, curve = scan_best_sensor_x(
        lens=lens,
        object_point=object_point,
        sensor_x_values=sensor_scan,
        sampling_mode="random",
        random_samples=600,
        seed=123,
        min_sensor_x=min_sensor_x,
    )
    focus_analysis = analyze_focus_curve(curve)
    lens.sensor.x = best_sensor_x
    print(f"Autofocus complete: best_sensor_x = {best_sensor_x:.3f} mm")
    if not focus_analysis["focus_found"]:
        print(
            "Warning: no real focus was found in the valid sensor range "
            f"({focus_analysis['reason']}, RMS={focus_analysis['best_rms_radius_mm']:.3f} mm)."
        )
    plot_focus_curve(curve, best_sensor_x, save_path=str(output_dir / "focus_curve.png"))

    results = trace_object_point_for_focus(
        lens=lens,
        object_point=object_point,
        sampling_mode="random",
        random_samples=2500,
        seed=7,
    )
    print_summary(results)
    plot_three_views(
        lens=lens,
        results=results,
        object_point=object_point,
        title="3D Lens Demo with Autofocus",
        show_failed=False,
        save_path=str(output_dir / "ray_trace_three_views.png"),
    )

    hits = sensor_hits(results)
    psf = hits_to_psf(
        hits_yz=hits,
        sensor_half_width_y=lens.sensor.half_width_y,
        sensor_half_width_z=lens.sensor.half_width_z,
        image_shape=(129, 129),
    )
    psf_crop = crop_psf_center(psf, crop_shape=(65, 65))

    scene = synthetic_scene((128, 128))
    image = simulate_gray_cmos_first_step(scene, psf_crop, exposure_scale=1.0)
    plot_psf_and_image(scene, psf_crop, image, save_path=str(output_dir / "psf_and_image.png"))

    if ACTIVE_MODEL_PATH.exists():
        object_points = load_obj_as_target_points(
            ACTIVE_MODEL_PATH,
            object_distance=object_distance,
            target_span=56.0,
            edge_samples=18,
        )
        object_source = str(ACTIVE_MODEL_PATH)
    else:
        object_points = build_3d_wire_target(object_distance=object_distance)
        object_source = "built_in_3d_wire_target"
    object_sensor_hits, object_sensor_weights, object_total_rays = trace_object_target(
        lens=lens,
        object_points=object_points,
        random_samples_per_point=120,
    )
    object_sensor_image = hits_to_sensor_image(
        object_sensor_hits,
        object_sensor_weights,
        sensor_half_width_y=lens.sensor.half_width_y,
        sensor_half_width_z=lens.sensor.half_width_z,
        image_shape=(256, 256),
    )
    plt.imsave(
        output_dir / "object_sensor_full_frame.png",
        object_sensor_image,
        cmap="gray",
        origin="lower",
    )
    plot_object_and_sensor_image(
        object_points=object_points[:, :3],
        object_intensities=object_points[:, 3],
        sensor_image=object_sensor_image,
        save_path=str(output_dir / "object_sensor_image.png"),
    )

    event_config = EventCameraConfig(
        frame_count=18,
        duration_s=0.18,
        contrast_threshold=0.22,
    )
    object_shift_mm_yz = (-7.0, 5.0)
    physical_motion = trace_physical_motion_frames(
        lens=lens,
        object_points=object_points,
        config=event_config,
        object_shift_mm_yz=object_shift_mm_yz,
        random_samples_per_point=32,
        image_shape=(256, 256),
    )
    event_camera_data = simulate_event_camera_from_frames(
        physical_motion["frames"],
        physical_motion["times"],
        config=event_config,
        object_shift_mm_yz=object_shift_mm_yz,
        frame_source="physical_ray_trace",
    )
    event_camera_data["physical_frame_hit_counts"] = physical_motion["hit_counts"]
    event_camera_data["physical_frame_total_rays"] = physical_motion["total_rays"]
    event_camera_data["physical_frame_trace_random_samples"] = physical_motion[
        "random_samples_per_point"
    ]
    event_camera_data["motion"]["total_shift_pixels_yx"] = (0.0, 0.0)
    event_camera_data["motion"]["object_shift_mm_yz"] = object_shift_mm_yz
    plot_event_camera_results(
        event_camera_data["frames"],
        event_camera_data["event_count_image"],
        event_camera_data["event_polarity_image"],
        save_path=str(output_dir / "event_camera_summary.png"),
    )
    plot_event_video_strip(
        event_camera_data["frames"],
        save_path=str(output_dir / "event_video_strip.png"),
    )

    write_simulation_outputs(
        output_dir,
        lens_mode=lens_mode,
        lens_name=lens.name,
        object_distance=object_distance,
        object_height_y=object_height_y,
        object_height_z=object_height_z,
        initial_sensor_x=initial_sensor_x,
        stop_radius=stop_radius,
        best_sensor_x=best_sensor_x,
        min_sensor_x=min_sensor_x,
        focus_analysis=focus_analysis,
        curve=curve,
        results=results,
        hits=hits,
        psf=psf,
        psf_crop=psf_crop,
        scene=scene,
        image=image,
        object_points=object_points,
        object_sensor_hits=object_sensor_hits,
        object_sensor_weights=object_sensor_weights,
        object_sensor_image=object_sensor_image,
        object_total_rays=object_total_rays,
        object_source=object_source,
        event_camera_data=event_camera_data,
    )
    print(f"Saved outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    args = parse_args()
    main(lens_mode=args.lens_mode)
