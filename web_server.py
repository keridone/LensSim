from __future__ import annotations

import json
import subprocess
import sys
from io import BytesIO
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import matplotlib.pyplot as plt
import numpy as np

from lens3d.model_target import load_obj_as_target_points
from lens3d.geometry import Vec3
from lens3d.sampling import generate_object_rays_via_stop_3d
from lens3d.surfaces import ApertureStop3D, SensorPlane3D, SphericalSurface3D
from lens3d.system import LENS_MODES, build_lens_system_3d
from lens3d.autofocus import spot_rms_radius, trace_object_point_for_focus
from lens3d.psf import sensor_hits
from main import hits_to_sensor_image, shifted_object_points, trace_object_target


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
OUTPUTS_DIR = ROOT / "outputs"
MODELS_DIR = ROOT / "models"
ACTIVE_MODEL_PATH = MODELS_DIR / "active_model.obj"
LIVE_FRAME_CACHE: dict[tuple, np.ndarray] = {}
LIVE_FRAME_CACHE_ORDER: list[tuple] = []
LIVE_FRAME_CACHE_LIMIT = 80
FOCUS_FRAME_CACHE: dict[tuple, np.ndarray] = {}
FOCUS_FRAME_CACHE_ORDER: list[tuple] = []
FOCUS_FRAME_CACHE_LIMIT = 80


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _read_summary(run_dir: Path) -> dict:
    summary_path = run_dir / "simulation_summary.json"
    if not summary_path.exists():
        return {}
    return json.loads(summary_path.read_text(encoding="utf-8"))


def _lens_mode_from_summary(summary: dict) -> str:
    mode = summary.get("parameters", {}).get("lens_mode", "biconvex")
    return mode if mode in LENS_MODES else "biconvex"


def _build_lens_from_summary(summary: dict, sensor_x: float, stop_radius: float = 7.0):
    return build_lens_system_3d(
        mode=_lens_mode_from_summary(summary),
        sensor_x=float(sensor_x),
        stop_radius=stop_radius,
    )


def _shift_lens_group(lens, lens_shift_x: float, sensor_x: float):
    surfaces = [
        SphericalSurface3D(
            surface.x_vertex + lens_shift_x,
            surface.radius,
            surface.aperture_radius,
            surface.n_left,
            surface.n_right,
            surface.label,
        )
        for surface in lens.surfaces
    ]
    stop = ApertureStop3D(
        x=lens.stop.x + lens_shift_x,
        radius=lens.stop.radius,
        label=lens.stop.label,
    )
    sensor = SensorPlane3D(
        x=sensor_x,
        half_width_y=lens.sensor.half_width_y,
        half_width_z=lens.sensor.half_width_z,
        label=lens.sensor.label,
    )
    return type(lens)(surfaces=surfaces, stop=stop, sensor=sensor, name=lens.name)


def list_runs() -> list[dict]:
    if not OUTPUTS_DIR.exists():
        return []

    runs = []
    for run_dir in sorted(OUTPUTS_DIR.iterdir(), key=lambda p: p.name, reverse=True):
        if not run_dir.is_dir():
            continue
        images = sorted(path.name for path in run_dir.glob("*.png"))
        data_files = sorted(path.name for path in run_dir.glob("*.*") if path.suffix.lower() != ".png")
        runs.append(
            {
                "name": run_dir.name,
                "summary": _read_summary(run_dir),
                "images": images,
                "dataFiles": data_files,
            }
        )
    return runs


def latest_run_name() -> str | None:
    runs = list_runs()
    return runs[0]["name"] if runs else None


def scene_payload(run_name: str | None) -> dict:
    if run_name is None:
        run_name = latest_run_name()
    if run_name is None:
        return {"run": None, "objectPoints": [], "sensorHits": []}

    run_dir = OUTPUTS_DIR / run_name
    npz_path = run_dir / "simulation_data.npz"
    summary = _read_summary(run_dir)
    best_sensor_x = (
        summary.get("results", {})
        .get("best_sensor_x_mm", 70.0)
    )

    lens = _build_lens_from_summary(summary, sensor_x=float(best_sensor_x), stop_radius=7.0)
    lens_payload = {
        "name": lens.name,
        "stop": {"x": lens.stop.x, "radius": lens.stop.radius},
        "sensor": {
            "x": lens.sensor.x,
            "halfWidthY": lens.sensor.half_width_y,
            "halfWidthZ": lens.sensor.half_width_z,
        },
        "surfaces": [
            {
                "label": surface.label,
                "xVertex": surface.x_vertex,
                "radius": surface.radius,
                "apertureRadius": surface.aperture_radius,
                "centerX": surface.center.x,
            }
            for surface in lens.surfaces
        ],
    }

    object_points = np.zeros((0, 4), dtype=float)
    sensor_hits = np.zeros((0, 2), dtype=float)
    if npz_path.exists():
        with np.load(npz_path) as data:
            if "object_points" in data:
                object_points = data["object_points"]
            if "object_sensor_hits_yz" in data:
                sensor_hits = data["object_sensor_hits_yz"]

    if len(sensor_hits) > 2500:
        step = max(1, len(sensor_hits) // 2500)
        sensor_hits = sensor_hits[::step]

    return {
        "run": run_name,
        "summary": summary,
        "lens": lens_payload,
        "objectPoints": object_points,
        "sensorHits": sensor_hits,
    }


def playback_payload(run_name: str | None) -> dict:
    if run_name is None:
        run_name = latest_run_name()
    if run_name is None:
        return {"run": None, "frameCount": 0, "times": []}

    run_dir = OUTPUTS_DIR / run_name
    npz_path = run_dir / "simulation_data.npz"
    summary = _read_summary(run_dir)
    if not npz_path.exists():
        return {"run": run_name, "summary": summary, "frameCount": 0, "times": []}

    with np.load(npz_path) as data:
        times = data["event_times"] if "event_times" in data else np.zeros((0,), dtype=float)
        object_points = data["object_points"] if "object_points" in data else np.zeros((0, 4), dtype=float)
        frames = data["event_frames"] if "event_frames" in data else np.zeros((0, 1, 1), dtype=float)
        total_shift_pixels_yx = (
            data["event_motion_total_shift_pixels_yx"]
            if "event_motion_total_shift_pixels_yx" in data
            else np.asarray(
                summary.get("results", {})
                .get("event_camera", {})
                .get("motion", {})
                .get("total_shift_pixels_yx", [-18.0, 26.0]),
                dtype=float,
            )
        )
        object_shift_mm_yz = (
            data["event_motion_object_shift_mm_yz"]
            if "event_motion_object_shift_mm_yz" in data
            else np.asarray(
                summary.get("results", {})
                .get("event_camera", {})
                .get("motion", {})
                .get("object_shift_mm_yz", [-7.0, 5.0]),
                dtype=float,
            )
        )

    object_sample = object_points
    if len(object_sample) > 360:
        step = max(1, len(object_sample) // 360)
        object_sample = object_sample[::step]

    frame_shape = list(frames.shape[1:]) if len(frames) else [0, 0]
    return {
        "run": run_name,
        "summary": summary,
        "frameCount": int(len(frames)),
        "times": times,
        "frameShape": frame_shape,
        "objectPoints": object_sample,
        "motion": {
            "totalShiftPixelsYX": total_shift_pixels_yx,
            "objectShiftMmYZ": object_shift_mm_yz,
        },
    }


def _run_lens_and_points(run_name: str | None):
    if run_name is None:
        run_name = latest_run_name()
    if run_name is None:
        return None, None, None

    run_dir = OUTPUTS_DIR / run_name
    npz_path = run_dir / "simulation_data.npz"
    if not npz_path.exists():
        return run_name, None, None

    summary = _read_summary(run_dir)
    best_sensor_x = summary.get("results", {}).get("best_sensor_x_mm", 70.0)
    lens = _build_lens_from_summary(summary, sensor_x=float(best_sensor_x), stop_radius=7.0)
    with np.load(npz_path) as data:
        object_points = data["object_points"] if "object_points" in data else np.zeros((0, 4), dtype=float)
    return run_name, lens, object_points


def _remember_live_frame_cache(key: tuple, image: np.ndarray) -> None:
    LIVE_FRAME_CACHE[key] = image
    LIVE_FRAME_CACHE_ORDER.append(key)
    while len(LIVE_FRAME_CACHE_ORDER) > LIVE_FRAME_CACHE_LIMIT:
        old_key = LIVE_FRAME_CACHE_ORDER.pop(0)
        LIVE_FRAME_CACHE.pop(old_key, None)


def _remember_focus_frame_cache(key: tuple, image: np.ndarray) -> None:
    FOCUS_FRAME_CACHE[key] = image
    FOCUS_FRAME_CACHE_ORDER.append(key)
    while len(FOCUS_FRAME_CACHE_ORDER) > FOCUS_FRAME_CACHE_LIMIT:
        old_key = FOCUS_FRAME_CACHE_ORDER.pop(0)
        FOCUS_FRAME_CACHE.pop(old_key, None)


def _run_summary_and_object_points(run_name: str | None):
    if run_name is None:
        run_name = latest_run_name()
    if run_name is None:
        return None, None, None

    run_dir = OUTPUTS_DIR / run_name
    npz_path = run_dir / "simulation_data.npz"
    if not npz_path.exists():
        return run_name, _read_summary(run_dir), np.zeros((0, 4), dtype=float)

    with np.load(npz_path) as data:
        object_points = data["object_points"] if "object_points" in data else np.zeros((0, 4), dtype=float)
    return run_name, _read_summary(run_dir), object_points


def live_frame_image(
    run_name: str | None,
    shift_y: float,
    shift_z: float,
    samples_per_point: int = 8,
    image_size: int = 192,
) -> tuple[str | None, np.ndarray | None]:
    run_name, lens, object_points = _run_lens_and_points(run_name)
    if run_name is None or lens is None or object_points is None or len(object_points) == 0:
        return run_name, None

    samples = int(np.clip(samples_per_point, 2, 24))
    size = int(np.clip(image_size, 96, 256))
    key = (run_name, round(float(shift_y), 3), round(float(shift_z), 3), samples, size)
    cached = LIVE_FRAME_CACHE.get(key)
    if cached is not None:
        return run_name, cached

    shifted_points = shifted_object_points(object_points, shift_y=float(shift_y), shift_z=float(shift_z))
    hits, weights, _ = trace_object_target(
        lens=lens,
        object_points=shifted_points,
        random_samples_per_point=samples,
        seed_base=9000,
    )
    image = hits_to_sensor_image(
        hits,
        weights,
        sensor_half_width_y=lens.sensor.half_width_y,
        sensor_half_width_z=lens.sensor.half_width_z,
        image_shape=(size, size),
    )
    _remember_live_frame_cache(key, image)
    return run_name, image


def _focus_curve_for_run(run_name: str) -> np.ndarray:
    path = OUTPUTS_DIR / run_name / "focus_curve.csv"
    if not path.exists():
        return np.zeros((0, 3), dtype=float)
    curve = np.loadtxt(path, delimiter=",", skiprows=1)
    if curve.ndim == 1:
        curve = curve.reshape(1, -1)
    return curve


def _focus_frame_sensor_positions(curve: np.ndarray, best_sensor_x: float, frame_count: int = 17) -> np.ndarray:
    valid = curve[np.isfinite(curve[:, 1]) & (curve[:, 2] > 0)]
    if len(valid) == 0:
        return np.asarray([best_sensor_x], dtype=float)

    valid = valid[np.argsort(valid[:, 0])]
    lower = max(float(valid[:, 0].min()), best_sensor_x - 14.0)
    upper = min(float(valid[:, 0].max()), best_sensor_x + 14.0)
    if upper - lower < 4.0:
        lower = float(valid[:, 0].min())
        upper = float(valid[:, 0].max())
    positions = np.linspace(lower, upper, frame_count)
    if np.all(np.abs(positions - best_sensor_x) > 1e-6):
        positions[len(positions) // 2] = best_sensor_x
    return np.unique(np.round(positions, decimals=5))


def _curve_rms_at(curve: np.ndarray, sensor_x: float) -> float:
    valid = curve[np.isfinite(curve[:, 1]) & (curve[:, 2] > 0)]
    if len(valid) == 0:
        return float("nan")
    order = np.argsort(valid[:, 0])
    xs = valid[order, 0]
    rms = valid[order, 1]
    return float(np.interp(float(sensor_x), xs, rms))


def focus_frame_image(
    run_name: str | None,
    sensor_x: float,
    lens_shift_x: float = 0.0,
    samples_per_point: int = 6,
    image_size: int = 192,
) -> tuple[str | None, np.ndarray | None]:
    run_name, summary, object_points = _run_summary_and_object_points(run_name)
    if run_name is None or summary is None or len(object_points) == 0:
        return run_name, None

    samples = int(np.clip(samples_per_point, 2, 14))
    size = int(np.clip(image_size, 96, 256))
    key = (run_name, round(float(sensor_x), 4), round(float(lens_shift_x), 4), samples, size)
    cached = FOCUS_FRAME_CACHE.get(key)
    if cached is not None:
        return run_name, cached

    base_lens = _build_lens_from_summary(summary, sensor_x=float(sensor_x), stop_radius=7.0)
    lens = _shift_lens_group(base_lens, float(lens_shift_x), sensor_x=float(sensor_x))
    hits, weights, _ = trace_object_target(
        lens=lens,
        object_points=object_points,
        random_samples_per_point=samples,
        seed_base=11000,
    )
    image = hits_to_sensor_image(
        hits,
        weights,
        sensor_half_width_y=lens.sensor.half_width_y,
        sensor_half_width_z=lens.sensor.half_width_z,
        image_shape=(size, size),
    )
    _remember_focus_frame_cache(key, image)
    return run_name, image


def send_png_array(handler: SimpleHTTPRequestHandler, image: np.ndarray) -> None:
    buf = BytesIO()
    plt.imsave(buf, image, cmap="gray", vmin=0.0, vmax=1.0, origin="lower", format="png")
    body = buf.getvalue()
    handler.send_response(200)
    handler.send_header("Content-Type", "image/png")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def true_ray_paths_payload(run_name: str | None) -> dict:
    playback = playback_payload(run_name)
    if playback.get("run") is None or playback.get("frameCount", 0) == 0:
        return {"run": playback.get("run"), "frameCount": 0, "frames": []}

    summary = playback.get("summary", {})
    best_sensor_x = (
        summary.get("results", {})
        .get("best_sensor_x_mm", 70.0)
    )
    lens = _build_lens_from_summary(summary, sensor_x=float(best_sensor_x), stop_radius=7.0)

    object_points = np.asarray(playback.get("objectPoints", []), dtype=float)
    if len(object_points) == 0:
        return {"run": playback["run"], "frameCount": playback["frameCount"], "frames": []}

    point_count = min(8, len(object_points))
    point_indices = np.linspace(0, len(object_points) - 1, point_count, dtype=int)
    selected_points = object_points[point_indices]
    frame_count = int(playback["frameCount"])
    shift_y, shift_z = [float(v) for v in playback["motion"]["objectShiftMmYZ"]]
    frame_payload = []

    for frame_index in range(frame_count):
        alpha = frame_index / max(1, frame_count - 1)
        offset_y = shift_y * alpha
        offset_z = shift_z * alpha
        rays_payload = []

        for point_index, (x, y, z, intensity) in enumerate(selected_points):
            object_point = Vec3(float(x), float(y) + offset_y, float(z) + offset_z)
            rays = generate_object_rays_via_stop_3d(
                object_point=object_point,
                stop_x=lens.stop.x,
                stop_radius=lens.stop.radius,
                fill_ratio=0.78,
                mode="random",
                random_samples=5,
                seed=7000 + point_index,
            )
            for ray_index, ray in enumerate(rays):
                traced = lens.trace_ray(ray)
                if len(traced.segments) == 0:
                    continue

                path = [
                    [
                        float(traced.segments[0].start.x),
                        float(traced.segments[0].start.y),
                        float(traced.segments[0].start.z),
                    ]
                ]
                path.extend(
                    [
                        float(segment.end.x),
                        float(segment.end.y),
                        float(segment.end.z),
                    ]
                    for segment in traced.segments
                )
                rays_payload.append(
                    {
                        "objectIndex": int(point_indices[point_index]),
                        "rayIndex": int(ray_index),
                        "intensity": float(intensity),
                        "hitSensor": traced.hit_sensor is not None,
                        "terminatedReason": traced.terminated_reason,
                        "path": path,
                    }
                )

        frame_payload.append({"frameIndex": frame_index, "rays": rays_payload})

    return {
        "run": playback["run"],
        "frameCount": frame_count,
        "sampledObjectPointCount": int(point_count),
        "raysPerObjectPoint": 5,
        "frames": frame_payload,
    }


def trace_sample_ray_paths(lens, object_points: np.ndarray, shift_y: float, shift_z: float) -> dict:
    if len(object_points) == 0:
        return {"rays": []}

    point_count = min(8, len(object_points))
    point_indices = np.linspace(0, len(object_points) - 1, point_count, dtype=int)
    selected_points = object_points[point_indices]
    rays_payload = []

    for point_index, (x, y, z, intensity) in enumerate(selected_points):
        object_point = Vec3(float(x), float(y) + shift_y, float(z) + shift_z)
        rays = generate_object_rays_via_stop_3d(
            object_point=object_point,
            stop_x=lens.stop.x,
            stop_radius=lens.stop.radius,
            fill_ratio=0.78,
            mode="random",
            random_samples=5,
            seed=7000 + point_index,
        )
        for ray_index, ray in enumerate(rays):
            traced = lens.trace_ray(ray)
            if len(traced.segments) == 0:
                continue

            path = [
                [
                    float(traced.segments[0].start.x),
                    float(traced.segments[0].start.y),
                    float(traced.segments[0].start.z),
                ]
            ]
            path.extend(
                [
                    float(segment.end.x),
                    float(segment.end.y),
                    float(segment.end.z),
                ]
                for segment in traced.segments
            )
            rays_payload.append(
                {
                    "objectIndex": int(point_indices[point_index]),
                    "rayIndex": int(ray_index),
                    "intensity": float(intensity),
                    "hitSensor": traced.hit_sensor is not None,
                    "terminatedReason": traced.terminated_reason,
                    "path": path,
                }
            )

    return {"rays": rays_payload}


def live_ray_paths_payload(run_name: str | None, shift_y: float, shift_z: float) -> dict:
    run_name, lens, object_points = _run_lens_and_points(run_name)
    if run_name is None or lens is None or object_points is None:
        return {"run": run_name, "frame": {"rays": []}}

    return {
        "run": run_name,
        "shiftY": float(shift_y),
        "shiftZ": float(shift_z),
        "frame": trace_sample_ray_paths(lens, object_points, float(shift_y), float(shift_z)),
    }


def focus_2d_payload(run_name: str | None) -> dict:
    run_name, summary, object_points = _run_summary_and_object_points(run_name)
    if run_name is None or summary is None:
        return {"run": None, "frames": []}

    results = summary.get("results", {})
    params = summary.get("parameters", {})
    best_sensor_x = float(results.get("best_sensor_x_mm", 70.0))
    object_distance = float(params.get("object_distance_mm", 200.0))
    base_lens = _build_lens_from_summary(summary, sensor_x=best_sensor_x, stop_radius=7.0)
    object_point = Vec3(-object_distance, 0.0, 0.0)

    lens_shifts = np.linspace(-12.0, 12.0, 17)
    rms_values = []
    for lens_shift in lens_shifts:
        lens = _shift_lens_group(base_lens, float(lens_shift), sensor_x=best_sensor_x)
        focus_results = trace_object_point_for_focus(
            lens=lens,
            object_point=object_point,
            sampling_mode="random",
            random_samples=240,
            seed=2024,
        )
        hits = sensor_hits(focus_results)
        rms_values.append(spot_rms_radius(focus_results) if len(hits) else float("nan"))
    rms_values = np.asarray(rms_values, dtype=float)
    finite_rms = rms_values[np.isfinite(rms_values)]
    rms_min = float(finite_rms.min()) if len(finite_rms) else 0.0
    rms_max = float(finite_rms.max()) if len(finite_rms) else 1.0

    frames = []
    for index, lens_shift in enumerate(lens_shifts):
        lens = _shift_lens_group(base_lens, float(lens_shift), sensor_x=best_sensor_x)
        rays = generate_object_rays_via_stop_3d(
            object_point=object_point,
            stop_x=lens.stop.x,
            stop_radius=lens.stop.radius,
            fill_ratio=0.92,
            mode="rings",
            radial_steps=3,
            angular_steps=8,
        )
        ray_payload = []
        for ray in rays[:28]:
            traced = lens.trace_ray(ray)
            if not traced.segments:
                continue
            path = [[float(traced.segments[0].start.x), float(traced.segments[0].start.y)]]
            path.extend([float(segment.end.x), float(segment.end.y)] for segment in traced.segments)
            ray_payload.append(
                {
                    "hitSensor": traced.hit_sensor is not None,
                    "path": path,
                }
            )

        rms = float(rms_values[index]) if index < len(rms_values) else float("nan")
        if np.isfinite(rms) and rms_max > rms_min:
            sharpness = 1.0 - (rms - rms_min) / (rms_max - rms_min)
        else:
            sharpness = 0.0
        frames.append(
            {
                "index": int(index),
                "sensorX": float(best_sensor_x),
                "lensShiftX": float(lens_shift),
                "rmsRadius": rms,
                "sharpness": float(np.clip(sharpness, 0.0, 1.0)),
                "imageUrl": (
                    f"/api/focus-frame?run={run_name}"
                    f"&sensorX={float(best_sensor_x):.5f}"
                    f"&lensShift={float(lens_shift):.5f}&samples=6&size=192"
                ),
                "rays": ray_payload,
            }
        )

    return {
        "run": run_name,
        "summary": summary,
        "bestSensorX": best_sensor_x,
        "objectPoint": {"x": object_point.x, "y": object_point.y},
        "lens": {
            "name": base_lens.name,
            "stop": {"x": base_lens.stop.x, "radius": base_lens.stop.radius},
            "sensorHalfWidthY": base_lens.sensor.half_width_y,
            "surfaces": [
                {
                    "label": surface.label,
                    "xVertex": surface.x_vertex,
                    "radius": surface.radius,
                    "apertureRadius": surface.aperture_radius,
                    "centerX": surface.center.x,
                }
                for surface in base_lens.surfaces
            ],
        },
        "frames": frames,
        "rmsRange": {"min": rms_min, "max": rms_max},
    }


def send_png_frame(handler: SimpleHTTPRequestHandler, run_name: str | None, frame_index: int) -> None:
    if run_name is None:
        run_name = latest_run_name()
    if run_name is None:
        handler.send_error(404)
        return

    npz_path = OUTPUTS_DIR / run_name / "simulation_data.npz"
    if not npz_path.exists():
        handler.send_error(404)
        return

    with np.load(npz_path) as data:
        if "event_frames" not in data:
            handler.send_error(404)
            return
        frames = data["event_frames"]
        idx = int(np.clip(frame_index, 0, len(frames) - 1))
        frame = frames[idx]

    send_png_array(handler, frame)


class LensSimHandler(SimpleHTTPRequestHandler):
    def translate_path(self, path: str) -> str:
        parsed = urlparse(path)
        request_path = unquote(parsed.path)
        if request_path.startswith("/outputs/"):
            rel = request_path.removeprefix("/outputs/").lstrip("/")
            return str((OUTPUTS_DIR / rel).resolve())
        if request_path == "/":
            return str(WEB_DIR / "index.html")
        if request_path == "/focus":
            return str(WEB_DIR / "focus.html")
        rel = request_path.lstrip("/")
        return str((WEB_DIR / rel).resolve())

    def send_json(self, payload: object) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=_json_default).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/results":
            self.send_json({"runs": list_runs(), "lensModes": LENS_MODES})
            return
        if parsed.path == "/api/scene":
            params = parse_qs(parsed.query)
            run_name = params.get("run", [None])[0]
            self.send_json(scene_payload(run_name))
            return
        if parsed.path == "/api/playback":
            params = parse_qs(parsed.query)
            run_name = params.get("run", [None])[0]
            self.send_json(playback_payload(run_name))
            return
        if parsed.path == "/api/ray-paths":
            params = parse_qs(parsed.query)
            run_name = params.get("run", [None])[0]
            self.send_json(true_ray_paths_payload(run_name))
            return
        if parsed.path == "/api/frame":
            params = parse_qs(parsed.query)
            run_name = params.get("run", [None])[0]
            frame_index = int(params.get("idx", [0])[0])
            send_png_frame(self, run_name, frame_index)
            return
        if parsed.path == "/api/live-frame":
            params = parse_qs(parsed.query)
            run_name = params.get("run", [None])[0]
            shift_y = float(params.get("shiftY", [0.0])[0])
            shift_z = float(params.get("shiftZ", [0.0])[0])
            samples = int(params.get("samples", [8])[0])
            size = int(params.get("size", [192])[0])
            _, image = live_frame_image(run_name, shift_y, shift_z, samples, size)
            if image is None:
                self.send_error(404)
                return
            send_png_array(self, image)
            return
        if parsed.path == "/api/live-rays":
            params = parse_qs(parsed.query)
            run_name = params.get("run", [None])[0]
            shift_y = float(params.get("shiftY", [0.0])[0])
            shift_z = float(params.get("shiftZ", [0.0])[0])
            self.send_json(live_ray_paths_payload(run_name, shift_y, shift_z))
            return
        if parsed.path == "/api/focus-2d":
            params = parse_qs(parsed.query)
            run_name = params.get("run", [None])[0]
            self.send_json(focus_2d_payload(run_name))
            return
        if parsed.path == "/api/focus-frame":
            params = parse_qs(parsed.query)
            run_name = params.get("run", [None])[0]
            sensor_x = float(params.get("sensorX", [0.0])[0])
            lens_shift = float(params.get("lensShift", [0.0])[0])
            samples = int(params.get("samples", [6])[0])
            size = int(params.get("size", [192])[0])
            _, image = focus_frame_image(run_name, sensor_x, lens_shift, samples, size)
            if image is None:
                self.send_error(404)
                return
            send_png_array(self, image)
            return
        super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/model":
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            try:
                payload = json.loads(raw_body.decode("utf-8"))
                name = str(payload.get("name", "active_model.obj"))
                content = str(payload["content"])
                if not name.lower().endswith(".obj"):
                    self.send_json({"ok": False, "error": "Only OBJ models can be used for simulation."})
                    return
                MODELS_DIR.mkdir(parents=True, exist_ok=True)
                ACTIVE_MODEL_PATH.write_text(content, encoding="utf-8")
                (MODELS_DIR / "active_model_source.txt").write_text(name, encoding="utf-8")
                preview_points = load_obj_as_target_points(
                    ACTIVE_MODEL_PATH,
                    object_distance=200.0,
                    target_span=56.0,
                    edge_samples=18,
                )
                self.send_json(
                    {
                        "ok": True,
                        "activeModel": str(ACTIVE_MODEL_PATH),
                        "sourceName": name,
                        "previewPoints": preview_points,
                    }
                )
            except Exception as exc:
                self.send_json({"ok": False, "error": str(exc)})
            return

        if parsed.path != "/api/run":
            self.send_error(404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            payload_in = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            lens_mode = str(payload_in.get("lensMode", "biconvex"))
            if lens_mode not in LENS_MODES:
                self.send_json(
                    {
                        "ok": False,
                        "returnCode": None,
                        "stdout": "",
                        "stderr": f"Unknown lens mode: {lens_mode}",
                        "runs": list_runs(),
                    }
                )
                return
            completed = subprocess.run(
                [sys.executable, str(ROOT / "main.py"), "--lens-mode", lens_mode],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
            )
            payload = {
                "ok": completed.returncode == 0,
                "returnCode": completed.returncode,
                "lensMode": lens_mode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
                "runs": list_runs(),
            }
            self.send_json(payload)
        except subprocess.TimeoutExpired as exc:
            self.send_json(
                {
                    "ok": False,
                    "returnCode": None,
                    "stdout": exc.stdout or "",
                    "stderr": "Simulation timed out after 300 seconds.",
                    "runs": list_runs(),
                }
            )


def main() -> None:
    host = "127.0.0.1"
    port = 8765
    server = ThreadingHTTPServer((host, port), LensSimHandler)
    print(f"LensSim web UI: http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
