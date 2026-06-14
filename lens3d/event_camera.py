from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EventCameraConfig:
    frame_count: int = 18
    duration_s: float = 0.18
    contrast_threshold: float = 0.22
    log_eps: float = 1e-3
    max_events: int = 500_000


def shift_image_bilinear(image: np.ndarray, shift_yx: tuple[float, float]) -> np.ndarray:
    shift_y, shift_x = shift_yx
    h, w = image.shape
    rows, cols = np.indices((h, w), dtype=float)
    src_rows = rows - shift_y
    src_cols = cols - shift_x

    r0 = np.floor(src_rows).astype(int)
    c0 = np.floor(src_cols).astype(int)
    r1 = r0 + 1
    c1 = c0 + 1

    valid = (r0 >= 0) & (r1 < h) & (c0 >= 0) & (c1 < w)
    out = np.zeros_like(image, dtype=float)
    if not np.any(valid):
        return out

    wr = src_rows - r0
    wc = src_cols - c0
    out[valid] = (
        image[r0[valid], c0[valid]] * (1 - wr[valid]) * (1 - wc[valid])
        + image[r1[valid], c0[valid]] * wr[valid] * (1 - wc[valid])
        + image[r0[valid], c1[valid]] * (1 - wr[valid]) * wc[valid]
        + image[r1[valid], c1[valid]] * wr[valid] * wc[valid]
    )
    return out


def generate_motion_frames(
    base_image: np.ndarray,
    config: EventCameraConfig,
    total_shift_yx: tuple[float, float] = (-18.0, 26.0),
    brightness_modulation: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    frames = []
    times = np.linspace(0.0, config.duration_s, config.frame_count)
    for idx, _ in enumerate(times):
        alpha = idx / max(1, config.frame_count - 1)
        shift = (total_shift_yx[0] * alpha, total_shift_yx[1] * alpha)
        frame = shift_image_bilinear(base_image, shift)
        gain = 1.0 + brightness_modulation * np.sin(2.0 * np.pi * alpha)
        frame = np.clip(frame * gain, 0.0, 1.0)
        frames.append(frame)
    return np.asarray(frames, dtype=float), times


def simulate_events_from_frames(
    frames: np.ndarray,
    times: np.ndarray,
    config: EventCameraConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(frames) == 0:
        empty_events = np.zeros((0, 4), dtype=float)
        return empty_events, np.zeros((0, 0), dtype=float), np.zeros((0, 0), dtype=float)

    reference_log = np.log(frames[0] + config.log_eps)
    h, w = frames[0].shape
    count_image = np.zeros((h, w), dtype=float)
    polarity_image = np.zeros((h, w), dtype=float)
    events: list[tuple[float, int, int, int]] = []

    for frame, t in zip(frames[1:], times[1:]):
        current_log = np.log(frame + config.log_eps)
        delta = current_log - reference_log
        positive_counts = np.floor(np.maximum(delta, 0.0) / config.contrast_threshold).astype(int)
        negative_counts = np.floor(np.maximum(-delta, 0.0) / config.contrast_threshold).astype(int)

        for polarity, counts in ((1, positive_counts), (-1, negative_counts)):
            rows, cols = np.nonzero(counts)
            for row, col in zip(rows.tolist(), cols.tolist()):
                n = int(counts[row, col])
                if n <= 0:
                    continue
                remaining = config.max_events - len(events)
                if remaining <= 0:
                    break
                emit_count = min(n, remaining)
                events.extend((float(t), row, col, polarity) for _ in range(emit_count))
                count_image[row, col] += emit_count
                polarity_image[row, col] += polarity * emit_count
            if len(events) >= config.max_events:
                break

        reference_log += (positive_counts - negative_counts) * config.contrast_threshold
        if len(events) >= config.max_events:
            break

    event_array = np.asarray(events, dtype=float) if events else np.zeros((0, 4), dtype=float)
    return event_array, count_image, polarity_image


def simulate_event_camera_video(
    base_image: np.ndarray,
    config: EventCameraConfig | None = None,
    total_shift_yx: tuple[float, float] = (-18.0, 26.0),
    object_shift_mm_yz: tuple[float, float] = (-7.0, 5.0),
) -> dict:
    config = config or EventCameraConfig()
    frames, times = generate_motion_frames(base_image, config, total_shift_yx=total_shift_yx)
    return simulate_event_camera_from_frames(
        frames,
        times,
        config=config,
        total_shift_yx=total_shift_yx,
        object_shift_mm_yz=object_shift_mm_yz,
        frame_source="image_shift",
    )


def simulate_event_camera_from_frames(
    frames: np.ndarray,
    times: np.ndarray,
    config: EventCameraConfig | None = None,
    total_shift_yx: tuple[float, float] = (-18.0, 26.0),
    object_shift_mm_yz: tuple[float, float] = (-7.0, 5.0),
    frame_source: str = "physical_ray_trace",
) -> dict:
    config = config or EventCameraConfig(frame_count=len(frames))
    frames = np.asarray(frames, dtype=float)
    if len(frames) and frames.max() > 0:
        frames = frames / frames.max()
    events, count_image, polarity_image = simulate_events_from_frames(frames, times, config)
    return {
        "frames": frames,
        "times": times,
        "events": events,
        "event_count_image": count_image,
        "event_polarity_image": polarity_image,
        "config": config,
        "motion": {
            "total_shift_pixels_yx": total_shift_yx,
            "object_shift_mm_yz": object_shift_mm_yz,
            "frame_source": frame_source,
        },
    }
