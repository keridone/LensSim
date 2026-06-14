from __future__ import annotations

import numpy as np


def synthetic_scene(shape: tuple[int, int] = (128, 128)) -> np.ndarray:
    h, w = shape
    img = np.zeros((h, w), dtype=float)

    # 十字
    img[h // 2 - 2:h // 2 + 2, w // 4: 3 * w // 4] = 1.0
    img[h // 4: 3 * h // 4, w // 2 - 2:w // 2 + 2] = 1.0

    # 方块
    img[18:36, 18:36] = 0.7

    # 斜线
    for i in range(20, 100):
        j = i
        if 0 <= j < w:
            img[i, j] = 1.0
            if i + 1 < h:
                img[i + 1, j] = 1.0
    return img


def fft_convolve2d_same(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    ih, iw = image.shape
    kh, kw = kernel.shape
    out_shape = (ih + kh - 1, iw + kw - 1)

    f_img = np.fft.rfftn(image, out_shape)
    f_ker = np.fft.rfftn(kernel, out_shape)
    conv = np.fft.irfftn(f_img * f_ker, out_shape)

    y0 = (kh - 1) // 2
    x0 = (kw - 1) // 2
    return conv[y0:y0 + ih, x0:x0 + iw]


def simulate_gray_cmos_first_step(scene: np.ndarray, psf: np.ndarray, exposure_scale: float = 1.0) -> np.ndarray:
    blurred = fft_convolve2d_same(scene, psf)
    blurred *= exposure_scale
    if blurred.max() > 0:
        blurred = blurred / blurred.max()
    return np.clip(blurred, 0.0, 1.0)
