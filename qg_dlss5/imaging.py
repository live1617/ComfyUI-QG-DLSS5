# -*- coding: utf-8 -*-
"""ComfyUI IMAGE 张量与 worker RGBA8 帧之间的转换。"""
from __future__ import annotations

import numpy as np
import torch

try:
    import cv2
except ImportError:  # 在节点执行时再报错，不因为缺库导致整个插件加载失败
    cv2 = None


def require_cv2() -> None:
    if cv2 is None:
        raise RuntimeError(
            "缺少 OpenCV（cv2）：缩放、居中补边与光流运动估计都需要它。"
            "请安装 opencv-python；若已装 opencv-contrib-python 则无需重复安装。"
        )


def fit_frame(rgba: np.ndarray, width: int, height: int) -> np.ndarray:
    """把 RGBA 帧等比缩放并居中补边到 width×height，不变形。"""
    require_cv2()
    source_height, source_width = rgba.shape[:2]
    if (source_width, source_height) == (width, height):
        return np.ascontiguousarray(rgba, dtype=np.uint8)

    scale = min(width / source_width, height / source_height)
    fit_width = max(1, min(width, int(round(source_width * scale))))
    fit_height = max(1, min(height, int(round(source_height * scale))))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(rgba, (fit_width, fit_height), interpolation=interpolation)

    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    left = (width - fit_width) // 2
    top = (height - fit_height) // 2
    canvas[top : top + fit_height, left : left + fit_width] = resized
    return canvas


def tensor_to_rgba(frame: torch.Tensor) -> np.ndarray:
    """把单帧 (H, W, C) 的 0..1 浮点张量转成连续的 RGBA8 数组。"""
    array = frame.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0).numpy()
    array = np.rint(array * 255.0).astype(np.uint8)
    channels = array.shape[2]
    if channels == 4:
        return np.ascontiguousarray(array)
    if channels == 3:
        height, width = array.shape[:2]
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        rgba[..., :3] = array
        rgba[..., 3] = 255
        return rgba
    if channels == 1:
        return tensor_to_rgba(frame.repeat(1, 1, 3))
    raise ValueError(f"不支持的图像通道数：{channels}（仅支持 1、3、4 通道）。")


def rgba_to_tensor(rgba: np.ndarray, *, keep_alpha: bool) -> torch.Tensor:
    """把 worker 返回的 RGBA8 帧转回 0..1 浮点张量。"""
    channels = 4 if keep_alpha else 3
    array = np.ascontiguousarray(rgba[..., :channels], dtype=np.float32) / 255.0
    return torch.from_numpy(array)


def resize_alpha(alpha: np.ndarray, width: int, height: int) -> np.ndarray:
    """把源图 alpha 平面缩放到输出网格。"""
    require_cv2()
    if alpha.shape[:2] == (height, width):
        return alpha
    return cv2.resize(alpha, (width, height), interpolation=cv2.INTER_LINEAR)
