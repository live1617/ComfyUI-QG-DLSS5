# -*- coding: utf-8 -*-
"""相邻帧之间的 OpenCV DIS 光流插帧（独立实现，不使用 NVIDIA DLSSG）。"""
from __future__ import annotations

import numpy as np

from .imaging import cv2, require_cv2

SCENE_SAMPLE_WIDTH = 256
MIN_FLOW_SIZE = 32


def _as_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3 and frame.shape[2] >= 3:
        return cv2.cvtColor(frame[..., :3], cv2.COLOR_RGB2GRAY)
    raise ValueError("插帧输入帧必须是 HxW 灰度或 HxWx3/4 的 RGB(A) 图像。")


def scene_difference(previous: np.ndarray, current: np.ndarray) -> float:
    """两帧缩小灰度图的平均绝对差（0..1），用于判断场景切换。"""
    require_cv2()
    if previous.shape != current.shape:
        raise ValueError(
            f"相邻帧尺寸不一致：{previous.shape} 与 {current.shape}，无法插帧。"
        )
    left = _as_gray(previous)
    right = _as_gray(current)
    height, width = left.shape[:2]
    scale = min(1.0, SCENE_SAMPLE_WIDTH / float(max(1, width)))
    if scale < 1.0:
        size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        left = cv2.resize(left, size, interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, size, interpolation=cv2.INTER_AREA)
    return float(np.mean(cv2.absdiff(left, right))) / 255.0


def _optical_flow(
    gray_from: np.ndarray, gray_to: np.ndarray, flow_width: int
) -> np.ndarray:
    """估计 from→to 的稠密光流，返回原分辨率下的 float32 (H, W, 2)。"""
    height, width = gray_from.shape[:2]
    scale = min(1.0, float(flow_width) / float(max(1, width)))
    small_w = max(MIN_FLOW_SIZE, int(round(width * scale / 2.0) * 2))
    small_h = max(MIN_FLOW_SIZE, int(round(height * scale / 2.0) * 2))
    if (small_w, small_h) == (width, height):
        source, target = gray_from, gray_to
    else:
        source = cv2.resize(gray_from, (small_w, small_h), interpolation=cv2.INTER_AREA)
        target = cv2.resize(gray_to, (small_w, small_h), interpolation=cv2.INTER_AREA)
    engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    engine.setUseSpatialPropagation(True)
    flow = engine.calc(source, target, None)
    if (small_w, small_h) != (width, height):
        flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)
        flow[..., 0] *= width / float(small_w)
        flow[..., 1] *= height / float(small_h)
    return flow


def interpolate_pair(
    previous: np.ndarray,
    current: np.ndarray,
    *,
    t: float = 0.5,
    flow_width: int = 960,
) -> np.ndarray:
    """在相邻两帧之间合成时刻 t（0..1）的中间帧，输入输出均为 HxWx3 RGB8。"""
    require_cv2()
    if previous.shape != current.shape:
        raise ValueError(
            f"相邻帧尺寸不一致：{previous.shape} 与 {current.shape}，无法插帧。"
        )
    if previous.ndim != 3 or previous.shape[2] != 3:
        raise ValueError(
            f"插帧输入必须是 HxWx3 的 RGB8 帧，当前形状为 {previous.shape}。"
        )
    t = float(t)
    if not 0.0 < t < 1.0:
        raise ValueError(f"插帧时刻 t 必须在 0 到 1 之间，当前为 {t:g}。")
    height, width = previous.shape[:2]
    gray_previous = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
    gray_current = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
    # cv2 的光流语义：I_from(x) ≈ I_to(x + flow(x))。
    flow_forward = _optical_flow(gray_previous, gray_current, flow_width)
    flow_backward = _optical_flow(gray_current, gray_previous, flow_width)

    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    # 前帧向中间时刻推进 t 比例；后帧回退 (1-t) 比例。
    map_previous_x = grid_x - t * flow_forward[..., 0]
    map_previous_y = grid_y - t * flow_forward[..., 1]
    map_current_x = grid_x - (1.0 - t) * flow_backward[..., 0]
    map_current_y = grid_y - (1.0 - t) * flow_backward[..., 1]
    warped_previous = cv2.remap(
        previous, map_previous_x, map_previous_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped_current = cv2.remap(
        current, map_current_x, map_current_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)

    previous_f = warped_previous.astype(np.float32)
    current_f = warped_current
    blended = previous_f * (1.0 - t) + current_f * t
    # 双向 warp 差异大的位置多为遮挡/新露出，退回交叉淡化以避免撕裂拖影。
    error = np.mean(np.abs(previous_f - current_f), axis=2)
    occlusion = np.clip((error - 12.0) / 24.0, 0.0, 1.0)[..., None]
    crossfade = (
        previous.astype(np.float32) * (1.0 - t) + current.astype(np.float32) * t
    )
    output = blended * (1.0 - occlusion) + crossfade * occlusion
    return np.clip(np.rint(output), 0.0, 255.0).astype(np.uint8)
