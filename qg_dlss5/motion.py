# -*- coding: utf-8 -*-
"""为 DLSS 时序累积估计运动矢量与场景切换。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .imaging import cv2, require_cv2


@dataclass(frozen=True, slots=True)
class Guide:
    """单帧的运动导引：FP16 运动矢量与历史重置标志。"""

    motion: np.ndarray
    reset: bool
    scene_score: float


class TemporalGuide:
    """用稠密光流在渲染分辨率下估计相邻帧的向后运动矢量。"""

    def __init__(
        self,
        width: int,
        height: int,
        *,
        flow_width: int = 640,
        scene_change_threshold: float = 0.24,
        enabled: bool = True,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.enabled = bool(enabled)
        self.scene_change_threshold = float(scene_change_threshold)
        self.zero_motion = np.zeros((self.height, self.width, 2), dtype=np.float16)
        self._previous_gray: np.ndarray | None = None
        self._seen_first = False

        scale = min(1.0, flow_width / max(1, self.width))
        self.flow_width = max(64, int(round(self.width * scale / 2) * 2))
        self.flow_height = max(64, int(round(self.height * scale / 2) * 2))

        self._flow = None
        if self.enabled:
            require_cv2()
            self._flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            self._flow.setUseSpatialPropagation(True)
            self._flow.setFinestScale(1)

    def _gray(self, rgba: np.ndarray) -> np.ndarray:
        require_cv2()
        gray = cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY)
        return cv2.resize(
            gray, (self.flow_width, self.flow_height), interpolation=cv2.INTER_AREA
        )

    def process(self, rgba: np.ndarray) -> Guide:
        """返回当前帧的导引；首帧总是重置历史。"""
        if not self.enabled:
            # 关闭运动估计时只重置首帧，否则每帧都重置会丢掉时序累积。
            first = not self._seen_first
            self._seen_first = True
            return Guide(motion=self.zero_motion, reset=first, scene_score=0.0)

        current = self._gray(rgba)
        if self._previous_gray is None:
            self._previous_gray = current
            return Guide(motion=self.zero_motion, reset=True, scene_score=1.0)

        scene_score = float(np.mean(cv2.absdiff(current, self._previous_gray))) / 255.0
        reset = scene_score > self.scene_change_threshold
        if reset:
            motion = self.zero_motion
        else:
            # 光流方向是当前帧 -> 上一帧（向后运动）。
            flow = self._flow.calc(current, self._previous_gray, None)
            flow = cv2.resize(flow, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            flow[..., 0] *= self.width / float(self.flow_width)
            flow[..., 1] *= self.height / float(self.flow_height)
            motion = np.ascontiguousarray(flow.astype(np.float16))

        self._previous_gray = current
        return Guide(motion=motion, reset=reset, scene_score=scene_score)
