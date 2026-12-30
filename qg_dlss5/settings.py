# -*- coding: utf-8 -*-
"""用户可见的 DLSS 5 神经渲染参数、默认值与尺寸规则。"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

# 稳定内部键（写入工作流 JSON，不随界面语言变化）；显示文本由 locales/ 与前端扩展按语言切换。
# "name" 为 worker 协议字段，保持官方英文标识不变。
UPSCALING_MODES: dict[str, dict] = {
    "1x": {"factor": 1.0, "name": "DLAA", "perf_quality": 5},
    "1.5x": {"factor": 1.5, "name": "Quality", "perf_quality": 2},
    "1.724x": {"factor": 1.724, "name": "Balanced", "perf_quality": 1},
    "2x": {"factor": 2.0, "name": "Performance", "perf_quality": 0},
    "3x": {"factor": 3.0, "name": "Ultra Performance", "perf_quality": 3},
}
UPSCALING_LABELS = list(UPSCALING_MODES)
# 历史界面标签 -> 稳定内部键（兼容存量工作流与脚本中的旧值）。
UPSCALING_LEGACY = {
    "1x（DLAA / 原生）": "1x", "1 倍（原生抗锯齿）": "1x",
    "1.5x（Quality）": "1.5x", "1.5 倍（高质量）": "1.5x",
    "1.724x（Balanced）": "1.724x", "1.724 倍（均衡）": "1.724x",
    "2x（Performance）": "2x", "2 倍（高性能）": "2x",
    "3x（Ultra Performance）": "3x", "3 倍（极致性能）": "3x",
}

NR_PRESETS = {"default": 0, "preset_1": 1, "preset_2": 2, "preset_3": 3}
NR_STYLES = {"default": 0, "natural": 1, "cinematic": 2}
# 稳定键 j/k/l/m 依次对应 NVIDIA 官方模型预设 J / K / L / M（数值不变）。
DLSS_MODEL_PRESETS = {"default": 0, "j": 10, "k": 11, "l": 12, "m": 13}
# 历史英文/中文标签 -> 稳定内部键，仅用于输入兼容，不出现在下拉选项中。
OPTION_LEGACY = {
    "nr_preset": {
        "Default": "default", "默认": "default",
        "Preset #1": "preset_1", "预设一": "preset_1",
        "Preset #2": "preset_2", "预设二": "preset_2",
        "Preset #3": "preset_3", "预设三": "preset_3",
    },
    "nr_style": {
        "Default": "default", "默认": "default",
        "Natural": "natural", "自然": "natural",
        "Cinematic": "cinematic", "电影": "cinematic",
    },
    "dlss_model_preset": {
        "Default": "default", "默认": "default",
        "J": "j", "柔和": "j",
        "K": "k", "较柔和": "k",
        "L": "l", "标准": "l",
        "M": "m", "细节增强": "m",
    },
}

def _norm_option_label(value: str) -> str:
    """归一化历史界面标签的全角/半角括号、空格与大小写差异。"""
    return re.sub(r"\s+", "", value.strip().lower().replace("（", "(").replace("）", ")"))


UPSCALING_LEGACY_NORM = {_norm_option_label(k): v for k, v in UPSCALING_LEGACY.items()}
OPTION_LEGACY_NORM = {
    name: {_norm_option_label(k): v for k, v in table.items()}
    for name, table in OPTION_LEGACY.items()
}

MOTION_AUTO = "auto"
MOTION_FLOW = "flow"
MOTION_NONE = "off"
MOTION_MODES = [MOTION_AUTO, MOTION_FLOW, MOTION_NONE]
MOTION_LEGACY = {"自动": "auto", "光流": "flow", "关闭": "off"}

MAX_LONG_EDGE = 7680
MAX_SHORT_EDGE = 4320
MAX_WARMUP_FRAMES = 16
DEFAULT_FLOW_WIDTH = 640

_CONTROL_RANGES = {
    "nr_intensity": (0.0, 2.0),
    "local_tone_strength": (0.0, 2.0),
    "local_structure_strength": (0.0, 2.0),
    "skin_structure_strength": (-1.0, 2.0),
}


def resolve_upscaling(label_or_factor) -> tuple[float, dict]:
    """接受界面标签或倍率数值，返回 (倍率, 模式信息)。"""
    if isinstance(label_or_factor, str):
        label_or_factor = UPSCALING_LEGACY.get(
            label_or_factor,
            UPSCALING_LEGACY_NORM.get(_norm_option_label(label_or_factor), label_or_factor),
        )
        try:
            mode = UPSCALING_MODES[label_or_factor]
        except KeyError as exc:
            choices = "、".join(UPSCALING_LABELS)
            raise ValueError(
                f"未知的放大倍率 {label_or_factor!r}，可选：{choices}。"
            ) from exc
        return float(mode["factor"]), mode

    value = float(label_or_factor)
    for label, mode in UPSCALING_MODES.items():
        if math.isclose(value, float(mode["factor"]), rel_tol=0.0, abs_tol=1e-9):
            return float(mode["factor"]), mode
    choices = "、".join(f"{m['factor']:g}x" for m in UPSCALING_MODES.values())
    raise ValueError(f"不支持的放大倍率 {value:g}x，可选：{choices}。")


def _even(value: float) -> int:
    """四舍五入到最近的偶数，最小为 2。"""
    return max(2, int(math.floor(value / 2.0 + 0.5)) * 2)


def resolve_output_size(width: int, height: int, factor) -> tuple[int, int]:
    """按倍率算出输出尺寸，并校验不超过 8K 边界。"""
    factor, _ = resolve_upscaling(factor)
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError(f"输入尺寸非法：{width}x{height}。")
    output_width = _even(width * factor)
    output_height = _even(height * factor)
    if (
        max(output_width, output_height) > MAX_LONG_EDGE
        or min(output_width, output_height) > MAX_SHORT_EDGE
    ):
        usable = [
            label
            for label, mode in UPSCALING_MODES.items()
            if max(_even(width * mode["factor"]), _even(height * mode["factor"])) <= MAX_LONG_EDGE
            and min(_even(width * mode["factor"]), _even(height * mode["factor"])) <= MAX_SHORT_EDGE
        ]
        if usable:
            hint = f"请改用 {usable[-1]} 或更低的倍率。"
        else:
            hint = "输入本身已经超过支持的最大尺寸，请先缩小输入。"
        raise ValueError(
            f"输出尺寸 {output_width}x{output_height} 超过支持上限 "
            f"{MAX_LONG_EDGE}x{MAX_SHORT_EDGE}。{hint}"
        )
    return output_width, output_height


@dataclass(frozen=True, slots=True)
class DlssOptions:
    """经过校验的神经渲染参数，两个处理节点共用。"""

    upscaling_factor: float = 1.0
    nr_preset: str = "default"
    nr_style: str = "default"
    dlss_model_preset: str = "default"
    nr_intensity: float = 0.75
    local_tone_strength: float = 1.0
    local_structure_strength: float = 1.5
    skin_structure_strength: float = 2.0
    automatic_mask: bool = True
    warmup_frames: int = 0
    motion_mode: str = MOTION_AUTO
    scene_change_threshold: float = 0.24
    flow_width: int = DEFAULT_FLOW_WIDTH

    @classmethod
    def create(cls, **values) -> "DlssOptions":
        """从界面控件值构建设置对象，任何非法值都直接报中文错误。"""
        upscaling = values.pop("upscaling_mode", None)
        if upscaling is not None:
            values["upscaling_factor"] = resolve_upscaling(upscaling)[0]

        for name, table, label in (
            ("nr_preset", NR_PRESETS, "神经渲染预设"),
            ("nr_style", NR_STYLES, "神经渲染风格"),
            ("dlss_model_preset", DLSS_MODEL_PRESETS, "模型预设"),
        ):
            value = values.get(name)
            if isinstance(value, str):
                value = OPTION_LEGACY[name].get(
                    value,
                    OPTION_LEGACY_NORM[name].get(_norm_option_label(value), value),
                )
                values[name] = value
            if value is not None and value not in table:
                raise ValueError(
                    f"未知的{label} {value!r}，可选：{'、'.join(table)}。"
                )

        for name, (minimum, maximum) in _CONTROL_RANGES.items():
            if name not in values:
                continue
            value = float(values[name])
            if not math.isfinite(value) or not minimum <= value <= maximum:
                raise ValueError(
                    f"{name} 必须在 {minimum:g} 到 {maximum:g} 之间，当前为 {value:g}。"
                )
            values[name] = value

        motion = values.get("motion_mode")
        if isinstance(motion, str):
            motion = MOTION_LEGACY.get(motion, motion)
            values["motion_mode"] = motion
        if motion is not None and motion not in MOTION_MODES:
            raise ValueError(
                f"未知的运动模式 {motion!r}，可选：{'、'.join(MOTION_MODES)}。"
            )

        threshold = values.get("scene_change_threshold")
        if threshold is not None:
            threshold = float(threshold)
            if not 0.01 <= threshold <= 1.0:
                raise ValueError("场景切换阈值必须在 0.01 到 1.0 之间。")
            values["scene_change_threshold"] = threshold

        warmup = values.get("warmup_frames")
        if warmup is not None:
            warmup = int(warmup)
            if not 0 <= warmup <= MAX_WARMUP_FRAMES:
                raise ValueError(f"预热帧数必须在 0 到 {MAX_WARMUP_FRAMES} 之间。")
            values["warmup_frames"] = warmup

        flow_width = values.get("flow_width")
        if flow_width is not None:
            flow_width = int(flow_width)
            if not 64 <= flow_width <= 4096:
                raise ValueError("光流计算宽度必须在 64 到 4096 之间。")
            values["flow_width"] = flow_width

        mask = values.get("automatic_mask")
        if mask is not None and not isinstance(mask, bool):
            raise ValueError("automatic_mask 必须是布尔值。")

        options = cls(**values)
        resolve_upscaling(options.upscaling_factor)
        return options

    @property
    def mode(self) -> dict:
        return resolve_upscaling(self.upscaling_factor)[1]

    def native(self) -> dict:
        """翻译成 worker 会话头需要的字段（兼容直接构造时传入的旧英文标签）。"""
        def _code(table: dict, field: str, key: str) -> int:
            return table[OPTION_LEGACY[field].get(key, key)]

        return {
            "profile": 0,
            "preset": _code(NR_PRESETS, "nr_preset", self.nr_preset),
            "style": _code(NR_STYLES, "nr_style", self.nr_style),
            "auto_mask": int(bool(self.automatic_mask)),
            "ui_correction": 0,
            "intensity": self.nr_intensity,
            "local_tone": self.local_tone_strength,
            "local_structure": self.local_structure_strength,
            "skin_structure": self.skin_structure_strength,
            "dlss_model_preset": _code(DLSS_MODEL_PRESETS, "dlss_model_preset", self.dlss_model_preset),
        }

    def wants_motion(self, frame_count: int) -> bool:
        if self.motion_mode == MOTION_NONE:
            return False
        if self.motion_mode == MOTION_FLOW:
            return True
        return frame_count > 1


@dataclass(frozen=True, slots=True)
class SessionConfig:
    """处理节点需要的全部信息：参数与运行时目录覆盖。"""

    options: DlssOptions
    runtime_dir: str = ""

    @property
    def runtime_override(self) -> str | None:
        return self.runtime_dir.strip() or None
