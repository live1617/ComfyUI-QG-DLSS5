# -*- coding: utf-8 -*-
"""QG DLSS5 DLSSG 插帧：用 NVIDIA DLSS Frame Generation（Feature 11）生成 2x~6x 帧率视频。"""
from __future__ import annotations

import math
import numbers
from collections.abc import Mapping

import numpy as np
import torch
from comfy_api.latest import InputImpl, io
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.utils import ProgressBar

from . import guidance, media
from .dlssg import DlssgError, DlssgInterpolator, DlssgSession
from .guidance import (
    FLOW_BACKEND_CHOICES,
    FLOW_BACKEND_DEFAULT,
    GUIDANCE_BOTH,
    GUIDANCE_CHOICES,
    GUIDANCE_DEPTH,
    GUIDANCE_FLOW,
    GUIDANCE_OFF,
    NVOF_PERF_CHOICES,
    NVOF_PERF_DEFAULT,
    DepthSource,
    create_motion_estimator,
    parse_flow_backend,
    parse_guidance,
)
from .imaging import tensor_to_rgba
from .interpolate import scene_difference
from .nodes_video import (
    _FrameSource,
    _allocate_video_path,
    _validate_fps,
    _video_node_output,
)

CATEGORY = "QG-DLSS5"

MULTI_FRAME_CHOICES = ("2x", "3x", "4x", "5x", "6x")
MULTI_FRAME_FACTORS = {"2x": 2, "3x": 3, "4x": 4, "5x": 5, "6x": 6}
MULTI_FRAME_LEGACY = {
    "2 倍": "2x", "3 倍": "3x", "4 倍": "4x", "5 倍": "5x", "6 倍": "6x",
}


def parse_multi_frame(value) -> int:
    """把稳定倍率键解析成整数（2~6），兼容历史中文标签。"""
    text = str(value).strip().lower()
    text = MULTI_FRAME_LEGACY.get(text, text)
    if text in MULTI_FRAME_FACTORS:
        return MULTI_FRAME_FACTORS[text]
    raise ValueError(
        f"生成倍率只能是 {' / '.join(MULTI_FRAME_CHOICES)}，当前为 {value!r}。"
    )


# VHS_VIDEOINFO 里可能存放源帧率的键，按优先级依次尝试。
VIDEO_INFO_FPS_KEYS = ("loaded_fps", "fps", "source_fps", "frame_rate")


def _safe_positive_float(value) -> float:
    """只接受标量型帧率值；不解析帧数据/二进制负载。"""
    if isinstance(value, (bytes, bytearray, memoryview, bool)):
        return 0.0
    if isinstance(value, numbers.Real):
        result = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text or len(text) > 32:
            return 0.0
        try:
            result = float(text)
        except (TypeError, ValueError, OverflowError):
            return 0.0
    else:
        return 0.0
    return result if math.isfinite(result) and result > 0.0 else 0.0


def video_info_fps(video_info) -> float:
    """从 VHS_VIDEOINFO（dict 或对象）读取源帧率；读不到时返回 0.0。"""
    if video_info is None or isinstance(video_info, (bytes, bytearray, memoryview)):
        return 0.0
    if isinstance(video_info, Mapping):
        items = [
            (key, video_info.get(key))
            for key in VIDEO_INFO_FPS_KEYS
            if key in video_info
        ]
    else:
        items = []
        for key in VIDEO_INFO_FPS_KEYS:
            try:
                items.append((key, getattr(video_info, key)))
            except AttributeError:
                continue
    for _key, raw_value in items:
        value = _safe_positive_float(raw_value)
        if value > 0.0:
            return value
    return 0.0


def resolve_source_fps(
    output_fps, fps, video_info, video_fps: float = 0.0
) -> tuple[float, str]:
    """确定源帧率，返回 (源帧率, 来源说明)。

    优先级：手动 output_fps（大于 0）> VIDEO 输入自带的帧率 >
    video_info 里的源帧率 > 旧 fps 参数兜底。
    最终输出帧率 = 源帧率 × multi_frame 倍率（由调用方计算）。
    """
    try:
        manual = float(output_fps)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"output_fps 必须是数字，当前为 {output_fps!r}。"
        ) from exc
    if not math.isfinite(manual) or not 0.0 <= manual <= 240.0:
        raise ValueError(
            f"output_fps 必须在 0 到 240 之间（0 表示自动），当前为 {output_fps!r}。"
        )
    if manual > 0.0:
        return manual, "output_fps 手动"
    try:
        hinted = float(video_fps)
    except (TypeError, ValueError):
        hinted = 0.0
    if math.isfinite(hinted) and hinted > 0.0:
        return hinted, "视频源"
    info_fps = video_info_fps(video_info)
    if info_fps > 0.0:
        return info_fps, "video_info"
    return _validate_fps(fps, maximum=120.0), "fps 参数"


class QGDLSS5DLSSGInterpolate(io.ComfyNode):
    """NVIDIA DLSSG（Frame Generation，Feature 11）2x ~ 6x 原生插帧。

    与「QG DLSS5 光流插帧」（OpenCV DIS 光流）不同，本节点调用 NVIDIA 显卡的
    DLSS 帧生成神经网络；需要 nvngx_dlssg.dll 与插件自带的 qg_dlssg_native.dll。
    3x~6x 多帧生成依赖驱动能力 DLSSG.MultiFrameCountMax >= 2~5（RTX 50 系 + 较新驱动）。
    """

    CATEGORY = CATEGORY

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QG_DLSS5DLSSGInterpolate",
            display_name="QG DLSS5 DLSSG 插帧",
            category=cls.CATEGORY,
            description=(
                "用 NVIDIA DLSS Frame Generation 在每两帧真实画面之间生成 1~5 帧，输出 2x~6x "
                "帧率视频（N 帧 → N×multi_frame 帧）。multi_frame 选 3x~6x 时启用多帧生成"
                "（DLSSG.MultiFrameCount=2~5），需要 RTX 50 系显卡与较新驱动，初始化时会校验"
                "DLSSG.MultiFrameCountMax，能力不足将给出中文报错。直接连接 ComfyUI「VIDEO」输入"
                "（images 与 video 二选一）时用 ffmpeg 管道流式逐帧解码、插帧、编码，"
                "内存峰值与片长无关。源帧率优先取 output_fps（手动值，>0 生效），"
                "其次 VIDEO 输入自带帧率，再次取 video_info（VHS_VIDEOINFO）里的源帧率，"
                "最后用 fps 参数兜底；最终输出帧率 = 源帧率 × multi_frame。"
                "DLSSG 自行估计运动，首帧只建立时序历史；相邻帧亮度突变超过阈值视为场景切换，"
                "重置历史并重复前一帧占位。默认不传外部引导（DLSSG 自行估计运动）；"
                "也可通过 guidance 选择「光流」（默认优先硬件 NVOFA，不可用时回退 OpenCV DIS）、"
                "「深度」（由 depth_images 接入深度图，越亮越近的归一化逆深度）或「光流 + 深度」。"
                "需要 NVIDIA 官方 nvngx_dlssg.dll"
                "（放 ComfyUI models/DLSS5/dlssg，纯英文路径）与 RTX 40/50 系显卡。"
                "无 DLSSG 环境时可改用「QG DLSS5 光流插帧」。"
            ),
            search_aliases=["插帧", "dlssg", "补帧", "fps", "video", "dlss", "dlss5", "qg"],
            inputs=[
                io.Image.Input(
                    "images",
                    display_name="图像序列",
                    optional=True,
                    tooltip="按播放顺序排列的原始 IMAGE 帧序列（与 video 二选一），至少 2 帧。",
                ),
                io.Video.Input(
                    "video",
                    display_name="视频",
                    optional=True,
                    tooltip=(
                        "可选 ComfyUI VIDEO（与 images 二选一）：用 ffmpeg 管道流式逐帧解码，"
                        "内存峰值与片长无关；自动采用视频源帧率（优先于 video_info）；"
                        "未连接 audio 时自动混入视频自带音轨。"
                    ),
                ),
                io.Custom("VHS_VIDEOINFO").Input(
                    "video_info",
                    display_name="视频信息",
                    optional=True,
                    tooltip=(
                        "可选 VHS_VIDEOINFO（VideoHelperSuite「加载视频」节点的输出）："
                        "output_fps 为 0 时从中读取源帧率（loaded_fps / fps / source_fps / frame_rate）。"
                    ),
                ),
                io.Combo.Input(
                    "multi_frame",
                    display_name="生成倍率",
                    options=list(MULTI_FRAME_CHOICES),
                    default=MULTI_FRAME_CHOICES[0],
                    tooltip=(
                        "生成倍率：2x 每两帧生成 1 帧；3x~6x 启用 NVIDIA DLSSG 多帧生成，"
                        "每两帧分别生成 2~5 帧（需要 RTX 50 系显卡与较新驱动，"
                        "DLSSG.MultiFrameCountMax ≥ 2~5；实际能力不足时会给出中文报错）。"
                        "输出帧率 = 源帧率 × 倍率，上限 240 fps，播放时长不变。"
                    ),
                ),
                io.Float.Input(
                    "output_fps",
                    display_name="源帧率",
                    default=0.0,
                    min=0.0,
                    max=240.0,
                    step=0.01,
                    tooltip=(
                        "0 = 自动：优先取 VIDEO 输入自带帧率，其次从 video_info 读取（读不到时用 fps 参数）；"
                        "大于 0 时手动指定源帧率。此值是源帧率，实际输出帧率为它乘以 multi_frame。"
                    ),
                ),
                io.Float.Input(
                    "fps",
                    display_name="兜底帧率",
                    default=30.0,
                    min=1.0,
                    max=120.0,
                    step=0.01,
                    tooltip=(
                        "源帧率兜底值：仅当 output_fps 为 0、未连接 video 且未能从 video_info "
                        "读到帧率时使用。输出视频以源帧率乘以 multi_frame 编码，保持播放时长不变。"
                    ),
                ),
                io.Combo.Input(
                    "guidance",
                    display_name="插帧引导",
                    options=GUIDANCE_CHOICES,
                    default=GUIDANCE_OFF,
                    tooltip=(
                        "外部引导：关闭 = DLSSG 自行估计运动；光流 = 估计当前帧→上一帧的运动矢量"
                        "（默认优先硬件 NVOFA，不可用时回退 OpenCV DIS，可用 flow_backend 指定）；"
                        "深度 = 接入 depth_images 深度图；光流 + 深度 = 两者同时传入。"
                        "需要桥接 DLL 支持引导（qg_dlssg_native.dll）。"
                    ),
                ),
                io.Image.Input(
                    "depth_images",
                    display_name="深度图序列",
                    optional=True,
                    tooltip=(
                        "可选深度图 IMAGE（guidance 含「深度」时必填）：归一化逆深度，"
                        "越亮越近；1 帧则所有帧共用，或不少于输入帧数时逐帧取用；"
                        "尺寸与输入不同会自动缩放。亮=远的深度图请勾选 depth_invert。"
                    ),
                ),
                io.Audio.Input(
                    "audio",
                    display_name="音频",
                    optional=True,
                    tooltip=(
                        "可选音频：编码为 AAC 混入输出视频。"
                        "连接 audio 时优先于 video 自带音轨。"
                    ),
                ),
                io.String.Input(
                    "output_prefix",
                    display_name="输出文件前缀",
                    default="QG-DLSS5/dlssg",
                    tooltip="输出文件前缀（相对 ComfyUI 的 output 目录，不含扩展名）。",
                ),
                io.Float.Input(
                    "scene_change_threshold",
                    display_name="场景切换阈值",
                    default=0.32,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip=(
                        "相邻帧平均亮度差超过该值视为场景切换：重置 DLSSG 历史、重复前一帧占位，"
                        "避免跨场景生成错误中间帧。0 始终视为切换，1 永不视为切换。"
                    ),
                    advanced=True,
                ),
                io.Int.Input(
                    "frame_count",
                    display_name="处理帧数",
                    default=0,
                    min=0,
                    tooltip="0 = 使用全部输入帧；大于 0 时只处理前 N 帧（至少 2 帧）。",
                    advanced=True,
                ),
                io.Int.Input(
                    "flow_width",
                    display_name="光流计算宽度",
                    default=960,
                    min=128,
                    max=2048,
                    tooltip=(
                        "OpenCV DIS 光流的最大估计宽度（仅使用 OpenCV DIS 后端时生效）："
                        "越大越准也越慢；NVOFA 始终按源分辨率计算。"
                    ),
                    advanced=True,
                ),
                io.Combo.Input(
                    "flow_backend",
                    display_name="光流后端",
                    options=list(FLOW_BACKEND_CHOICES),
                    default=FLOW_BACKEND_DEFAULT,
                    tooltip=(
                        "光流后端（仅 guidance 含「光流」时生效）：auto = 优先硬件 NVOFA，"
                        "不可用或运行失败时回退 OpenCV DIS；nvof = 只用 NVIDIA NVOFA"
                        "（复用驱动自带的 nvofapi64.dll / nvcuda.dll，快且准）；"
                        "dis = 只用 CPU 光流。"
                    ),
                    advanced=True,
                ),
                io.Combo.Input(
                    "flow_perf",
                    display_name="光流性能档位",
                    options=list(NVOF_PERF_CHOICES),
                    default=NVOF_PERF_DEFAULT,
                    tooltip=(
                        "仅 NVOFA 硬件光流生效：balanced（默认，均衡）/ quality（更准、更慢）/ "
                        "fast（更快）。关闭光流引导或回退 OpenCV DIS 时忽略。"
                    ),
                    advanced=True,
                ),
                io.Boolean.Input(
                    "temporal_hints",
                    display_name="光流时域提示",
                    default=False,
                    tooltip=(
                        "仅 NVOFA 硬件光流生效：开启时利用上一帧光流作时域提示，连续平滑视频"
                        "可能更稳；场景切换时自动重建 NVOFA 会话清空历史。默认关闭"
                        "（逐帧独立、开销更低）；回退 OpenCV DIS 时忽略。"
                    ),
                    advanced=True,
                ),
                io.Boolean.Input(
                    "depth_invert",
                    display_name="反转深度",
                    default=False,
                    tooltip=(
                        "仅 guidance 含「深度」时生效：关闭 = 深度图越亮越近（默认，"
                        "Depth Anything 约定）；打开 = 深度图越亮越远，插件自动反相。"
                    ),
                    advanced=True,
                ),
                io.Combo.Input(
                    "encoder",
                    display_name="视频编码器",
                    options=media.ENCODER_CHOICES,
                    default=media.ENCODER_AUTO,
                    tooltip="H.264 编码器；自动模式优先 NVENC，失败回退 libx264。",
                    advanced=True,
                ),
                io.Int.Input(
                    "crf",
                    display_name="画质系数（CRF/QP）",
                    default=16,
                    min=0,
                    max=51,
                    tooltip="质量参数：越小画质越高、文件越大。",
                    advanced=True,
                ),
                io.String.Input(
                    "dlssg_runtime_dir",
                    display_name="DLSSG 运行库目录",
                    default="",
                    tooltip=(
                        "可选：含 nvngx_dlssg.dll 的目录（必须纯英文路径）。留空依次尝试环境变量 "
                        "QG_DLSS5_DLSSG_RUNTIME_DIR、ComfyUI models/DLSS5/dlssg（内置与外挂 models 目录）。"
                    ),
                    advanced=True,
                ),
            ],
            outputs=[
                io.Video.Output("video", display_name="输出视频", tooltip="DLSSG 插帧后的视频文件（2x~6x 帧率）。"),
                io.String.Output("status", display_name="处理摘要", tooltip="处理摘要（输入帧数 → 输出帧数、帧率、场景切换、编码器）。"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor | None = None,
        video_info=None,
        multi_frame: str = MULTI_FRAME_CHOICES[0],
        output_fps: float = 0.0,
        fps: float = 30.0,
        guidance: str = GUIDANCE_OFF,
        depth_images=None,
        audio=None,
        output_prefix: str = "QG-DLSS5/dlssg",
        scene_change_threshold: float = 0.32,
        frame_count: int = 0,
        flow_width: int = 960,
        flow_backend: str = FLOW_BACKEND_DEFAULT,
        flow_perf: str = NVOF_PERF_DEFAULT,
        temporal_hints: bool = False,
        depth_invert: bool = False,
        encoder: str = media.ENCODER_AUTO,
        crf: int = 16,
        dlssg_runtime_dir: str = "",
        video=None,
    ) -> io.NodeOutput:
        source = _FrameSource(
            images, video, minimum=2, frame_count=frame_count, label="DLSSG 插帧"
        )
        motion_estimator = None
        try:
            width, height = source.width, source.height
            video_fps = source.fps if source.is_video else 0.0
            multiplier = parse_multi_frame(multi_frame)
            source_fps, fps_source = resolve_source_fps(
                output_fps, fps, video_info, video_fps
            )
            output_fps = source_fps * multiplier
            if output_fps > 240.0:
                raise ValueError(
                    f"源帧率 {source_fps:g} fps 的 {multiplier} 倍为 {output_fps:g} fps，"
                    "超出输出上限 240 fps。"
                )
            use_flow, use_depth = parse_guidance(guidance)
            parse_flow_backend(flow_backend)
            try:
                threshold = float(scene_change_threshold)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"场景切换阈值必须是数字，当前为 {scene_change_threshold!r}。"
                ) from exc
            if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
                raise ValueError(
                    f"场景切换阈值必须在 0 到 1 之间，当前为 {scene_change_threshold!r}。"
                )
            if isinstance(crf, bool) or not 0 <= int(crf) <= 51:
                raise ValueError(f"crf 必须在 0 到 51 之间，当前为 {crf!r}。")

            # 视频编码要求偶数尺寸（yuv420p）；DLSSG 与引导均按补边后的会话尺寸执行。
            pad_width = width + width % 2
            pad_height = height + height % 2

            depth_source = None
            if use_depth:
                if depth_images is None:
                    raise ValueError(
                        f"guidance 为「{guidance}」时必须连接 depth_images："
                        "请传入深度图 IMAGE（越亮越近；亮=远请打开 depth_invert）。"
                    )
                depth_source = DepthSource(
                    depth_images,
                    source.total,
                    pad_width,
                    pad_height,
                    invert=bool(depth_invert),
                )
            if use_flow:
                motion_estimator = create_motion_estimator(
                    pad_width, pad_height, flow_width=flow_width, backend=flow_backend,
                    flow_perf=flow_perf, temporal_hints=bool(temporal_hints),
                )

            runtime_dir = str(dlssg_runtime_dir).strip() or None
            audio_obj, audio_kwargs = source.audio_settings(audio)

            out_path, use_intermediate = _allocate_video_path(
                cls, output_prefix, pad_width, pad_height
            )
            written = 0
            processed = 0
            try:
                with DlssgSession(
                    pad_width, pad_height, runtime_dir=runtime_dir,
                    multiplier=multiplier,
                ) as session:
                    interpolator = DlssgInterpolator(
                        session, threshold, multiplier=multiplier
                    )
                    with media.VideoWriter(
                        path=out_path,
                        width=pad_width,
                        height=pad_height,
                        fps=output_fps,
                        encoder=encoder,
                        crf=int(crf),
                        intermediate=use_intermediate,
                        audio=audio_obj,
                        **audio_kwargs,
                    ) as writer:
                        progress = ProgressBar(source.estimated_total or 2)
                        previous_rgba = None
                        for index, rgba in enumerate(source.frames()):
                            throw_exception_if_processing_interrupted()
                            processed += 1
                            if (pad_width, pad_height) != (width, height):
                                padded = np.zeros((pad_height, pad_width, 4), dtype=np.uint8)
                                padded[:height, :width] = rgba
                                rgba = padded
                            depth = depth_source(index) if depth_source is not None else None
                            motion = None
                            if motion_estimator is not None:
                                if previous_rgba is not None:
                                    if (
                                        temporal_hints
                                        and scene_difference(previous_rgba[..., :3], rgba[..., :3])
                                        > threshold
                                    ):
                                        motion_estimator.reset()
                                    motion = motion_estimator.estimate(rgba, previous_rgba)
                                previous_rgba = rgba
                            for frame in interpolator.push(rgba, motion=motion, depth=depth):
                                writer.write(frame[..., :3])
                                written += 1
                            progress.update(1)
                        for frame in interpolator.finish():
                            writer.write(frame[..., :3])
                            written += 1
                size_note = (
                    f" | 尺寸 {width}x{height} → {pad_width}x{pad_height}"
                    if (pad_width, pad_height) != (width, height)
                    else ""
                )
                guidance_note = (
                    f" | 引导 {guidance.strip()}" if (use_flow or use_depth) else ""
                )
                if motion_estimator is not None:
                    guidance_note += f" | 光流后端 {motion_estimator.backend_label}"
                    if motion_estimator.backend_label == "NVOFA":
                        perf_note = f"（{flow_perf}"
                        if temporal_hints:
                            perf_note += "，时域提示开"
                        guidance_note += perf_note + "）"
                multi_note = ""
                if multiplier > 2:
                    max_multiplier = getattr(session, "max_multiplier", None)
                    cap_text = (
                        f"，驱动上限 {max_multiplier}x" if isinstance(max_multiplier, int) else ""
                    )
                    multi_note = f" | 多帧生成 {multiplier}x{cap_text}"
                status = (
                    f"QG DLSS5 DLSSG 插帧完成：{out_path.name} | {processed} → {written} 帧 @ "
                    f"{output_fps:g} fps（源 {source_fps:g} fps ×{multiplier}，来自 {fps_source}） | "
                    f"场景切换 {interpolator.cuts} 处 | "
                    f"DLSSG 生成 {interpolator.generated} 帧 | 补帧 {interpolator.duplicated} 帧"
                    f"{size_note}{guidance_note}{multi_note} | "
                    f"编码器 {writer.used_encoder} | "
                    f"音频{'已混入' if writer.audio_attached else '无'} | 输出 {out_path}"
                )
            except BaseException:
                out_path.unlink(missing_ok=True)
                raise
            return _video_node_output(cls, out_path, use_intermediate, status)
        finally:
            if motion_estimator is not None:
                motion_estimator.close()
            source.close()

NODE_CLASS_MAPPINGS = {"QG_DLSS5DLSSGInterpolate": QGDLSS5DLSSGInterpolate}
NODE_DISPLAY_NAME_MAPPINGS = {"QG_DLSS5DLSSGInterpolate": "QG DLSS5 DLSSG 插帧"}

__all__ = [
    "QGDLSS5DLSSGInterpolate",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "DlssgError",
    "VIDEO_INFO_FPS_KEYS",
    "video_info_fps",
    "resolve_source_fps",
    "GUIDANCE_OFF",
    "GUIDANCE_FLOW",
    "GUIDANCE_DEPTH",
    "GUIDANCE_BOTH",
    "GUIDANCE_CHOICES",
    "FLOW_BACKEND_CHOICES",
    "FLOW_BACKEND_DEFAULT",
    "NVOF_PERF_CHOICES",
    "NVOF_PERF_DEFAULT",
    "MULTI_FRAME_CHOICES",
    "MULTI_FRAME_FACTORS",
    "parse_multi_frame",
]
