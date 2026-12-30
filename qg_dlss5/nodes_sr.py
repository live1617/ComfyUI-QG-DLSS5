# -*- coding: utf-8 -*-
"""QG DLSS5 原生超分：用 NVIDIA DLSS Super Resolution（NGX Feature 1）放大 IMAGE / VIDEO。"""
from __future__ import annotations

import numpy as np
import torch
from comfy_api.latest import InputImpl, io
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.utils import ProgressBar

from . import media
from .guidance import (
    FLOW_BACKEND_CHOICES,
    FLOW_BACKEND_DEFAULT,
    GUIDANCE_BOTH,
    GUIDANCE_DEPTH,
    GUIDANCE_FLOW,
    GUIDANCE_OFF,
    GUIDANCE_CHOICES,
    NVOF_PERF_CHOICES,
    NVOF_PERF_DEFAULT,
    DepthSource,
    create_motion_estimator,
    parse_flow_backend,
    parse_guidance,
)
from .imaging import rgba_to_tensor, tensor_to_rgba
from .interpolate import scene_difference
from .nodes_video import (
    _FrameSource,
    _allocate_video_path,
    _validate_fps,
    _validate_images,
    _video_node_output,
)
from .sr import MAX_OUTPUT_SIDE, SrError, SrSession, find_bridge  # noqa: F401

CATEGORY = "QG-DLSS5"

SCALE_CHOICES = ("2x", "4x")
SCALE_FACTORS = {"2x": 2, "4x": 4}
SCALE_LEGACY = {"2 倍": "2x", "4 倍": "4x"}
# 与桥接层 choose_perf_quality + 预设映射一致：2x → Performance → M，4x → UltraPerformance → L。
SCALE_PRESET_LABELS = {"2x": "M", "4x": "L"}
# 仅用于判断光流时域提示是否需要重置（与 DLSSG 默认场景切换阈值一致）。
NVOF_TEMPORAL_CUT_THRESHOLD = 0.32

SR_GUIDANCE_OFF = GUIDANCE_OFF
SR_GUIDANCE_CHOICES = GUIDANCE_CHOICES  # noqa: F405


def parse_scale(scale) -> int:
    """把稳定倍率键解析成整数倍数，兼容历史中文标签。"""
    text = str(scale).strip().lower()
    text = SCALE_LEGACY.get(text, text)
    if text in SCALE_FACTORS:
        return SCALE_FACTORS[text]
    raise ValueError(f"放大倍率只能是 {' / '.join(SCALE_CHOICES)}，当前为 {scale!r}。")


def parse_sr_guidance(value) -> tuple[bool, bool]:
    """解析 SR 的 guidance 选项（与 DLSSG 共用稳定键和历史别名）。"""
    return parse_guidance(value)


class QGDLSS5NativeSR(io.ComfyNode):
    """NVIDIA DLSS Super Resolution 原生超分（2x / 4x）。

    与「QG DLSS5 图像增强」里的神经渲染不同，本节点只调用 DLSS 超分神经网络
    把分辨率放大；不依赖 DLSS 5 的 DLSSNR 运行时，只需要模型目录中的
    nvngx_dlss.dll 与插件自带的 qg_dlss_sr_native.dll。
    """

    CATEGORY = CATEGORY

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QG_DLSS5NativeSR",
            display_name="QG DLSS5 原生超分（DLSS SR）",
            category=cls.CATEGORY,
            description=(
                "用 NVIDIA DLSS Super Resolution 把输入 IMAGE 批次逐帧放大 2 倍或 4 倍"
                "（不影响原始张量，输出图像序列）。默认常量深度 + 零运动、每帧独立超分"
                "（适合单张/多张图片）；开启 temporal 时帧间保留时序历史（适合连续视频帧）。"
                "也可通过 guidance 选择「光流」（默认优先硬件 NVOFA，不可用时回退 OpenCV DIS，"
                "需要 temporal）「深度」（由 depth_images 接入归一化逆深度图）或两者同时；"
                "已关闭 alpha 上采样，按倍率选择渲染预设（2x→M、4x→L）。"
                "需要 NVIDIA RTX 显卡与 ComfyUI models/DLSS5/runtime 里的 nvngx_dlss.dll，"
                "以及插件自带的 native/qg_dlss_sr_native.dll。"
            ),
            search_aliases=["超分", "放大", "upscale", "sr", "dlss", "dlss5", "2x", "4x", "qg"],
            inputs=[
                io.Image.Input("images", display_name="图像序列", tooltip="待超分的 IMAGE 批次 [帧数, 高, 宽, 通道]。"),
                io.Combo.Input(
                    "scale",
                    display_name="放大倍率",
                    options=list(SCALE_CHOICES),
                    default=SCALE_CHOICES[0],
                    tooltip="放大倍率：2x 或 4x；输出尺寸为输入宽高乘以该倍数。",
                ),
                io.Combo.Input(
                    "guidance",
                    display_name="超分引导",
                    options=SR_GUIDANCE_CHOICES,
                    default=SR_GUIDANCE_OFF,
                    tooltip=(
                        "外部引导（需要带引导导出的桥接 DLL）：关闭 = 常量深度 0.5 + 零运动；"
                        "光流 = 估计当前帧→上一帧的运动矢量（需开启 temporal；默认优先硬件 NVOFA，"
                        "不可用时回退 OpenCV DIS，可用 flow_backend 指定）；"
                        "深度 = 接入 depth_images 深度图；光流 + 深度 = 两者同时传入。"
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
                io.Boolean.Input(
                    "temporal",
                    display_name="启用时序",
                    default=False,
                    tooltip=(
                        "关闭（默认）：每帧独立超分，适合互不相关的图片。"
                        "开启：帧间保留 DLSS 时序历史，适合连续视频帧（也是光流引导的前提）。"
                    ),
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
                io.String.Input(
                    "sr_runtime_dir",
                    display_name="DLSS SR 运行库目录",
                    default="",
                    tooltip=(
                        "可选：含 nvngx_dlss.dll 的目录（必须纯英文路径）。留空依次尝试环境变量 "
                        "QG_DLSS5_SR_RUNTIME_DIR、ComfyUI models/DLSS5/runtime（内置与外挂 models 目录）。"
                    ),
                    advanced=True,
                ),
            ],
            outputs=[
                io.Image.Output("images", display_name="输出图像", tooltip="超分后的 IMAGE 批次（3 通道，0..1 浮点）。"),
                io.String.Output("status", display_name="处理摘要", tooltip="处理摘要（帧数、放大前后尺寸、时序模式、预设、引导）。"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        scale=SCALE_CHOICES[0],
        guidance: str = SR_GUIDANCE_OFF,
        depth_images=None,
        temporal: bool = False,
        flow_width: int = 960,
        flow_backend: str = FLOW_BACKEND_DEFAULT,
        flow_perf: str = NVOF_PERF_DEFAULT,
        temporal_hints: bool = False,
        depth_invert: bool = False,
        sr_runtime_dir: str = "",
    ) -> io.NodeOutput:
        count, height, width, _channels = _validate_images(images, minimum=1)
        factor = parse_scale(scale)
        scale_text = str(scale).strip().lower()
        scale_text = SCALE_LEGACY.get(scale_text, scale_text)
        out_width = width * factor
        out_height = height * factor
        if out_width > MAX_OUTPUT_SIDE or out_height > MAX_OUTPUT_SIDE:
            raise ValueError(
                f"DLSS 超分输出尺寸 {out_width}x{out_height} 超出上限 "
                f"{MAX_OUTPUT_SIDE}x{MAX_OUTPUT_SIDE}，请减小输入尺寸或选择更低倍率。"
            )
        use_flow, use_depth = parse_sr_guidance(guidance)
        parse_flow_backend(flow_backend)
        motion_estimator = None
        if use_flow:
            if not temporal:
                raise ValueError(
                    "DLSS SR 光流引导需要开启 temporal（连续视频帧模式）："
                    "光流只在帧间保留时序历史时生效。"
                )
            if count < 2:
                raise ValueError("DLSS SR 光流引导至少需要 2 帧连续画面。")
            motion_estimator = create_motion_estimator(
                width, height, flow_width=flow_width, backend=flow_backend,
                flow_perf=flow_perf, temporal_hints=bool(temporal_hints),
            )
        depth_source = None
        if use_depth:
            if depth_images is None:
                raise ValueError(
                    f"guidance 为「{guidance}」时必须连接 depth_images："
                    "请传入深度图 IMAGE（越亮越近；亮=远请打开 depth_invert）。"
                )
            depth_source = DepthSource(
                depth_images, count, width, height, invert=bool(depth_invert)
            )

        runtime_dir = str(sr_runtime_dir).strip() or None
        out = torch.empty((count, out_height, out_width, 3), dtype=torch.float32)
        progress = ProgressBar(count)
        try:
            with SrSession(
                width, height, out_width, out_height, runtime_dir=runtime_dir
            ) as session:
                previous_rgba = None
                for index in range(count):
                    throw_exception_if_processing_interrupted()
                    rgba = tensor_to_rgba(images[index])
                    motion = None
                    if motion_estimator is not None:
                        if previous_rgba is not None:
                            if (
                                temporal_hints
                                and scene_difference(previous_rgba[..., :3], rgba[..., :3])
                                > NVOF_TEMPORAL_CUT_THRESHOLD
                            ):
                                motion_estimator.reset()
                            motion = motion_estimator.estimate(rgba, previous_rgba)
                        previous_rgba = rgba
                    depth = depth_source(index) if depth_source is not None else None
                    if not temporal:
                        session.reset()
                    if motion is None and depth is None:
                        big = session.process(rgba)
                    else:
                        big = session.process(rgba, motion=motion, depth=depth)
                    out[index] = rgba_to_tensor(big, keep_alpha=False)
                    progress.update(1)
        finally:
            if motion_estimator is not None:
                motion_estimator.close()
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
        version = getattr(session, "runtime_version", "") or ""
        version_note = f" | 运行库 {version}" if version else ""
        status = (
            f"QG DLSS5 原生超分完成：{count} 帧 | {width}x{height} → {out_width}x{out_height}"
            f"（{factor}x） | 时序：{'连续视频帧' if temporal else '逐帧独立'} | "
            f"预设 {SCALE_PRESET_LABELS.get(scale_text, '?')}{guidance_note} | "
            f"桥接 {session.bridge_path.name}{version_note}"
        )
        return io.NodeOutput(out, status)


class QGDLSS5VideoSR(io.ComfyNode):
    """NVIDIA DLSS Super Resolution 视频超分（2x / 4x，输出 VIDEO）。

    与「QG DLSS5 原生超分（DLSS SR）」共享同一桥接 DLL 与运行时，
    区别是本节点直接把 ComfyUI VIDEO（或 IMAGE 帧序列）流式超分并编码成视频，
    自动沿用源帧率与音轨，内存峰值与片长无关。
    """

    CATEGORY = CATEGORY

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QG_DLSS5VideoSR",
            display_name="QG DLSS5 视频超分（DLSS SR）",
            category=cls.CATEGORY,
            description=(
                "用 NVIDIA DLSS Super Resolution 对视频逐帧放大 2 倍或 4 倍并编码为 H.264 VIDEO"
                "（帧数不变，输出分辨率 = 源分辨率 × 倍率）。images 与 video 二选一："
                "接 ComfyUI「VIDEO」时用 ffmpeg 管道流式逐帧解码、超分、编码，内存峰值与片长无关，"
                "自动采用视频源帧率，未连接 audio 时自动混入视频自带音轨；"
                "接 IMAGE 帧序列时用 fps 参数指定输出帧率。默认开启 temporal（保留 DLSS 时序历史，"
                "适合连续视频帧），关闭则逐帧独立超分。可通过 guidance 选择光流（默认优先硬件 NVOFA，"
                "不可用时回退 OpenCV DIS，需开启 temporal）、深度（depth_images 越亮越近）或两者同时；"
                "已关闭 alpha 上采样，按倍率选择渲染预设（2x→M、4x→L）。"
                "需要 NVIDIA RTX 显卡与 ComfyUI models/DLSS5/runtime 里的 nvngx_dlss.dll，"
                "以及插件自带的 native/qg_dlss_sr_native.dll。"
            ),
            search_aliases=["视频超分", "放大", "upscale", "sr", "dlss", "dlss5", "video", "2x", "4x", "qg"],
            inputs=[
                io.Image.Input(
                    "images",
                    display_name="图像序列",
                    optional=True,
                    tooltip="按播放顺序排列的 IMAGE 帧序列（与 video 二选一）。",
                ),
                io.Video.Input(
                    "video",
                    display_name="视频",
                    optional=True,
                    tooltip=(
                        "可选 ComfyUI VIDEO（与 images 二选一）：用 ffmpeg 管道流式逐帧解码，"
                        "内存峰值与片长无关；自动采用视频源帧率；未连接 audio 时自动混入视频自带音轨。"
                    ),
                ),
                io.Combo.Input(
                    "scale",
                    display_name="放大倍率",
                    options=list(SCALE_CHOICES),
                    default=SCALE_CHOICES[0],
                    tooltip="放大倍率：2x 或 4x；输出分辨率为源宽高乘以该倍数。",
                ),
                io.Float.Input(
                    "fps",
                    display_name="兜底帧率",
                    default=30.0,
                    min=0.01,
                    max=240.0,
                    step=0.01,
                    tooltip="输出视频帧率（仅 images 输入时生效；连接 video 时自动采用视频源帧率）。",
                ),
                io.Int.Input(
                    "frame_count",
                    display_name="处理帧数",
                    default=0,
                    min=0,
                    tooltip="0 = 使用全部输入帧；大于 0 时只处理前 N 帧。",
                ),
                io.Combo.Input(
                    "guidance",
                    display_name="超分引导",
                    options=SR_GUIDANCE_CHOICES,
                    default=SR_GUIDANCE_OFF,
                    tooltip=(
                        "外部引导（需要带引导导出的桥接 DLL）：关闭 = 常量深度 0.5 + 零运动；"
                        "光流 = 估计当前帧→上一帧的运动矢量（需开启 temporal；默认优先硬件 NVOFA，"
                        "不可用时回退 OpenCV DIS，可用 flow_backend 指定）；"
                        "深度 = 接入 depth_images 深度图；光流 + 深度 = 两者同时传入。"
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
                    tooltip="可选音频：编码为 AAC 混入输出视频。连接 audio 时优先于 video 自带音轨。",
                ),
                io.String.Input(
                    "output_prefix",
                    display_name="输出文件前缀",
                    default="QG-DLSS5/video_sr",
                    tooltip="输出文件前缀（相对 ComfyUI 的 output 目录，不含扩展名）。",
                ),
                io.Boolean.Input(
                    "temporal",
                    display_name="启用时序",
                    default=True,
                    tooltip=(
                        "开启（默认）：帧间保留 DLSS 时序历史，适合连续视频帧（也是光流引导的前提）。"
                        "关闭：每帧独立超分，适合互不相关的图片帧。"
                    ),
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
                    "sr_runtime_dir",
                    display_name="DLSS SR 运行库目录",
                    default="",
                    tooltip=(
                        "可选：含 nvngx_dlss.dll 的目录（必须纯英文路径）。留空依次尝试环境变量 "
                        "QG_DLSS5_SR_RUNTIME_DIR、ComfyUI models/DLSS5/runtime（内置与外挂 models 目录）。"
                    ),
                    advanced=True,
                ),
            ],
            outputs=[
                io.Video.Output("video", display_name="输出视频", tooltip="DLSS SR 超分后的视频文件（分辨率放大 2x/4x，帧率不变）。"),
                io.String.Output("status", display_name="处理摘要", tooltip="处理摘要（帧数、放大前后尺寸、帧率、时序模式、预设、引导、编码器）。"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor | None = None,
        video=None,
        scale: str = "2x",
        fps: float = 30.0,
        frame_count: int = 0,
        guidance: str = SR_GUIDANCE_OFF,
        depth_images=None,
        audio=None,
        output_prefix: str = "QG-DLSS5/video_sr",
        temporal: bool = True,
        flow_width: int = 960,
        flow_backend: str = FLOW_BACKEND_DEFAULT,
        flow_perf: str = NVOF_PERF_DEFAULT,
        temporal_hints: bool = False,
        depth_invert: bool = False,
        encoder: str = media.ENCODER_AUTO,
        crf: int = 16,
        sr_runtime_dir: str = "",
    ) -> io.NodeOutput:
        source = _FrameSource(
            images, video, minimum=1, frame_count=frame_count, label="视频超分"
        )
        motion_estimator = None
        try:
            width, height = source.width, source.height
            factor = parse_scale(scale)
            scale_text = str(scale).strip().lower()
            scale_text = SCALE_LEGACY.get(scale_text, scale_text)
            out_width, out_height = width * factor, height * factor
            if out_width > MAX_OUTPUT_SIDE or out_height > MAX_OUTPUT_SIDE:
                raise ValueError(
                    f"DLSS 超分输出尺寸 {out_width}x{out_height} 超出上限 "
                    f"{MAX_OUTPUT_SIDE}x{MAX_OUTPUT_SIDE}，请减小输入尺寸或选择更低倍率。"
                )
            if source.is_video and source.fps > 0.0:
                fps = source.fps
            else:
                fps = _validate_fps(fps, maximum=240.0)
            if not 0.01 <= float(fps) <= 240.0:
                raise ValueError(f"视频帧率必须在 0.01 到 240 之间，当前为 {fps:g}。")
            if isinstance(crf, bool) or not 0 <= int(crf) <= 51:
                raise ValueError(f"crf 必须在 0 到 51 之间，当前为 {crf!r}。")
            use_flow, use_depth = parse_sr_guidance(guidance)
            parse_flow_backend(flow_backend)
            if use_flow:
                if not temporal:
                    raise ValueError(
                        "DLSS SR 光流引导需要开启 temporal（连续视频帧模式）："
                        "光流只在帧间保留时序历史时生效。"
                    )
                motion_estimator = create_motion_estimator(
                    width, height, flow_width=flow_width, backend=flow_backend
                )
            depth_source = None
            if use_depth:
                if depth_images is None:
                    raise ValueError(
                        f"guidance 为「{guidance}」时必须连接 depth_images："
                        "请传入深度图 IMAGE（越亮越近；亮=远请打开 depth_invert）。"
                    )
                depth_source = DepthSource(
                    depth_images, source.total, width, height, invert=bool(depth_invert)
                )

            runtime_dir = str(sr_runtime_dir).strip() or None
            audio_obj, audio_kwargs = source.audio_settings(audio)
            out_path, use_intermediate = _allocate_video_path(
                cls, output_prefix, out_width, out_height
            )
            processed = 0
            try:
                with SrSession(
                    width, height, out_width, out_height, runtime_dir=runtime_dir
                ) as session:
                    with media.VideoWriter(
                        path=out_path,
                        width=out_width,
                        height=out_height,
                        fps=fps,
                        encoder=encoder,
                        crf=int(crf),
                        intermediate=use_intermediate,
                        audio=audio_obj,
                        **audio_kwargs,
                    ) as writer:
                        progress = ProgressBar(source.estimated_total or 1)
                        previous_rgba = None
                        for rgba in source.frames():
                            throw_exception_if_processing_interrupted()
                            motion = None
                            if motion_estimator is not None:
                                if previous_rgba is not None:
                                    if (
                                        temporal_hints
                                        and scene_difference(previous_rgba[..., :3], rgba[..., :3])
                                        > NVOF_TEMPORAL_CUT_THRESHOLD
                                    ):
                                        motion_estimator.reset()
                                    motion = motion_estimator.estimate(rgba, previous_rgba)
                                previous_rgba = rgba
                            depth = depth_source(processed) if depth_source is not None else None
                            if not temporal:
                                session.reset()
                            if motion is None and depth is None:
                                big = session.process(rgba)
                            else:
                                big = session.process(rgba, motion=motion, depth=depth)
                            writer.write(big[..., :3])
                            processed += 1
                            progress.update(1)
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
                version = getattr(session, "runtime_version", "") or ""
                version_note = f" | 运行库 {version}" if version else ""
                status = (
                    f"QG DLSS5 视频超分完成：{out_path.name} | {processed} 帧 | "
                    f"{width}x{height} → {out_width}x{out_height}（{factor}x）@ {fps:g} fps | "
                    f"时序：{'连续视频帧' if temporal else '逐帧独立'} | "
                    f"预设 {SCALE_PRESET_LABELS.get(scale_text, '?')}{guidance_note} | "
                    f"桥接 {session.bridge_path.name}{version_note} | "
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


NODE_CLASS_MAPPINGS = {
    "QG_DLSS5NativeSR": QGDLSS5NativeSR,
    "QG_DLSS5VideoSR": QGDLSS5VideoSR,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "QG_DLSS5NativeSR": "QG DLSS5 原生超分（DLSS SR）",
    "QG_DLSS5VideoSR": "QG DLSS5 视频超分（DLSS SR）",
}

__all__ = [
    "QGDLSS5NativeSR",
    "QGDLSS5VideoSR",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "SCALE_CHOICES",
    "SCALE_FACTORS",
    "SCALE_PRESET_LABELS",
    "SR_GUIDANCE_OFF",
    "SR_GUIDANCE_CHOICES",
    "parse_scale",
    "parse_sr_guidance",
    "FLOW_BACKEND_CHOICES",
    "FLOW_BACKEND_DEFAULT",
    "NVOF_PERF_CHOICES",
    "NVOF_PERF_DEFAULT",
    "SrError",
]
