# -*- coding: utf-8 -*-
"""视频增强与光流插帧两个节点（`describe_backend` 保留作只读诊断工具）。"""
from __future__ import annotations

import logging
import math

import numpy as np
import torch
from comfy_api.latest import InputImpl, io
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.utils import ProgressBar

from . import media
from .diagnostics import ensure_supported
from .imaging import fit_frame, tensor_to_rgba
from .interpolate import interpolate_pair, scene_difference
from .motion import TemporalGuide
from .nodes_enhance import _confirm_feature_18, _release_vram
from .nodes_settings import DLSS5_SETTINGS
from .runtime_locator import find_runtime
from .session import DlssSession

logger = logging.getLogger("QG-DLSS5")

CATEGORY = "QG-DLSS5"

# 本插件产出的 VIDEO 处理节点；串联时上游写 FFV1 无损中转，避免多道 H.264 有损累积。
VIDEO_NODE_IDS = frozenset({
    "QG_DLSS5EnhanceVideo",
    "QG_DLSS5InterpolateFrames",
    "QG_DLSS5DLSSGInterpolate",
    "QG_DLSS5VideoSR",
})


def _allocate_video_path(cls, output_prefix: str, width: int, height: int):
    """按工作流下游决定输出路径：下游仍是 QG 视频节点时用临时无损中转文件。"""
    use_intermediate = media.has_downstream_video_node(
        media.hidden_value(cls, "prompt"),
        media.hidden_value(cls, "unique_id"),
        VIDEO_NODE_IDS,
    )
    if use_intermediate:
        return media.allocate_intermediate_path(), True
    return media.allocate_output_path(output_prefix, width=width, height=height), False


def _video_node_output(cls, out_path, intermediate: bool, status: str):
    """包装 ComfyUI VIDEO 返回；中转文件随对象释放自动回收。"""
    video = InputImpl.VideoFromFile(str(out_path))
    if intermediate:
        media.attach_intermediate_cleanup(video, out_path)
        status += " | 无损中转 FFV1（仅下游终点编码为 H.264）"
    return io.NodeOutput(video, status)


def _validate_images(images, *, minimum: int) -> tuple[int, int, int, int]:
    """校验 IMAGE 批次，返回 (帧数, 高, 宽, 通道数)。"""
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        shape = getattr(images, "shape", type(images).__name__)
        raise ValueError(
            f"输入 images 必须是四维张量 (B, H, W, C)，实际为 {shape}。"
        )
    count, height, width, channels = (int(v) for v in images.shape)
    if count < minimum:
        raise ValueError(
            f"输入帧数不足：至少需要 {minimum} 帧，当前只有 {count} 帧。"
        )
    if channels not in (1, 3, 4):
        raise ValueError(f"不支持的图像通道数：{channels}（仅支持 1、3、4 通道）。")
    return count, height, width, channels


def _validate_fps(fps, *, maximum: float) -> float:
    try:
        value = float(fps)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"帧率 fps 非法：{fps!r}。") from exc
    if not math.isfinite(value) or not 1.0 <= value <= maximum:
        raise ValueError(f"帧率 fps 必须在 1 到 {maximum:g} 之间，当前为 {value:g}。")
    return value


def _parse_frame_count(frame_count) -> int:
    """校验 frame_count 参数，返回非负整数请求（0 表示使用全部输入帧）。"""
    if isinstance(frame_count, bool):
        raise ValueError("frame_count 必须是整数（0 表示使用全部输入帧）。")
    try:
        requested = int(frame_count)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"frame_count 必须是整数（0 表示使用全部输入帧），当前为 {frame_count!r}。"
        ) from exc
    if requested < 0:
        raise ValueError("frame_count 不能为负数（0 表示使用全部输入帧）。")
    return requested


def _resolve_frame_count(count: int, frame_count) -> int:
    requested = _parse_frame_count(frame_count)
    if requested == 0:
        return count
    if requested > count:
        raise ValueError(
            f"frame_count={requested} 大于输入帧数 {count}。请改小，或填 0 使用全部帧。"
        )
    return requested


_FRAME_INPUT_HELP = (
    "images 与 video 只能连接一个：接 VIDEO 时请断开 images，接帧序列时请断开 video"
)


class _FrameSource:
    """统一的帧来源：IMAGE 帧批次或 ComfyUI VIDEO（流式逐帧），二选一。

    - images：内存中的 4D 张量批次，逐帧转 RGBA8；
    - video：media.VideoInputFrames，文件源由 ffmpeg 管道逐帧解码、内存与片长无关，
      并附带源帧率与音频（原视频音轨直拷或内存 AUDIO 字典）。

    `total` 为精确的有效帧数（已知时）；视频源帧数未知（裁剪后或容器缺 nb_frames）
    时为 None，此时由 `limit`（frame_count>0）限制读取，其余按实际读出的帧数。
    """

    def __init__(self, images, video, *, minimum: int, frame_count, label: str) -> None:
        self.label = label
        self.minimum = int(minimum)
        self.images = None
        self.video = None
        self.is_video = False
        self.total: int | None = None
        self.limit = 0
        self.width = 0
        self.height = 0
        self.fps = 0.0
        if images is None and video is None:
            raise ValueError(
                f"{label}：必须连接 images 或 video 之一（VIDEO 输入可直接流式读取）。"
            )
        if images is not None and video is not None:
            raise ValueError(f"{label}：{_FRAME_INPUT_HELP}。")
        requested = _parse_frame_count(frame_count)
        if video is not None:
            self.video = media.VideoInputFrames(video)
            try:
                self.is_video = True
                self.width = self.video.width
                self.height = self.video.height
                self.fps = float(self.video.fps or 0.0)
                if self.video.frame_count is not None:
                    if requested > self.video.frame_count:
                        raise ValueError(
                            f"frame_count={requested} 大于输入帧数 {self.video.frame_count}。"
                            "请改小，或填 0 使用全部帧。"
                        )
                    self.total = (
                        self.video.frame_count if requested == 0 else requested
                    )
                    self.limit = self.total
                    if self.total < self.minimum:
                        raise ValueError(
                            f"{label}：至少需要 {self.minimum} 帧，"
                            f"当前只有 {self.total} 帧。"
                        )
                else:
                    self.limit = requested
            except BaseException:
                self.video.close()
                raise
            return
        count, height, width, _channels = _validate_images(images, minimum=self.minimum)
        if requested > count:
            raise ValueError(
                f"frame_count={requested} 大于输入帧数 {count}。请改小，或填 0 使用全部帧。"
            )
        self.images = images
        self.width, self.height = width, height
        self.total = count if requested == 0 else requested
        self.limit = self.total

    @property
    def estimated_total(self) -> int | None:
        """进度条用的总帧数估计（视频未知时可略偏离实际）。"""
        if self.images is not None:
            return self.total
        estimate = self.video.estimated_frames if self.video is not None else None
        if estimate is None:
            return self.limit or None
        if self.limit:
            estimate = min(estimate, self.limit)
        return max(1, estimate)

    def frames(self):
        """逐帧产出 RGBA8 数组；实际不足 minimum 帧时报错。"""
        if self.images is not None:
            for index in range(int(self.total)):
                yield tensor_to_rgba(self.images[index])
            return
        produced = 0
        iterator = self.video.frames()
        try:
            while self.limit == 0 or produced < self.limit:
                try:
                    frame = next(iterator)
                except StopIteration:
                    break
                produced += 1
                yield frame
        finally:
            iterator.close()
        if produced < self.minimum:
            raise ValueError(
                f"{self.label}：至少需要 {self.minimum} 帧，当前只有 {produced} 帧。"
            )

    def audio_settings(self, audio) -> tuple[object, dict]:
        """返回 (audio, VideoWriter 附加关键字)：手动 AUDIO 优先，其次 VIDEO 自带音频。"""
        if audio is not None:
            return audio, {}
        if self.video is not None:
            if self.video.audio is not None:
                return self.video.audio, {}
            if self.video.has_audio and self.video.audio_source:
                return None, {
                    "audio_source": self.video.audio_source,
                    "audio_source_start": self.video.audio_start,
                    "audio_source_duration": self.video.audio_duration,
                    "audio_source_codec": self.video.audio_codec,
                }
        return None, {}

    def close(self) -> None:
        if self.video is not None:
            self.video.close()

    def __enter__(self) -> "_FrameSource":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def describe_backend(runtime_dir: str = "") -> str:
    """只读检查后端，任何一步失败都写进文本而不是抛错。"""
    lines = ["【QG DLSS5 后端状态】"]
    try:
        layout = find_runtime(runtime_dir.strip() or None)
        lines.append(f"运行时目录：{layout.root}")
        gpu, bundle = ensure_supported(layout)
        lines.append(
            f"显卡：{gpu['name']}（驱动 {gpu['driver']}，显存 {gpu['memory_mb']} MB，"
            f"计算能力 {gpu['compute_capability']}）"
        )
        lines.append(f"Add-on 指纹：{bundle['addon_sha256'][:16]}…")
        lines.append(f"Neural 运行时指纹：{bundle['neural_sha256'][:16]}…")
    except Exception as exc:  # noqa: BLE001 - 状态节点只报告，不抛错
        lines.append(f"运行时不可用：{exc}")
    try:
        ffmpeg = media.find_ffmpeg()
        lines.append(f"ffmpeg：{ffmpeg}")
        lines.append(
            "H.264 NVENC："
            + ("可用" if media.nvenc_works(ffmpeg) else "不可用（自动模式回退 libx264）")
        )
        lines.append(
            "libx264：" + ("可用" if media.has_encoder(ffmpeg, "libx264") else "不可用")
        )
    except Exception as exc:  # noqa: BLE001
        lines.append(f"ffmpeg 不可用：{exc}")
    try:
        from .imaging import cv2

        lines.append(
            "OpenCV：" + (cv2.__version__ if cv2 is not None else "未安装（光流相关功能不可用）")
        )
    except Exception as exc:  # noqa: BLE001
        lines.append(f"OpenCV：检测失败（{exc}）")
    try:
        from .dlssg import dlssg_status

        lines.extend(dlssg_status().splitlines())
    except Exception as exc:  # noqa: BLE001
        lines.append(f"DLSSG：检测失败（{exc}）")
    try:
        from .sr import sr_status

        lines.extend(sr_status().splitlines())
    except Exception as exc:  # noqa: BLE001
        lines.append(f"DLSS SR：检测失败（{exc}）")
    return "\n".join(lines)


class QGDLSS5EnhanceVideo(io.ComfyNode):
    """把 IMAGE 帧序列逐帧送进 DLSS 5 神经渲染并编码成 H.264 视频。"""

    CATEGORY = CATEGORY

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QG_DLSS5EnhanceVideo",
            display_name="QG DLSS5 视频增强",
            category=cls.CATEGORY,
            description=(
                "把 IMAGE 帧序列逐帧送进原生 DLSS 5 神经渲染，经 ffmpeg 编码为 H.264 视频"
                "（自动模式优先 NVENC，实测不可用则回退 libx264），可选把音频编码为 AAC 混入。"
                "适合接「加载视频 → 获取视频组件」得到的帧、fps 与音频。"
                "也可直接连接 ComfyUI「VIDEO」输入（images 与 video 二选一）："
                "按 ffmpeg 管道流式逐帧解码、处理、编码，内存峰值与视频长度无关；"
                "自动采用视频源帧率；未连接 audio 时自动混入视频自带音轨。"
            ),
            search_aliases=["dlss", "dlss5", "视频", "video", "增强", "放大", "nvenc", "qg"],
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
                DLSS5_SETTINGS.Input("settings", display_name="设置", tooltip="连接一个 QG DLSS5 设置节点。"),
                io.Float.Input(
                    "fps",
                    display_name="兜底帧率",
                    default=30.0,
                    min=1.0,
                    max=240.0,
                    step=0.01,
                    tooltip=(
                        "输出视频帧率（仅 images 输入时生效；连接 video 时自动采用视频源帧率）。"
                        "接「获取视频组件」的 fps 输出可保持源帧率。"
                    ),
                ),
                io.Int.Input(
                    "frame_count",
                    display_name="处理帧数",
                    default=0,
                    min=0,
                    tooltip="0 = 使用全部输入帧；大于 0 时只处理前 N 帧。",
                ),
                io.Audio.Input(
                    "audio",
                    display_name="音频",
                    optional=True,
                    tooltip=(
                        "可选音频：编码为 AAC（192k）混入输出视频，并裁剪到视频时长。"
                        "连接 audio 时优先于 video 自带音轨。"
                    ),
                ),
                io.String.Input(
                    "output_prefix",
                    display_name="输出文件前缀",
                    default="QG-DLSS5/video",
                    tooltip="输出文件前缀（相对 ComfyUI 的 output 目录，不含扩展名）。",
                ),
                io.Combo.Input(
                    "encoder",
                    display_name="视频编码器",
                    options=media.ENCODER_CHOICES,
                    default=media.ENCODER_AUTO,
                    tooltip=(
                        "H.264 编码器。「自动」先真实试编码一次 NVENC，成功才用 h264_nvenc，"
                        "否则回退 libx264。"
                    ),
                    advanced=True,
                ),
                io.Int.Input(
                    "crf",
                    display_name="画质系数（CRF/QP）",
                    default=16,
                    min=0,
                    max=51,
                    tooltip="质量参数：越小画质越高、文件越大；NVENC 下作为 QP，libx264 下作为 CRF。",
                    advanced=True,
                ),
                io.Boolean.Input(
                    "verify_neural_rendering",
                    display_name="校验神经渲染",
                    default=True,
                    tooltip=(
                        "渲染后检查 ReShade 日志里的 feature 18 执行证据，缺失时报错并删除半成品，"
                        "避免悄悄退回普通放大。"
                    ),
                    advanced=True,
                ),
                io.Boolean.Input(
                    "release_vram",
                    display_name="渲染前释放显存",
                    default=True,
                    tooltip="渲染前卸载 ComfyUI 已缓存的模型并清理显存缓存。",
                    advanced=True,
                ),
            ],
            outputs=[
                io.Video.Output("video", display_name="输出视频", tooltip="编码好的视频文件，可接保存视频或继续处理。"),
                io.String.Output("status", display_name="处理摘要", tooltip="处理摘要（帧数、帧率、编码器、输出路径）。"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor | None = None,
        settings=None,
        fps: float = 30.0,
        frame_count: int = 0,
        audio=None,
        output_prefix: str = "QG-DLSS5/video",
        encoder: str = media.ENCODER_AUTO,
        crf: int = 16,
        verify_neural_rendering: bool = True,
        release_vram: bool = True,
        video=None,
    ) -> io.NodeOutput:
        source = _FrameSource(
            images, video, minimum=1, frame_count=frame_count, label="视频增强"
        )
        try:
            width, height = source.width, source.height
            if min(width, height) < 64:
                raise ValueError(
                    f"输入帧尺寸 {width}x{height} 太小：DLSS 5 要求两条边都不小于 64 像素。"
                )
            if source.is_video and source.fps > 0.0:
                # 连接 VIDEO 时采用视频源帧率，fps 参数不再生效。
                fps = source.fps
            else:
                fps = _validate_fps(fps, maximum=240.0)
            if not 0.01 <= float(fps) <= 240.0:
                raise ValueError(
                    f"视频帧率必须在 0.01 到 240 之间，当前为 {fps:g}。"
                )
            if isinstance(crf, bool) or not 0 <= int(crf) <= 51:
                raise ValueError(f"crf 必须在 0 到 51 之间，当前为 {crf!r}。")
            # 在启动 DLSS worker 之前先确认 ffmpeg 与编码器选项可用，避免白白占用显卡。
            media.choose_encoder(encoder, crf=int(crf))

            layout = find_runtime(settings.runtime_override)
            options = settings.options
            if release_vram:
                _release_vram()

            audio_obj, audio_kwargs = source.audio_settings(audio)
            total_hint = (
                source.total
                if source.total is not None
                else (source.estimated_total or 2)
            )
            out_path, use_intermediate = _allocate_video_path(
                cls, output_prefix, width, height
            )
            try:
                with DlssSession(
                    layout,
                    options,
                    input_width=width,
                    input_height=height,
                    frame_count=total_hint,
                ) as session:
                    guide = TemporalGuide(
                        session.render_width,
                        session.render_height,
                        flow_width=options.flow_width,
                        scene_change_threshold=options.scene_change_threshold,
                        enabled=options.wants_motion(total_hint),
                    )
                    processed = 0
                    progress = ProgressBar(source.estimated_total or 1)
                    with media.VideoWriter(
                        path=out_path,
                        width=session.output_width,
                        height=session.output_height,
                        fps=fps,
                        encoder=encoder,
                        crf=int(crf),
                        intermediate=use_intermediate,
                        audio=audio_obj,
                        **audio_kwargs,
                    ) as writer:
                        for index, rgba in enumerate(source.frames()):
                            throw_exception_if_processing_interrupted()
                            rgba = fit_frame(
                                rgba,
                                session.render_width,
                                session.render_height,
                            )
                            motion = guide.process(rgba)
                            enhanced, _pts = session.submit(
                                index=index,
                                rgba=rgba,
                                motion=motion.motion,
                                reset=motion.reset,
                                pts=index,
                            )
                            writer.write(enhanced[..., :3])
                            processed += 1
                            progress.update(1)
                # worker 退出后 ReShade 日志才完整落盘，校验放在会话关闭之后。
                _confirm_feature_18(session, verify_neural_rendering)
                status = (
                    f"QG DLSS5 视频增强完成：{out_path.name} | "
                    f"{session.output_width}x{session.output_height} | {processed} 帧 @ {fps:g} fps | "
                    f"编码器 {writer.used_encoder} | "
                    f"音频{'已混入' if writer.audio_attached else '无'} | 输出 {out_path}"
                )
            except BaseException:
                out_path.unlink(missing_ok=True)
                raise
            return _video_node_output(cls, out_path, use_intermediate, status)
        finally:
            source.close()

class QGDLSS5InterpolateFrames(io.ComfyNode):
    """相邻帧 2 倍光流插帧（独立实现，不依赖 DLSSG）。"""

    CATEGORY = CATEGORY

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QG_DLSS5InterpolateFrames",
            display_name="QG DLSS5 光流插帧",
            category=cls.CATEGORY,
            description=(
                "把 IMAGE 帧序列按 2 倍补帧：用 OpenCV DIS 双向稠密光流在每对相邻帧之间合成 1 帧，"
                "场景切换处改为重复前帧以避免鬼影，最后经 ffmpeg 编码为 2 倍帧率的 H.264 视频，"
                "可选混入音频保持播放时长。也可直接连接 ComfyUI「VIDEO」输入（images 与 video "
                "二选一）：流式逐帧解码、插帧、编码，内存峰值与片长无关，自动采用视频源帧率，"
                "未连接 audio 时自动混入视频自带音轨。注意：这是独立光流插帧，不是 NVIDIA DLSSG；"
                "需要原生 DLSSG 帧生成时请用「QG DLSS5 DLSSG 插帧」节点。"
            ),
            search_aliases=["插帧", "interpolate", "光流", "补帧", "fps", "video", "qg"],
            inputs=[
                io.Image.Input(
                    "images",
                    display_name="图像序列",
                    optional=True,
                    tooltip="原始 IMAGE 帧序列（与 video 二选一），至少 2 帧。",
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
                io.Float.Input(
                    "fps",
                    display_name="兜底帧率",
                    default=30.0,
                    min=1.0,
                    max=120.0,
                    step=0.01,
                    tooltip=(
                        "输入帧率（仅 images 输入时生效；连接 video 时自动采用视频源帧率）；"
                        "输出视频以 2 倍帧率编码，保持播放时长不变。"
                    ),
                ),
                io.Float.Input(
                    "scene_change_threshold",
                    display_name="场景切换阈值",
                    default=0.32,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip=(
                        "相邻帧平均亮度差超过该值视为场景切换：不合成中间帧而重复前帧，"
                        "避免跨场景鬼影。0 始终视为切换，1 永不视为切换。"
                    ),
                    advanced=True,
                ),
                io.Int.Input(
                    "flow_width",
                    display_name="光流计算宽度",
                    default=960,
                    min=128,
                    max=2048,
                    tooltip="光流计算的最大宽度：越大越准也越慢。",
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
                    default="QG-DLSS5/interpolated",
                    tooltip="输出文件前缀（相对 ComfyUI 的 output 目录，不含扩展名）。",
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
            ],
            outputs=[
                io.Video.Output("video", display_name="输出视频", tooltip="插帧后的视频文件（2 倍帧率）。"),
                io.String.Output("status", display_name="处理摘要", tooltip="处理摘要（输入帧数 → 输出帧数、帧率、场景切换数、编码器）。"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor | None = None,
        fps: float = 30.0,
        scene_change_threshold: float = 0.32,
        flow_width: int = 960,
        audio=None,
        output_prefix: str = "QG-DLSS5/interpolated",
        encoder: str = media.ENCODER_AUTO,
        crf: int = 16,
        frame_count: int = 0,
        video=None,
    ) -> io.NodeOutput:
        source = _FrameSource(
            images, video, minimum=2, frame_count=frame_count, label="光流插帧"
        )
        try:
            width, height = source.width, source.height
            if source.is_video and source.fps > 0.0:
                fps = source.fps
            else:
                fps = _validate_fps(fps, maximum=120.0)
            output_fps = float(fps) * 2.0
            if not 0.02 <= output_fps <= 240.0:
                raise ValueError(
                    f"输入帧率 {fps:g} fps 的 2 倍为 {output_fps:g} fps，超出输出上限 240 fps。"
                )
            if not math.isfinite(float(scene_change_threshold)) or not 0.0 <= float(
                scene_change_threshold
            ) <= 1.0:
                raise ValueError(
                    f"场景切换阈值必须在 0 到 1 之间，当前为 {scene_change_threshold!r}。"
                )
            if isinstance(flow_width, bool) or not 128 <= int(flow_width) <= 2048:
                raise ValueError(f"光流宽度必须在 128 到 2048 之间，当前为 {flow_width!r}。")
            if isinstance(crf, bool) or not 0 <= int(crf) <= 51:
                raise ValueError(f"crf 必须在 0 到 51 之间，当前为 {crf!r}。")

            audio_obj, audio_kwargs = source.audio_settings(audio)
            out_path, use_intermediate = _allocate_video_path(
                cls, output_prefix, width, height
            )
            cuts = 0
            written = 0
            processed = 0
            try:
                with media.VideoWriter(
                    path=out_path,
                    width=width,
                    height=height,
                    fps=output_fps,
                    encoder=encoder,
                    crf=int(crf),
                    intermediate=use_intermediate,
                    audio=audio_obj,
                    **audio_kwargs,
                ) as writer:
                    progress = ProgressBar(source.estimated_total or 2)
                    previous = None
                    for frame in source.frames():
                        throw_exception_if_processing_interrupted()
                        current = np.ascontiguousarray(frame[..., :3])
                        processed += 1
                        if previous is None:
                            writer.write(current)
                            written += 1
                            previous = current
                            progress.update(1)
                            continue
                        difference = scene_difference(previous, current)
                        if difference > float(scene_change_threshold):
                            # 场景切换：不合成跨场景中间帧，用重复前帧保持时间轴长度。
                            middle = previous
                            cuts += 1
                        else:
                            middle = interpolate_pair(
                                previous, current, flow_width=int(flow_width)
                            )
                        writer.write(middle)
                        writer.write(current)
                        written += 2
                        previous = current
                        progress.update(1)
                status = (
                    f"QG DLSS5 光流插帧完成：{out_path.name} | {processed} → {written} 帧 @ "
                    f"{output_fps:g} fps（输入 {fps:g} fps ×2） | 场景切换 {cuts} 处 | "
                    f"编码器 {writer.used_encoder} | "
                    f"音频{'已混入' if writer.audio_attached else '无'} | 输出 {out_path}"
                )
            except BaseException:
                out_path.unlink(missing_ok=True)
                raise
            return _video_node_output(cls, out_path, use_intermediate, status)
        finally:
            source.close()

NODE_CLASS_MAPPINGS = {
    "QG_DLSS5EnhanceVideo": QGDLSS5EnhanceVideo,
    "QG_DLSS5InterpolateFrames": QGDLSS5InterpolateFrames,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "QG_DLSS5EnhanceVideo": "QG DLSS5 视频增强",
    "QG_DLSS5InterpolateFrames": "QG DLSS5 光流插帧",
}
