# -*- coding: utf-8 -*-
"""QG_DLSS5EnhanceImages：把图像批次送进 DLSS 5 神经渲染。"""
from __future__ import annotations

import logging

import torch
from comfy_api.latest import io
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.utils import ProgressBar

from .imaging import fit_frame, resize_alpha, rgba_to_tensor, tensor_to_rgba
from .motion import TemporalGuide
from .nodes_settings import DLSS5_SETTINGS
from .runtime_locator import find_runtime
from .session import DlssSession

logger = logging.getLogger("QG-DLSS5")

DESCRIPTION = (
    "把每张图送进原生 DLSS 5 神经渲染（NGX feature 18）再取回。"
    "批次顺序即时序顺序：需要时序累积时按播放顺序传入视频帧；"
    "单张图会自动跳过光流。4 通道输入会保留原始 alpha。"
)


def _release_vram() -> None:
    """渲染前尽量释放 ComfyUI 已缓存的模型显存，降低 16GB 卡上的 OOM 风险。"""
    try:
        import comfy.model_management as model_management

        model_management.unload_all_models()
        model_management.soft_empty_cache()
    except Exception as exc:  # 释放失败不影响渲染本身
        logger.warning("QG-DLSS5: 释放显存时出错（已忽略）：%s", exc)


def _confirm_feature_18(session: DlssSession, enabled: bool) -> None:
    """渲染结束后检查 ReShade 日志，避免静默退化成普通放大。"""
    if not enabled:
        return
    report = session.feature_report()
    if report["native_fallback"]:
        logger.info(
            "QG-DLSS5: 运行时先完成放大，再在输出分辨率上执行神经渲染（属于正常路径）。"
        )
    logger.info("QG-DLSS5: 已确认 %d 帧完成了 feature-18 神经渲染。", session.frames_submitted)


class QGDLSS5EnhanceImages(io.ComfyNode):
    CATEGORY = "QG-DLSS5"

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QG_DLSS5EnhanceImages",
            display_name="QG DLSS5 图像增强",
            category=cls.CATEGORY,
            description=DESCRIPTION,
            search_aliases=["dlss", "dlss5", "神经渲染", "增强", "放大", "upscale", "qg"],
            inputs=[
                io.Image.Input(
                    "images",
                    display_name="图像序列",
                    tooltip="待增强的图像批次；按播放顺序传入时可用时序累积。",
                ),
                DLSS5_SETTINGS.Input("settings", display_name="设置", tooltip="连接一个 QG DLSS5 设置节点。"),
                io.Boolean.Input(
                    "verify_neural_rendering",
                    display_name="校验神经渲染",
                    default=True,
                    tooltip=(
                        "渲染结束后检查 ReShade 日志里是否有签名 feature 18 的执行证据，"
                        "没有则报错，避免悄悄退回普通放大。"
                    ),
                    advanced=True,
                ),
                io.Boolean.Input(
                    "release_vram",
                    display_name="渲染前释放显存",
                    default=True,
                    tooltip=(
                        "渲染前卸载 ComfyUI 已缓存的模型并清理显存缓存，降低显存不足风险；"
                        "如果画布上后续节点还要复用同一批模型，可按需关闭。"
                    ),
                    advanced=True,
                ),
            ],
            outputs=[io.Image.Output("images", display_name="输出图像")],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        settings,
        verify_neural_rendering: bool = True,
        release_vram: bool = True,
    ) -> io.NodeOutput:
        layout = find_runtime(settings.runtime_override)
        options = settings.options

        if images.ndim != 4:
            raise ValueError(
                f"输入 images 必须是四维张量 (B, H, W, C)，实际维度为 {images.ndim}。"
            )
        count, height, width, channels = images.shape
        if count == 0:
            raise ValueError("输入批次为空，无法进行 DLSS5 增强。")
        if channels not in (1, 3, 4):
            raise ValueError(f"不支持的图像通道数：{channels}（仅支持 1、3、4 通道）。")
        keep_alpha = channels == 4

        if release_vram:
            _release_vram()

        with DlssSession(
            layout,
            options,
            input_width=width,
            input_height=height,
            frame_count=count,
        ) as session:
            guide = TemporalGuide(
                session.render_width,
                session.render_height,
                flow_width=options.flow_width,
                scene_change_threshold=options.scene_change_threshold,
                enabled=options.wants_motion(count),
            )
            result = torch.empty(
                (count, session.output_height, session.output_width, 4 if keep_alpha else 3),
                dtype=torch.float32,
            )
            progress = ProgressBar(count)
            for index in range(count):
                throw_exception_if_processing_interrupted()
                rgba = fit_frame(
                    tensor_to_rgba(images[index]),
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
                if keep_alpha:
                    # DLSS 只重建颜色，alpha 从源帧缩放后带回。
                    enhanced[..., 3] = resize_alpha(
                        rgba[..., 3], session.output_width, session.output_height
                    )
                result[index] = rgba_to_tensor(enhanced, keep_alpha=keep_alpha)
                progress.update(1)

        # 日志在 worker 退出时才完整落盘，所以放在会话关闭之后检查。
        _confirm_feature_18(session, verify_neural_rendering)
        return io.NodeOutput(result)


NODE_CLASS_MAPPINGS = {"QG_DLSS5EnhanceImages": QGDLSS5EnhanceImages}
NODE_DISPLAY_NAME_MAPPINGS = {"QG_DLSS5EnhanceImages": "QG DLSS5 图像增强"}
