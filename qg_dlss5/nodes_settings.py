# -*- coding: utf-8 -*-
"""QG_DLSS5Settings：集中收集 DLSS 5 神经渲染参数。"""
from __future__ import annotations

from comfy_api.latest import io

from .settings import (
    DLSS_MODEL_PRESETS,
    MOTION_MODES,
    NR_PRESETS,
    NR_STYLES,
    UPSCALING_LABELS,
    DlssOptions,
    SessionConfig,
)

DLSS5_SETTINGS = io.Custom("QG_DLSS5_SETTINGS")

DESCRIPTION = (
    "DLSS 5 神经渲染参数面板：放大倍率、神经渲染风格与强度、模型预设、"
    "自动皮肤遮罩、运动估计等。输出设置对象，同时接到 QG DLSS5 图像增强节点。"
)


class QGDLSS5Settings(io.ComfyNode):
    CATEGORY = "QG-DLSS5"

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QG_DLSS5Settings",
            display_name="QG DLSS5 设置",
            category=cls.CATEGORY,
            description=DESCRIPTION,
            search_aliases=["dlss", "dlss5", "神经渲染", "nvidia", "增强", "qg"],
            inputs=[
                io.Combo.Input(
                    "upscaling_mode",
                    display_name="放大模式",
                    options=UPSCALING_LABELS,
                    default=UPSCALING_LABELS[0],
                    tooltip=(
                        "放大倍率。1x（DLAA）只在原分辨率做神经渲染；"
                        "其余倍率在渲染的同时放大输出。"
                    ),
                ),
                io.Combo.Input(
                    "nr_preset",
                    display_name="神经渲染预设",
                    options=list(NR_PRESETS),
                    default="default",
                    tooltip="神经渲染内部预设。当前运行时版本下各值实测输出一致。",
                ),
                io.Combo.Input(
                    "nr_style",
                    display_name="神经渲染风格",
                    options=list(NR_STYLES),
                    default="default",
                    tooltip="风格：Natural 更贴近原图，Cinematic 对比度与明暗更强。",
                ),
                io.Float.Input(
                    "nr_intensity",
                    display_name="神经渲染强度",
                    default=0.75,
                    min=0.0,
                    max=2.0,
                    step=0.01,
                    tooltip=(
                        "神经渲染总强度。当前运行时实测大于 1.0 不再增强，"
                        "小于 1.0 会按比例回混原图；默认 0.75 保留部分原图肤色。"
                    ),
                ),
                io.Float.Input(
                    "local_tone_strength",
                    display_name="局部色调强度",
                    default=1.0,
                    min=0.0,
                    max=2.0,
                    step=0.01,
                    tooltip="局部色调映射强度。",
                ),
                io.Float.Input(
                    "local_structure_strength",
                    display_name="局部结构强度",
                    default=1.5,
                    min=0.0,
                    max=2.0,
                    step=0.01,
                    tooltip="局部细节与结构重建强度；越大保留的纹理越多，2.0 更偏写实人脸。",
                ),
                io.Float.Input(
                    "skin_structure_strength",
                    display_name="皮肤结构强度",
                    default=2.0,
                    min=-1.0,
                    max=2.0,
                    step=0.01,
                    tooltip=(
                        "皮肤与毛孔重建强度，只有开启 automatic_mask 才生效；"
                        "-1 交给模型自行决定。"
                    ),
                ),
                io.Boolean.Input(
                    "automatic_mask",
                    display_name="自动人像蒙版",
                    default=True,
                    tooltip="让模型自动识别人像皮肤区域；也是皮肤强度生效的前提。",
                ),
                io.Combo.Input(
                    "dlss_model_preset",
                    display_name="DLSS 模型预设",
                    options=list(DLSS_MODEL_PRESETS),
                    default="default",
                    tooltip=(
                        "模型预设。Default、J、K 最柔和；L、M 明显重建更多皮肤与头发纹理。"
                        "若报错提示实际应用预览不同，请改回 Default。"
                    ),
                ),
                io.Combo.Input(
                    "motion",
                    display_name="运动矢量模式",
                    options=MOTION_MODES,
                    default=MOTION_MODES[0],
                    tooltip=(
                        "时序运动矢量：自动在单张图时跳过光流、多帧时启用；"
                        "光流强制估计；关闭只适用于连续画面或静态机位。"
                    ),
                    advanced=True,
                ),
                io.Float.Input(
                    "scene_change_threshold",
                    display_name="场景切换阈值",
                    default=0.24,
                    min=0.01,
                    max=1.0,
                    step=0.01,
                    tooltip="相邻帧平均亮度变化超过该值时重置时序历史。",
                    advanced=True,
                ),
                io.Int.Input(
                    "warmup_frames",
                    display_name="预热帧数",
                    default=0,
                    min=0,
                    max=16,
                    tooltip="输出稳定前额外让 worker 预渲染的帧数。",
                    advanced=True,
                ),
                io.String.Input(
                    "runtime_dir",
                    display_name="DLSS 5 运行库目录",
                    default="",
                    tooltip=(
                        "可选。DLSS 5 运行时目录（包含 nvngx.dll 的文件夹，也可填 "
                        "应用根目录或 ComfyUI models 目录）。留空则依次尝试环境变量 "
                        "QG_DLSS5_RUNTIME_DIR / DLSS5_RUNTIME_DIR、config.json、"
                        "ComfyUI models 目录（内置与外部挂载）下的 DLSS5、"
                        "插件自带 runtime 与常见安装位置。"
                    ),
                    advanced=True,
                ),
            ],
            outputs=[DLSS5_SETTINGS.Output("settings", display_name="设置")],
        )

    @classmethod
    def execute(
        cls,
        upscaling_mode: str,
        nr_preset: str,
        nr_style: str,
        nr_intensity: float,
        local_tone_strength: float,
        local_structure_strength: float,
        skin_structure_strength: float,
        automatic_mask: bool,
        dlss_model_preset: str,
        motion: str,
        scene_change_threshold: float,
        warmup_frames: int,
        runtime_dir: str,
    ) -> io.NodeOutput:
        options = DlssOptions.create(
            upscaling_mode=upscaling_mode,
            nr_preset=nr_preset,
            nr_style=nr_style,
            dlss_model_preset=dlss_model_preset,
            nr_intensity=nr_intensity,
            local_tone_strength=local_tone_strength,
            local_structure_strength=local_structure_strength,
            skin_structure_strength=skin_structure_strength,
            automatic_mask=bool(automatic_mask),
            warmup_frames=int(warmup_frames),
            motion_mode=motion,
            scene_change_threshold=float(scene_change_threshold),
        )
        return io.NodeOutput(SessionConfig(options=options, runtime_dir=runtime_dir))


NODE_CLASS_MAPPINGS = {"QG_DLSS5Settings": QGDLSS5Settings}
NODE_DISPLAY_NAME_MAPPINGS = {"QG_DLSS5Settings": "QG DLSS5 设置"}
