# -*- coding: utf-8 -*-
"""ComfyUI-QG-DLSS5 —— DLSS 5 神经渲染与 DLSSG 帧生成节点包（自写、复用本机运行时）。

节点 ID 使用 QG_ 前缀；NVIDIA 运行时二进制不打包在仓库内，
由用户放到 ComfyUI 的 models/DLSS5 目录（含外部挂载的 models 目录）。
"""
from .qg_dlss5.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__version__ = "0.12.0"

WEB_DIRECTORY = "./js"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
