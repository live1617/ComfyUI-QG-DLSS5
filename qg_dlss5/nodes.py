# -*- coding: utf-8 -*-
"""汇总 QG-DLSS5 的节点注册表。"""
from .nodes_dlssg import NODE_CLASS_MAPPINGS as _DLSSG
from .nodes_dlssg import NODE_DISPLAY_NAME_MAPPINGS as _DLSSG_NAMES
from .nodes_enhance import NODE_CLASS_MAPPINGS as _ENHANCE
from .nodes_enhance import NODE_DISPLAY_NAME_MAPPINGS as _ENHANCE_NAMES
from .nodes_settings import NODE_CLASS_MAPPINGS as _SETTINGS
from .nodes_settings import NODE_DISPLAY_NAME_MAPPINGS as _SETTINGS_NAMES
from .nodes_sr import NODE_CLASS_MAPPINGS as _SR
from .nodes_sr import NODE_DISPLAY_NAME_MAPPINGS as _SR_NAMES
from .nodes_video import NODE_CLASS_MAPPINGS as _VIDEO
from .nodes_video import NODE_DISPLAY_NAME_MAPPINGS as _VIDEO_NAMES

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for _classes, _names in (
    (_SETTINGS, _SETTINGS_NAMES),
    (_ENHANCE, _ENHANCE_NAMES),
    (_VIDEO, _VIDEO_NAMES),
    (_DLSSG, _DLSSG_NAMES),
    (_SR, _SR_NAMES),
):
    NODE_CLASS_MAPPINGS.update(_classes)
    NODE_DISPLAY_NAME_MAPPINGS.update(_names)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
