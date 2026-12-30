# -*- coding: utf-8 -*-
"""QG-DLSS5 契约测试。

不启动 ComfyUI 主程序，只把 ComfyUI 目录加入 sys.path 以提供 comfy_api，
直接调用各节点 execute() 验证：
1. 节点注册与 Schema
2. 参数校验、模型预设翻译、输出尺寸与 8K 边界
3. 运行时发现（显式路径、环境变量、config.json、自动发现）
4. GPU 解析与运行时指纹、ReShade 日志 feature 18 校验
5. version-4 协议打包/拆包与边界读取
6. 用假 worker 做会话端到端（握手、逐帧、错误路径）
7. 成像转换、居中补边与光流时序导引
8. 节点级端到端（假 worker，不依赖显卡）
9. ffmpeg 定位、编码器选择、路径安全、WAV 写出与视频封装
10. 光流插帧（中间帧位置、场景切换、奇数尺寸）与插帧节点
11. 视频增强节点（假 worker + 真 ffmpeg）
12. DLSSG 原生插帧：定位/ASCII 回退、帧序与场景切换、节点端到端（假会话）
13. DLSS SR 原生超分：定位/ASCII 回退、版本读取、引导解析、节点端到端（假会话）、倍率/尺寸边界与预设映射
14. DLSSG 外部引导：guidance 解析、光流估计（方向/缩放）、深度源、节点端到端（假会话）、光流后端（NVOFA/DIS 回退门面）
15. VIDEO 流式输入：ffprobe 探测、ffmpeg 管道逐帧解码、trim/crop、BytesIO 临时文件、内存帧源回退、三节点端到端与音频直拷
16. DLSSG 3x/4x 多帧生成与 DLSS SR 视频超分节点（假会话 + 真 ffmpeg）
17. v0.11 优化：Python↔DLL 零拷贝契约、5x/6x 多帧、NVOFA 性能档位/时域提示与场景切换重置
18. v0.12 无损中转：图判定、FFV1 逐像素无损、weakref 回收与两节点串联
19. 节点与端口全中文显示名（display_name 汉化，API id 不变）
20. 随 ComfyUI 语言切换中英文：后端稳定内部键、locales 官方多语言包、前端选项显示层
"""
from __future__ import annotations

import atexit
import io as pyio
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY = r"D:/Leopard-cat-meow-ComfyUI-v5/ComfyUI"
if not os.path.isdir(COMFY):
    COMFY = os.path.join(
        os.path.dirname(os.path.dirname(ROOT)), "Leopard-cat-meow-ComfyUI-v5", "ComfyUI"
    )
sys.path.insert(0, COMFY)
sys.path.insert(0, ROOT)
os.chdir(COMFY)

# 契约测试不依赖显卡：强制关闭 NVOFA，节点光流引导走 OpenCV DIS（同时覆盖自动回退路径）。
# NVOFA 真机路径由 tests/smoke_dlssg.py、tests/smoke_sr.py 与下列假 NVOFA 门面用例覆盖。
_ORIG_NVOF_DISABLE = os.environ.get("QG_DLSS5_NVOF")
os.environ["QG_DLSS5_NVOF"] = "0"

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, cond, detail: str = "") -> None:
    CHECKS.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (" | " + detail if detail else ""), flush=True)


import qg_dlss5.diagnostics as D  # noqa: E402
import qg_dlss5.dlssg as DLSSG  # noqa: E402
import qg_dlss5.guidance as GUIDE  # noqa: E402
import qg_dlss5.imaging as IMG  # noqa: E402
import qg_dlss5.interpolate as INTERP  # noqa: E402
import qg_dlss5.media as MEDIA  # noqa: E402
import qg_dlss5.motion as MOT  # noqa: E402
import qg_dlss5.nodes as N  # noqa: E402
import qg_dlss5.nodes_dlssg as NDLSSG  # noqa: E402
import qg_dlss5.nodes_enhance as ENH  # noqa: E402
import qg_dlss5.nodes_sr as NSR  # noqa: E402
import qg_dlss5.nodes_video as VIDEO  # noqa: E402
import qg_dlss5.sr as SR  # noqa: E402
import qg_dlss5.protocol as PROTO  # noqa: E402
import qg_dlss5.runtime_locator as LOC  # noqa: E402
import qg_dlss5.session as SESSION  # noqa: E402
from qg_dlss5.settings import (  # noqa: E402
    DLSS_MODEL_PRESETS,
    DlssOptions,
    SessionConfig,
    resolve_output_size,
    resolve_upscaling,
)

MAPPINGS = N.NODE_CLASS_MAPPINGS
NAMES = N.NODE_DISPLAY_NAME_MAPPINGS
FAKE_WORKER = os.path.join(ROOT, "tests", "_fake_worker.py")
TEMP_ROOT = Path(tempfile.mkdtemp(prefix="qg_dlss5_test_"))
atexit.register(shutil.rmtree, TEMP_ROOT, ignore_errors=True)


def run(node_id: str, **kwargs):
    return MAPPINGS[node_id].execute(**kwargs).result


def expect_error(fn, exc_types, keyword: str, label: str) -> None:
    try:
        fn()
        check(label, False, "未抛出异常")
    except exc_types as exc:
        check(label, keyword in str(exc), str(exc)[:160])
    except Exception as exc:  # noqa: BLE001
        check(label, False, f"异常类型不符：{type(exc).__name__}: {exc}")


def make_runtime(root: Path, *, all_files: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    names = LOC.REQUIRED_RUNTIME_FILES if all_files else (LOC.WORKER_NAME,)
    for name in names:
        (root / name).write_bytes(b"dummy-" + name.encode())
    return root


def write_reshade_log(root: Path, text: str) -> None:
    (root / "ReShade.log").write_text(text, encoding="utf-8")


VALID_LOG = (
    "[DLSS 5 Neural Rendering] DLSS5 Generic: signed DLSSNR 310.8.0 D3D12 runtime initialized\n"
    "[DLSS 5 Neural Rendering] DLSS5 Generic: feature 18 created via the signed snippet\n"
    "[DLSS 5 Neural Rendering] DLSS5 Generic: inline feature 18 evaluation succeeded (count=1)\n"
)


def with_env(mode: str):
    os.environ["QG_FAKE_WORKER_MODE"] = mode


def clear_env():
    os.environ.pop("QG_FAKE_WORKER_MODE", None)


# ---------------------------------------------------------------- 1. 注册与 Schema
check("注册 7 个节点", len(MAPPINGS) == 7, str(sorted(MAPPINGS)))
check(
    "节点 ID 全部 QG_ 前缀",
    all(key.startswith("QG_") for key in MAPPINGS)
    and set(MAPPINGS)
    == {
        "QG_DLSS5Settings",
        "QG_DLSS5EnhanceImages",
        "QG_DLSS5EnhanceVideo",
        "QG_DLSS5InterpolateFrames",
        "QG_DLSS5DLSSGInterpolate",
        "QG_DLSS5NativeSR",
        "QG_DLSS5VideoSR",
    },
    str(sorted(MAPPINGS)),
)
check("显示名齐全", all(NAMES.get(key) for key in MAPPINGS))
for node_id, cls in MAPPINGS.items():
    schema = cls.define_schema()
    check(
        "Schema %s" % node_id,
        schema.node_id == node_id
        and schema.display_name == NAMES[node_id]
        and schema.category == "QG-DLSS5"
        and len(schema.inputs) > 0
        and len(schema.outputs) > 0,
    )
    check("execute 为类方法 %s" % node_id, callable(cls.execute))

_sch_s = MAPPINGS["QG_DLSS5Settings"].define_schema()
_SIN = {item.id: item for item in _sch_s.inputs}
check(
    "设置节点 13 个输入",
    set(_SIN)
    == {
        "upscaling_mode", "nr_preset", "nr_style", "nr_intensity",
        "local_tone_strength", "local_structure_strength",
        "skin_structure_strength", "automatic_mask", "dlss_model_preset",
        "motion", "scene_change_threshold", "warmup_frames", "runtime_dir",
    },
    str(sorted(_SIN)),
)
check("设置节点默认值",
      _SIN["upscaling_mode"].default == "1x"
      and _SIN["dlss_model_preset"].default == "default"
      and _SIN["automatic_mask"].default is True
      and _SIN["skin_structure_strength"].default == 2.0
      and _SIN["local_structure_strength"].default == 1.5
      and _SIN["nr_intensity"].default == 0.75
      and _SIN["motion"].default == "auto"
      and _SIN["scene_change_threshold"].default == 0.24
      and _SIN["warmup_frames"].default == 0
      and _SIN["runtime_dir"].default == "")
check("设置节点输出类型", [o.id for o in _sch_s.outputs] == ["settings"])
check("高级参数已标记", _SIN["motion"].advanced is True
      and _SIN["runtime_dir"].advanced is True
      and _SIN["upscaling_mode"].advanced is not True)

_sch_e = MAPPINGS["QG_DLSS5EnhanceImages"].define_schema()
_EIN = {item.id: item for item in _sch_e.inputs}
check("增强节点输入", set(_EIN) == {"images", "settings", "verify_neural_rendering", "release_vram"},
      str(sorted(_EIN)))
check("增强节点默认值", _EIN["verify_neural_rendering"].default is True
      and _EIN["release_vram"].default is True)
check("增强节点输出", [o.id for o in _sch_e.outputs] == ["images"])

_sch_v = MAPPINGS["QG_DLSS5EnhanceVideo"].define_schema()
_VIN = {item.id: item for item in _sch_v.inputs}
check(
    "视频增强节点输入",
    set(_VIN)
    == {
        "images", "video", "settings", "fps", "frame_count", "audio", "output_prefix",
        "encoder", "crf", "verify_neural_rendering", "release_vram",
    },
    str(sorted(_VIN)),
)
check(
    "视频增强节点默认值与可选输入",
    _VIN["fps"].default == 30.0
    and _VIN["frame_count"].default == 0
    and _VIN["encoder"].default == MEDIA.ENCODER_AUTO
    and _VIN["crf"].default == 16
    and _VIN["audio"].optional is True
    and _VIN["images"].optional is True
    and _VIN["video"].optional is True and _VIN["video"].io_type == "VIDEO"
    and _VIN["output_prefix"].default == "QG-DLSS5/video"
    and _VIN["encoder"].advanced is True,
    f"video io_type={_VIN['video'].io_type} optional={_VIN['video'].optional}",
)
check(
    "视频增强节点输出",
    [o.id for o in _sch_v.outputs] == ["video", "status"],
    str([o.id for o in _sch_v.outputs]),
)

_sch_i = MAPPINGS["QG_DLSS5InterpolateFrames"].define_schema()
_IIN = {item.id: item for item in _sch_i.inputs}
check(
    "光流插帧节点输入",
    set(_IIN)
    == {
        "images", "video", "fps", "scene_change_threshold", "flow_width", "frame_count",
        "audio", "output_prefix", "encoder", "crf",
    },
    str(sorted(_IIN)),
)
check(
    "光流插帧节点默认值",
    _IIN["fps"].default == 30.0
    and _IIN["scene_change_threshold"].default == 0.32
    and _IIN["flow_width"].default == 960
    and _IIN["frame_count"].default == 0 and _IIN["frame_count"].advanced is True
    and _IIN["audio"].optional is True
    and _IIN["images"].optional is True
    and _IIN["video"].optional is True and _IIN["video"].io_type == "VIDEO"
    and _IIN["output_prefix"].default == "QG-DLSS5/interpolated",
    f"video io_type={_IIN['video'].io_type} optional={_IIN['video'].optional}",
)
check(
    "光流插帧节点输出",
    [o.id for o in _sch_i.outputs] == ["video", "status"],
    str([o.id for o in _sch_i.outputs]),
)

_sch_g = MAPPINGS["QG_DLSS5DLSSGInterpolate"].define_schema()
_GIN = {item.id: item for item in _sch_g.inputs}
check(
    "DLSSG 插帧节点输入",
    set(_GIN)
    == {
        "images", "video", "video_info", "multi_frame", "output_fps", "fps", "guidance", "depth_images",
        "audio", "output_prefix", "scene_change_threshold", "frame_count",
        "flow_width", "flow_backend", "flow_perf", "temporal_hints",
        "depth_invert", "encoder", "crf", "dlssg_runtime_dir",
    },
    str(sorted(_GIN)),
)
check(
    "DLSSG 引导输入定义",
    _GIN["guidance"].default == GUIDE.GUIDANCE_OFF
    and list(_GIN["guidance"].options) == list(GUIDE.GUIDANCE_CHOICES)
    and _GIN["depth_images"].optional is True
    and _GIN["depth_images"].io_type == "IMAGE"
    and _GIN["flow_width"].default == 960
    and _GIN["flow_width"].min == 128
    and _GIN["flow_width"].max == 2048
    and _GIN["flow_backend"].default == GUIDE.FLOW_BACKEND_DEFAULT
    and list(_GIN["flow_backend"].options) == list(GUIDE.FLOW_BACKEND_CHOICES)
    and _GIN["flow_backend"].advanced is True
    and _GIN["flow_perf"].default == GUIDE.NVOF_PERF_DEFAULT
    and list(_GIN["flow_perf"].options) == list(GUIDE.NVOF_PERF_CHOICES)
    and _GIN["flow_perf"].advanced is True
    and _GIN["temporal_hints"].default is False
    and _GIN["temporal_hints"].advanced is True
    and _GIN["depth_invert"].default is False
    and _GIN["flow_width"].advanced is True
    and _GIN["depth_invert"].advanced is True,
    f"guidance={_GIN['guidance'].default} depth_images={_GIN['depth_images'].io_type}",
)
check(
    "DLSSG 插帧节点 video_info/output_fps 定义",
    _GIN["images"].optional is True
    and _GIN["video"].optional is True and _GIN["video"].io_type == "VIDEO"
    and _GIN["video_info"].optional is True
    and _GIN["video_info"].io_type == "VHS_VIDEOINFO"
    and _GIN["output_fps"].default == 0.0
    and _GIN["output_fps"].min == 0.0
    and _GIN["output_fps"].max == 240.0
    and     _GIN["output_fps"].optional is False
    and _GIN["multi_frame"].default == "2x"
    and list(_GIN["multi_frame"].options) == list(NDLSSG.MULTI_FRAME_CHOICES)
    and _GIN["fps"].default == 30.0
    and _GIN["audio"].optional is True,
    f"video_info io_type={_GIN['video_info'].io_type} output_fps={_GIN['output_fps'].default}",
)
check(
    "DLSSG 插帧节点输出",
    [o.id for o in _sch_g.outputs] == ["video", "status"],
    str([o.id for o in _sch_g.outputs]),
)

_sch_r = MAPPINGS["QG_DLSS5NativeSR"].define_schema()
_RIN = {item.id: item for item in _sch_r.inputs}
check(
    "DLSS SR 节点输入",
    set(_RIN) == {
        "images", "scale", "guidance", "depth_images", "temporal",
        "flow_width", "flow_backend", "flow_perf", "temporal_hints",
        "depth_invert", "sr_runtime_dir",
    },
    str(sorted(_RIN)),
)
check(
    "DLSS SR 节点默认值",
    _RIN["scale"].default == "2x"
    and list(_RIN["scale"].options) == ["2x", "4x"]
    and _RIN["guidance"].default == NSR.SR_GUIDANCE_OFF
    and list(_RIN["guidance"].options) == list(NSR.SR_GUIDANCE_CHOICES)
    and list(NSR.SR_GUIDANCE_CHOICES) == [
        NSR.SR_GUIDANCE_OFF, GUIDE.GUIDANCE_FLOW, GUIDE.GUIDANCE_DEPTH, GUIDE.GUIDANCE_BOTH,
    ]
    and _RIN["depth_images"].optional is True
    and _RIN["depth_images"].io_type == "IMAGE"
    and _RIN["temporal"].default is False
    and _RIN["temporal"].advanced is True
    and _RIN["flow_width"].default == 960
    and _RIN["flow_width"].min == 128
    and _RIN["flow_width"].max == 2048
    and _RIN["flow_width"].advanced is True
    and _RIN["flow_backend"].default == GUIDE.FLOW_BACKEND_DEFAULT
    and list(_RIN["flow_backend"].options) == list(GUIDE.FLOW_BACKEND_CHOICES)
    and _RIN["flow_backend"].advanced is True
    and _RIN["depth_invert"].default is False
    and _RIN["depth_invert"].advanced is True
    and _RIN["sr_runtime_dir"].default == "",
    f"guidance={_RIN['guidance'].default} depth_images={_RIN['depth_images'].io_type}",
)
check(
    "DLSS SR 节点输出",
    [o.id for o in _sch_r.outputs] == ["images", "status"],
    str([o.id for o in _sch_r.outputs]),
)


# ---------------------------------------------------------------- 2. 参数与尺寸
def settings_payload(**overrides):
    payload = {
        "upscaling_mode": "1x",
        "nr_preset": "default",
        "nr_style": "default",
        "nr_intensity": 0.75,
        "local_tone_strength": 1.0,
        "local_structure_strength": 1.5,
        "skin_structure_strength": 2.0,
        "automatic_mask": True,
        "dlss_model_preset": "default",
        "motion": "auto",
        "scene_change_threshold": 0.24,
        "warmup_frames": 0,
        "runtime_dir": "",
    }
    payload.update(overrides)
    return payload


(config,) = run("QG_DLSS5Settings", **settings_payload())
check("设置节点返回 SessionConfig", isinstance(config, SessionConfig))
check("默认 DlssOptions",
      config.options.upscaling_factor == 1.0
      and config.options.dlss_model_preset == "default"
      and config.options.nr_intensity == 0.75
      and config.options.automatic_mask is True
      and config.options.skin_structure_strength == 2.0)
_check_defaults = __import__("qg_dlss5.settings", fromlist=["DlssOptions"]).DlssOptions()
check("DlssOptions 缺省值与节点默认一致",
      _check_defaults.nr_intensity == 0.75
      and _check_defaults.dlss_model_preset == "default"
      and _check_defaults.local_structure_strength == 1.5
      and _check_defaults.skin_structure_strength == 2.0)

(config2,) = run("QG_DLSS5Settings", **settings_payload(
    upscaling_mode="2x", nr_style="cinematic",
    dlss_model_preset="l", runtime_dir=" D:/x "))
check("设置节点透传覆盖值",
      config2.options.upscaling_factor == 2.0 and config2.options.nr_style == "cinematic"
      and config2.options.dlss_model_preset == "l"
      and config2.runtime_override == "D:/x")

check("倍率标签 5 个", len(__import__("qg_dlss5.settings", fromlist=["x"]).UPSCALING_LABELS) == 5)
factor, mode = resolve_upscaling("1.724x")
check("倍率标签解析", abs(factor - 1.724) < 1e-9 and mode["perf_quality"] == 1 and mode["name"] == "Balanced")
check("倍率数值解析", resolve_upscaling(2.0)[0] == 2.0)
expect_error(lambda: resolve_upscaling("4x"), ValueError, "未知的放大倍率", "非法倍率标签报错")
expect_error(lambda: resolve_upscaling(2.5), ValueError, "不支持", "非法倍率数值报错")

for label, kwargs in (
    ("非法神经渲染预设", dict(nr_preset="X")),
    ("非法风格", dict(nr_style="X")),
    ("非法模型预设", dict(dlss_model_preset="Z")),
    ("强度超范围", dict(nr_intensity=2.5)),
    ("皮肤强度超范围", dict(skin_structure_strength=-2.0)),
    ("非法运动模式", dict(motion_mode="bogus")),
    ("场景阈值过小", dict(scene_change_threshold=0.0)),
    ("场景阈值过大", dict(scene_change_threshold=1.5)),
    ("预热帧过多", dict(warmup_frames=17)),
    ("遮罩非布尔", dict(automatic_mask=1)),
    ("倍率非法", dict(upscaling_factor=5.0)),
):
    expect_error(lambda k=kwargs: DlssOptions.create(**k), ValueError, "", label + "报错")

_native = config.options.native()
check("native 翻译字段",
      _native["dlss_model_preset"] == 0 and _native["preset"] == 0
      and _native["style"] == 0 and _native["auto_mask"] == 1
      and _native["profile"] == 0 and _native["ui_correction"] == 0
      and _native["intensity"] == 0.75 and _native["skin_structure"] == 2.0)
check("预设编号表", DLSS_MODEL_PRESETS == {"default": 0, "j": 10, "k": 11, "l": 12, "m": 13})

opt = DlssOptions.create(motion_mode="auto")
check("运动模式 auto：单图关闭、多帧启用",
      opt.wants_motion(1) is False and opt.wants_motion(2) is True)
check("运动模式 光流 强制启用", DlssOptions.create(motion_mode="flow").wants_motion(1) is True)
check("运动模式 关闭", DlssOptions.create(motion_mode="off").wants_motion(4) is False)

check("输出尺寸 1.5x", resolve_output_size(1024, 768, 1.5) == (1536, 1152))
check("输出尺寸偶数取整", resolve_output_size(101, 101, 1.5) == (152, 152))
check("输出尺寸 1x 原样", resolve_output_size(1920, 1080, 1.0) == (1920, 1080))
check("输出尺寸恰好 8K 边界允许", resolve_output_size(2560, 1440, 3.0) == (7680, 4320))
check("输出尺寸 4K 2x 允许", resolve_output_size(3840, 2160, 2.0) == (7680, 4320))
expect_error(lambda: resolve_output_size(3840, 2160, 3.0), ValueError,
             "超过支持上限", "输出超 8K 报错")
try:
    resolve_output_size(3840, 2160, 3.0)
except ValueError as exc:
    check("超限提示可用倍率", "2x" in str(exc), str(exc))
expect_error(lambda: resolve_output_size(0, 10, 1.0), ValueError, "输入尺寸非法", "零尺寸报错")


# ---------------------------------------------------------------- 3. 运行时发现
rt_ok = make_runtime(TEMP_ROOT / "rt_ok")
layout = LOC.find_runtime(str(rt_ok))
check("显式 runtime 目录发现", layout.root == rt_ok.resolve() and layout.worker.is_file())
app_root = TEMP_ROOT / "app"
make_runtime(app_root / "bin" / "runtime")
layout_app = LOC.find_runtime(str(app_root))
check("允许填应用根目录", layout_app.root == (app_root / "bin" / "runtime").resolve())

rt_bad = make_runtime(TEMP_ROOT / "rt_bad", all_files=False)
layout_bad = LOC.RuntimeLayout(root=rt_bad)
expect_error(layout_bad.validate, LOC.RuntimeMissing, "dxgi.dll", "运行时缺文件报错")
expect_error(lambda: LOC.find_runtime(str(TEMP_ROOT / "nope")), LOC.RuntimeMissing,
             "已搜索", "显式路径不存在报错")

old_env = {k: os.environ.get(k) for k in LOC.RUNTIME_ENVS}
for k in LOC.RUNTIME_ENVS:
    os.environ.pop(k, None)
old_config = LOC.CONFIG_FILE
LOC.CONFIG_FILE = TEMP_ROOT / "no_config.json"
try:
    os.environ["QG_DLSS5_RUNTIME_DIR"] = str(rt_ok)
    check("环境变量 QG_DLSS5_RUNTIME_DIR 生效", LOC.find_runtime().root == rt_ok.resolve())
    os.environ.pop("QG_DLSS5_RUNTIME_DIR")
    os.environ["DLSS5_RUNTIME_DIR"] = str(rt_ok)
    check("兼容环境变量 DLSS5_RUNTIME_DIR 生效", LOC.find_runtime().root == rt_ok.resolve())
    os.environ.pop("DLSS5_RUNTIME_DIR")

    cfg_path = TEMP_ROOT / "config.json"
    LOC.CONFIG_FILE = cfg_path
    written = LOC.write_config(rt_ok)
    check("write_config 写入 runtime_dir", written.is_file() and
          LOC.read_config().get("runtime_dir") == str(rt_ok.resolve()))
    check("config.json 被发现", LOC.find_runtime().root == rt_ok.resolve())
    LOC.CONFIG_FILE = TEMP_ROOT / "no_config.json"

    # ---- ComfyUI models 目录（内置与外挂）发现 ----
    real_model_roots = LOC._model_roots
    try:
        models_builtin = TEMP_ROOT / "models_builtin"
        models_extra = TEMP_ROOT / "models_extra"
        (models_builtin / "checkpoints").mkdir(parents=True, exist_ok=True)
        extra_rt = make_runtime(models_extra / "DLSS5" / "runtime")
        LOC._model_roots = lambda: [models_builtin, models_extra]
        found = LOC.find_runtime()
        check("外挂 models 目录下的 DLSS5/runtime 被发现",
              found.root == extra_rt.resolve(), str(found.root))
        check("runtime_dir 直接填 models 目录可落到 DLSS5/runtime",
              LOC.find_runtime(str(models_extra)).root == extra_rt.resolve())
        builtin_rt = make_runtime(models_builtin / "DLSS5" / "runtime")
        found = LOC.find_runtime()
        check("内置 models 优先于外挂 models",
              found.root == builtin_rt.resolve(), str(found.root))
        models_flat = TEMP_ROOT / "models_flat"
        flat_rt = make_runtime(models_flat / "DLSS5")
        LOC._model_roots = lambda: [models_flat]
        check("5 个文件平铺在 models/DLSS5 也能发现",
              LOC.find_runtime().root == flat_rt.resolve())
        models_app = TEMP_ROOT / "models_app"
        app_rt = make_runtime(models_app / "DLSS.5.Visual.Enhancer" / "bin" / "runtime")
        LOC._model_roots = lambda: [models_app]
        check("models 下整套应用目录（DLSS.5.Visual.Enhancer/bin/runtime）也能发现",
              LOC.find_runtime().root == app_rt.resolve())
        LOC._model_roots = lambda: [TEMP_ROOT / "models_no_runtime"]
        local_app_rt = Path("D:/DLSS.5.Visual.Enhancer/bin/runtime")
        try:
            fallback = LOC.find_runtime()
            ok = fallback.root != (TEMP_ROOT / "models_no_runtime").resolve()
            if local_app_rt.is_dir():
                ok = ok and fallback.root == local_app_rt.resolve()
            check("models 无运行时继续回退到后续候选", ok, str(fallback.root))
        except LOC.RuntimeMissing as exc:
            check("models 无运行时继续回退到后续候选",
                  "已搜索" in str(exc) and "models_no_runtime" in str(exc), str(exc)[:160])
    finally:
        LOC._model_roots = real_model_roots

    roots_now = LOC._model_roots()
    builtin_models = (Path(COMFY) / "models").resolve()
    check("models 根包含内置 ComfyUI/models",
          any(r.resolve() == builtin_models for r in roots_now),
          " / ".join(str(r) for r in roots_now))
    if (Path(COMFY) / "extra_model_paths.yaml").is_file():
        check("models 根包含外部挂载 models 目录",
              len(roots_now) >= 3, " / ".join(str(r) for r in roots_now))

    local_models_rt = builtin_models / "DLSS5" / "runtime"
    local_app = Path("D:/DLSS.5.Visual.Enhancer")
    if local_models_rt.is_dir() or local_app.is_dir():
        try:
            found = LOC.find_runtime()
            expected = local_models_rt if local_models_rt.is_dir() else local_app / "bin" / "runtime"
            check("自动发现优先命中 models/DLSS5/runtime（其次已安装应用）",
                  found.root == expected.resolve(), str(found.root))
        except LOC.RuntimeMissing as exc:
            check("自动发现优先命中 models/DLSS5/runtime（其次已安装应用）", False, str(exc)[:160])
    else:
        print("SKIP 本机既无 models/DLSS5/runtime 也无 DLSS.5.Visual.Enhancer，跳过自动发现实测", flush=True)
finally:
    LOC.CONFIG_FILE = old_config
    for k, v in old_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


# ---------------------------------------------------------------- 4. GPU 与诊断
g = D.parse_gpu_line("NVIDIA GeForce RTX 5060 Ti, 621.47, 16311, 12.0")
check("解析 RTX 5060 Ti", g is not None and g["generation"] == 50
      and g["memory_mb"] == 16311 and g["beta"] is False, str(g))
g30 = D.parse_gpu_line("NVIDIA GeForce RTX 3090, 560.00, 24576, 8.6")
check("解析 RTX 3090 为 30 实验路径", g30 is not None and g30["generation"] == 30
      and g30["beta"] is True, str(g30))
gp = D.parse_gpu_line("NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 580.00, 98304, 12.0")
check("RTX PRO 靠计算能力识别为 50", gp is not None and gp["generation"] == 50, str(gp))
g80 = D.parse_gpu_line("Quadro RTX 8000, 570.00, 49152, 7.5")
check("旧 RTX 8000 识别为 80", g80 is not None and g80["generation"] == 80, str(g80))
check("非 RTX 行忽略", D.parse_gpu_line("NVIDIA A100-SXM4-80GB, 550.00, 81920, 8.0") is None)

try:
    real_gpu = D.detect_gpu()
    check("本机 GPU 检测受支持", real_gpu["generation"] in (30, 40, 50),
          f"{real_gpu['name']} / 驱动 {real_gpu['driver']} / 代际 {real_gpu['generation']}")
except RuntimeError as exc:
    print("SKIP 本机 nvidia-smi 不可用：" + str(exc)[:120], flush=True)

bundle = D.inspect_bundle(layout)
check("运行指纹返回 64 位十六进制",
      len(bundle["addon_sha256"]) == 64 and len(bundle["neural_sha256"]) == 64
      and bundle["known_ampere_pair"] is False)

check("feature 18 校验通过", D.verify_feature_18(VALID_LOG)["verified"] is True)
check("native_fallback 识别",
      D.verify_feature_18(VALID_LOG + "NR upscaling fell back to native\n")["native_fallback"] is True)
expect_error(lambda: D.verify_feature_18("feature 18 created via the signed snippet\n"),
             RuntimeError, "缺少以下证据", "缺少 feature 18 证据报错")
try:
    D.verify_feature_18("")
except RuntimeError as exc:
    check("缺失证据列举 marker 名", "inline feature 18 evaluation succeeded" in str(exc), str(exc)[:120])

ring = D.LogRing()
for i in range(520):
    ring.add(f"line {i}" + (" error" if i == 0 else ""))
snap = ring.snapshot()
check("日志环形缓冲钉住开头诊断行", any("line 0 error" in line for line in snap[:3])
      and any("已省略" in line for line in snap))


# ---------------------------------------------------------------- 5. 协议
check("结构尺寸", PROTO.VIDEO_HEADER.size == 72 and PROTO.SETUP_RESPONSE.size == 48
      and PROTO.FRAME_HEADER.size == 24 and PROTO.RESULT_HEADER.size == 28)
header = PROTO.pack_video_header(
    input_width=1024, input_height=768, output_width=2048, output_height=1536,
    warmup_frames=2, frame_count=5, perf_quality=0, native=config.options.native(),
)
fields = struct.unpack("<14I4f", header)
check("会话头字段顺序",
      fields[0] == PROTO.VIDEO_MAGIC and fields[1:5] == (1024, 768, 2048, 1536)
      and fields[5] == 2 and fields[6] == 5 and fields[7] == 0 and fields[8] == 0
      and fields[14] == 0.75 and fields[17] == 2.0, str(fields))
fh = PROTO.pack_frame_header(3, True, 99)
check("帧头打包", struct.unpack("<4Iq", fh) == (PROTO.FRAME_MAGIC, 3, 1, 0, 99))
setup_bytes = struct.pack("<12I", PROTO.SETUP_MAGIC, 1, 0, 512, 512, 1024, 1024, 64, 64, 8192, 8192, 13)
setup_obj = PROTO.SetupResponse.unpack(setup_bytes)
check("握手应答拆包", setup_obj.ok == 1 and setup_obj.render_width == 512
      and setup_obj.output_width == 1024 and setup_obj.applied_model_preset == 13)
expect_error(lambda: PROTO.SetupResponse.unpack(struct.pack("<12I", 0, *([0] * 11))),
             RuntimeError, "version-4", "握手魔数错误报错")
result_bytes = struct.pack("<5Iq", PROTO.RESULT_MAGIC, 2, 1, 4096, 1, 7)
result_obj = PROTO.ResultHeader.unpack(result_bytes)
check("结果头拆包", result_obj.index == 2 and result_obj.byte_count == 4096 and result_obj.pts == 7)
expect_error(lambda: PROTO.ResultHeader.unpack(struct.pack("<5Iq", 0, 0, 0, 0, 0, 0)),
             RuntimeError, "魔数", "结果头魔数错误报错")
check("read_exact 读取", PROTO.read_exact(pyio.BytesIO(b"abcdef"), 4) == b"abcd")
expect_error(lambda: PROTO.read_exact(pyio.BytesIO(b"ab"), 4), EOFError, "2 字节", "短读抛 EOFError")
target = np.zeros((2, 2), dtype=np.uint8)
PROTO.read_into(pyio.BytesIO(bytes(range(4))), target)
check("read_into 填充数组", target.tolist() == [[0, 1], [2, 3]])


# ---------------------------------------------------------------- 6. 假 worker 会话
_ORIG_ENSURE = SESSION.ensure_supported
SESSION.ensure_supported = lambda layout: (
    {
        "name": "Fake RTX 4090",
        "driver": "000.00",
        "memory_mb": 24576,
        "compute_capability": "8.9",
        "generation": 40,
        "beta": False,
    },
    {"addon_sha256": "A" * 64, "neural_sha256": "B" * 64, "known_ampere_pair": True},
)


def make_session(layout, options, width=160, height=120, frames=1):
    return SESSION.DlssSession(
        layout,
        options,
        input_width=width,
        input_height=height,
        frame_count=frames,
        _worker_command=[sys.executable, FAKE_WORKER, "--video"],
    )


def zero_motion(height, width):
    return np.zeros((height, width, 2), dtype=np.float16)


rt = make_runtime(TEMP_ROOT / "session_rt")
write_reshade_log(rt, VALID_LOG)
layout = LOC.find_runtime(str(rt))
opt2 = DlssOptions.create(upscaling_mode="2x（Performance）")

with_env("ok")
try:
    sess = make_session(layout, opt2)
finally:
    clear_env()
check("会话握手尺寸",
      sess.render_width == 160 and sess.render_height == 120
      and sess.output_width == 320 and sess.output_height == 240,
      f"{sess.render_width}x{sess.render_height} -> {sess.output_width}x{sess.output_height}")
rgba = np.full((120, 160, 4), 200, dtype=np.uint8)
rgba[0, 0] = (1, 2, 3, 255)
out, pts = sess.submit(index=0, rgba=rgba, motion=zero_motion(120, 160), reset=True, pts=5)
check("提交返回放大帧",
      out.shape == (240, 320, 4) and out[0, 0, 0] == 1 and out[0, 0, 3] == 255 and pts == 5,
      f"{out.shape} / pts={pts}")
check("帧计数", sess.frames_submitted == 1)
sess.close()
check("关闭后会话标记已关闭", sess._closed is True)
report = sess.feature_report()
check("feature 报告验证通过", report["verified"] is True and report["native_fallback"] is False)

with_env("ok")
try:
    sess_open = make_session(layout, DlssOptions.create())
    expect_error(sess_open.feature_report, RuntimeError, "关闭之后", "关闭前读取 feature 报告报错")
    sess_open.abort()
finally:
    clear_env()


def session_error(mode, options=None, submit=False):
    write_reshade_log(rt, VALID_LOG)
    os.environ["QG_FAKE_WORKER_MODE"] = mode
    try:
        sess = make_session(layout, options or DlssOptions.create())
        if submit:
            try:
                sess.submit(index=0, rgba=np.zeros((120, 160, 4), np.uint8),
                            motion=zero_motion(120, 160), reset=True, pts=0)
            finally:
                sess.abort()
    finally:
        clear_env()


expect_error(lambda: session_error("bad_setup_magic"), RuntimeError, "version-4", "握手魔数错误报错")
expect_error(lambda: session_error("setup_fail"), RuntimeError, "NGX 0xBAD00001", "握手 ok=0 报错")
expect_error(lambda: session_error("bad_output"), RuntimeError, "不一致", "输出尺寸不一致报错")
expect_error(lambda: session_error("wrong_preset"), RuntimeError, "模型预设", "预设不符报错")
expect_error(lambda: session_error("ngx_fail", submit=True), RuntimeError, "feature-18 评估失败", "逐帧 NGX 失败报错")
expect_error(lambda: session_error("bad_bytecount", submit=True), RuntimeError, "无效响应", "帧字节数错误报错")
expect_error(lambda: session_error("crash_mid", submit=True), RuntimeError, "第 0 帧", "worker 中途退出报错")

write_reshade_log(rt, "feature 18 created via the signed snippet\n")
with_env("ok")
try:
    sess_bad_log = make_session(layout, DlssOptions.create())
    sess_bad_log.submit(index=0, rgba=np.zeros((120, 160, 4), np.uint8),
                        motion=zero_motion(120, 160), reset=True, pts=0)
finally:
    clear_env()
sess_bad_log.close()
expect_error(sess_bad_log.feature_report, RuntimeError, "缺少以下证据", "缺失证据时 feature 报告报错")


# ---------------------------------------------------------------- 7. 成像与光流
t3 = torch.zeros(3, 4, 3)
t3[0, 0] = torch.tensor([1.0, 0.5, 0.0])
r3 = IMG.tensor_to_rgba(t3)
check("3 通道转 RGBA8",
      r3.shape == (3, 4, 4) and r3.dtype == np.uint8
      and r3[0, 0, 0] == 255 and r3[0, 0, 1] == 128 and r3[0, 0, 3] == 255,
      str(r3[0, 0].tolist()))
r1 = IMG.tensor_to_rgba(torch.ones(2, 2, 1))
check("1 通道转 RGBA8", r1.shape == (2, 2, 4) and r1[0, 0, 0] == 255 and r1[0, 0, 3] == 255)
t4 = torch.zeros(2, 2, 4)
t4[..., 3] = 0.5
r4 = IMG.tensor_to_rgba(t4)
check("4 通道保留 alpha", r4.shape == (2, 2, 4) and r4[0, 0, 3] == 128)
back4 = IMG.rgba_to_tensor(r4, keep_alpha=True)
back3 = IMG.rgba_to_tensor(r4, keep_alpha=False)
check("RGBA8 转张量", back4.shape == (2, 2, 4) and back3.shape == (2, 2, 3)
      and abs(float(back4[0, 0, 3]) - 128 / 255) < 1e-6)
expect_error(lambda: IMG.tensor_to_rgba(torch.zeros(2, 2, 2)), ValueError, "通道数", "非法图像通道报错")

fit = IMG.fit_frame(np.full((200, 400, 4), 100, np.uint8), 400, 400)
check("居中补边尺寸与位置",
      fit.shape == (400, 400, 4) and fit[0, 0, 0] == 0 and fit[100, 0, 0] == 100
      and fit[399, 0, 0] == 0, f"top={fit[0,0,0]} middle={fit[100,0,0]} bottom={fit[399,0,0]}")
same = IMG.fit_frame(np.full((50, 60, 4), 7, np.uint8), 60, 50)
check("尺寸一致不重采样", same.shape == (50, 60, 4) and int(same.min()) == 7 and int(same.max()) == 7)
alpha_up = IMG.resize_alpha(np.ones((50, 60), np.float32), 120, 100)
check("alpha 同步放大", alpha_up.shape == (100, 120) and float(alpha_up.max()) == 1.0)

g0 = MOT.TemporalGuide(64, 64, enabled=False)
frame0 = np.zeros((64, 64, 4), np.uint8)
g_a = g0.process(frame0)
g_b = g0.process(frame0)
check("关闭运动的导引",
      g_a.reset is True and g_b.reset is False
      and g_a.motion.shape == (64, 64, 2) and g_a.motion.dtype == np.float16)

g1 = MOT.TemporalGuide(128, 96, flow_width=64, enabled=True)
frame = np.zeros((96, 128, 4), np.uint8)
frame[..., :3] = 120
first = g1.process(frame)
second = g1.process(frame)
check("光流首帧重置历史",
      first.reset is True and first.scene_score == 1.0 and first.motion.shape == (96, 128, 2))
check("相同帧不重置且光流近似为零",
      second.reset is False and second.motion.shape == (96, 128, 2)
      and float(np.abs(second.motion).max()) < 0.5,
      f"score={second.scene_score:.4f}")
bright = np.full((96, 128, 4), 255, np.uint8)
third = g1.process(bright)
check("亮度突变触发场景重置", third.reset is True and third.scene_score > 0.24,
      f"score={third.scene_score:.4f}")


# ---------------------------------------------------------------- 8. 节点级端到端
_ORIG_SESSION_CLS = ENH.DlssSession


class _TestSession(SESSION.DlssSession):
    """把假 worker 命令注入节点实际使用的会话类。"""

    def __init__(self, layout, options, *, input_width, input_height, frame_count):
        super().__init__(
            layout,
            options,
            input_width=input_width,
            input_height=input_height,
            frame_count=frame_count,
            _worker_command=[sys.executable, FAKE_WORKER, "--video"],
        )


ENH.DlssSession = _TestSession
write_reshade_log(rt, VALID_LOG)
os.environ["QG_FAKE_WORKER_MODE"] = "ok"
try:
    torch.manual_seed(7)
    img = torch.rand(2, 64, 96, 3, dtype=torch.float32)
    cfg = SessionConfig(
        options=DlssOptions.create(upscaling_mode="2x（Performance）"),
        runtime_dir=str(rt),
    )
    (out,) = run(
        "QG_DLSS5EnhanceImages", images=img, settings=cfg,
        verify_neural_rendering=True, release_vram=False,
    )
    quant = torch.from_numpy(np.rint(img.clamp(0, 1).numpy() * 255).astype(np.float32) / 255.0)
    expected = quant.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    diff = float((out - expected).abs().max())
    check("节点 2x 输出形状", tuple(out.shape) == (2, 128, 192, 3), str(tuple(out.shape)))
    check("节点 2x 像素与源一致", diff <= 1.0 / 255 + 1e-6, f"max diff={diff:.6f}")

    img4 = torch.rand(1, 64, 96, 4)
    img4[..., 3] = 1.0
    (out4,) = run(
        "QG_DLSS5EnhanceImages", images=img4, settings=cfg,
        verify_neural_rendering=True, release_vram=False,
    )
    check("节点 4 通道保留 alpha",
          tuple(out4.shape) == (1, 128, 192, 4)
          and float((out4[..., 3] - 1.0).abs().max()) < 1e-3,
          str(tuple(out4.shape)))

    cfg1 = SessionConfig(
        options=DlssOptions.create(upscaling_mode="1x（DLAA / 原生）"),
        runtime_dir=str(rt),
    )
    (out1,) = run(
        "QG_DLSS5EnhanceImages", images=torch.rand(1, 64, 80, 1), settings=cfg1,
        verify_neural_rendering=False, release_vram=False,
    )
    check("节点 1 通道转 3 通道", tuple(out1.shape) == (1, 64, 80, 3), str(tuple(out1.shape)))

    img_single = torch.rand(1, 64, 96, 3)
    (outs,) = run(
        "QG_DLSS5EnhanceImages", images=img_single, settings=cfg1,
        verify_neural_rendering=False, release_vram=False,
    )
    quant2 = torch.from_numpy(
        np.rint(img_single.numpy() * 255).astype(np.float32) / 255.0
    )
    diff_s = float((outs - quant2).abs().max())
    check("节点 1x 单图逐像素一致",
          tuple(outs.shape) == (1, 64, 96, 3) and diff_s <= 1.0 / 255 + 1e-6,
          f"max diff={diff_s:.6f}")

    write_reshade_log(rt, "feature 18 created via the signed snippet\n")
    expect_error(
        lambda: run(
            "QG_DLSS5EnhanceImages", images=img_single, settings=cfg1,
            verify_neural_rendering=True, release_vram=False,
        ),
        RuntimeError, "缺少以下证据", "节点开启校验且日志无证据时报错",
    )
    (out_noverify,) = run(
        "QG_DLSS5EnhanceImages", images=img_single, settings=cfg1,
        verify_neural_rendering=False, release_vram=False,
    )
    check("节点关闭校验仍可出图", tuple(out_noverify.shape) == (1, 64, 96, 3))

    expect_error(
        lambda: run(
            "QG_DLSS5EnhanceImages", images=torch.zeros(64, 96, 3), settings=cfg1,
            verify_neural_rendering=False, release_vram=False,
        ),
        ValueError, "四维", "非四维输入报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5EnhanceImages", images=torch.zeros(0, 64, 96, 3), settings=cfg1,
            verify_neural_rendering=False, release_vram=False,
        ),
        ValueError, "批次为空", "空批次报错",
    )
    cfg_missing = SessionConfig(
        options=DlssOptions.create(), runtime_dir=str(TEMP_ROOT / "absent")
    )
    expect_error(
        lambda: run(
            "QG_DLSS5EnhanceImages", images=img_single, settings=cfg_missing,
            verify_neural_rendering=False, release_vram=False,
        ),
        LOC.RuntimeMissing, "已搜索", "节点内缺少运行时给出中文提示",
    )
finally:
    ENH.DlssSession = _ORIG_SESSION_CLS
    SESSION.ensure_supported = _ORIG_ENSURE
    clear_env()


# ---------------------------------------------------------------- 9. 媒体与 ffmpeg
def ffprobe_bin() -> str | None:
    try:
        ffmpeg = MEDIA.find_ffmpeg()
    except Exception:
        return None
    sibling = Path(ffmpeg).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
    if sibling.is_file():
        return str(sibling)
    return shutil.which("ffprobe")


def probe_stream(path, stream: str, entries: str, *, count: bool = False):
    tool = ffprobe_bin()
    if tool is None:
        return None
    command = [tool, "-v", "error"]
    if count:
        command.append("-count_frames")
    command += [
        "-select_streams", stream,
        "-show_entries", f"stream={entries}",
        "-of", "default=nw=1",
        str(path),
    ]
    proc = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        return None
    info: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            info[key.strip()] = value.strip()
    return info


ffmpeg_path = MEDIA.find_ffmpeg()
check("ffmpeg 可定位", Path(ffmpeg_path).is_file(), ffmpeg_path)
check("ffmpeg 带 libx264", MEDIA.has_encoder(ffmpeg_path, "libx264"))
expect_error(
    lambda: MEDIA.choose_encoder("bad"),
    MEDIA.MediaError, "未知的编码器", "非法编码器选项报错",
)
expect_error(
    lambda: MEDIA.choose_encoder(MEDIA.ENCODER_X264, crf=52),
    MEDIA.MediaError, "0 到 51", "crf 越界报错",
)
_x264_name, _x264_args = MEDIA.choose_encoder(MEDIA.ENCODER_X264, crf=18)
check("libx264 参数", _x264_name == MEDIA.ENCODER_X264
      and _x264_args[:4] == ["-c:v", "libx264", "-preset", "medium"]
      and "18" in _x264_args, str(_x264_args))
_nv_ok = MEDIA.nvenc_works(ffmpeg_path, 640, 480)
_auto_name, _auto_args = MEDIA.choose_encoder(MEDIA.ENCODER_AUTO, crf=16, width=640, height=480)
check("自动编码器与 NVENC 实测一致",
      (_auto_name == MEDIA.ENCODER_NVENC) == _nv_ok
      and _auto_name in (MEDIA.ENCODER_NVENC, MEDIA.ENCODER_X264),
      f"nvenc_ok={_nv_ok} auto={_auto_name}")
if not MEDIA.nvenc_works(ffmpeg_path, 64, 64):
    expect_error(
        lambda: MEDIA.choose_encoder(MEDIA.ENCODER_NVENC, width=64, height=64),
        MEDIA.MediaError, "硬件编码", "过小尺寸显式硬件编码报错",
    )
else:
    check("过小尺寸显式 NVENC 报错（本机 NVENC 支持小尺寸，跳过）", True)

_out_root = TEMP_ROOT / "node_out"
expect_error(
    lambda: MEDIA.allocate_output_path("../evil", output_dir=_out_root),
    MEDIA.MediaError, "..", "输出前缀禁止越出输出目录",
)
expect_error(
    lambda: MEDIA.allocate_output_path("C:/evil/x", output_dir=_out_root),
    MEDIA.MediaError, "相对路径", "输出前缀禁止盘符绝对路径",
)
expect_error(
    lambda: MEDIA.allocate_output_path("/abs/x", output_dir=_out_root),
    MEDIA.MediaError, "相对路径", "输出前缀禁止根路径",
)
_p1 = MEDIA.allocate_output_path("qg_test/clip", output_dir=_out_root)
_p2 = MEDIA.allocate_output_path("qg_test/clip", output_dir=_out_root)
check("输出路径按 ComfyUI 命名递增",
      _p1.name == "clip_00001_.mp4" and _p2.name == "clip_00002_.mp4"
      and _p1.parent == (_out_root / "qg_test").resolve(),
      f"{_p1} / {_p2}")
_p0 = MEDIA.allocate_output_path("   ", output_dir=_out_root)
check("空前缀回退默认前缀",
      _p0.parent.name == "QG-DLSS5" and _p0.name.startswith("video_"), str(_p0))

_wav_path = TEMP_ROOT / "audio_test.wav"
_samples = np.zeros((1, 2, 800), dtype=np.float32)
_samples[0, 0] = 0.5
_samples[0, 1] = -0.25
check(
    "音频写出 WAV",
    MEDIA.write_audio_wav(
        {"waveform": torch.from_numpy(_samples), "sample_rate": 8000}, _wav_path
    )
    is True,
)
with wave.open(str(_wav_path), "rb") as _wav:
    check(
        "WAV 参数与采样数",
        _wav.getnchannels() == 2 and _wav.getsampwidth() == 2
        and _wav.getframerate() == 8000 and _wav.getnframes() == 800,
        f"ch={_wav.getnchannels()} rate={_wav.getframerate()} frames={_wav.getnframes()}",
    )
expect_error(
    lambda: MEDIA.write_audio_wav({"waveform": torch.zeros(2, 10)}, TEMP_ROOT / "bad.wav"),
    MEDIA.MediaError, "AUDIO", "非法音频字典报错",
)
check("None 音频不写文件", MEDIA.write_audio_wav(None, TEMP_ROOT / "none.wav") is False)

_direct = TEMP_ROOT / "direct.mp4"
_audio_dict = {"waveform": torch.rand(1, 1, 8000) * 0.5, "sample_rate": 8000}
with MEDIA.VideoWriter(
    path=_direct, width=320, height=240, fps=12.0,
    encoder=MEDIA.ENCODER_AUTO, crf=20, audio=_audio_dict,
) as _writer:
    for _i in range(4):
        _writer.write(np.full((240, 320, 3), _i * 50, dtype=np.uint8))
_used = _writer.used_encoder
_attached = _writer.audio_attached
_written = _writer.frames_written
check(
    "VideoWriter 写出并混入音频",
    _direct.is_file() and _direct.stat().st_size > 0 and _attached
    and _written == 4 and _used in (MEDIA.ENCODER_NVENC, MEDIA.ENCODER_X264),
    f"{_direct.stat().st_size} bytes / {_used} / attached={_attached}",
)
if ffprobe_bin():
    _vinfo = probe_stream(_direct, "v:0", "codec_name,width,height,nb_read_frames", count=True)
    _ainfo = probe_stream(_direct, "a:0", "codec_name,channels,sample_rate")
    check("VideoWriter 视频流 4 帧 320x240",
          _vinfo is not None and _vinfo.get("codec_name") == "h264"
          and _vinfo.get("width") == "320" and _vinfo.get("height") == "240"
          and _vinfo.get("nb_read_frames") == "4", str(_vinfo))
    check("VideoWriter 音频流 AAC",
          _ainfo is not None and _ainfo.get("codec_name") == "aac"
          and _ainfo.get("sample_rate") == "8000", str(_ainfo))
else:
    check("ffprobe 可用（跳过媒体流探测）", False, "找不到 ffprobe")

# ---------------------------------------------------------------- 10. 光流插帧
_square_a = np.zeros((96, 128, 3), dtype=np.uint8)
_square_a[32:64, 24:56] = 255
_square_b = np.zeros((96, 128, 3), dtype=np.uint8)
_square_b[32:64, 40:72] = 255
check("相同帧场景差为 0", INTERP.scene_difference(_square_a, _square_a) == 0.0)
check("黑帧与白帧场景差为 1",
      INTERP.scene_difference(np.zeros((16, 16, 3), np.uint8),
                              np.full((16, 16, 3), 255, np.uint8)) == 1.0)
_ab = INTERP.scene_difference(_square_a, _square_b)
check("位移帧场景差较小", 0.0 < _ab < 0.2, f"{_ab:.4f}")
_mid = INTERP.interpolate_pair(_square_a, _square_b)
_cols = np.where(_mid[48, :, 0] > 128)[0]
check("插帧中间帧形状与类型", _mid.shape == (96, 128, 3) and _mid.dtype == np.uint8)
check(
    "插帧方块落在两帧中点",
    len(_cols) > 0 and 30 <= int(_cols.min()) <= 34 and 58 <= int(_cols.max()) <= 66,
    f"cols={int(_cols.min()) if len(_cols) else None}..{int(_cols.max()) if len(_cols) else None}",
)
expect_error(
    lambda: INTERP.interpolate_pair(_square_a, _square_b, t=0.0),
    ValueError, "0 到 1", "插帧时刻越界报错",
)
expect_error(
    lambda: INTERP.interpolate_pair(_square_a, _square_a[:48]),
    ValueError, "尺寸不一致", "插帧尺寸不一致报错",
)
expect_error(
    lambda: INTERP.scene_difference(_square_a, _square_a[:48]),
    ValueError, "尺寸不一致", "场景差尺寸不一致报错",
)

# ---------------------------------------------------------------- 11. 视频增强 / 插帧 / 状态节点
_ORIG_VIDEO_SESSION = VIDEO.DlssSession
_ORIG_OUTPUT_DIR = MEDIA.output_directory
_FAKE_GPU = {
    "name": "Fake RTX 4090", "driver": "000.00", "memory_mb": 24576,
    "compute_capability": "8.9", "generation": 40, "beta": False,
}
_FAKE_BUNDLE = {"addon_sha256": "A" * 64, "neural_sha256": "B" * 64, "known_ampere_pair": True}
_VIDEO_OUT_ROOT = TEMP_ROOT / "node_video_out"
MEDIA.output_directory = lambda: _VIDEO_OUT_ROOT
VIDEO.DlssSession = _TestSession
SESSION.ensure_supported = lambda layout: (_FAKE_GPU, _FAKE_BUNDLE)
write_reshade_log(rt, VALID_LOG)
os.environ["QG_FAKE_WORKER_MODE"] = "ok"
try:
    _cfg_v = SessionConfig(
        options=DlssOptions.create(upscaling_mode="2x（Performance）"),
        runtime_dir=str(rt),
    )
    _frames = torch.rand(3, 64, 96, 3, dtype=torch.float32)
    _audio_in = {"waveform": torch.rand(1, 2, 16000) * 0.5, "sample_rate": 16000}
    _video_obj, _status_v = run(
        "QG_DLSS5EnhanceVideo", images=_frames, settings=_cfg_v, fps=24.0,
        frame_count=0, audio=_audio_in, output_prefix="qg_video/clip",
        encoder=MEDIA.ENCODER_AUTO, crf=20,
        verify_neural_rendering=True, release_vram=False,
    )
    _out_v = _VIDEO_OUT_ROOT / "qg_video" / "clip_00001_.mp4"
    check(
        "视频增强节点输出文件与状态",
        _out_v.is_file() and _out_v.stat().st_size > 0 and _video_obj is not None
        and "3 帧 @ 24 fps" in _status_v and "clip_00001_.mp4" in _status_v
        and "音频已混入" in _status_v,
        _status_v,
    )
    if ffprobe_bin():
        _vv = probe_stream(_out_v, "v:0", "codec_name,width,height,nb_read_frames", count=True)
        _va = probe_stream(_out_v, "a:0", "codec_name,channels,sample_rate")
        check(
            "视频增强节点 2x 输出尺寸与帧数",
            _vv is not None and _vv.get("codec_name") == "h264"
            and _vv.get("width") == "192" and _vv.get("height") == "128"
            and _vv.get("nb_read_frames") == "3", str(_vv),
        )
        check(
            "视频增强节点混入 AAC 音频",
            _va is not None and _va.get("codec_name") == "aac"
            and _va.get("sample_rate") == "16000", str(_va),
        )
    _video_obj2, _status_v2 = run(
        "QG_DLSS5EnhanceVideo", images=_frames, settings=_cfg_v, fps=24.0,
        frame_count=2, audio=None, output_prefix="qg_video/clip",
        encoder=MEDIA.ENCODER_AUTO, crf=20,
        verify_neural_rendering=False, release_vram=False,
    )
    check(
        "视频增强 frame_count 只处理前 2 帧且无音频",
        "2 帧" in _status_v2 and "音频无" in _status_v2
        and "clip_00002_.mp4" in _status_v2,
        _status_v2,
    )
    expect_error(
        lambda: run(
            "QG_DLSS5EnhanceVideo", images=_frames, settings=_cfg_v, fps=0.0,
            verify_neural_rendering=False, release_vram=False,
        ),
        ValueError, "1 到 240", "视频 fps 越界报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5EnhanceVideo", images=_frames, settings=_cfg_v, fps=24.0,
            frame_count=5, verify_neural_rendering=False, release_vram=False,
        ),
        ValueError, "大于输入帧数", "frame_count 超过输入帧数报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5EnhanceVideo", images=torch.rand(1, 32, 96, 3), settings=_cfg_v,
            verify_neural_rendering=False, release_vram=False,
        ),
        ValueError, "64 像素", "视频输入尺寸过小报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5EnhanceVideo", images=_frames, settings=_cfg_v, fps=24.0,
            audio={"bad": 1}, verify_neural_rendering=False, release_vram=False,
        ),
        MEDIA.MediaError, "AUDIO", "视频节点非法音频报错",
    )

    # 插帧节点
    _interp_frames = torch.zeros(4, 64, 64, 3, dtype=torch.float32)
    for _i in range(4):
        _interp_frames[_i, 10:40, 5 + _i * 6 : 25 + _i * 6] = 1.0
    _iv, _status_i = run(
        "QG_DLSS5InterpolateFrames", images=_interp_frames, fps=24.0,
        scene_change_threshold=0.32, flow_width=256, audio=None,
        output_prefix="qg_interp/clip", encoder=MEDIA.ENCODER_AUTO, crf=20,
    )
    _out_i = _VIDEO_OUT_ROOT / "qg_interp" / "clip_00001_.mp4"
    check(
        "插帧节点 4 帧变 7 帧",
        _out_i.is_file() and _out_i.stat().st_size > 0 and _iv is not None
        and "4 → 7 帧 @ 48 fps" in _status_i and "场景切换 0 处" in _status_i,
        _status_i,
    )
    if ffprobe_bin():
        _ivinfo = probe_stream(_out_i, "v:0", "width,height,nb_read_frames,r_frame_rate", count=True)
        check(
            "插帧视频 48fps 7 帧 64x64",
            _ivinfo is not None and _ivinfo.get("nb_read_frames") == "7"
            and _ivinfo.get("r_frame_rate") == "48/1"
            and _ivinfo.get("width") == "64" and _ivinfo.get("height") == "64",
            str(_ivinfo),
        )
    _cut_frames = torch.zeros(3, 64, 64, 3, dtype=torch.float32)
    _cut_frames[2] = 1.0
    _cv, _status_c = run(
        "QG_DLSS5InterpolateFrames", images=_cut_frames, fps=24.0,
        scene_change_threshold=0.32, flow_width=256, audio=None,
        output_prefix="qg_interp/cut", encoder=MEDIA.ENCODER_X264, crf=20,
    )
    check(
        "插帧遇场景切换重复前帧并保持帧数",
        "3 → 5 帧 @ 48 fps" in _status_c and "场景切换 1 处" in _status_c,
        _status_c,
    )
    _odd_frames = torch.zeros(2, 65, 63, 3, dtype=torch.float32)
    _odd_frames[1] = 0.2
    _ov, _status_o = run(
        "QG_DLSS5InterpolateFrames", images=_odd_frames, fps=12.0,
        scene_change_threshold=0.32, flow_width=256, audio=None,
        output_prefix="qg_interp/odd", encoder=MEDIA.ENCODER_AUTO, crf=20,
    )
    _out_o = _VIDEO_OUT_ROOT / "qg_interp" / "odd_00001_.mp4"
    if ffprobe_bin():
        _oinfo = probe_stream(_out_o, "v:0", "width,height,nb_read_frames", count=True)
        check(
            "插帧奇数尺寸自动补偶",
            _out_o.is_file() and _oinfo is not None
            and _oinfo.get("width") == "64" and _oinfo.get("height") == "66"
            and _oinfo.get("nb_read_frames") == "3", str(_oinfo),
        )
    expect_error(
        lambda: run("QG_DLSS5InterpolateFrames", images=torch.zeros(1, 64, 64, 3)),
        ValueError, "至少需要 2 帧", "插帧输入不足 2 帧报错",
    )
    expect_error(
        lambda: run("QG_DLSS5InterpolateFrames", images=_interp_frames, fps=200.0),
        ValueError, "1 到 120", "插帧 fps 越界报错",
    )
    expect_error(
        lambda: run("QG_DLSS5InterpolateFrames", images=_interp_frames, fps=24.0, flow_width=64),
        ValueError, "128 到 2048", "插帧光流宽度越界报错",
    )
    expect_error(
        lambda: run("QG_DLSS5InterpolateFrames", images=_interp_frames, fps=24.0,
                    scene_change_threshold=1.5),
        ValueError, "0 到 1", "插帧场景阈值越界报错",
    )

finally:
    VIDEO.DlssSession = _ORIG_VIDEO_SESSION
    MEDIA.output_directory = _ORIG_OUTPUT_DIR
    SESSION.ensure_supported = _ORIG_ENSURE
    clear_env()


# ---------------------------------------------------------------- 12. DLSSG 原生插帧
_DLSSG_ENV_KEYS = (
    "QG_DLSS5_DLSSG_DLL",
    "QG_DLSS5_DLSSG_RUNTIME_DIR",
    "QG_DLSS5_DLSSG_ASCII_DIR",
    "TE_DLSS5_FG_DLL",
)
_DLSSG_ENV_BACKUP = {key: os.environ.get(key) for key in _DLSSG_ENV_KEYS}
_DLSSG_OUT_ROOT = TEMP_ROOT / "node_dlssg_out"
_FAKE_DLSSG_RUNTIME = TEMP_ROOT / "dlssg_runtime"
_FAKE_DLSSG_RUNTIME.mkdir(parents=True, exist_ok=True)
(_FAKE_DLSSG_RUNTIME / DLSSG.DLSSG_RUNTIME_DLL).write_bytes(b"dummy-dlssg")
_FAKE_BRIDGE = TEMP_ROOT / "fake_te_dlssg_native.dll"
_FAKE_BRIDGE.write_bytes(b"dummy-bridge")
_ORIG_NDLSSG_SESSION = NDLSSG.DlssgSession

try:
    _native_dir = Path(ROOT) / "native"
    check(
        "仓库内置自研 DLSSG 桥接 DLL 与源码",
        (_native_dir / "qg_dlssg_native.dll").is_file()
        and (_native_dir / "src" / "qg_dlssg_native.cpp").is_file()
        and (_native_dir / "src" / "qg_ngx_min.h").is_file()
        and (_native_dir / "src" / "build.bat").is_file(),
    )
    check(
        "仓库不再包含 TE 桥接 DLL 且优先使用自研桥接",
        not (_native_dir / "te_dlssg_native.dll").exists()
        and DLSSG.BRIDGE_DLL_NAMES[0] == "qg_dlssg_native.dll"
        and DLSSG.BRIDGE_DLL_NAMES[1] == "te_dlssg_native.dll",
    )
    os.environ.pop("QG_DLSS5_DLSSG_DLL", None)
    check(
        "未设环境变量时默认定位 native/qg_dlssg_native.dll",
        DLSSG.find_bridge() == (_native_dir / "qg_dlssg_native.dll").resolve(),
    )
    os.environ["QG_DLSS5_DLSSG_DLL"] = str(_FAKE_BRIDGE)
    os.environ["QG_DLSS5_DLSSG_RUNTIME_DIR"] = str(_FAKE_DLSSG_RUNTIME)
    check("DLSSG 桥接 DLL 环境变量定位", DLSSG.find_bridge() == _FAKE_BRIDGE.resolve())
    expect_error(
        lambda: DLSSG.find_bridge(TEMP_ROOT / "no_bridge.dll"),
        DLSSG.DlssgError, "桥接 DLL", "缺失 DLSSG 桥接 DLL 报错",
    )
    check(
        "DLSSG 运行时环境变量定位",
        DLSSG.find_runtime_dir() == _FAKE_DLSSG_RUNTIME.resolve(),
    )
    expect_error(
        lambda: DLSSG.find_runtime_dir(TEMP_ROOT / "no_dlssg"),
        DLSSG.DlssgError, "nvngx_dlssg.dll", "缺失 DLSSG 运行时目录报错",
    )
    _dlssg_status = DLSSG.dlssg_status()
    check(
        "DLSSG 状态摘要",
        "DLSSG 桥接：" in _dlssg_status and "DLSSG 运行时：" in _dlssg_status
        and "fake_te_dlssg_native.dll" in _dlssg_status and "dlssg_runtime" in _dlssg_status,
        _dlssg_status,
    )

    # 桥接 DLL 只接受纯 ASCII 运行时路径：非 ASCII 时复制到回退目录
    _non_ascii = TEMP_ROOT / "中文运行时"
    _non_ascii.mkdir(parents=True, exist_ok=True)
    (_non_ascii / DLSSG.DLSSG_RUNTIME_DLL).write_bytes(b"x" * 16)
    _ascii_fallback = TEMP_ROOT / "dlssg_ascii_fallback"
    os.environ["QG_DLSS5_DLSSG_ASCII_DIR"] = str(_ascii_fallback)
    _ascii_dir = DLSSG.ensure_ascii_runtime(_non_ascii)
    check(
        "非 ASCII 运行时路径复制到 ASCII 回退目录",
        _ascii_dir == _ascii_fallback and str(_ascii_dir).isascii()
        and (_ascii_fallback / DLSSG.DLSSG_RUNTIME_DLL).is_file(),
        str(_ascii_dir),
    )
    _plain_rt = TEMP_ROOT / "dlssg_plain_rt"
    _plain_rt.mkdir(parents=True, exist_ok=True)
    check(
        "纯 ASCII 运行时路径原样返回",
        DLSSG.ensure_ascii_runtime(_plain_rt) == _plain_rt,
    )

    class _FakeInterpSession:
        def __init__(self):
            self.calls: list[tuple[int, ...]] = []
            self.resets = 0
            self._prime = True
            self._prev = None

        def process(self, rgba):
            self.calls.append(tuple(rgba.shape))
            if self._prime:
                self._prime = False
                self._prev = rgba
                return None
            middle = (
                (self._prev[..., :3].astype(np.uint16) + rgba[..., :3].astype(np.uint16)) // 2
            ).astype(np.uint8)
            result = rgba.copy()
            result[..., :3] = middle
            self._prev = rgba
            return result

        def reset(self):
            self.resets += 1
            self._prime = True
            self._prev = None

    def _rgba_frame(shift: int) -> np.ndarray:
        frame = np.zeros((64, 64, 4), dtype=np.uint8)
        frame[..., 3] = 255
        frame[16:40, 4 + shift : 22 + shift, :3] = 250
        return frame

    _seq = [_rgba_frame(i * 4) for i in range(4)]
    _sess1 = _FakeInterpSession()
    _interp1 = DLSSG.DlssgInterpolator(_sess1, 0.32)
    _out1: list[np.ndarray] = []
    for _frame in _seq:
        _out1.extend(_interp1.push(_frame))
    _out1.extend(_interp1.finish())
    _mid01 = (
        (_seq[0][..., :3].astype(np.uint16) + _seq[1][..., :3].astype(np.uint16)) // 2
    ).astype(np.uint8)
    check(
        "DLSSG 序列 4 帧变 8 帧（首帧预热、尾帧补齐）",
        len(_out1) == 8 and _interp1.inputs == 4 and _interp1.outputs == 8
        and _interp1.generated == 3 and _interp1.duplicated == 1 and _interp1.cuts == 0
        and np.array_equal(_out1[0], _seq[0]),
        f"len={len(_out1)} gen={_interp1.generated} dup={_interp1.duplicated}",
    )
    check(
        "DLSSG 生成帧位于两真实帧之间",
        np.array_equal(_out1[1][..., :3], _mid01) and np.array_equal(_out1[2], _seq[1])
        and np.array_equal(_out1[-1], _seq[-1]),
    )

    _cut_seq = [
        _seq[0], _seq[1],
        np.full((64, 64, 4), 255, dtype=np.uint8),
        np.full((64, 64, 4), 255, dtype=np.uint8),
    ]
    _cut_seq[3][16:40, 12:28, :3] = 0
    _sess2 = _FakeInterpSession()
    _interp2 = DLSSG.DlssgInterpolator(_sess2, 0.32)
    _out2: list[np.ndarray] = []
    for _frame in _cut_seq:
        _out2.extend(_interp2.push(_frame))
    _out2.extend(_interp2.finish())
    check(
        "DLSSG 场景切换重置历史并重复前帧占位",
        _interp2.cuts == 1 and _sess2.resets == 1 and len(_out2) == 8
        and np.array_equal(_out2[3], _cut_seq[1]) and np.array_equal(_out2[4], _cut_seq[2]),
        f"cuts={_interp2.cuts} resets={_sess2.resets} len={len(_out2)}",
    )
    expect_error(
        lambda: DLSSG.DlssgInterpolator(_sess2, 1.5),
        ValueError, "0 到 1", "DLSSG 场景阈值越界报错",
    )
    expect_error(
        lambda: _interp2.push(np.zeros((32, 32, 4), dtype=np.uint8)),
        ValueError, "尺寸不一致", "DLSSG 输入帧尺寸变化报错",
    )

    class _FakeSessionCtx:
        instances: list["_FakeSessionCtx"] = []

        def __init__(self, width, height, runtime_dir=None, bridge=None, multiplier=2):
            self.width = int(width)
            self.height = int(height)
            self.runtime_dir = runtime_dir
            self.multiplier = int(multiplier)
            self.multi_frame_max = max(1, self.multiplier - 1)
            self.max_multiplier = self.multi_frame_max + 1
            self.resets = 0
            self._prime = True
            self._prev = None
            self.calls: list[tuple[object, object]] = []
            if self.multiplier > 2:
                self.process_multi = self._process_multi
            _FakeSessionCtx.instances.append(self)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def _process_multi(self, rgba, motion=None, depth=None, count=None):
            """模拟 3x/4x 多帧生成：按 t=(i+1)/(count+1) 线性插值中间帧。"""
            self.calls.append((motion, depth))
            if self._prime:
                self._prime = False
                self._prev = rgba
                return []
            requested = self.multi_frame_max if count is None else int(count)
            out = []
            for index in range(requested):
                alpha = (index + 1) / (requested + 1)
                middle = (
                    self._prev[..., :3].astype(np.float32) * (1.0 - alpha)
                    + rgba[..., :3].astype(np.float32) * alpha
                ).round().astype(np.uint8)
                frame = rgba.copy()
                frame[..., :3] = middle
                out.append(frame)
            self._prev = rgba
            return out

        def process(self, rgba, motion=None, depth=None):
            self.calls.append((motion, depth))
            if self._prime:
                self._prime = False
                self._prev = rgba
                return None
            middle = (
                (self._prev[..., :3].astype(np.uint16) + rgba[..., :3].astype(np.uint16)) // 2
            ).astype(np.uint8)
            result = rgba.copy()
            result[..., :3] = middle
            self._prev = rgba
            return result

        def reset(self):
            self.resets += 1
            self._prime = True
            self._prev = None

    _prev_output_dir = MEDIA.output_directory
    MEDIA.output_directory = lambda: _DLSSG_OUT_ROOT
    NDLSSG.DlssgSession = _FakeSessionCtx
    try:
        _dframes = torch.zeros(3, 65, 63, 3, dtype=torch.float32)
        for _i in range(3):
            _dframes[_i, 10:40, 5 + _i * 6 : 25 + _i * 6] = 1.0
        _audio_in = {"waveform": torch.rand(1, 2, 16000) * 0.5, "sample_rate": 16000}
        _dv, _dstatus = run(
            "QG_DLSS5DLSSGInterpolate", images=_dframes, fps=24.0, audio=_audio_in,
            output_prefix="qg_dlssg/clip", scene_change_threshold=0.32, frame_count=0,
            encoder=MEDIA.ENCODER_X264, crf=20, dlssg_runtime_dir="",
        )
        _dout = _DLSSG_OUT_ROOT / "qg_dlssg" / "clip_00001_.mp4"
        check(
            "DLSSG 插帧节点 3 帧变 6 帧（奇数尺寸自动补偶、音频混入）",
            _dout.is_file() and _dout.stat().st_size > 0 and _dv is not None
            and "3 → 6 帧 @ 48 fps" in _dstatus and "场景切换 0 处" in _dstatus
            and "DLSSG 生成 2 帧" in _dstatus and "63x65 → 64x66" in _dstatus
            and "音频已混入" in _dstatus
            and _FakeSessionCtx.instances[-1].width == 64
            and _FakeSessionCtx.instances[-1].height == 66,
            _dstatus,
        )
        if ffprobe_bin():
            _dinfor = probe_stream(
                _dout, "v:0", "codec_name,width,height,nb_read_frames,r_frame_rate", count=True
            )
            _dainfo = probe_stream(_dout, "a:0", "codec_name,sample_rate")
            check(
                "DLSSG 输出 48fps 6 帧 64x66 H.264 + AAC",
                _dinfor is not None and _dinfor.get("nb_read_frames") == "6"
                and _dinfor.get("r_frame_rate") == "48/1" and _dinfor.get("codec_name") == "h264"
                and _dinfor.get("width") == "64" and _dinfor.get("height") == "66"
                and _dainfo is not None and _dainfo.get("codec_name") == "aac",
                f"{_dinfor} / {_dainfo}",
            )
        _dv2, _dstatus2 = run(
            "QG_DLSS5DLSSGInterpolate", images=_dframes, fps=24.0, audio=None,
            output_prefix="qg_dlssg/clip", scene_change_threshold=0.32, frame_count=2,
            encoder=MEDIA.ENCODER_X264, crf=20, dlssg_runtime_dir="",
        )
        check(
            "DLSSG 插帧 frame_count=2 只处理前 2 帧且无音频",
            "2 → 4 帧 @ 48 fps" in _dstatus2 and "音频无" in _dstatus2
            and "clip_00002_.mp4" in _dstatus2,
            _dstatus2,
        )
        _default_session = _FakeSessionCtx.instances[-1]
        check(
            "DLSSG 默认（无引导）不向会话传 motion/depth",
            len(_default_session.calls) == 2
            and all(m is None and d is None for m, d in _default_session.calls),
            str([(type(m).__name__, type(d).__name__) for m, d in _default_session.calls]),
        )
        _dcut_frames = torch.zeros(4, 64, 64, 3, dtype=torch.float32)
        for _i in range(2):
            _dcut_frames[_i, 10:40, 5 + _i * 6 : 25 + _i * 6] = 1.0
        _dcut_frames[2] = 1.0
        _dcut_frames[3] = 1.0
        _dcut_frames[3, 10:40, 12:30] = 0.0
        _dv3, _dstatus3 = run(
            "QG_DLSS5DLSSGInterpolate", images=_dcut_frames, fps=24.0, audio=None,
            output_prefix="qg_dlssg/cut", scene_change_threshold=0.32, frame_count=0,
            encoder=MEDIA.ENCODER_X264, crf=20, dlssg_runtime_dir="",
        )
        check(
            "DLSSG 插帧节点场景切换计数",
            "4 → 8 帧 @ 48 fps" in _dstatus3 and "场景切换 1 处" in _dstatus3
            and _FakeSessionCtx.instances[-1].resets == 1,
            _dstatus3,
        )
        # ---- P1: video_info / output_fps 自动帧率
        check(
            "DLSSG video_info_fps 按 loaded_fps 优先读取",
            NDLSSG.video_info_fps({"loaded_fps": 29.97, "fps": 30.0, "source_fps": 60.0}) == 29.97
            and NDLSSG.video_info_fps({"fps": 0.0, "source_fps": 25.0}) == 25.0
            and NDLSSG.video_info_fps({"frame_rate": "23.976"}) == 23.976,
            str(NDLSSG.video_info_fps({"loaded_fps": 29.97})),
        )
        check(
            "DLSSG video_info_fps 忽略无效值/字节并支持对象属性",
            NDLSSG.video_info_fps({"loaded_fps": b"\x00" * 8, "fps": 10.0}) == 10.0
            and NDLSSG.video_info_fps({"loaded_fps": float("nan"), "fps": -5.0}) == 0.0
            and NDLSSG.video_info_fps(None) == 0.0
            and NDLSSG.video_info_fps(b"raw-bytes") == 0.0
            and NDLSSG.video_info_fps([("fps", 30.0)]) == 0.0
            and NDLSSG.video_info_fps(type("VI", (), {"fps": 12.0})()) == 12.0,
        )
        check(
            "DLSSG 源帧率优先级：手动 output_fps > video_info > fps 参数",
            NDLSSG.resolve_source_fps(60.0, 24.0, {"source_fps": 50.0}) == (60.0, "output_fps 手动")
            and NDLSSG.resolve_source_fps(0.0, 24.0, {"source_fps": 25.5}) == (25.5, "video_info")
            and NDLSSG.resolve_source_fps(0.0, 24.0, None) == (24.0, "fps 参数")
            and NDLSSG.resolve_source_fps(0.0, 24.0, {"fps": 0.0}) == (24.0, "fps 参数"),
        )
        _dv_vi, _dstatus_vi = run(
            "QG_DLSS5DLSSGInterpolate", images=_dframes, video_info={"source_fps": 25.0},
            output_fps=0.0, fps=24.0, audio=None,
            output_prefix="qg_dlssg/vi", scene_change_threshold=0.32, frame_count=0,
            encoder=MEDIA.ENCODER_X264, crf=20, dlssg_runtime_dir="",
        )
        check(
            "DLSSG 节点从 video_info 读取源帧率（25 → 50 fps）",
            "3 → 6 帧 @ 50 fps（源 25 fps ×2，来自 video_info）" in _dstatus_vi,
            _dstatus_vi,
        )
        _dv_man, _dstatus_man = run(
            "QG_DLSS5DLSSGInterpolate", images=_dframes, video_info={"source_fps": 25.0},
            output_fps=30.0, fps=24.0, audio=None,
            output_prefix="qg_dlssg/manual", scene_change_threshold=0.32, frame_count=0,
            encoder=MEDIA.ENCODER_X264, crf=20, dlssg_runtime_dir="",
        )
        check(
            "DLSSG 节点手动 output_fps 覆盖 video_info（30 → 60 fps）",
            "6 帧 @ 60 fps（源 30 fps ×2，来自 output_fps 手动）" in _dstatus_man,
            _dstatus_man,
        )
        expect_error(
            lambda: run(
                "QG_DLSS5DLSSGInterpolate", images=_dframes, output_fps=300.0,
            ),
            ValueError, "0 到 240", "DLSSG output_fps 越界报错",
        )
        expect_error(
            lambda: run(
                "QG_DLSS5DLSSGInterpolate", images=_dframes, output_fps=-1.0,
            ),
            ValueError, "0 到 240", "DLSSG output_fps 负值报错",
        )
        expect_error(
            lambda: run(
                "QG_DLSS5DLSSGInterpolate", images=torch.zeros(1, 64, 64, 3),
            ),
            ValueError, "至少需要 2 帧", "DLSSG 输入不足 2 帧报错",
        )
        expect_error(
            lambda: run(
                "QG_DLSS5DLSSGInterpolate", images=_dframes, fps=200.0,
            ),
            ValueError, "1 到 120", "DLSSG fps 越界报错",
        )
        expect_error(
            lambda: run(
                "QG_DLSS5DLSSGInterpolate", images=_dframes, scene_change_threshold=1.5,
            ),
            ValueError, "0 到 1", "DLSSG 场景阈值越界报错",
        )
        expect_error(
            lambda: run(
                "QG_DLSS5DLSSGInterpolate", images=_dframes, crf=60,
            ),
            ValueError, "0 到 51", "DLSSG crf 越界报错",
        )
        expect_error(
            lambda: run(
                "QG_DLSS5DLSSGInterpolate", images=_dframes, frame_count=5,
            ),
            ValueError, "大于输入帧数", "DLSSG frame_count 超过输入帧数报错",
        )
    finally:
        NDLSSG.DlssgSession = _ORIG_NDLSSG_SESSION
        MEDIA.output_directory = _prev_output_dir

    # 真实会话分支：运行时目录缺失时应给出明确的中文提示（不占用显卡）
    expect_error(
        lambda: run(
            "QG_DLSS5DLSSGInterpolate", images=_dframes, fps=24.0, audio=None,
            output_prefix="qg_dlssg/missing", encoder=MEDIA.ENCODER_X264, crf=20,
            dlssg_runtime_dir=str(TEMP_ROOT / "no_such_runtime"),
        ),
        DLSSG.DlssgError, "nvngx_dlssg.dll", "DLSSG 缺失运行时明确报错",
    )
finally:
    NDLSSG.DlssgSession = _ORIG_NDLSSG_SESSION
    for _key, _value in _DLSSG_ENV_BACKUP.items():
        if _value is None:
            os.environ.pop(_key, None)
        else:
            os.environ[_key] = _value

# ---------------------------------------------------------------- 13. DLSS SR 原生超分
_SR_ENV_KEYS = (
    "QG_DLSS5_SR_DLL",
    "QG_DLSS5_SR_RUNTIME_DIR",
    "QG_DLSS5_SR_ASCII_DIR",
)
_SR_ENV_BACKUP = {key: os.environ.get(key) for key in _SR_ENV_KEYS}
_FAKE_SR_RUNTIME = TEMP_ROOT / "sr_runtime"
_FAKE_SR_RUNTIME.mkdir(parents=True, exist_ok=True)
(_FAKE_SR_RUNTIME / SR.SR_RUNTIME_DLL).write_bytes(b"dummy-dlss")
_FAKE_SR_BRIDGE = TEMP_ROOT / "fake_qg_dlss_sr_native.dll"
_FAKE_SR_BRIDGE.write_bytes(b"dummy-sr-bridge")
_ORIG_NSR_SESSION = NSR.SrSession

try:
    _native_dir = Path(ROOT) / "native"
    check(
        "仓库内置自研 DLSS SR 桥接 DLL 与源码",
        (_native_dir / "qg_dlss_sr_native.dll").is_file()
        and (_native_dir / "src" / "qg_dlss_sr_native.cpp").is_file(),
    )
    for _key in ("QG_DLSS5_SR_DLL", "QG_DLSS5_SR_RUNTIME_DIR"):
        os.environ.pop(_key, None)
    os.environ["QG_DLSS5_SR_DLL"] = str(_FAKE_SR_BRIDGE)
    os.environ["QG_DLSS5_SR_RUNTIME_DIR"] = str(_FAKE_SR_RUNTIME)
    check("DLSS SR 桥接 DLL 环境变量定位", SR.find_bridge() == _FAKE_SR_BRIDGE.resolve())
    expect_error(
        lambda: SR.find_bridge(TEMP_ROOT / "no_sr_bridge.dll"),
        SR.SrError, "桥接 DLL", "缺失 DLSS SR 桥接 DLL 报错",
    )
    check(
        "DLSS SR 运行时环境变量定位",
        SR.find_runtime_dir() == _FAKE_SR_RUNTIME.resolve(),
    )
    expect_error(
        lambda: SR.find_runtime_dir(TEMP_ROOT / "no_sr_runtime"),
        SR.SrError, "nvngx_dlss.dll", "缺失 DLSS SR 运行时目录报错",
    )
    _sr_status = SR.sr_status()
    check(
        "DLSS SR 状态摘要",
        "DLSS SR 桥接：" in _sr_status and "DLSS SR 运行时：" in _sr_status
        and "fake_qg_dlss_sr_native.dll" in _sr_status and "sr_runtime" in _sr_status,
        _sr_status,
    )
    check(
        "DLSS SR 运行时版本读取（不支持版本的假 DLL / 无效路径返回空串）",
        SR.runtime_version(_FAKE_SR_RUNTIME) == ""
        and SR.runtime_version(TEMP_ROOT / "no_sr_runtime") == ""
        and SR._file_version(_FAKE_SR_RUNTIME / SR.SR_RUNTIME_DLL) == ""
        and "版本" not in _sr_status,
    )
    _real_sr_rt = Path(r"D:/Leopard-cat-meow-ComfyUI-v5/models/DLSS5/runtime")
    if (_real_sr_rt / SR.SR_RUNTIME_DLL).is_file():
        _real_ver = SR.runtime_version(_real_sr_rt)
        check(
            "DLSS SR 运行库文件版本格式（x.y.z.w）",
            bool(_real_ver) and len(_real_ver.split(".")) == 4
            and all(part.isdigit() for part in _real_ver.split(".")),
            _real_ver,
        )
    else:
        print("SKIP 本机无 models/DLSS5/runtime/nvngx_dlss.dll，跳过真实运行库版本读取", flush=True)
    _sr_non_ascii = TEMP_ROOT / "中文SR运行时"
    _sr_non_ascii.mkdir(parents=True, exist_ok=True)
    (_sr_non_ascii / SR.SR_RUNTIME_DLL).write_bytes(b"y" * 16)
    _sr_fallback = TEMP_ROOT / "sr_ascii_fallback"
    os.environ["QG_DLSS5_SR_ASCII_DIR"] = str(_sr_fallback)
    _sr_ascii_dir = SR.ensure_ascii_runtime(_sr_non_ascii)
    check(
        "DLSS SR 非 ASCII 运行时路径复制到 ASCII 回退目录",
        _sr_ascii_dir == _sr_fallback and str(_sr_ascii_dir).isascii()
        and (_sr_fallback / SR.SR_RUNTIME_DLL).is_file(),
        str(_sr_ascii_dir),
    )
    _sr_plain = TEMP_ROOT / "sr_plain_rt"
    _sr_plain.mkdir(parents=True, exist_ok=True)
    check("DLSS SR 纯 ASCII 运行时路径原样返回", SR.ensure_ascii_runtime(_sr_plain) == _sr_plain)
    check(
        "DLSS SR 倍率解析（含旧 Nx 兼容）",
        NSR.parse_scale("2 倍") == 2 and NSR.parse_scale("4 倍") == 4
        and NSR.parse_scale("2x") == 2 and NSR.parse_scale(" 4X ") == 4,
    )
    expect_error(
        lambda: NSR.parse_scale("8x"), ValueError, "2x / 4x", "DLSS SR 非法倍率报错",
    )
    check(
        "DLSS SR guidance 解析（含旧 OFF 兼容）",
        NSR.parse_sr_guidance(NSR.SR_GUIDANCE_OFF) == (False, False)
        and NSR.parse_sr_guidance(GUIDE.GUIDANCE_OFF) == (False, False)
        and NSR.parse_sr_guidance(GUIDE.GUIDANCE_FLOW) == (True, False)
        and NSR.parse_sr_guidance(GUIDE.GUIDANCE_DEPTH) == (False, True)
        and NSR.parse_sr_guidance(GUIDE.GUIDANCE_BOTH) == (True, True)
        and NSR.parse_sr_guidance(" " + GUIDE.GUIDANCE_FLOW + " ") == (True, False),
    )
    expect_error(
        lambda: NSR.parse_sr_guidance("自动"),
        ValueError, "guidance 只能是", "DLSS SR 非法 guidance 报错",
    )
    expect_error(
        lambda: NSR.parse_sr_guidance(None),
        ValueError, "guidance 只能是", "DLSS SR guidance 非字符串报错",
    )
    check(
        "DLSS SR 预设映射表（2 倍→M、4 倍→L）",
        NSR.SCALE_PRESET_LABELS == {"2x": "M", "4x": "L"},
    )

    class _FakeSrSession:
        instances: list["_FakeSrSession"] = []

        def __init__(self, width, height, out_width, out_height, *, runtime_dir=None, bridge=None):
            self.width = int(width)
            self.height = int(height)
            self.out_width = int(out_width)
            self.out_height = int(out_height)
            self.runtime_dir = runtime_dir
            self.bridge_path = Path(bridge or _FAKE_SR_BRIDGE)
            self.resets = 0
            self.processed = 0
            self.calls: list[tuple[object, object]] = []
            _FakeSrSession.instances.append(self)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def reset(self):
            self.resets += 1

        def process(self, rgba, motion=None, depth=None):
            self.processed += 1
            self.calls.append((motion, depth))
            out = np.empty((self.out_height, self.out_width, 4), dtype=np.uint8)
            fy = self.out_height // self.height
            fx = self.out_width // self.width
            out[..., :3] = rgba[..., :3].repeat(fy, axis=0).repeat(fx, axis=1)
            out[..., 3] = 255
            return out

    NSR.SrSession = _FakeSrSession
    try:
        _sr_frames = torch.zeros(2, 24, 32, 3, dtype=torch.float32)
        _sr_frames[0, 4:12, 6:14] = 0.8
        _sr_frames[1, 4:12, 10:18, 1] = 0.6
        _sr_out, _sr_status_text = run(
            "QG_DLSS5NativeSR", images=_sr_frames, scale="2x", temporal=False, sr_runtime_dir="",
        )
        _sess = _FakeSrSession.instances[-1]
        check(
            "DLSS SR 节点 2 帧 2x 输出尺寸与类型",
            tuple(_sr_out.shape) == (2, 48, 64, 3) and _sr_out.dtype == torch.float32
            and float(_sr_out.min()) >= 0.0 and float(_sr_out.max()) <= 1.0
            and (float(_sr_out[0, 8:24, 12:28, 0].mean()) > 0.5),
            str(tuple(_sr_out.shape)),
        )
        check(
            "DLSS SR 节点逐帧独立模式每帧重置并输出状态",
            _sess.resets == 2 and _sess.processed == 2
            and "2 帧 | 32x24 → 64x48（2x）" in _sr_status_text
            and "逐帧独立" in _sr_status_text and "qg_dlss_sr_native" in _sr_status_text
            and "预设 M" in _sr_status_text,
            _sr_status_text,
        )
        check(
            "DLSS SR 关闭引导时不传 motion/depth",
            _sess.calls == [(None, None), (None, None)] and "引导" not in _sr_status_text,
            str(_sess.calls),
        )
        _sr_out_t, _sr_status_t = run(
            "QG_DLSS5NativeSR", images=_sr_frames, scale="4x", temporal=True, sr_runtime_dir="",
        )
        _sess_t = _FakeSrSession.instances[-1]
        check(
            "DLSS SR 节点 4x 连续视频帧模式不额外重置",
            tuple(_sr_out_t.shape) == (2, 96, 128, 3)
            and _sess_t.resets == 0 and _sess_t.processed == 2
            and "4x" in _sr_status_t and "连续视频帧" in _sr_status_t
            and "预设 L" in _sr_status_t
            and _sess_t.calls == [(None, None), (None, None)],
            _sr_status_t,
        )

        # ---- SR 外部引导（假会话记录每帧收到的 motion/depth）
        def _sr_flow_frames():
            frames = torch.zeros(3, 64, 64, 3, dtype=torch.float32)
            for index, shift in enumerate((0, 8, 16)):
                frames[index, 18:46, 8 + shift : 30 + shift] = 0.9
                # 棋盘纹理避免 DIS 在纯色块上退化
                frames[index, 24:40:8, 12 + shift : 26 + shift : 8] = 0.1
            return frames

        _sr_flow = _sr_flow_frames()
        _sr_out_f, _sr_status_f = run(
            "QG_DLSS5NativeSR", images=_sr_flow, scale="2x",
            guidance=GUIDE.GUIDANCE_FLOW, temporal=True, flow_width=128,
            sr_runtime_dir="",
        )
        _sess_f = _FakeSrSession.instances[-1]
        _flow_calls = _sess_f.calls
        _sr_fx = (
            float(np.median(_flow_calls[1][0][22:42, 22:34, 0].astype(np.float32)))
            if len(_flow_calls) > 1 and _flow_calls[1][0] is not None else 0.0
        )
        check(
            "DLSS SR 光流引导端到端（首帧无 motion，后续帧有 motion 且方向正确）",
            len(_flow_calls) == 3
            and _flow_calls[0][0] is None
            and _flow_calls[1][0] is not None and _flow_calls[2][0] is not None
            and _flow_calls[1][0].shape == (64, 64, 2)
            and _flow_calls[1][0].dtype == np.float16
            and -12.0 < _sr_fx < -1.0
            and all(call[1] is None for call in _flow_calls)
            and _sess_f.resets == 0
            and "引导 flow" in _sr_status_f and "光流后端 OpenCV DIS（回退）" in _sr_status_f
            and "连续视频帧" in _sr_status_f
            and "预设 M" in _sr_status_f
            and tuple(_sr_out_f.shape) == (3, 128, 128, 3),
            f"{_sr_status_f} flow_x={_sr_fx:.2f}",
        )

        _sr_depth = torch.full((1, 12, 16, 3), 0.8)
        _sr_out_d, _sr_status_d = run(
            "QG_DLSS5NativeSR", images=_sr_frames, scale="2x",
            guidance=GUIDE.GUIDANCE_DEPTH, depth_images=_sr_depth,
            depth_invert=True, temporal=False, sr_runtime_dir="",
        )
        _sess_d = _FakeSrSession.instances[-1]
        _depth_calls = _sess_d.calls
        check(
            "DLSS SR 深度引导端到端（反相 + 缩放到输入尺寸 + 逐帧传递）",
            len(_depth_calls) == 2
            and all(call[0] is None for call in _depth_calls)
            and all(
                call[1] is not None and call[1].shape == (24, 32)
                and call[1].dtype == np.float32
                and abs(float(call[1].mean()) - 0.2) < 1e-4
                for call in _depth_calls
            )
            and _sess_d.resets == 2 and "引导 depth" in _sr_status_d
            and "预设 M" in _sr_status_d,
            _sr_status_d,
        )

        _sr_depth3 = torch.stack([torch.full((64, 64, 3), v) for v in (0.2, 0.5, 0.8)])
        _sr_out_b, _sr_status_b = run(
            "QG_DLSS5NativeSR", images=_sr_flow, scale="2x",
            guidance=GUIDE.GUIDANCE_BOTH, depth_images=_sr_depth3,
            temporal=True, flow_width=128, sr_runtime_dir="",
        )
        _sess_b = _FakeSrSession.instances[-1]
        _both_calls = _sess_b.calls
        check(
            "DLSS SR 光流+深度引导端到端（逐帧深度值）",
            len(_both_calls) == 3
            and _both_calls[0][0] is None
            and _both_calls[1][0] is not None and _both_calls[2][0] is not None
            and all(
                call[1] is not None and call[1].shape == (64, 64)
                and call[1].dtype == np.float32
                for call in _both_calls
            )
            and [round(float(call[1].mean()), 3) for call in _both_calls] == [0.2, 0.5, 0.8]
            and _sess_b.resets == 0
            and "引导 flow_depth" in _sr_status_b
            and "光流后端 OpenCV DIS（回退）" in _sr_status_b,
            _sr_status_b,
        )

        expect_error(
            lambda: run(
                "QG_DLSS5NativeSR", images=_sr_frames, scale="2x",
                guidance=GUIDE.GUIDANCE_FLOW, temporal=False,
            ),
            ValueError, "temporal", "DLSS SR 光流引导未开 temporal 报错",
        )
        expect_error(
            lambda: run(
                "QG_DLSS5NativeSR", images=_sr_flow[:1], scale="2x",
                guidance=GUIDE.GUIDANCE_FLOW, temporal=True, flow_width=128,
            ),
            ValueError, "至少需要 2 帧", "DLSS SR 光流引导单帧报错",
        )
        expect_error(
            lambda: run(
                "QG_DLSS5NativeSR", images=_sr_frames, scale="2x",
                guidance=GUIDE.GUIDANCE_DEPTH,
            ),
            ValueError, "depth_images", "DLSS SR 深度引导缺 depth_images 报错",
        )
        expect_error(
            lambda: run(
                "QG_DLSS5NativeSR", images=_sr_flow, scale="2x",
                guidance=GUIDE.GUIDANCE_DEPTH, depth_images=torch.zeros(2, 64, 64, 3),
            ),
            ValueError, "帧数不足", "DLSS SR 深度引导帧数不足报错",
        )
        expect_error(
            lambda: run(
                "QG_DLSS5NativeSR", images=_sr_frames, scale="2x",
                guidance=GUIDE.GUIDANCE_DEPTH, depth_images=torch.zeros(24, 32, 3),
            ),
            ValueError, "四维", "DLSS SR 深度引导深度图非四维报错",
        )
        expect_error(
            lambda: run(
                "QG_DLSS5NativeSR", images=_sr_frames, scale="2x",
                guidance="自动",
            ),
            ValueError, "guidance 只能是", "DLSS SR 非法 guidance 报错",
        )
        expect_error(
            lambda: run(
                "QG_DLSS5NativeSR", images=_sr_flow, scale="2x",
                guidance=GUIDE.GUIDANCE_FLOW, temporal=True, flow_width=10,
            ),
            ValueError, "光流宽度", "DLSS SR 光流宽度过小报错",
        )
        expect_error(
            lambda: run(
                "QG_DLSS5NativeSR", images=_sr_flow, scale="2x",
                guidance=GUIDE.GUIDANCE_FLOW, temporal=True, flow_width=5000,
            ),
            ValueError, "光流宽度", "DLSS SR 光流宽度过大报错",
        )
        expect_error(
            lambda: run(
                "QG_DLSS5NativeSR", images=_sr_flow, scale="2x",
                guidance=GUIDE.GUIDANCE_FLOW, temporal=True, flow_backend="CUDA",
            ),
            ValueError, "flow_backend 只能是", "DLSS SR 非法 flow_backend 报错",
        )
        expect_error(
            lambda: run("QG_DLSS5NativeSR", images=_sr_frames, scale="8x"),
            ValueError, "2x / 4x", "DLSS SR 节点非法倍率报错",
        )
        expect_error(
            lambda: run("QG_DLSS5NativeSR", images=torch.zeros(1, 5000, 100, 3), scale="4x"),
            ValueError, "超出上限", "DLSS SR 节点输出尺寸超限报错",
        )
        expect_error(
            lambda: run("QG_DLSS5NativeSR", images=torch.zeros(1, 24, 32, 5)),
            ValueError, "通道数", "DLSS SR 节点不支持的通道数报错",
        )
    finally:
        NSR.SrSession = _ORIG_NSR_SESSION

    # 真实会话分支：运行时目录缺失时给出明确中文提示（不占用显卡）
    expect_error(
        lambda: run(
            "QG_DLSS5NativeSR", images=_sr_frames, scale="2x", temporal=False,
            sr_runtime_dir=str(TEMP_ROOT / "no_such_sr_runtime"),
        ),
        SR.SrError, "nvngx_dlss.dll", "DLSS SR 缺失运行时明确报错",
    )
finally:
    NSR.SrSession = _ORIG_NSR_SESSION
    for _key, _value in _SR_ENV_BACKUP.items():
        if _value is None:
            os.environ.pop(_key, None)
        else:
            os.environ[_key] = _value

# ---------------------------------------------------------------- 14. DLSSG 外部引导
check(
    "guidance 四种选项解析",
    GUIDE.parse_guidance(GUIDE.GUIDANCE_OFF) == (False, False)
    and GUIDE.parse_guidance(GUIDE.GUIDANCE_FLOW) == (True, False)
    and GUIDE.parse_guidance(GUIDE.GUIDANCE_DEPTH) == (False, True)
    and GUIDE.parse_guidance(GUIDE.GUIDANCE_BOTH) == (True, True)
    and GUIDE.parse_guidance("  " + GUIDE.GUIDANCE_FLOW + " ") == (True, False),
)
expect_error(
    lambda: GUIDE.parse_guidance("自动"),
    ValueError, "guidance 只能是", "guidance 非法选项报错",
)
expect_error(
    lambda: GUIDE.parse_guidance(None),
    ValueError, "guidance 只能是", "guidance 非字符串报错",
)


def _flow_frames(size: int = 64, shifts=(0, 6, 12)):
    frames = np.zeros((len(shifts), size, size, 4), dtype=np.uint8)
    frames[..., 3] = 255
    for index, shift in enumerate(shifts):
        top, bottom = int(size * 0.28), int(size * 0.72)
        left = int(size * 0.12) + shift
        right = left + int(size * 0.34)
        frames[index, top:bottom, left:right, :3] = 230
        # 加一点棋盘纹理，避免纯色块导致 DIS 退化。
        frames[index, top + 6 : bottom - 6 : 8, left + 4 : right - 4 : 8, :3] = 30
    return frames


_gf = _flow_frames()
_gm = GUIDE.MotionEstimator(64, 64, flow_width=128)
_gmv = _gm.estimate(_gf[2], _gf[1])
check(
    "光流估计输出形状/类型/连续",
    _gmv.shape == (64, 64, 2) and _gmv.dtype == np.float16
    and _gmv.flags["C_CONTIGUOUS"] and _gmv.flags["WRITEABLE"],
    f"{_gmv.shape} {_gmv.dtype}",
)
_gmx = float(np.median(_gmv[22:42, 22:34, 0].astype(np.float32)))
_gmy = float(np.median(_gmv[22:42, 22:34, 1].astype(np.float32)))
check(
    "光流方向为 current→previous（方块右移 → x 为负）",
    -10.0 < _gmx < -3.0 and abs(_gmy) < 3.0,
    f"flow=({_gmx:.2f}, {_gmy:.2f})",
)
_static_mv = _gm.estimate(_gf[1], _gf[1])
check(
    "光流静止帧接近零",
    float(np.abs(_static_mv.astype(np.float32)).max()) <= 0.5,
    str(float(np.abs(_static_mv.astype(np.float32)).max())),
)
# 缩放回源像素：256 宽帧按 flow_width=128 缩到 128 计算，位移应仍约为 -20 源像素。
_big_frames = _flow_frames(256, (0, 20))
_big_est = GUIDE.MotionEstimator(256, 256, flow_width=128)
check(
    "光流缩小估计尺寸正确",
    _big_est.small_width == 128 and _big_est.small_height == 128,
    f"{_big_est.small_width}x{_big_est.small_height}",
)
_big_mv = _big_est.estimate(_big_frames[1], _big_frames[0])
_big_x = float(np.median(_big_mv[80:168, 80:130, 0].astype(np.float32)))
check(
    "光流位移按源像素缩放",
    -26.0 < _big_x < -14.0,
    f"flow_x={_big_x:.2f}",
)
expect_error(
    lambda: GUIDE.MotionEstimator(64, 64, flow_width=10),
    ValueError, "光流宽度", "光流宽度过小报错",
)
expect_error(
    lambda: GUIDE.MotionEstimator(64, 64, flow_width=5000),
    ValueError, "光流宽度", "光流宽度过大报错",
)
expect_error(
    lambda: GUIDE.MotionEstimator(64, 64, flow_width=True),
    ValueError, "光流宽度", "光流宽度非数字报错",
)
expect_error(
    lambda: _gm.estimate(np.zeros((32, 32, 4), dtype=np.uint8), _gf[0]),
    ValueError, "光流输入帧尺寸", "光流输入尺寸不符报错",
)

_d_single = torch.full((1, 32, 48, 3), 0.8)
_ds_single = GUIDE.DepthSource(_d_single, 3, 64, 60)
_d_plane = _ds_single(2)
check(
    "深度源单帧广播并缩放到会话尺寸",
    _d_plane.shape == (60, 64) and _d_plane.dtype == np.float32
    and _d_plane.flags["C_CONTIGUOUS"]
    and abs(float(_d_plane.mean()) - 0.8) < 1e-4,
    f"{_d_plane.shape} mean={float(_d_plane.mean()):.3f}",
)
_ds_inv = GUIDE.DepthSource(_d_single, 3, 64, 60, invert=True)
check(
    "深度源反相（亮=远 → 亮=近）",
    abs(float(_ds_inv(0).mean()) - 0.2) < 1e-4,
    str(float(_ds_inv(0).mean())),
)
_d_multi = torch.stack([torch.full((10, 12, 3), v) for v in (0.2, 0.5, 0.9)])
_ds_multi = GUIDE.DepthSource(_d_multi, 3, 10, 10)
check(
    "深度源逐帧取用",
    abs(float(_ds_multi(0).mean()) - 0.2) < 1e-4
    and abs(float(_ds_multi(1).mean()) - 0.5) < 1e-4
    and abs(float(_ds_multi(2).mean()) - 0.9) < 1e-4
    and _ds_multi(2).shape == (10, 10),
)
check(
    "深度源支持 1 通道与 4 通道（忽略 alpha 取 RGB 均值）",
    abs(float(GUIDE.DepthSource(torch.full((1, 8, 8, 1), 0.3), 1, 8, 8)(0).mean()) - 0.3) < 1e-4
    and abs(float(GUIDE.DepthSource(
        torch.cat([torch.full((1, 8, 8, 3), 0.6), torch.zeros(1, 8, 8, 1)], dim=-1),
        1, 8, 8,
    )(0).mean()) - 0.6) < 1e-4,
)
expect_error(
    lambda: GUIDE.DepthSource(torch.zeros(8, 8, 3), 2, 8, 8),
    ValueError, "四维", "深度源非四维报错",
)
expect_error(
    lambda: GUIDE.DepthSource([[0.5]], 1, 8, 8),
    ValueError, "IMAGE 张量", "深度源非张量报错",
)
expect_error(
    lambda: GUIDE.DepthSource(torch.zeros(0, 8, 8, 3), 1, 8, 8),
    ValueError, "不能为空", "深度源空批次报错",
)
expect_error(
    lambda: GUIDE.DepthSource(torch.zeros(2, 8, 8, 3), 3, 8, 8),
    ValueError, "帧数不足", "深度源帧数不足报错",
)
expect_error(
    lambda: GUIDE.DepthSource(torch.zeros(1, 8, 8, 2), 1, 8, 8)(0),
    ValueError, "通道数", "深度源非法通道数报错",
)
expect_error(
    lambda: GUIDE.DepthSource(torch.full((1, 8, 8, 3), float("nan")), 1, 8, 8)(0),
    ValueError, "NaN", "深度源含 NaN 报错",
)

# ---- 节点端到端（假会话记录每次 process 收到的 motion/depth）
_GUIDE_OUT_ROOT = TEMP_ROOT / "guided_out"
_GUIDE_OUT_ROOT.mkdir(parents=True, exist_ok=True)
_g_prev_out = MEDIA.output_directory
MEDIA.output_directory = lambda: _GUIDE_OUT_ROOT
NDLSSG.DlssgSession = _FakeSessionCtx
try:
    _g_frames = torch.from_numpy(_gf[..., :3].astype(np.float32) / 255.0)
    _gv_flow, _gst_flow = run(
        "QG_DLSS5DLSSGInterpolate", images=_g_frames, fps=24.0, audio=None,
        guidance=GUIDE.GUIDANCE_FLOW, output_prefix="qg_guide/flow",
        scene_change_threshold=0.32, frame_count=0, flow_width=128,
        encoder=MEDIA.ENCODER_X264, crf=20, dlssg_runtime_dir="",
    )
    _flow_calls = _FakeSessionCtx.instances[-1].calls
    check(
        "DLSSG 光流引导端到端（首帧无 motion，后续帧有 motion）",
        len(_flow_calls) == 3
        and _flow_calls[0][0] is None
        and _flow_calls[1][0] is not None
        and _flow_calls[2][0] is not None
        and _flow_calls[1][0].shape == (64, 64, 2)
        and _flow_calls[1][0].dtype == np.float16
        and -10.0 < float(np.median(_flow_calls[1][0][22:42, 16:28, 0].astype(np.float32))) < -1.0
        and all(call[1] is None for call in _flow_calls)
        and "引导 flow" in _gst_flow
        and "光流后端 OpenCV DIS（回退）" in _gst_flow
        and (_GUIDE_OUT_ROOT / "qg_guide" / "flow_00001_.mp4").is_file(),
        _gst_flow,
    )
    _dep_single = torch.full((1, 32, 48, 3), 0.8)
    _gv_dep, _gst_dep = run(
        "QG_DLSS5DLSSGInterpolate", images=_g_frames, fps=24.0, audio=None,
        guidance=GUIDE.GUIDANCE_DEPTH, depth_images=_dep_single, depth_invert=True,
        output_prefix="qg_guide/depth", scene_change_threshold=0.32, frame_count=0,
        encoder=MEDIA.ENCODER_X264, crf=20, dlssg_runtime_dir="",
    )
    _dep_calls = _FakeSessionCtx.instances[-1].calls
    check(
        "DLSSG 深度引导端到端（反相 + 缩放 + 逐帧传递）",
        len(_dep_calls) == 3
        and all(call[0] is None for call in _dep_calls)
        and all(
            call[1] is not None and call[1].shape == (64, 64)
            and call[1].dtype == np.float32
            and abs(float(call[1].mean()) - 0.2) < 1e-4
            for call in _dep_calls
        )
        and "引导 depth" in _gst_dep
        and (_GUIDE_OUT_ROOT / "qg_guide" / "depth_00001_.mp4").is_file(),
        _gst_dep,
    )
    _dep_frames = torch.stack([torch.full((64, 64, 3), v) for v in (0.2, 0.5, 0.8)])
    _gv_both, _gst_both = run(
        "QG_DLSS5DLSSGInterpolate", images=_g_frames, fps=24.0, audio=None,
        guidance=GUIDE.GUIDANCE_BOTH, depth_images=_dep_frames,
        output_prefix="qg_guide/both", scene_change_threshold=0.32, frame_count=0,
        flow_width=128, encoder=MEDIA.ENCODER_X264, crf=20, dlssg_runtime_dir="",
    )
    _both_calls = _FakeSessionCtx.instances[-1].calls
    check(
        "DLSSG 光流+深度引导端到端（逐帧深度值）",
        len(_both_calls) == 3
        and _both_calls[0][0] is None
        and _both_calls[1][0] is not None and _both_calls[2][0] is not None
        and [round(float(call[1].mean()), 3) for call in _both_calls] == [0.2, 0.5, 0.8]
        and "引导 flow_depth" in _gst_both
        and (_GUIDE_OUT_ROOT / "qg_guide" / "both_00001_.mp4").is_file(),
        _gst_both,
    )
    # 场景切换：切场景帧（第 3 帧）不传 motion、仍传 depth；切后第一帧重新有 motion。
    _cut_frames = torch.zeros(4, 64, 64, 3, dtype=torch.float32)
    _cut_frames[0, 18:46, 8:30] = 1.0
    _cut_frames[1, 18:46, 14:36] = 1.0
    _cut_frames[2] = 1.0
    _cut_frames[3] = 1.0
    _cut_frames[3, 10:40, 12:30] = 0.0
    _gv_cut, _gst_cut = run(
        "QG_DLSS5DLSSGInterpolate", images=_cut_frames, fps=24.0, audio=None,
        guidance=GUIDE.GUIDANCE_BOTH, depth_images=_dep_single,
        output_prefix="qg_guide/cut", scene_change_threshold=0.32, frame_count=0,
        flow_width=128, encoder=MEDIA.ENCODER_X264, crf=20, dlssg_runtime_dir="",
    )
    _cut_session = _FakeSessionCtx.instances[-1]
    _cut_calls = _cut_session.calls
    check(
        "DLSSG 引导在场景切换时丢弃 motion 且照常传 depth",
        len(_cut_calls) == 4
        and _cut_calls[0][0] is None
        and _cut_calls[1][0] is not None
        and _cut_calls[2][0] is None
        and _cut_calls[3][0] is not None
        and all(call[1] is not None for call in _cut_calls)
        and _cut_session.resets == 1
        and "场景切换 1 处" in _gst_cut,
        _gst_cut,
    )
    _gv_dis, _gst_dis = run(
        "QG_DLSS5DLSSGInterpolate", images=_g_frames, fps=24.0, audio=None,
        guidance=GUIDE.GUIDANCE_FLOW, flow_backend=GUIDE.FLOW_BACKEND_DIS,
        output_prefix="qg_guide/flow_dis", scene_change_threshold=0.32, frame_count=0,
        flow_width=128, encoder=MEDIA.ENCODER_X264, crf=20, dlssg_runtime_dir="",
    )
    check(
        "DLSSG flow_backend=OpenCV DIS 明确走 CPU 光流（无回退标注）",
        "引导 flow" in _gst_dis and "光流后端 OpenCV DIS" in _gst_dis
        and "回退" not in _gst_dis,
        _gst_dis,
    )
    expect_error(
        lambda: run(
            "QG_DLSS5DLSSGInterpolate", images=_g_frames, fps=24.0, audio=None,
            guidance=GUIDE.GUIDANCE_FLOW, flow_backend="CUDA", flow_width=128,
        ),
        ValueError, "flow_backend 只能是", "DLSSG 非法 flow_backend 报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5DLSSGInterpolate", images=_g_frames, fps=24.0, audio=None,
            guidance=GUIDE.GUIDANCE_FLOW, flow_backend=GUIDE.FLOW_BACKEND_NVOF,
            flow_width=128,
        ),
        GUIDE.FlowBackendError, "NVOFA 硬件光流不可用", "DLSSG 仅 NVOFA 在禁用以时报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5DLSSGInterpolate", images=_g_frames, fps=24.0,
            guidance="自动",
        ),
        ValueError, "guidance 只能是", "引导节点非法 guidance 报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5DLSSGInterpolate", images=_g_frames, fps=24.0,
            guidance=GUIDE.GUIDANCE_DEPTH,
        ),
        ValueError, "depth_images", "引导含深度但缺 depth_images 报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5DLSSGInterpolate", images=_g_frames, fps=24.0,
            guidance=GUIDE.GUIDANCE_DEPTH, depth_images=torch.zeros(2, 64, 64, 3),
        ),
        ValueError, "depth_images 帧数不足", "引导深度图帧数不足报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5DLSSGInterpolate", images=_g_frames, fps=24.0,
            guidance=GUIDE.GUIDANCE_DEPTH, depth_images=torch.zeros(64, 64, 3),
        ),
        ValueError, "四维", "引导深度图非四维报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5DLSSGInterpolate", images=_g_frames, fps=24.0,
            guidance=GUIDE.GUIDANCE_FLOW, flow_width=10,
        ),
        ValueError, "光流宽度", "引导光流宽度过小报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5DLSSGInterpolate", images=_g_frames, fps=24.0,
            guidance=GUIDE.GUIDANCE_FLOW, flow_width=5000,
        ),
        ValueError, "光流宽度", "引导光流宽度过大报错",
    )
finally:
    NDLSSG.DlssgSession = _ORIG_NDLSSG_SESSION
    MEDIA.output_directory = _g_prev_out

# ---------------------------------------------------------------- 14b. 光流后端门面（NVOFA / DIS 回退）
check(
    "flow_backend 解析（中文选项/别名/规范值）",
    GUIDE.parse_flow_backend(GUIDE.FLOW_BACKEND_AUTO) == "auto"
    and GUIDE.parse_flow_backend(GUIDE.FLOW_BACKEND_NVOF) == "nvof"
    and GUIDE.parse_flow_backend(GUIDE.FLOW_BACKEND_DIS) == "dis"
    and GUIDE.parse_flow_backend("自动") == "auto"
    and GUIDE.parse_flow_backend("dis") == "dis"
    and GUIDE.parse_flow_backend(" " + GUIDE.FLOW_BACKEND_NVOF + " ") == "nvof",
    str(GUIDE.FLOW_BACKEND_CHOICES),
)
expect_error(
    lambda: GUIDE.parse_flow_backend("CUDA"),
    ValueError, "flow_backend 只能是", "flow_backend 非法选项报错",
)
expect_error(
    lambda: GUIDE.parse_flow_backend(None),
    ValueError, "flow_backend 只能是", "flow_backend 非字符串报错",
)
# 参数校验先于驱动加载（不依赖显卡）
expect_error(
    lambda: GUIDE.NvofMotionEstimator(16, 16),
    GUIDE.FlowBackendUnavailable, "32–8192", "NVOFA 尺寸过小报错",
)
expect_error(
    lambda: GUIDE.NvofMotionEstimator(9000, 64),
    GUIDE.FlowBackendUnavailable, "32–8192", "NVOFA 尺寸过大报错",
)
expect_error(
    lambda: GUIDE.NvofMotionEstimator(64, 64, grid=3),
    ValueError, "网格", "NVOFA 非法网格报错",
)
expect_error(
    lambda: GUIDE.NvofMotionEstimator(64, 64, perf="ultra"),
    ValueError, "性能档", "NVOFA 非法性能档报错",
)
# 当前测试进程已设 QG_DLSS5_NVOF=0：验证真实环境变量禁用 → 回退 DIS
_fe_auto = GUIDE.create_motion_estimator(64, 64, flow_width=128, backend=GUIDE.FLOW_BACKEND_AUTO)
_fa_mv = _fe_auto.estimate(_gf[1], _gf[0])
check(
    "flow_backend 自动模式：环境变量禁用 NVOFA 时回退 DIS 并标注原因",
    _fe_auto.backend_label == "OpenCV DIS（回退）"
    and "QG_DLSS5_NVOF" in _fe_auto.fallback_reason
    and _fa_mv.shape == (64, 64, 2) and _fa_mv.dtype == np.float16
    and -8.0 < float(np.median(_fa_mv[22:42, 22:34, 0].astype(np.float32))) < -1.0,
    f"{_fe_auto.backend_label} | {_fe_auto.fallback_reason}",
)
_fe_auto.close()
check(
    "光流门面关闭后后端标签快照保持",
    _fe_auto.backend_label == "OpenCV DIS（回退）",
    _fe_auto.backend_label,
)
expect_error(
    lambda: _fe_auto.estimate(_gf[1], _gf[0]),
    GUIDE.FlowBackendError, "已关闭", "光流门面关闭后不可再估计",
)
expect_error(
    lambda: GUIDE.create_motion_estimator(64, 64, flow_width=128, backend=GUIDE.FLOW_BACKEND_NVOF),
    GUIDE.FlowBackendError, "NVOFA 硬件光流不可用", "仅硬件 NVOFA 模式在禁用以时报错",
)
_fe_dis = GUIDE.create_motion_estimator(64, 64, flow_width=128, backend=GUIDE.FLOW_BACKEND_DIS)
check(
    "flow_backend 指定 OpenCV DIS 时标签不带回退",
    _fe_dis.backend_label == "OpenCV DIS" and _fe_dis.info == "",
    _fe_dis.backend_label,
)
_fe_dis.close()

# 用假 NVOFA 类验证门面的成功/运行回退/仅 NVOFA 失败路径（不依赖显卡）
_ORIG_NVOF_CLASS = GUIDE.NvofMotionEstimator


class _FakeNvof:
    mode = "ok"
    instances: list["_FakeNvof"] = []

    def __init__(self, width, height, **kwargs):
        if _FakeNvof.mode == "fail_init":
            raise GUIDE.FlowBackendUnavailable("模拟无可用 NVIDIA 光流硬件")
        self.width, self.height = int(width), int(height)
        self.info = "fake-nvof"
        self.calls = []
        self.closed = False
        _FakeNvof.instances.append(self)

    def estimate(self, current, previous):
        self.calls.append((current.shape, previous.shape))
        if _FakeNvof.mode == "fail_run":
            raise GUIDE.FlowBackendError("模拟 NVOFA 运行失败")
        out = np.zeros((self.height, self.width, 2), dtype=np.float16)
        out[..., 0] = np.float16(-2.0)
        return out

    def close(self):
        self.closed = True


try:
    GUIDE.NvofMotionEstimator = _FakeNvof
    _FakeNvof.mode = "ok"
    _FakeNvof.instances = []
    _fk = GUIDE.create_motion_estimator(64, 64, flow_width=128, backend=GUIDE.FLOW_BACKEND_AUTO)
    _fk_out = _fk.estimate(_gf[1], _gf[0])
    check(
        "flow_backend 自动模式：NVOFA 可用时走硬件路径",
        _fk.backend_label == "NVOFA" and _fk.info == "fake-nvof"
        and _fk_out.shape == (64, 64, 2) and _fk_out.dtype == np.float16
        and float(_fk_out[0, 0, 0]) == -2.0
        and len(_FakeNvof.instances) == 1 and len(_FakeNvof.instances[0].calls) == 1,
        _fk.backend_label,
    )
    _fk.close()
    check(
        "flow_backend NVOFA 关闭后标签快照为 NVOFA 且调用 close",
        _fk.backend_label == "NVOFA" and _FakeNvof.instances[0].closed is True,
        _fk.backend_label,
    )
    expect_error(
        lambda: _fk.estimate(_gf[1], _gf[0]),
        GUIDE.FlowBackendError, "已关闭", "光流门面关闭后不可再估计（NVOFA）",
    )

    _FakeNvof.mode = "fail_init"
    expect_error(
        lambda: GUIDE.create_motion_estimator(
            64, 64, flow_width=128, backend=GUIDE.FLOW_BACKEND_NVOF
        ),
        GUIDE.FlowBackendError, "模拟无可用 NVIDIA 光流硬件",
        "仅硬件 NVOFA 模式初始化失败报错",
    )
    _fk_fb = GUIDE.create_motion_estimator(64, 64, flow_width=128, backend=GUIDE.FLOW_BACKEND_AUTO)
    check(
        "flow_backend 自动模式：NVOFA 初始化失败回退 DIS",
        _fk_fb.backend_label == "OpenCV DIS（回退）"
        and "模拟无可用" in _fk_fb.fallback_reason,
        _fk_fb.backend_label,
    )
    _fk_fb.close()

    _FakeNvof.mode = "ok"
    _FakeNvof.instances = []
    _fk_rt = GUIDE.create_motion_estimator(64, 64, flow_width=128, backend=GUIDE.FLOW_BACKEND_AUTO)
    _FakeNvof.mode = "fail_run"
    _rt_out = _fk_rt.estimate(_gf[1], _gf[0])
    check(
        "flow_backend 自动模式：NVOFA 运行失败回退 DIS 并输出有效光流",
        _fk_rt.backend_label == "OpenCV DIS（回退）"
        and "模拟 NVOFA 运行失败" in _fk_rt.fallback_reason
        and _rt_out.shape == (64, 64, 2) and _rt_out.dtype == np.float16
        and -8.0 < float(np.median(_rt_out[22:42, 22:34, 0].astype(np.float32))) < -1.0
        and _FakeNvof.instances[-1].closed is True,
        _fk_rt.backend_label,
    )
    _fk_rt.close()

    _FakeNvof.mode = "fail_run"
    _fk_only = GUIDE.create_motion_estimator(64, 64, flow_width=128, backend=GUIDE.FLOW_BACKEND_NVOF)
    expect_error(
        lambda: _fk_only.estimate(_gf[1], _gf[0]),
        GUIDE.FlowBackendError, "模拟 NVOFA 运行失败", "仅硬件 NVOFA 模式运行失败直接报错",
    )
    _fk_only.close()
finally:
    GUIDE.NvofMotionEstimator = _ORIG_NVOF_CLASS

# ---------------------------------------------------------------- 15. VIDEO 流式输入
from comfy_api.latest import InputImpl as _V_InputImpl  # noqa: E402
from comfy_api.latest._util.video_types import VideoComponents as _V_Components  # noqa: E402
from fractions import Fraction as _V_Fraction  # noqa: E402

_V_ORIG_VIDEO_SESSION = VIDEO.DlssSession
_V_ORIG_DLSSG_SESSION = NDLSSG.DlssgSession
_V_ORIG_ENSURE = SESSION.ensure_supported
_V_OUT_ROOT = TEMP_ROOT / "video_stream_out"
_V_SRC_DIR = TEMP_ROOT / "video_stream_src"
_V_SRC_DIR.mkdir(parents=True, exist_ok=True)
_V_SRC = _V_SRC_DIR / "src.mp4"
_V_SRC_FRAMES = 6
_V_SRC_W, _V_SRC_H, _V_SRC_FPS = 96, 64, 12.0


def _v_frame(index: int) -> np.ndarray:
    frame = np.zeros((_V_SRC_H, _V_SRC_W, 3), dtype=np.uint8)
    frame[:, :, 0] = 20 + index * 28
    frame[:, :, 1] = 30
    frame[:, :, 2] = 40
    x0 = 8 + index * 6
    frame[12:44, x0 : x0 + 24, :] = 235
    frame[20:36, x0 + 6 : x0 + 18, 1] = 30
    return frame


with MEDIA.VideoWriter(
    path=_V_SRC, width=_V_SRC_W, height=_V_SRC_H, fps=_V_SRC_FPS,
    encoder=MEDIA.ENCODER_X264, crf=18,
    audio={"waveform": torch.zeros(1, 1, 8000) + 0.1, "sample_rate": 8000},
) as _vw_src:
    for _vi in range(_V_SRC_FRAMES):
        _vw_src.write(_v_frame(_vi))

_V_SRC_INFO = MEDIA.probe_video(_V_SRC)
check(
    "VIDEO 源探测：ffprobe 读出尺寸/帧率/帧数/音轨",
    _V_SRC_INFO.width == _V_SRC_W and _V_SRC_INFO.height == _V_SRC_H
    and abs(_V_SRC_INFO.fps - _V_SRC_FPS) < 0.01
    and _V_SRC_INFO.frame_count == _V_SRC_FRAMES
    and _V_SRC_INFO.has_audio and _V_SRC_INFO.audio_codec == "aac",
    str(_V_SRC_INFO),
)
check("ffprobe 可定位", Path(MEDIA.find_ffprobe()).is_file(), MEDIA.find_ffprobe())
expect_error(
    lambda: MEDIA.VideoReader(TEMP_ROOT / "no_such_video.mp4"),
    MEDIA.MediaError, "视频文件不存在", "VideoReader 不存在的文件报错",
)
_V_READ = list(MEDIA.VideoReader(_V_SRC))
check(
    "VideoReader 逐帧解码出全部 RGBA 帧",
    len(_V_READ) == _V_SRC_FRAMES and _V_READ[0].shape == (_V_SRC_H, _V_SRC_W, 4)
    and _V_READ[0].dtype == np.uint8 and int(_V_READ[0][..., 3].min()) == 255
    and abs(int(_V_READ[0][2, 2, 0]) - 20) <= 6 and abs(int(_V_READ[-1][2, 2, 0]) - 160) <= 8,
    f"frames={len(_V_READ)} f0={int(_V_READ[0][2, 2, 0])} f5={int(_V_READ[-1][2, 2, 0])}",
)

_V_VF = _V_InputImpl.VideoFromFile(str(_V_SRC))
_V_SRC_STREAM = MEDIA.VideoInputFrames(_V_VF)
_V_STREAM_FRAMES = list(_V_SRC_STREAM.frames())
_V_SRC_META = (
    _V_SRC_STREAM.streamed, _V_SRC_STREAM.width, _V_SRC_STREAM.height,
    _V_SRC_STREAM.fps, _V_SRC_STREAM.frame_count, _V_SRC_STREAM.has_audio,
    _V_SRC_STREAM.audio_source, _V_SRC_STREAM.audio_codec,
)
_V_SRC_STREAM.close()
check(
    "VideoFromFile 流式元数据（帧率/帧数/音轨来源）",
    _V_SRC_META[0] is True and _V_SRC_META[1:4] == (_V_SRC_W, _V_SRC_H, _V_SRC_FPS)
    and _V_SRC_META[4] == _V_SRC_FRAMES and _V_SRC_META[5] is True
    and _V_SRC_META[6] == str(_V_SRC) and _V_SRC_META[7] == "aac"
    and len(_V_STREAM_FRAMES) == _V_SRC_FRAMES
    and _V_STREAM_FRAMES[0].shape == (_V_SRC_H, _V_SRC_W, 4),
    str(_V_SRC_META),
)

_V_BYTES = _V_SRC.read_bytes()
_V_BI = MEDIA.VideoInputFrames(_V_InputImpl.VideoFromFile(pyio.BytesIO(_V_BYTES)))
_V_BI_TMP = _V_BI._temp_path
_V_BI_FRAMES = list(_V_BI.frames())
_V_BI_STREAMED = _V_BI.streamed
_V_BI_COUNT = len(_V_BI_FRAMES)
_V_BI.close()
check(
    "VIDEO BytesIO 源落临时文件流式解码并在关闭后清理",
    _V_BI_STREAMED and _V_BI_COUNT == _V_SRC_FRAMES
    and _V_BI_TMP is not None and not _V_BI_TMP.exists(),
    f"frames={_V_BI_COUNT}",
)

_V_TRIM = _V_InputImpl.VideoFromFile(
    str(_V_SRC), start_time=0.25, duration=0.25
).as_cropped(4, 8, 64, 32)
_V_TRIM_STREAM = MEDIA.VideoInputFrames(_V_TRIM)
_V_TRIM_FRAMES = list(_V_TRIM_STREAM.frames())
_V_TRIM_META = (
    _V_TRIM_STREAM.width, _V_TRIM_STREAM.height, _V_TRIM_STREAM.frame_count,
    _V_TRIM_STREAM.streamed, _V_TRIM_STREAM.audio_start, _V_TRIM_STREAM.audio_duration,
)
_V_TRIM_STREAM.close()
check(
    "VIDEO trim/crop 生效（尺寸取裁剪后、帧数未知、音频窗口跟随）",
    _V_TRIM_META[:4] == (64, 32, None, True) and _V_TRIM_META[4:] == (0.25, 0.25)
    and len(_V_TRIM_FRAMES) == 3
    and all(frame.shape == (32, 64, 4) for frame in _V_TRIM_FRAMES),
    f"{_V_TRIM_META} frames={len(_V_TRIM_FRAMES)}",
)

_V_MEM_TENSOR = torch.zeros(4, 48, 64, 3, dtype=torch.float32)
_V_MEM_TENSOR[..., 0] = 0.5
_V_MEM_VIDEO = _V_InputImpl.VideoFromComponents(
    _V_Components(images=_V_MEM_TENSOR, frame_rate=_V_Fraction(24, 1), audio=None)
)
_V_MEM_STREAM = MEDIA.VideoInputFrames(_V_MEM_VIDEO)
_V_MEM_FRAMES = list(_V_MEM_STREAM.frames())
_V_MEM_META = (
    _V_MEM_STREAM.streamed, _V_MEM_STREAM.width, _V_MEM_STREAM.height,
    _V_MEM_STREAM.fps, _V_MEM_STREAM.frame_count, _V_MEM_STREAM.has_audio,
)
_V_MEM_STREAM.close()
check(
    "VIDEOFromComponents 内存帧源回退（非流式、保留帧率与帧数）",
    _V_MEM_META[0] is False and _V_MEM_META[1:4] == (64, 48, 24.0)
    and _V_MEM_META[4:] == (4, False) and len(_V_MEM_FRAMES) == 4
    and _V_MEM_FRAMES[0].shape == (48, 64, 4)
    and abs(int(_V_MEM_FRAMES[0][0, 0, 0]) - 128) <= 1,
    str(_V_MEM_META),
)

expect_error(
    lambda: VIDEO._FrameSource(
        torch.zeros(1, 8, 8, 3), _V_VF, minimum=1, frame_count=0, label="测试"
    ),
    ValueError, "只能连接一个", "images 与 video 同时连接报错",
)
expect_error(
    lambda: VIDEO._FrameSource(None, None, minimum=1, frame_count=0, label="测试"),
    ValueError, "必须连接", "images 与 video 都未连接报错",
)
expect_error(
    lambda: MEDIA.VideoInputFrames("not-a-video"),
    MEDIA.MediaError, "VIDEO 对象", "非 VIDEO 对象报错",
)
_V_BAD = _V_SRC_DIR / "broken.mp4"
_V_BAD.write_bytes(b"not a real video \x00\x01" * 8)
expect_error(
    lambda: MEDIA.VideoInputFrames(_V_InputImpl.VideoFromFile(str(_V_BAD))),
    MEDIA.MediaError, "视频", "损坏视频探测报错",
)
check(
    "DLSSG 源帧率优先级：手动 > 视频源 > video_info > fps 参数",
    NDLSSG.resolve_source_fps(60.0, 24.0, {"source_fps": 25.5}, 12.0) == (60.0, "output_fps 手动")
    and NDLSSG.resolve_source_fps(0.0, 24.0, {"source_fps": 25.5}, 12.0) == (12.0, "视频源")
    and NDLSSG.resolve_source_fps(0.0, 24.0, None, 0.0) == (24.0, "fps 参数"),
)

# 节点端到端（假 worker / 假 DLSSG 会话 + 真 ffmpeg）
_prev_out_15 = MEDIA.output_directory
MEDIA.output_directory = lambda: _V_OUT_ROOT
VIDEO.DlssSession = _TestSession
NDLSSG.DlssgSession = _FakeSessionCtx
SESSION.ensure_supported = lambda layout: (_FAKE_GPU, _FAKE_BUNDLE)
write_reshade_log(rt, VALID_LOG)
os.environ["QG_FAKE_WORKER_MODE"] = "ok"
try:
    _v_cfg = SessionConfig(
        options=DlssOptions.create(upscaling_mode="2x（Performance）"),
        runtime_dir=str(rt),
    )
    _v_video, _v_status = run(
        "QG_DLSS5EnhanceVideo", images=None, video=_V_VF, settings=_v_cfg, fps=30.0,
        frame_count=0, audio=None, output_prefix="qg_video/src",
        encoder=MEDIA.ENCODER_X264, crf=20,
        verify_neural_rendering=False, release_vram=False,
    )
    _v_out = _V_OUT_ROOT / "qg_video" / "src_00001_.mp4"
    check(
        "视频增强 VIDEO 输入：流式处理 6 帧、采用源帧率、自动混入源音轨",
        _v_out.is_file() and _v_status is not None
        and "192x128" in _v_status and "6 帧 @ 12 fps" in _v_status
        and "音频已混入" in _v_status,
        _v_status,
    )
    if ffprobe_bin():
        _v_vinfo = probe_stream(_v_out, "v:0", "width,height,nb_read_frames,r_frame_rate", count=True)
        _v_ainfo = probe_stream(_v_out, "a:0", "codec_name,sample_rate")
        check(
            "视频增强 VIDEO 输出 6 帧 192x128 @12fps + 源音频",
            _v_vinfo is not None and _v_vinfo.get("nb_read_frames") == "6"
            and _v_vinfo.get("width") == "192" and _v_vinfo.get("height") == "128"
            and _v_vinfo.get("r_frame_rate") == "12/1"
            and _v_ainfo is not None and _v_ainfo.get("sample_rate") == "8000",
            f"{_v_vinfo} / {_v_ainfo}",
        )
    _v_video2, _v_status2 = run(
        "QG_DLSS5EnhanceVideo", images=None, video=_V_VF, settings=_v_cfg, fps=30.0,
        frame_count=2, audio=None, output_prefix="qg_video/src",
        encoder=MEDIA.ENCODER_X264, crf=20,
        verify_neural_rendering=False, release_vram=False,
    )
    check(
        "视频增强 VIDEO 输入 frame_count=2 只处理前 2 帧",
        "2 帧 @ 12 fps" in _v_status2, _v_status2,
    )
    _v_audio = {"waveform": torch.rand(1, 1, 16000) * 0.5, "sample_rate": 16000}
    _v_video3, _v_status3 = run(
        "QG_DLSS5EnhanceVideo", images=None, video=_V_VF, settings=_v_cfg, fps=30.0,
        frame_count=2, audio=_v_audio, output_prefix="qg_video/src",
        encoder=MEDIA.ENCODER_X264, crf=20,
        verify_neural_rendering=False, release_vram=False,
    )
    _v_out3 = _V_OUT_ROOT / "qg_video" / "src_00003_.mp4"
    if ffprobe_bin():
        _v_a3 = probe_stream(_v_out3, "a:0", "sample_rate")
        check(
            "视频增强 VIDEO 输入手动 audio 优先于源音轨",
            _v_a3 is not None and _v_a3.get("sample_rate") == "16000", str(_v_a3),
        )
    expect_error(
        lambda: run(
            "QG_DLSS5EnhanceVideo", images=torch.zeros(2, 64, 96, 3), video=_V_VF,
            settings=_v_cfg, verify_neural_rendering=False, release_vram=False,
        ),
        ValueError, "只能连接一个", "视频增强 images 与 video 同时连接报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5EnhanceVideo", images=None, video=None, settings=_v_cfg,
            verify_neural_rendering=False, release_vram=False,
        ),
        ValueError, "必须连接", "视频增强 images 与 video 都未连接报错",
    )

    _v_iv, _v_ist = run(
        "QG_DLSS5InterpolateFrames", images=None, video=_V_VF, fps=30.0,
        scene_change_threshold=0.32, flow_width=128, audio=None,
        output_prefix="qg_interp/src", encoder=MEDIA.ENCODER_X264, crf=20,
    )
    _v_iout = _V_OUT_ROOT / "qg_interp" / "src_00001_.mp4"
    check(
        "光流插帧 VIDEO 输入：6 → 11 帧 @ 24 fps、自动源帧率与音轨",
        _v_iout.is_file() and "6 → 11 帧 @ 24 fps（输入 12 fps ×2）" in _v_ist
        and "音频已混入" in _v_ist,
        _v_ist,
    )
    if ffprobe_bin():
        _v_iinfo = probe_stream(
            _v_iout, "v:0", "nb_read_frames,r_frame_rate,width,height", count=True
        )
        _v_iainfo = probe_stream(_v_iout, "a:0", "codec_name")
        check(
            "光流插帧 VIDEO 输出 11 帧 24fps 96x64 + AAC",
            _v_iinfo is not None and _v_iinfo.get("nb_read_frames") == "11"
            and _v_iinfo.get("r_frame_rate") == "24/1"
            and _v_iinfo.get("width") == "96" and _v_iinfo.get("height") == "64"
            and _v_iainfo is not None and _v_iainfo.get("codec_name") == "aac",
            f"{_v_iinfo} / {_v_iainfo}",
        )
    _v_iv2, _v_ist2 = run(
        "QG_DLSS5InterpolateFrames", images=None, video=_V_VF, fps=30.0,
        scene_change_threshold=0.32, flow_width=128, frame_count=4, audio=None,
        output_prefix="qg_interp/src", encoder=MEDIA.ENCODER_X264, crf=20,
    )
    check(
        "光流插帧 VIDEO 输入 frame_count=4 → 7 帧",
        "4 → 7 帧 @ 24 fps" in _v_ist2, _v_ist2,
    )

    _v_gv, _v_gst = run(
        "QG_DLSS5DLSSGInterpolate", images=None, video=_V_VF, video_info=None,
        output_fps=0.0, fps=30.0, guidance=GUIDE.GUIDANCE_OFF, depth_images=None,
        audio=None, output_prefix="qg_dlssg/src", scene_change_threshold=0.32,
        frame_count=0, encoder=MEDIA.ENCODER_X264, crf=20, dlssg_runtime_dir="",
    )
    _v_gout = _V_OUT_ROOT / "qg_dlssg" / "src_00001_.mp4"
    check(
        "DLSSG VIDEO 输入：6 → 12 帧 @ 24 fps（源 12 fps，来自视频源）+ 源音轨",
        _v_gout.is_file()
        and "6 → 12 帧 @ 24 fps（源 12 fps ×2，来自 视频源）" in _v_gst
        and "DLSSG 生成 5 帧" in _v_gst and "音频已混入" in _v_gst
        and _FakeSessionCtx.instances[-1].width == 96
        and _FakeSessionCtx.instances[-1].height == 64,
        _v_gst,
    )
    if ffprobe_bin():
        _v_ginfo = probe_stream(
            _v_gout, "v:0", "nb_read_frames,r_frame_rate,width,height", count=True
        )
        _v_gainfo = probe_stream(_v_gout, "a:0", "codec_name")
        check(
            "DLSSG VIDEO 输出 12 帧 24fps 96x64 + AAC",
            _v_ginfo is not None and _v_ginfo.get("nb_read_frames") == "12"
            and _v_ginfo.get("r_frame_rate") == "24/1"
            and _v_ginfo.get("width") == "96" and _v_ginfo.get("height") == "64"
            and _v_gainfo is not None and _v_gainfo.get("codec_name") == "aac",
            f"{_v_ginfo} / {_v_gainfo}",
        )
    _v_gv2, _v_gst2 = run(
        "QG_DLSS5DLSSGInterpolate", images=None, video=_V_VF, fps=30.0, audio=None,
        output_prefix="qg_dlssg/src", frame_count=3, encoder=MEDIA.ENCODER_X264, crf=20,
        dlssg_runtime_dir="",
    )
    check(
        "DLSSG VIDEO 输入 frame_count=3 → 6 帧",
        "3 → 6 帧 @ 24 fps" in _v_gst2, _v_gst2,
    )
    _v_gv3, _v_gst3 = run(
        "QG_DLSS5DLSSGInterpolate", images=None, video=_V_VF, output_fps=30.0,
        fps=24.0, audio=None, output_prefix="qg_dlssg/src", encoder=MEDIA.ENCODER_X264,
        crf=20, dlssg_runtime_dir="",
    )
    check(
        "DLSSG VIDEO 输入 output_fps 手动值优先于视频源帧率",
        "6 → 12 帧 @ 60 fps（源 30 fps ×2，来自 output_fps 手动）" in _v_gst3,
        _v_gst3,
    )
    expect_error(
        lambda: run(
            "QG_DLSS5DLSSGInterpolate", images=None, video=_V_VF, output_fps=130.0,
            audio=None, output_prefix="qg_dlssg/too_fast", encoder=MEDIA.ENCODER_X264,
            crf=20, dlssg_runtime_dir="",
        ),
        ValueError, "240", "DLSSG 输出帧率超过 240 报错",
    )
    _v_gflow, _v_gflow_st = run(
        "QG_DLSS5DLSSGInterpolate", images=None, video=_V_VF, fps=30.0,
        guidance=GUIDE.GUIDANCE_FLOW, flow_width=128,
        flow_backend=GUIDE.FLOW_BACKEND_DIS, audio=None,
        output_prefix="qg_dlssg/flow", encoder=MEDIA.ENCODER_X264, crf=20,
        dlssg_runtime_dir="",
    )
    check(
        "DLSSG VIDEO 输入带光流引导（DIS）逐帧运行",
        "6 → 12 帧 @ 24 fps" in _v_gflow_st
        and "光流后端 OpenCV DIS" in _v_gflow_st and "引导 flow" in _v_gflow_st,
        _v_gflow_st,
    )
    _v_depth_single = torch.full((1, 64, 96, 3), 0.5, dtype=torch.float32)
    _v_gdepth, _v_gdepth_st = run(
        "QG_DLSS5DLSSGInterpolate", images=None, video=_V_VF, fps=30.0,
        guidance=GUIDE.GUIDANCE_DEPTH, depth_images=_v_depth_single, audio=None,
        output_prefix="qg_dlssg/depth", encoder=MEDIA.ENCODER_X264, crf=20,
        dlssg_runtime_dir="",
    )
    check(
        "DLSSG VIDEO 输入深度引导（单帧深度共用）",
        "6 → 12 帧 @ 24 fps" in _v_gdepth_st and "引导 depth" in _v_gdepth_st,
        _v_gdepth_st,
    )
    expect_error(
        lambda: run(
            "QG_DLSS5DLSSGInterpolate", images=None, video=_V_VF, fps=30.0,
            guidance=GUIDE.GUIDANCE_DEPTH, depth_images=torch.zeros(2, 64, 96, 3),
            audio=None, output_prefix="qg_dlssg/depth", encoder=MEDIA.ENCODER_X264,
            crf=20, dlssg_runtime_dir="",
        ),
        ValueError, "depth_images 帧数不足", "DLSSG VIDEO 深度图少于视频帧数报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5DLSSGInterpolate", images=None, video=_V_TRIM, fps=30.0,
            guidance=GUIDE.GUIDANCE_DEPTH, depth_images=torch.zeros(2, 64, 96, 3),
            audio=None, output_prefix="qg_dlssg/depthtrim", encoder=MEDIA.ENCODER_X264,
            crf=20, dlssg_runtime_dir="",
        ),
        ValueError, "depth_images 帧数不足", "DLSSG VIDEO 帧数未知时逐帧深度越界报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5DLSSGInterpolate", images=torch.zeros(3, 64, 96, 3), video=_V_VF,
            audio=None, output_prefix="qg_dlssg/both", encoder=MEDIA.ENCODER_X264,
            crf=20, dlssg_runtime_dir="",
        ),
        ValueError, "只能连接一个", "DLSSG images 与 video 同时连接报错",
    )
finally:
    VIDEO.DlssSession = _V_ORIG_VIDEO_SESSION
    NDLSSG.DlssgSession = _V_ORIG_DLSSG_SESSION
    SESSION.ensure_supported = _V_ORIG_ENSURE
    MEDIA.output_directory = _prev_out_15
    clear_env()

if _ORIG_NVOF_DISABLE is None:
    os.environ.pop("QG_DLSS5_NVOF", None)
else:
    os.environ["QG_DLSS5_NVOF"] = _ORIG_NVOF_DISABLE

# ---------------------------------------------------------------- 16. DLSSG 3x/4x 多帧与 SR 视频超分
_V16_ORIG_DLSSG = NDLSSG.DlssgSession
_V16_ORIG_SR = NSR.SrSession
_V16_ORIG_OUT = MEDIA.output_directory
_V16_OUT_ROOT = TEMP_ROOT / "v010_out"
_V16_OUT_ROOT.mkdir(parents=True, exist_ok=True)
MEDIA.output_directory = lambda: _V16_OUT_ROOT

# ---- 16a. DLSSG 多帧倍率解析与会话参数
check(
    "DLSSG multi_frame 倍率解析（稳定键 2x~6x，兼容旧中文值）",
    NDLSSG.parse_multi_frame("2 倍") == 2 and NDLSSG.parse_multi_frame("3 倍") == 3
    and NDLSSG.parse_multi_frame("4 倍") == 4 and NDLSSG.parse_multi_frame("5 倍") == 5
    and NDLSSG.parse_multi_frame("6 倍") == 6 and NDLSSG.parse_multi_frame(" 3 倍 ") == 3
    and NDLSSG.parse_multi_frame("3x") == 3
    and NDLSSG.MULTI_FRAME_CHOICES == ("2x", "3x", "4x", "5x", "6x")
    and NDLSSG.MULTI_FRAME_FACTORS == {"2x": 2, "3x": 3, "4x": 4, "5x": 5, "6x": 6},
)
expect_error(
    lambda: NDLSSG.parse_multi_frame("7x"),
    ValueError, "生成倍率只能是", "DLSSG 非法 multi_frame 报错",
)
for _bad_multi in (1, True, "3x", 2.5):
    expect_error(
        lambda value=_bad_multi: DLSSG.DlssgSession(64, 64, multiplier=value),
        ValueError, "生成倍率", f"DLSSG 会话非法 multiplier={_bad_multi!r} 报错",
    )


class _FakeMultiDlssgSession:
    """支持 process_multi 的假多帧会话，按 MultiFrameIndex 线性插值。"""

    def __init__(self, multiplier: int, max_multiplier: int | None = None, *, multi_api: bool = True):
        self.multiplier = int(multiplier)
        self.multi_frame_max = self.multiplier - 1
        self.max_multiplier = int(max_multiplier or self.multiplier)
        self.resets = 0
        self.calls: list[int] = []
        self._prime = True
        self._prev = None
        if multi_api:
            self.process_multi = self._process_multi

    def _process_multi(self, rgba, motion=None, depth=None, count=None):
        requested = self.multi_frame_max if count is None else int(count)
        self.calls.append(requested)
        if self._prime:
            self._prime = False
            self._prev = rgba
            return []
        out = []
        for index in range(requested):
            alpha = (index + 1) / (requested + 1)
            middle = (
                self._prev[..., :3].astype(np.float32) * (1.0 - alpha)
                + rgba[..., :3].astype(np.float32) * alpha
            ).round().astype(np.uint8)
            frame = rgba.copy()
            frame[..., :3] = middle
            out.append(frame)
        self._prev = rgba
        return out

    def process(self, rgba, motion=None, depth=None):
        frames = self._process_multi(rgba, motion, depth, count=1)
        return frames[0] if frames else None

    def reset(self):
        self.resets += 1
        self._prime = True
        self._prev = None


def _dlssg_ramp_frames(count: int = 4) -> list[np.ndarray]:
    frames = []
    for index in range(count):
        frame = np.zeros((64, 64, 4), dtype=np.uint8)
        frame[..., 3] = 255
        frame[16:40, 4 + index * 6 : 22 + index * 6, :3] = 200
        frame[..., 0] = 20 + index * 30
        frames.append(frame)
    return frames


for _multiplier, _expect_gen, _expect_dup in ((3, 6, 2), (4, 9, 3)):
    _mseq = _dlssg_ramp_frames(4)
    _msess = _FakeMultiDlssgSession(_multiplier)
    _minterp = DLSSG.DlssgInterpolator(_msess, 0.32, multiplier=_multiplier)
    _mout: list[np.ndarray] = []
    for _frame in _mseq:
        _mout.extend(_minterp.push(_frame))
    _mout.extend(_minterp.finish())
    _expected_len = 4 * _multiplier
    check(
        f"DLSSG {_multiplier}x 序列 4 帧变 {_expected_len} 帧（中间帧 {_multiplier - 1} 个/对）",
        len(_mout) == _expected_len and _minterp.generated == _expect_gen
        and _minterp.duplicated == _expect_dup and _minterp.cuts == 0
        and _msess.calls.count(_multiplier - 1) == 4
        and np.array_equal(_mout[0], _mseq[0])
        and np.array_equal(_mout[_multiplier], _mseq[1]),
        f"len={len(_mout)} gen={_minterp.generated} dup={_minterp.duplicated} calls={_msess.calls}",
    )
    _middles = [int(_mout[i][0, 0, 0]) for i in range(1, _multiplier)]
    check(
        f"DLSSG {_multiplier}x 中间帧按 MultiFrameIndex 时间顺序递增",
        all(_middles[i] < _middles[i + 1] for i in range(len(_middles) - 1))
        and _middles[0] > int(_mseq[0][0, 0, 0])
        and _middles[-1] < int(_mseq[1][0, 0, 0]),
        f"f0={int(_mseq[0][0, 0, 0])} middles={_middles} f1={int(_mseq[1][0, 0, 0])}",
    )

_mcut_seq = [
    _dlssg_ramp_frames(2)[0], _dlssg_ramp_frames(2)[1],
    np.full((64, 64, 4), 255, dtype=np.uint8),
    np.full((64, 64, 4), 255, dtype=np.uint8),
]
_mcut_seq[3][16:40, 12:28, :3] = 0
_mcut_sess = _FakeMultiDlssgSession(3)
_mcut_interp = DLSSG.DlssgInterpolator(_mcut_sess, 0.32, multiplier=3)
_mcut_out: list[np.ndarray] = []
for _frame in _mcut_seq:
    _mcut_out.extend(_mcut_interp.push(_frame))
_mcut_out.extend(_mcut_interp.finish())
check(
    "DLSSG 3x 场景切换重置历史并重复前帧占位",
    _mcut_interp.cuts == 1 and _mcut_sess.resets == 1 and len(_mcut_out) == 12
    and np.array_equal(_mcut_out[3], _mcut_seq[1])
    and np.array_equal(_mcut_out[4], _mcut_seq[1])
    and np.array_equal(_mcut_out[6], _mcut_seq[2]),
    f"cuts={_mcut_interp.cuts} resets={_mcut_sess.resets} len={len(_mcut_out)}",
)
expect_error(
    lambda: DLSSG.DlssgInterpolator(_FakeMultiDlssgSession(4, max_multiplier=2), multiplier=4),
    ValueError, "仅支持最高 2x", "DLSSG 插值器超过会话倍率上限报错",
)
expect_error(
    lambda: DLSSG.DlssgInterpolator(_FakeMultiDlssgSession(3, multi_api=False), multiplier=3),
    ValueError, "不支持多帧生成", "DLSSG 无多帧导出时 3x 报错",
)

# ---- 16b. DLSSG 3x/4x 节点端到端（假会话 + 真 ffmpeg）
NDLSSG.DlssgSession = _FakeSessionCtx
try:
    _v16_dframes = torch.zeros(3, 64, 96, 3, dtype=torch.float32)
    for _i in range(3):
        _v16_dframes[_i, 10:40, 6 + _i * 10 : 30 + _i * 10] = 0.9
    for _multi, _expect_fps, _expect_frames in (("3x", 72.0, 9), ("4x", 96.0, 12)):
        _dv16, _ds16 = run(
            "QG_DLSS5DLSSGInterpolate", images=_v16_dframes, fps=24.0,
            multi_frame=_multi, encoder=MEDIA.ENCODER_X264, crf=20,
            output_prefix=f"qg_dlssg/v010_{_multi}", dlssg_runtime_dir="",
        )
        _info16 = MEDIA.probe_video(_V16_OUT_ROOT / f"qg_dlssg/v010_{_multi}_00001_.mp4")
        check(
            f"DLSSG 节点 {_multi} 端到端：3 → {_expect_frames} 帧 @ {_expect_fps:g} fps",
            _info16.frame_count == _expect_frames and abs(_info16.fps - _expect_fps) < 0.05
            and _info16.width == 96 and _info16.height == 64
            and f"×{int(_multi[0])}" in _ds16 and f"多帧生成 {_multi}" in _ds16
            and f"DLSSG 生成 {(3 - 1) * (int(_multi[0]) - 1)} 帧" in _ds16,
            f"{str(_info16)} | {_ds16}",
        )
    _N16_before = len(_FakeSessionCtx.instances)
    expect_error(
        lambda: run(
            "QG_DLSS5DLSSGInterpolate", images=_v16_dframes, output_fps=130.0,
            multi_frame="3x", encoder=MEDIA.ENCODER_X264,
            output_prefix="qg_dlssg/v010_overflow", dlssg_runtime_dir="",
        ),
        ValueError, "超出输出上限 240 fps", "DLSSG 3x 输出帧率超 240 报错",
    )
    check("DLSSG 3x 超帧率报错未创建会话", len(_FakeSessionCtx.instances) == _N16_before)
    expect_error(
        lambda: run(
            "QG_DLSS5DLSSGInterpolate", images=_v16_dframes, fps=24.0,
            multi_frame="7x", encoder=MEDIA.ENCODER_X264,
            output_prefix="qg_dlssg/v010_bad", dlssg_runtime_dir="",
        ),
        ValueError, "生成倍率只能是", "DLSSG 节点非法 multi_frame 报错",
    )
    _vv16, _vs16 = run(
        "QG_DLSS5DLSSGInterpolate", video=_V_VF, multi_frame="3x",
        encoder=MEDIA.ENCODER_X264, crf=20, output_prefix="qg_dlssg/v010_video",
        dlssg_runtime_dir="",
    )
    _vinfo16 = MEDIA.probe_video(_V16_OUT_ROOT / "qg_dlssg/v010_video_00001_.mp4")
    check(
        "DLSSG 3x VIDEO 输入：6 → 18 帧 @ 36 fps + 源音轨",
        _vinfo16.frame_count == 18 and abs(_vinfo16.fps - 36.0) < 0.05
        and _vinfo16.has_audio and _vinfo16.audio_codec == "aac"
        and "×3" in _vs16 and "来自 视频源" in _vs16 and "多帧生成 3x" in _vs16,
        f"{str(_vinfo16)} | {_vs16}",
    )
    _vf16, _fs16 = run(
        "QG_DLSS5DLSSGInterpolate", video=_V_VF, multi_frame="4x",
        guidance=GUIDE.GUIDANCE_FLOW, flow_backend=GUIDE.FLOW_BACKEND_DIS,
        encoder=MEDIA.ENCODER_X264, crf=20, output_prefix="qg_dlssg/v010_flow",
        dlssg_runtime_dir="",
    )
    _finfo16 = MEDIA.probe_video(_V16_OUT_ROOT / "qg_dlssg/v010_flow_00001_.mp4")
    check(
        "DLSSG 4x + 光流引导（DIS）端到端：6 → 24 帧 @ 48 fps",
        _finfo16.frame_count == 24 and abs(_finfo16.fps - 48.0) < 0.05
        and "×4" in _fs16 and "引导 flow" in _fs16
        and "光流后端 OpenCV DIS" in _fs16,
        f"{str(_finfo16)} | {_fs16}",
    )
finally:
    NDLSSG.DlssgSession = _V16_ORIG_DLSSG

# ---- 16c. SR 视频超分节点（假会话 + 真 ffmpeg）
check(
    "QG_DLSS5VideoSR 节点已注册",
    "QG_DLSS5VideoSR" in MAPPINGS
    and NAMES.get("QG_DLSS5VideoSR") == "QG DLSS5 视频超分（DLSS SR）"
    and "video" in {item.id for item in MAPPINGS["QG_DLSS5VideoSR"].define_schema().inputs},
)


class _FakeVideoSrSession:
    instances: list["_FakeVideoSrSession"] = []

    def __init__(self, width, height, out_width, out_height, *, runtime_dir=None, bridge=None):
        self.width = int(width)
        self.height = int(height)
        self.out_width = int(out_width)
        self.out_height = int(out_height)
        self.runtime_dir = runtime_dir
        self.bridge_path = Path(bridge or "fake_qg_dlss_sr_native.dll")
        self.runtime_version = "310.8.0.0"
        self.resets = 0
        self.processed = 0
        self.calls: list[tuple[object, object]] = []
        _FakeVideoSrSession.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def reset(self):
        self.resets += 1

    def process(self, rgba, motion=None, depth=None):
        self.processed += 1
        self.calls.append((motion, depth))
        out = np.empty((self.out_height, self.out_width, 4), dtype=np.uint8)
        fy = self.out_height // self.height
        fx = self.out_width // self.width
        out[..., :3] = rgba[..., :3].repeat(fy, axis=0).repeat(fx, axis=1)
        out[..., 3] = 255
        return out


NSR.SrSession = _FakeVideoSrSession
try:
    _sr16_frames = torch.zeros(3, 32, 48, 3, dtype=torch.float32)
    for _i in range(3):
        _sr16_frames[_i, 6:20, 6 + _i * 8 : 18 + _i * 8] = 0.85
    _sv16, _ss16 = run(
        "QG_DLSS5VideoSR", images=_sr16_frames, scale="2x", fps=15.0,
        output_prefix="qg_video_sr/v16_2x", encoder=MEDIA.ENCODER_X264, crf=20,
        sr_runtime_dir="",
    )
    _si16 = MEDIA.probe_video(_V16_OUT_ROOT / "qg_video_sr/v16_2x_00001_.mp4")
    _sess16 = _FakeVideoSrSession.instances[-1]
    check(
        "视频超分 images 2x：3 帧 48x32 → 96x64 @15fps（默认连续时序）",
        _si16.frame_count == 3 and abs(_si16.fps - 15.0) < 0.05
        and _si16.width == 96 and _si16.height == 64
        and _sess16.processed == 3 and _sess16.resets == 0
        and "3 帧 | 48x32 → 96x64（2x）@ 15 fps" in _ss16
        and "连续视频帧" in _ss16 and "预设 M" in _ss16
        and "运行库 310.8.0.0" in _ss16,
        f"{str(_si16)} | {_ss16}",
    )
    _sv16_4, _ss16_4 = run(
        "QG_DLSS5VideoSR", images=_sr16_frames, scale="4x", fps=15.0,
        temporal=False, output_prefix="qg_video_sr/v16_4x",
        encoder=MEDIA.ENCODER_X264, crf=20, sr_runtime_dir="",
    )
    _si16_4 = MEDIA.probe_video(_V16_OUT_ROOT / "qg_video_sr/v16_4x_00001_.mp4")
    _sess16_4 = _FakeVideoSrSession.instances[-1]
    check(
        "视频超分 4x + 逐帧独立：3 帧 48x32 → 192x128 @15fps，每帧重置",
        _si16_4.frame_count == 3 and _si16_4.width == 192 and _si16_4.height == 128
        and _sess16_4.resets == 3 and "逐帧独立" in _ss16_4 and "预设 L" in _ss16_4,
        f"{str(_si16_4)} | {_ss16_4}",
    )
    _sv16_v, _ss16_v = run(
        "QG_DLSS5VideoSR", video=_V_VF, scale="2x",
        output_prefix="qg_video_sr/v16_video", encoder=MEDIA.ENCODER_X264,
        crf=20, sr_runtime_dir="",
    )
    _si16_v = MEDIA.probe_video(_V16_OUT_ROOT / "qg_video_sr/v16_video_00001_.mp4")
    check(
        "视频超分 VIDEO 输入：6 帧 96x64 → 192x128 @12fps + 源音轨",
        _si16_v.frame_count == 6 and abs(_si16_v.fps - 12.0) < 0.05
        and _si16_v.width == 192 and _si16_v.height == 128
        and _si16_v.has_audio and _si16_v.audio_codec == "aac"
        and "@ 12 fps" in _ss16_v and "音频已混入" in _ss16_v,
        f"{str(_si16_v)} | {_ss16_v}",
    )
    _audio16 = {"waveform": torch.zeros(1, 1, 8000) + 0.2, "sample_rate": 16000}
    _sv16_a, _ss16_a = run(
        "QG_DLSS5VideoSR", video=_V_VF, scale="2x", frame_count=3, audio=_audio16,
        output_prefix="qg_video_sr/v16_audio", encoder=MEDIA.ENCODER_X264,
        crf=20, sr_runtime_dir="",
    )
    _si16_a = MEDIA.probe_video(_V16_OUT_ROOT / "qg_video_sr/v16_audio_00001_.mp4")
    _sia16 = probe_stream(
        _V16_OUT_ROOT / "qg_video_sr/v16_audio_00001_.mp4", "a:0", "codec_name,sample_rate"
    )
    check(
        "视频超分 frame_count=3 + 手动 audio 优先",
        _si16_a.frame_count == 3 and _sia16["sample_rate"] == "16000"
        and "3 帧" in _ss16_a,
        f"{str(_si16_a)} / {_sia16}",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5VideoSR", images=_sr16_frames, video=_V_VF,
            output_prefix="qg_video_sr/v16_both", sr_runtime_dir="",
        ),
        ValueError, "只能连接一个", "视频超分 images 与 video 同时连接报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5VideoSR", output_prefix="qg_video_sr/v16_none", sr_runtime_dir="",
        ),
        ValueError, "必须连接 images 或 video", "视频超分 images/video 都未连接报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5VideoSR", images=torch.zeros(1, 5000, 5000, 3), scale="4x",
            output_prefix="qg_video_sr/v16_huge", sr_runtime_dir="",
        ),
        ValueError, "超出上限", "视频超分输出尺寸超过 16384 报错",
    )
    expect_error(
        lambda: run(
            "QG_DLSS5VideoSR", images=_sr16_frames, scale="2x",
            guidance=GUIDE.GUIDANCE_FLOW, temporal=False,
            output_prefix="qg_video_sr/v16_flow_notemporal", sr_runtime_dir="",
        ),
        ValueError, "需要开启 temporal", "视频超分光流引导未开 temporal 报错",
    )
    _sv16_f, _ss16_f = run(
        "QG_DLSS5VideoSR", images=_sr16_frames, scale="2x",
        guidance=GUIDE.GUIDANCE_FLOW, flow_backend=GUIDE.FLOW_BACKEND_DIS,
        output_prefix="qg_video_sr/v16_flow", encoder=MEDIA.ENCODER_X264,
        crf=20, sr_runtime_dir="",
    )
    _sf_sess = _FakeVideoSrSession.instances[-1]
    check(
        "视频超分光流引导（DIS）：首帧无 motion、后续帧传入 float16 motion",
        MEDIA.probe_video(_V16_OUT_ROOT / "qg_video_sr/v16_flow_00001_.mp4").frame_count == 3
        and _sf_sess.calls[0][0] is None
        and all(m is not None and m.dtype == np.float16 for m, _ in _sf_sess.calls[1:])
        and "引导 flow" in _ss16_f and "光流后端 OpenCV DIS" in _ss16_f,
        _ss16_f,
    )
    _depth16 = torch.full((1, 32, 48, 3), 0.7, dtype=torch.float32)
    _sv16_d, _ss16_d = run(
        "QG_DLSS5VideoSR", images=_sr16_frames, scale="2x",
        guidance=GUIDE.GUIDANCE_DEPTH, depth_images=_depth16,
        output_prefix="qg_video_sr/v16_depth", encoder=MEDIA.ENCODER_X264,
        crf=20, sr_runtime_dir="",
    )
    _sd_sess = _FakeVideoSrSession.instances[-1]
    check(
        "视频超分深度引导（单帧深度共用）",
        MEDIA.probe_video(_V16_OUT_ROOT / "qg_video_sr/v16_depth_00001_.mp4").frame_count == 3
        and all(d is not None and d.shape == (32, 48) and d.dtype == np.float32
                for _, d in _sd_sess.calls)
        and "引导 depth" in _ss16_d,
        _ss16_d,
    )
    expect_error(
        lambda: run(
            "QG_DLSS5VideoSR", images=_sr16_frames, scale="2x",
            guidance=GUIDE.GUIDANCE_DEPTH,
            depth_images=torch.zeros(2, 32, 48, 3),
            output_prefix="qg_video_sr/v16_depth_bad", sr_runtime_dir="",
        ),
        ValueError, "depth_images 帧数不足", "视频超分深度图帧数不足报错",
    )
finally:
    NSR.SrSession = _V16_ORIG_SR
    MEDIA.output_directory = _V16_ORIG_OUT
    clear_env()

# ---------------------------------------------------------------- 17. v0.11 优化项
_V17_OUT_ROOT = TEMP_ROOT / "v011_out"
_V17_OUT_ROOT.mkdir(parents=True, exist_ok=True)
_V17_ORIG_OUT = MEDIA.output_directory
_V17_ORIG_DLSSG = NDLSSG.DlssgSession
_V17_ORIG_NVOF = GUIDE.NvofMotionEstimator
_V17_ORIG_CREATE_MOTION = NDLSSG.create_motion_estimator
MEDIA.output_directory = lambda: _V17_OUT_ROOT

# ---- 17a. 三个节点的 NVOFA 可选参数 Schema
_sch_v = MAPPINGS["QG_DLSS5VideoSR"].define_schema()
_VIN = {item.id: item for item in _sch_v.inputs}
check(
    "视频超分节点 Schema 含 NVOFA 档位与时域提示",
    "flow_perf" in _VIN and "temporal_hints" in _VIN
    and _VIN["flow_perf"].default == GUIDE.NVOF_PERF_DEFAULT
    and list(_VIN["flow_perf"].options) == list(GUIDE.NVOF_PERF_CHOICES)
    and _VIN["flow_perf"].advanced is True
    and _VIN["temporal_hints"].default is False
    and _VIN["temporal_hints"].advanced is True,
    f"keys={list(_VIN)}",
)
check(
    "NVOFA 档位常量与参数校验",
    GUIDE.NVOF_PERF_CHOICES == ("balanced", "quality", "fast")
    and GUIDE.NVOF_PERF_DEFAULT == "balanced"
    and GUIDE.parse_nvof_perf("快速") == "fast" and GUIDE.parse_nvof_perf("fast") == "fast"
    and GUIDE.parse_nvof_perf("balanced") == "balanced",
    str(GUIDE.NVOF_PERF_CHOICES),
)
expect_error(
    lambda: GUIDE.NvofMotionEstimator(64, 64, perf="ultra"),
    ValueError, "性能档位", "NVOFA 非法性能档位报错",
)


# ---- 17b. NVOFA 性能档位/时域提示透传与 reset 转发（假 NVOFA）
class _FakeNvofEstimator:
    backend_label = "NVOFA"

    def __init__(self, width, height, **kwargs):
        self.width = width
        self.height = height
        self.kwargs = kwargs
        self.info = "nvof=2.0, temporal=off, cost=off"
        self.resets = 0

    def estimate(self, current, previous):
        return np.zeros((self.height, self.width, 2), dtype=np.float16)

    def reset(self):
        self.resets += 1

    def close(self):
        pass


GUIDE.NvofMotionEstimator = _FakeNvofEstimator
try:
    _est17 = GUIDE.create_motion_estimator(
        64, 96, backend=GUIDE.FLOW_BACKEND_NVOF,
        flow_perf="fast", temporal_hints=True,
    )
    check(
        "create_motion_estimator 透传 flow_perf/temporal_hints",
        _est17._nvof.kwargs.get("perf") == "fast"
        and _est17._nvof.kwargs.get("temporal_hints") is True
        and _est17.backend_label == "NVOFA",
        str(_est17._nvof.kwargs),
    )
    _est17.reset()
    check("FlowEstimator.reset 转发到 NVOFA", _est17._nvof.resets == 1)
    _est17.close()
finally:
    GUIDE.NvofMotionEstimator = _V17_ORIG_NVOF


# ---- 17c. 6x 多帧端到端 + 时域提示场景切换重置
class _FakeTemporalMotion:
    backend_label = "NVOFA"

    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs
        self.estimates = 0
        self.resets = 0

    def estimate(self, current, previous):
        self.estimates += 1
        return np.zeros((current.shape[0], current.shape[1], 2), dtype=np.float16)

    def reset(self):
        self.resets += 1

    def close(self):
        pass


_FAKE_MOTION17: _FakeTemporalMotion | None = None
NDLSSG.DlssgSession = _FakeSessionCtx


def _create_fake_temporal_motion(*args, **kwargs):
    global _FAKE_MOTION17
    _FAKE_MOTION17 = _FakeTemporalMotion(*args, **kwargs)
    return _FAKE_MOTION17


NDLSSG.create_motion_estimator = _create_fake_temporal_motion
try:
    _v17_frames = torch.zeros(3, 64, 96, 3, dtype=torch.float32)
    _v17_frames[1] = 1.0  # 与首帧灰度差 1.0 > 默认阈值 0.32，触发场景切换
    _v17_frames[2] = 1.0
    _dv17, _ds17 = run(
        "QG_DLSS5DLSSGInterpolate", images=_v17_frames, fps=24.0,
        multi_frame="6x", guidance=GUIDE.GUIDANCE_FLOW,
        flow_perf="fast", temporal_hints=True,
        encoder=MEDIA.ENCODER_X264, crf=20,
        output_prefix="qg_dlssg/v011_6x", dlssg_runtime_dir="",
    )
    _info17 = MEDIA.probe_video(_V17_OUT_ROOT / "qg_dlssg/v011_6x_00001_.mp4")
    check(
        "DLSSG 节点 6x 端到端：3 → 18 帧 @ 144 fps",
        _info17.frame_count == 18 and abs(_info17.fps - 144.0) < 0.1
        and "×6" in _ds17 and "多帧生成 6x，驱动上限 6x" in _ds17
        and "光流后端 NVOFA（fast，时域提示开）" in _ds17,
        f"{str(_info17)} | {_ds17}",
    )
    check(
        "时域提示开启时场景切换重置光流历史并透传档位",
        _FAKE_MOTION17 is not None
        and _FAKE_MOTION17.kwargs.get("flow_perf") == "fast"
        and _FAKE_MOTION17.kwargs.get("temporal_hints") is True
        and _FAKE_MOTION17.resets >= 1
        and _FAKE_MOTION17.estimates >= 2,
        str(None if _FAKE_MOTION17 is None else (
            _FAKE_MOTION17.kwargs, _FAKE_MOTION17.resets, _FAKE_MOTION17.estimates
        )),
    )
    _sess17 = _FakeSessionCtx.instances[-1]
    check(
        "6x 会话按多帧接口运行",
        _sess17.multiplier == 6 and _sess17.multi_frame_max == 5
        and len(_sess17.calls) >= 2,
        f"multiplier={_sess17.multiplier} calls={len(_sess17.calls)}",
    )
finally:
    NDLSSG.DlssgSession = _V17_ORIG_DLSSG
    NDLSSG.create_motion_estimator = _V17_ORIG_CREATE_MOTION
    MEDIA.output_directory = _V17_ORIG_OUT
    clear_env()

# ---------------------------------------------------------------- 18. v0.12 无损中转（消除多节点 MP4 有损累积）
import gc  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from comfy_api.latest import io as _CIO  # noqa: E402
from comfy_api.latest._input_impl import VideoFromFile  # noqa: E402
from comfy_api.latest._util import VideoCodec, VideoContainer  # noqa: E402

_V18_OUT_ROOT = TEMP_ROOT / "v012_out"
_V18_OUT_ROOT.mkdir(parents=True, exist_ok=True)
_V18_INTER_ROOT = MEDIA.intermediate_directory()
_V18_ORIG_OUT = MEDIA.output_directory
_V18_NO_HIDDEN = object()
_V18_ORIG_HIDDEN = {
    node_id: getattr(MAPPINGS[node_id], "hidden", _V18_NO_HIDDEN)
    for node_id in VIDEO.VIDEO_NODE_IDS
}
MEDIA.output_directory = lambda: _V18_OUT_ROOT

# ---- 18a. 图感知判定与 Schema
_V18_PROMPT = {
    "1": {"class_type": "QG_DLSS5DLSSGInterpolate", "inputs": {"video": ["0", 0]}},
    "2": {"class_type": "QG_DLSS5VideoSR", "inputs": {"images": ["1", 0]}},
    "3": {"class_type": "SaveVideo", "inputs": {"video": ["2", 0]}},
}
check(
    "下游是 QG 视频节点时启用无损中转",
    MEDIA.has_downstream_video_node(_V18_PROMPT, "1", VIDEO.VIDEO_NODE_IDS)
    and not MEDIA.has_downstream_video_node(_V18_PROMPT, "2", VIDEO.VIDEO_NODE_IDS),
)
check(
    "缺少 prompt / unique_id 时保持终端 H.264 行为",
    not MEDIA.has_downstream_video_node(None, "1", VIDEO.VIDEO_NODE_IDS)
    and not MEDIA.has_downstream_video_node(_V18_PROMPT, None, VIDEO.VIDEO_NODE_IDS)
    and not MEDIA.has_downstream_video_node({}, "1", VIDEO.VIDEO_NODE_IDS),
)
check(
    "字符串形式输入引用也能识别下游",
    MEDIA.has_downstream_video_node(
        {"2": {"class_type": "QG_DLSS5EnhanceVideo", "inputs": {"video": "1"}}},
        "1", VIDEO.VIDEO_NODE_IDS,
    ),
    "video='1'",
)
check(
    "四个 VIDEO 节点均声明 prompt/unique_id hidden",
    all(
        set(getattr(MAPPINGS[n].define_schema(), "hidden", []))
        >= {_CIO.Hidden.prompt, _CIO.Hidden.unique_id}
        for n in sorted(VIDEO.VIDEO_NODE_IDS)
    ),
    str(sorted(VIDEO.VIDEO_NODE_IDS)),
)

# ---- 18b. FFV1 无损中转逐像素一致（含奇数尺寸与音频）
_V18_W, _V18_H = 65, 49  # 奇数尺寸：FFV1 bgr0 无需 pad，无损能力优于 yuv420p 终稿
_rng18 = np.random.default_rng(18)
_V18_FRAMES = [
    _rng18.integers(0, 256, (_V18_H, _V18_W, 3), dtype=np.uint8)
    for _ in range(4)
]
_V18_LOSSLESS = _V18_INTER_ROOT / "qg_p3_unit_lossless.mkv"
_V18_H264 = _V18_OUT_ROOT / "qg_p3_unit_h264.mp4"
try:
    with MEDIA.VideoWriter(
        path=_V18_LOSSLESS, width=_V18_W, height=_V18_H, fps=12.0,
        intermediate=True,
        audio={"waveform": torch.zeros(1, 2, 4800), "sample_rate": 48000},
    ) as _w18:
        for _f in _V18_FRAMES:
            _w18.write(_f)
    with MEDIA.VideoWriter(
        path=_V18_H264, width=_V18_W, height=_V18_H, fps=12.0,
        encoder=MEDIA.ENCODER_X264, crf=16,
    ) as _w18b:
        for _f in _V18_FRAMES:
            _w18b.write(_f)
    _info18 = MEDIA.probe_video(_V18_LOSSLESS)
    check(
        "无损中转写出 FFV1 MKV（奇数尺寸原样、无 pad、PCM 音轨）",
        _info18.codec == "ffv1" and _info18.width == _V18_W
        and _info18.height == _V18_H and abs(_info18.fps - 12.0) < 0.05
        and _info18.has_audio and _info18.audio_codec == "pcm_s16le",
        str(_info18),
    )
    with MEDIA.VideoReader(_V18_LOSSLESS) as _rd18:
        _dec18 = [np.array(_fr)[..., :3] for _fr in _rd18]
    check(
        "FFV1 中转逐像素无损（对比原 RGB 帧）",
        len(_dec18) == len(_V18_FRAMES)
        and all(np.array_equal(a, b) for a, b in zip(_V18_FRAMES, _dec18)),
    )
    with MEDIA.VideoReader(_V18_H264) as _rd18b:
        _dec18b = [np.array(_fr)[..., :3] for _fr in _rd18b]
    check(
        "H.264 终稿为有损（验证中转必要性与 pad 行为）",
        len(_dec18b) == len(_V18_FRAMES)
        and any(not np.array_equal(a, b) for a, b in zip(_V18_FRAMES, _dec18b)),
    )
    # 模拟 SaveVideo：FFV1 MKV 转码为 H.264 MP4，不重编码则音频/画面会保持 FFV1
    _final18 = _V18_OUT_ROOT / "qg_p3_final_from_lossless.mp4"
    VideoFromFile(str(_V18_LOSSLESS)).save_to(
        str(_final18), format=VideoContainer.MP4, codec=VideoCodec.AUTO
    )
    _info18f = MEDIA.probe_video(_final18)
    check(
        "SaveVideo 风格转码：FFV1 中转 → H.264 MP4 终稿（yuv420p 偶数对齐、音频转 AAC）",
        _info18f.codec == "h264" and _info18f.width == _V18_W - 1
        and _info18f.height == _V18_H - 1 and _info18f.has_audio
        and _info18f.audio_codec == "aac" and _info18f.frame_count == 4,
        str(_info18f),
    )
finally:
    _V18_LOSSLESS.unlink(missing_ok=True)

# ---- 18c. weakref 自动回收中转文件
_V18_GC = MEDIA.allocate_intermediate_path()
_V18_GC.write_bytes(b"dummy")
_V18_OBJ = VideoFromFile(str(_V18_GC))
MEDIA.attach_intermediate_cleanup(_V18_OBJ, _V18_GC)
del _V18_OBJ
gc.collect()
check("VIDEO 对象释放后自动删除中转文件", not _V18_GC.exists())

# ---- 18d. 两节点串联端到端（假会话 + 真 ffmpeg）：上游无损、下游终点 H.264
NDLSSG.DlssgSession = _FakeSessionCtx
NSR.SrSession = _FakeVideoSrSession
try:
    for _node_id, _uid in (
        ("QG_DLSS5DLSSGInterpolate", "1"), ("QG_DLSS5VideoSR", "2")
    ):
        setattr(
            MAPPINGS[_node_id], "hidden",
            SimpleNamespace(prompt=_V18_PROMPT, unique_id=_uid),
        )
    _v18_frames = torch.zeros(3, 48, 64, 3, dtype=torch.float32)
    for _i in range(3):
        _v18_frames[_i, 8:36, 4 + _i * 12 : 28 + _i * 12] = 0.85
    _video18, _status18 = run(
        "QG_DLSS5DLSSGInterpolate", images=_v18_frames, fps=24.0,
        multi_frame="3x", encoder=MEDIA.ENCODER_X264, crf=20,
        output_prefix="qg_dlssg/v012_mid", dlssg_runtime_dir="",
    )
    _mid_path18 = Path(_video18.get_stream_source())
    _mid_info18 = MEDIA.probe_video(_mid_path18)
    check(
        "上游 DLSSG 节点输出 FFV1 无损中转而非 output 目录 MP4",
        _mid_path18.parent == _V18_INTER_ROOT and _mid_path18.suffix == ".mkv"
        and _mid_info18.codec == "ffv1" and abs(_mid_info18.fps - 72.0) < 0.1
        and "无损中转 FFV1" in _status18,
        f"{_mid_path18.name} | {str(_mid_info18)} | {_status18[-90:]}",
    )
    _final_video18, _final_status18 = run(
        "QG_DLSS5VideoSR", video=_video18, scale="2x", fps=0.0,
        guidance=GUIDE.GUIDANCE_OFF, temporal=True,
        encoder=MEDIA.ENCODER_X264, crf=18,
        output_prefix="qg_video_sr/v012_final", sr_runtime_dir="",
    )
    _final_path18 = Path(_final_video18.get_stream_source())
    _final_info18 = MEDIA.probe_video(_final_path18)
    check(
        "下游 VideoSR 消费无损中转并输出 H.264 终稿（仅一次有损编码）",
        _V18_OUT_ROOT in _final_path18.parents and _final_path18.suffix == ".mp4"
        and _final_info18.codec == "h264"
        and _final_info18.width == 128 and _final_info18.height == 96
        and abs(_final_info18.fps - 72.0) < 0.1
        and "无损中转" not in _final_status18,
        f"{_final_path18.name} | {str(_final_info18)} | {_final_status18[-90:]}",
    )
    _mid_str18 = str(_mid_path18)
    del _video18, _final_video18
    gc.collect()
    check("串联结束后无损中转文件已自动回收", not Path(_mid_str18).exists())
finally:
    NDLSSG.DlssgSession = _V17_ORIG_DLSSG
    NSR.SrSession = _V16_ORIG_SR
    for _node_id, _orig in _V18_ORIG_HIDDEN.items():
        if _orig is _V18_NO_HIDDEN:
            if hasattr(MAPPINGS[_node_id], "hidden"):
                delattr(MAPPINGS[_node_id], "hidden")
        else:
            setattr(MAPPINGS[_node_id], "hidden", _orig)
    MEDIA.output_directory = _V18_ORIG_OUT
    clear_env()

# ---------------------------------------------------------------- 19. 节点与端口全中文显示名
import re as _re

_cn = _re.compile(r"[\u4e00-\u9fff]")
_schemas19 = {nid: cls.define_schema() for nid, cls in N.NODE_CLASS_MAPPINGS.items()}
check(
    "7 个节点标题均为中文显示名",
    len(_schemas19) == 7 and all(_cn.search(s.display_name or "") for s in _schemas19.values()),
    "、".join(s.display_name or "" for s in _schemas19.values()),
)
_ports19 = [
    (nid, getattr(p, "id", ""), p.display_name or "")
    for nid, s in _schemas19.items()
    for p in list(getattr(s, "inputs", [])) + list(getattr(s, "outputs", []))
]
check(
    "全部输入/输出端口均带中文 display_name（API id 不变）",
    len(_ports19) >= 90 and all(_cn.search(d) for _, _, d in _ports19),
    f"{len(_ports19)} 个端口，缺失: " + ", ".join(f"{nid}.{pid}" for nid, pid, d in _ports19 if not _cn.search(d)),
)

# ---------------------------------------------------------------- 20. 随 ComfyUI 语言切换中英文
import json as _json

_stable_keys = {
    "multi_frame": {"2x", "3x", "4x", "5x", "6x"},
    "scale": {"2x", "4x"},
    "upscaling_mode": {"1x", "1.5x", "1.724x", "2x", "3x"},
    "nr_preset": {"default", "preset_1", "preset_2", "preset_3"},
    "nr_style": {"default", "natural", "cinematic"},
    "dlss_model_preset": {"default", "j", "k", "l", "m"},
    "motion": {"auto", "flow", "off"},
    "encoder": {"auto", "nvenc", "x264"},
    "guidance": {"off", "flow", "depth", "flow_depth"},
    "flow_backend": {"auto", "nvof", "dis"},
    "flow_perf": {"balanced", "quality", "fast"},
}
_combo_options = [
    (nid, item.id, opt)
    for nid, s in _schemas19.items()
    for item in s.inputs
    if getattr(item, "io_type", None) == "COMBO" or "options" in getattr(item, "as_dict", lambda: {})()
    for opt in (item.as_dict().get("options") or [])
]
check(
    "全部下拉选项值为稳定内部键（与显示语言解耦）",
    len(_combo_options) >= 40
    and all(str(o) in _stable_keys.get(pid, set()) for _, pid, o in _combo_options),
    f"{len(_combo_options)} 个选项，非稳定键: "
    + ", ".join(f"{nid}.{pid}={o}" for nid, pid, o in _combo_options if str(o) not in _stable_keys.get(pid, set())),
)
check(
    "旧版中文/英文标签仍可解析（存量脚本与工作流兼容）",
    NDLSSG.parse_multi_frame("3 倍") == 3
    and NSR.parse_scale("4 倍") == 4
    and GUIDE.parse_guidance("光流 + 深度") == (True, True)
    and GUIDE.parse_flow_backend("OpenCV DIS") == "dis"
    and GUIDE.parse_nvof_perf("快速") == "fast"
    and resolve_upscaling("2x（Performance）")[0] == 2.0
    and MEDIA.choose_encoder("硬件编码")[0] == MEDIA.ENCODER_NVENC
    and DlssOptions.create(nr_style="Cinematic", dlss_model_preset="L").native()["style"] == 2,
)

_locales = {}
for _lang in ("en", "zh"):
    _locale_path = os.path.join(ROOT, "locales", _lang, "main.json")
    _locales[_lang] = _json.load(open(_locale_path, encoding="utf-8")) if os.path.isfile(_locale_path) else {}
for _lang, _want_cn in (("en", False), ("zh", True)):
    _node_defs = _locales[_lang].get("nodeDefs", {})
    _missing = []
    for _nid, _schema in _schemas19.items():
        _def = _node_defs.get(_nid, {})
        if not _def.get("display_name") or not _def.get("description"):
            _missing.append(f"{_nid}.header")
        for _section, _items in (("inputs", _schema.inputs), ("outputs", _schema.outputs)):
            for _idx, _item in enumerate(_items):
                _key = _item.id if _section == "inputs" else str(_idx)
                _slot = _def.get(_section, {}).get(_key, {})
                _name = _slot.get("name", "")
                if _want_cn:
                    if _name != _item.display_name:
                        _missing.append(f"{_nid}.{_section}.{_key}.name")
                elif not _name or _cn.search(_name):
                    _missing.append(f"{_nid}.{_section}.{_key}.name")
                if getattr(_item, "tooltip", None):
                    _tip = _slot.get("tooltip", "")
                    if not _tip or (_want_cn and not _cn.search(_tip)) or (not _want_cn and _cn.search(_tip)):
                        _missing.append(f"{_nid}.{_section}.{_key}.tooltip")
    check(
        f"locales/{_lang}/main.json 覆盖 7 个节点、99 个端口与 tooltip",
        set(_node_defs) == set(_schemas19) and not _missing,
        f"节点 {len(_node_defs)} 个，缺失: " + ", ".join(_missing[:10]),
    )
    _all_text = _json.dumps(_node_defs, ensure_ascii=False)
    check(
        f"locales/{_lang} 显示语言为{'中文' if _want_cn else '英文'}",
        (bool(_cn.search(_all_text)) if _want_cn else not _cn.search(_all_text)),
    )

import qg_dlss5.settings as _settings

check(
    "存量历史标签可解析（含全角/半角括号与大小写变体）",
    resolve_upscaling("1x (DLAA / 原生)")[0] == 1.0
    and resolve_upscaling("1x（DLAA / 原生）")[0] == 1.0
    and resolve_upscaling("1X (DLAA / 原生)")[0] == 1.0
    and DlssOptions.create(nr_preset="Default", nr_style="natural", dlss_model_preset="j").native()["style"] == 1
    and _settings.MOTION_LEGACY["自动"] == "auto",
)

_js_text = open(os.path.join(ROOT, "js", "qg_dlss5_widgets.js"), encoding="utf-8").read()
check(
    "前端按语言映射全部稳定选项，且仅将历史标签迁移为稳定键",
    "getOptionLabel" in _js_text
    and "document.documentElement.lang" in _js_text
    and "function migrateLegacyValues" in _js_text
    and "canonicalKey(widget.name, widget.value)" in _js_text
    and "migrateLegacyValues(node);" in _js_text
    and "function normalizeOptionText" in _js_text
    and "loadedGraphNode(node)" in _js_text
    and all(
        len(_re.findall(rf"[\"']?{_re.escape(key)}[\"']?\s*:", _js_text)) >= 2
        for keys in _stable_keys.values()
        for key in keys
    ),
    f"稳定键 {sum(len(v) for v in _stable_keys.values())} 个",
)

# ---------------------------------------------------------------- 汇总
failed = [name for name, ok, _ in CHECKS if not ok]
print(
    f"\n合计 {len(CHECKS)} 项，通过 {len(CHECKS) - len(failed)} 项，失败 {len(failed)} 项",
    flush=True,
)
for name in failed:
    print("  FAIL: " + name, flush=True)
raise SystemExit(1 if failed else 0)
