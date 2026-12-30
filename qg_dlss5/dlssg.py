# -*- coding: utf-8 -*-
"""NVIDIA DLSSG（Frame Generation，Feature 11）原生插帧。

分三层：
1. 运行时定位：桥接 DLL（优先插件自带的 native/qg_dlssg_native.dll，缺失时可回退
   旧版 native/te_dlssg_native.dll）与 NVIDIA 的 nvngx_dlssg.dll；
2. 会话 DlssgSession：通过 ctypes 调用桥接 DLL，逐帧提交 RGBA 帧并取回生成的中间帧
   （2x：每对帧生成 1 帧；3x/4x 多帧生成：每对帧生成 2/3 帧，需要驱动
   DLSSG.MultiFrameCountMax ≥ 2/3，即 RTX 50 系 + 较新驱动）；
3. 序列逻辑 DlssgInterpolator：把 N 帧真实画面变成 N × multiplier 帧输出
   （multiplier = 2/3/4，含场景切换处理）。

已知限制（来自桥接 DLL 的实际行为）：
- 运行时目录必须是纯 ASCII 路径，否则桥接 DLL 加载 nvngx_dlssg.dll 会失败；
  路径含非 ASCII 字符时 ensure_ascii_runtime() 会把 DLL 复制到纯 ASCII 的回退目录；
- 只支持 Windows 与支持 DLSS Frame Generation 的 NVIDIA 显卡（RTX 40/50 系）；
- 默认不传外部引导（DLSSG 自行估计运动）；也可逐帧传入 motion（H×W×2 float16，
  current→previous 源像素位移）与 depth（H×W float32 归一化逆深度）引导，
  桥接层按 MvecScale=1.0、DepthInverted=1 交给 NGX。
"""
from __future__ import annotations

import ctypes
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

from .interpolate import scene_difference
from .runtime_locator import PACKAGE_ROOT, _model_roots

logger = logging.getLogger("QG-DLSS5")

BRIDGE_DLL_NAME = "qg_dlssg_native.dll"
# 优先自研桥接 DLL；保留旧 TE 桥接文件名作为兼容回退（若插件目录里同时存在两者，用前者）。
BRIDGE_DLL_NAMES = ("qg_dlssg_native.dll", "te_dlssg_native.dll")
BRIDGE_EXPORT_PREFIXES = ("qg_fg_", "te_fg_")
DLSSG_RUNTIME_DLL = "nvngx_dlssg.dll"
DLSSG_SUBDIR = "dlssg"

BRIDGE_ENVS = ("QG_DLSS5_DLSSG_DLL",)
RUNTIME_ENVS = ("QG_DLSS5_DLSSG_RUNTIME_DIR",)
ASCII_FALLBACK_ENV = "QG_DLSS5_DLSSG_ASCII_DIR"

RUNTIME_HINT = (
    "请把 NVIDIA 官方 DLSSG 运行库 nvngx_dlssg.dll 放到 ComfyUI 的 "
    "models/DLSS5/dlssg 目录（含外部挂载的 models 目录），"
    "或在节点 dlssg_runtime_dir 里填它的目录，或设置环境变量 QG_DLSS5_DLSSG_RUNTIME_DIR。"
    "该目录必须是纯英文（ASCII）路径。"
)


class DlssgError(RuntimeError):
    """DLSSG 不可用、初始化失败或逐帧生成失败。"""


# ------------------------------------------------------------------ 运行时定位


def find_bridge(override: str | os.PathLike[str] | None = None) -> Path:
    """定位 DLSSG 桥接 DLL；显式指定时只检查该路径。"""
    candidates: list[Path] = []
    if override and str(override).strip():
        candidates = [Path(str(override).strip()).expanduser()]
    else:
        for env_name in BRIDGE_ENVS:
            value = os.environ.get(env_name)
            if value:
                candidates.append(Path(value).expanduser())
        candidates.extend(PACKAGE_ROOT / "native" / name for name in BRIDGE_DLL_NAMES)
        candidates.extend(PACKAGE_ROOT / "runtime" / name for name in BRIDGE_DLL_NAMES)
        extra = os.environ.get("TE_DLSS5_FG_DLL")
        if extra:
            candidates.append(Path(extra).expanduser())
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate.resolve()
        except OSError:
            continue
    raise DlssgError(
        f"未找到 DLSSG 桥接 DLL（{' 或 '.join(BRIDGE_DLL_NAMES)}）。已查找：\n  "
        + "\n  ".join(str(c) for c in candidates or ["（没有可用的候选路径）"])
        + f"\n请确认插件目录下存在 native/{BRIDGE_DLL_NAME}（自带源码构建，见 native/src/），"
        "或用环境变量 QG_DLSS5_DLSSG_DLL 指定。"
    )


def _runtime_candidates(override: str | os.PathLike[str] | None) -> tuple[list[Path], bool]:
    if override and str(override).strip():
        return [Path(str(override).strip()).expanduser()], True
    candidates: list[Path] = []
    for env_name in RUNTIME_ENVS:
        value = os.environ.get(env_name)
        if value:
            candidates.append(Path(value).expanduser())
    for models_root in _model_roots():
        candidates.extend(
            (
                models_root / "DLSS5" / DLSSG_SUBDIR,
                models_root / "DLSS5" / "runtime" / DLSSG_SUBDIR,
                models_root / "DLSS.5.Visual.Enhancer" / DLSSG_SUBDIR,
            )
        )
    try:
        from .runtime_locator import find_runtime

        layout = find_runtime()
        candidates.append(layout.root / DLSSG_SUBDIR)
    except Exception:  # DLSS5 主运行时不存在时不影响 DLSSG 自身查找
        pass
    candidates.append(PACKAGE_ROOT / "runtime" / DLSSG_SUBDIR)
    return candidates, False


def find_runtime_dir(override: str | os.PathLike[str] | None = None) -> Path:
    """定位含 nvngx_dlssg.dll 的 DLSSG 运行时目录。"""
    candidates, explicit = _runtime_candidates(override)
    searched: list[str] = []
    for candidate in candidates:
        searched.append(str(candidate))
        try:
            if (candidate / DLSSG_RUNTIME_DLL).is_file():
                return candidate.resolve()
        except OSError:
            continue
    prefix = "指定的 DLSSG 运行时不可用：" if explicit else "未找到 DLSSG 运行时："
    raise DlssgError(
        f"{prefix}已查找以下位置的 {DLSSG_RUNTIME_DLL}：\n  "
        + "\n  ".join(searched or ["（没有可用的候选路径）"])
        + "\n\n"
        + RUNTIME_HINT
    )


def _ascii_fallback_dir() -> Path:
    override = os.environ.get(ASCII_FALLBACK_ENV)
    if override and override.strip():
        candidate = Path(override.strip()).expanduser()
    else:
        candidate = Path(os.environ.get("PUBLIC", r"C:\Users\Public")) / "QG-DLSS5" / "dlssg_runtime"
    if not str(candidate).isascii():
        raise DlssgError(
            f"DLSSG 运行时目录 {candidate} 含非 ASCII 字符，桥接 DLL 无法加载；"
            f"请把 {DLSSG_RUNTIME_DLL} 放到纯英文（ASCII）目录，"
            f"或用环境变量 {ASCII_FALLBACK_ENV} 指定一个纯英文目录。"
        )
    return candidate


def ensure_ascii_runtime(runtime_dir: str | os.PathLike[str]) -> Path:
    """桥接 DLL 只接受纯 ASCII 运行时路径；否则复制 DLL 到 ASCII 回退目录。"""
    source = Path(runtime_dir)
    if str(source).isascii():
        return source
    source_dll = source / DLSSG_RUNTIME_DLL
    if not source_dll.is_file():
        raise DlssgError(
            f"DLSSG 运行时目录 {source} 里缺少 {DLSSG_RUNTIME_DLL}。\n\n{RUNTIME_HINT}"
        )
    target_dir = _ascii_fallback_dir()
    target_dll = target_dir / DLSSG_RUNTIME_DLL
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        if (
            not target_dll.is_file()
            or target_dll.stat().st_size != source_dll.stat().st_size
        ):
            import shutil

            shutil.copy2(source_dll, target_dll)
    except OSError as exc:
        raise DlssgError(
            f"无法把 {DLSSG_RUNTIME_DLL} 复制到纯英文目录 {target_dir}：{exc}。"
            f"请手动把它放到纯英文路径（例如 models/DLSS5/dlssg），"
            f"或用环境变量 {ASCII_FALLBACK_ENV} 指定一个纯英文目录。"
        ) from exc
    logger.info("QG-DLSS5: DLSSG 运行时路径含非 ASCII 字符，已改用 %s", target_dir)
    return target_dir


def dlssg_status() -> str:
    """给后端状态节点用的只读摘要，不抛错。"""
    try:
        bridge = find_bridge()
        bridge_text = str(bridge)
    except Exception as exc:  # noqa: BLE001
        bridge_text = f"不可用（{exc}）"
    try:
        runtime = find_runtime_dir()
        runtime_text = str(runtime)
        if not str(runtime).isascii():
            runtime_text += "（含非 ASCII 字符，将自动复制到纯英文回退目录）"
    except Exception as exc:  # noqa: BLE001
        runtime_text = f"不可用（{exc}）"
    return f"DLSSG 桥接：{bridge_text}\nDLSSG 运行时：{runtime_text}"


# ------------------------------------------------------------------ 会话


class DlssgSession:
    """一次固定尺寸的 DLSSG 会话（2x 或 3x/4x 多帧插帧）。

    multiplier 为生成倍率：2 = 每对真实帧生成 1 帧（默认，2x），
    3 = 生成 2 帧（3x），4 = 生成 3 帧（4x）。多帧取决于驱动能力
    ``DLSSG.MultiFrameCountMax``（``multi_frame_max``，1 = 仅 2x，3 = 到 4x，
    5 = 到 6x），初始化时超能力会抛出中文错误。

    用法::

        with DlssgSession(640, 480) as session:
            session.process(frame0)              # 首帧只建立历史，返回 None
            middle = session.process(frame1)     # 2x：返回 frame0 与 frame1 之间的 1 帧
        with DlssgSession(640, 480, multiplier=4) as session:
            session.process_multi(frame0)        # 首帧预热，返回 []
            frames = session.process_multi(frame1)  # 4x：返回 3 个中间帧（按时间顺序）
    """

    def __init__(
        self,
        width: int,
        height: int,
        *,
        runtime_dir: str | os.PathLike[str] | None = None,
        bridge: str | os.PathLike[str] | None = None,
        multiplier: int = 2,
    ) -> None:
        if sys.platform != "win32":
            raise DlssgError("DLSSG 原生插帧仅支持 Windows。")
        self.width = int(width)
        self.height = int(height)
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"DLSSG 输入尺寸非法：{self.width}x{self.height}。")
        if isinstance(multiplier, bool) or not isinstance(multiplier, int) or multiplier < 2:
            raise ValueError(
                f"DLSSG 生成倍率必须是不小于 2 的整数，当前为 {multiplier!r}。"
            )
        self.multiplier = int(multiplier)
        self.multi_frame_count = self.multiplier - 1
        self.multi_frame_max = 1
        self._dll_dir = None
        self._dll = None
        self._handle = None
        self._closed = False

        bridge_path = find_bridge(bridge)
        runtime = ensure_ascii_runtime(find_runtime_dir(runtime_dir))
        runtime_text = os.path.normpath(str(runtime))
        if not runtime_text.isascii():
            raise DlssgError(f"DLSSG 运行时路径仍含非 ASCII 字符：{runtime_text}")
        self.runtime_dir = Path(runtime_text)
        self.bridge_path = bridge_path

        try:
            self._dll_dir = os.add_dll_directory(runtime_text)
        except OSError as exc:
            raise DlssgError(f"无法把 DLSSG 运行时目录加入 DLL 搜索路径：{exc}") from exc
        try:
            self._dll = ctypes.WinDLL(str(bridge_path))
        except OSError as exc:
            self._close_dll_dir()
            raise DlssgError(
                f"加载 DLSSG 桥接 DLL 失败：{bridge_path}：{exc}"
            ) from exc

        self._prefix = ""
        for prefix in BRIDGE_EXPORT_PREFIXES:
            if getattr(self._dll, prefix + "create", None) is not None:
                self._prefix = prefix
                break
        if not self._prefix:
            self._close_dll_dir()
            raise DlssgError(
                "DLSSG 桥接 DLL 缺少导出函数：需要 "
                + " 或 ".join(prefix + "create" for prefix in BRIDGE_EXPORT_PREFIXES)
                + f"（当前文件：{bridge_path}）"
            )
        prefix = self._prefix
        self._create = self._bind(prefix + "create", ctypes.c_void_p, [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p,
        ])
        self._process_fn = self._bind(prefix + "process_rgba_guided", ctypes.c_int, [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
        ])
        self._reset_fn = self._bind(prefix + "reset", None, [ctypes.c_void_p])
        self._destroy_fn = self._bind(prefix + "destroy", None, [ctypes.c_void_p])
        self._info_fn = self._optional(prefix + "info", ctypes.c_char_p, [ctypes.c_void_p])
        self._last_error_fn = self._optional(prefix + "last_error", ctypes.c_char_p, [])
        self._multi_fn = self._optional(prefix + "process_rgba_multi", ctypes.c_int, [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ])
        self._multi_max_fn = self._optional(
            prefix + "multi_frame_max", ctypes.c_int, [ctypes.c_void_p]
        )
        if self.multiplier > 2 and (self._multi_fn is None or self._multi_max_fn is None):
            self._dll = None
            self._close_dll_dir()
            raise DlssgError(
                f"当前 DLSSG 桥接 DLL 不支持 {self.multiplier}x 多帧生成"
                "（缺少 qg_fg_process_rgba_multi / qg_fg_multi_frame_max 导出）；"
                "请更新 native/qg_dlssg_native.dll，或把 multi_frame 改回 2x。"
            )

        settings = json.dumps(
            {"runtimeDir": runtime_text, "guidance": "zero"}, ensure_ascii=True
        )
        self._handle = self._create(
            self.width, self.height, settings.encode("ascii")
        )
        if not self._handle:
            detail = self._last_error()
            self._close_dll_dir()
            raise DlssgError(
                f"DLSSG 初始化失败：{self.width}x{self.height}"
                + (f"（{detail}）" if detail else "")
                + "。请确认显卡支持 DLSS 帧生成（RTX 40/50 系）、驱动为较新版本，"
                "且运行时为 NVIDIA 官方 nvngx_dlssg.dll。"
            )
        if self._multi_max_fn is not None:
            try:
                detected = int(self._multi_max_fn(self._handle))
            except Exception:  # noqa: BLE001 - 能力查询失败按仅 2x 处理
                detected = 1
            self.multi_frame_max = detected if detected >= 1 else 1
        self.max_multiplier = self.multi_frame_max + 1
        if self.multi_frame_count > self.multi_frame_max:
            max_multiplier = self.max_multiplier
            self.close()
            self._dll = None
            raise DlssgError(
                f"当前显卡或驱动仅支持最高 {max_multiplier}x 帧生成"
                f"（DLSSG.MultiFrameCountMax={self.multi_frame_max}），"
                f"无法使用 {self.multiplier}x 多帧；"
                "请把 multi_frame 改为 2x，或使用支持多帧生成的 RTX 50 系显卡与较新驱动。"
            )
        info = ""
        if self._info_fn is not None:
            try:
                raw = self._info_fn(self._handle)
                info = (raw or b"").decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                info = ""
        self.info = info
        logger.info(
            "QG-DLSS5: DLSSG 会话就绪（%dx%d，%dx，%s%s）",
            self.width, self.height, self.multiplier, self.bridge_path,
            f"，{info}" if info else "",
        )

    # -- 绑定辅助 ---------------------------------------------------------

    def _bind(self, name: str, restype, argtypes):
        fn = getattr(self._dll, name, None)
        if fn is None:
            self._close_dll_dir()
            raise DlssgError(f"DLSSG 桥接 DLL 缺少导出函数：{name}")
        fn.restype = restype
        fn.argtypes = argtypes
        return fn

    def _optional(self, name: str, restype, argtypes):
        fn = getattr(self._dll, name, None)
        if fn is None:
            return None
        fn.restype = restype
        fn.argtypes = argtypes
        return fn

    def _last_error(self) -> str:
        if self._last_error_fn is None:
            return ""
        try:
            raw = self._last_error_fn()
        except Exception:  # noqa: BLE001
            return ""
        return (raw or b"").decode("utf-8", "replace").strip()

    def _close_dll_dir(self) -> None:
        if self._dll_dir is not None:
            try:
                self._dll_dir.close()
            except OSError:
                pass
            self._dll_dir = None

    # -- 逐帧接口 ---------------------------------------------------------

    def _prepare_inputs(
        self,
        rgba: np.ndarray,
        motion: np.ndarray | None,
        depth: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """校验并整理输入帧/运动矢量/深度图，返回 (frame, motion_array, depth_array)。"""
        if self._closed or not self._handle:
            raise DlssgError("DLSSG 会话已关闭，不能再提交帧。")
        frame = np.ascontiguousarray(rgba, dtype=np.uint8)
        expected = (self.height, self.width, 4)
        if frame.shape != expected:
            raise DlssgError(
                f"DLSSG 输入帧形状应为 {expected}，实际为 {frame.shape}。"
            )
        motion_array = None
        if motion is not None:
            motion_array = np.ascontiguousarray(motion)
            if (
                motion_array.shape != (self.height, self.width, 2)
                or motion_array.dtype != np.float16
            ):
                raise DlssgError(
                    f"DLSSG 运动矢量应为形状 ({self.height}, {self.width}, 2) 的 float16，"
                    f"实际为 {motion_array.shape} {motion_array.dtype}。"
                )
        depth_array = None
        if depth is not None:
            depth_array = np.ascontiguousarray(depth)
            if (
                depth_array.shape != (self.height, self.width)
                or depth_array.dtype != np.float32
            ):
                raise DlssgError(
                    f"DLSSG 深度图应为形状 ({self.height}, {self.width}) 的 float32，"
                    f"实际为 {depth_array.shape} {depth_array.dtype}。"
                )
        return frame, motion_array, depth_array

    def process(
        self,
        rgba: np.ndarray,
        motion: np.ndarray | None = None,
        depth: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """提交一帧 RGBA8；按 2x 生成 1 个中间帧，首帧/重置后返回 None。

        motion（可选）：(H, W, 2) float16，current → previous 位移（源像素）。
        depth（可选）：(H, W) float32，归一化逆相对深度 [0, 1]，越大越近。
        传 None 表示该引导本帧不使用（桥接层会回退到零光流 / 常量深度 0.5）。
        多帧生成请用 ``process_multi``（默认按会话的 multiplier）。
        """
        frames = self.process_multi(rgba, motion=motion, depth=depth, count=1)
        return frames[0] if frames else None

    def process_multi(
        self,
        rgba: np.ndarray,
        motion: np.ndarray | None = None,
        depth: np.ndarray | None = None,
        count: int | None = None,
    ) -> list[np.ndarray]:
        """提交一帧 RGBA8；返回上一帧与本帧之间的全部生成帧列表（按时间顺序）。

        count：本次额外生成的帧数（1 = 2x，2 = 3x，…，5 = 6x），默认会话的
        ``multiplier - 1``。首帧/重置后的预热帧或一次生成不足时返回 ``[]``。
        motion / depth 含义与 ``process`` 相同；同一输入帧的多次评估共享同一份
        输入与引导。
        """
        requested = self.multi_frame_count if count is None else count
        if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1:
            raise DlssgError(
                f"DLSSG 生成帧数必须是正整数，当前为 {requested!r}。"
            )
        if requested > self.multi_frame_max:
            raise DlssgError(
                f"当前显卡或驱动仅支持最高 {self.max_multiplier}x 帧生成"
                f"（DLSSG.MultiFrameCountMax={self.multi_frame_max}），"
                f"无法一次生成 {requested} 帧（{requested + 1}x）。"
            )
        if self._multi_fn is None and requested > 1:
            raise DlssgError(
                "当前 DLSSG 桥接 DLL 不支持多帧生成（缺少 qg_fg_process_rgba_multi），"
                "请更新 native/qg_dlssg_native.dll，或使用 2x。"
            )
        frame, motion_array, depth_array = self._prepare_inputs(rgba, motion, depth)
        motion_ptr = (
            motion_array.ctypes.data_as(ctypes.c_void_p)
            if motion_array is not None else None
        )
        depth_ptr = (
            depth_array.ctypes.data_as(ctypes.c_void_p)
            if depth_array is not None else None
        )
        frame_bytes = self.width * self.height * 4
        # 零拷贝：直接把连续 NumPy 缓冲交给桥接 DLL（src 只读，dst 逐行完整覆盖）。
        src_ptr = frame.ctypes.data_as(ctypes.c_void_p)
        generated = ctypes.c_uint32(0)
        if self._multi_fn is None:
            dst = np.empty((1, self.height, self.width, 4), dtype=np.uint8)
            rc = self._process_fn(
                self._handle, src_ptr, motion_ptr, depth_ptr,
                dst.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_uint32(frame_bytes), ctypes.byref(generated),
            )
        else:
            dst = np.empty((requested, self.height, self.width, 4), dtype=np.uint8)
            rc = self._multi_fn(
                self._handle, src_ptr, motion_ptr, depth_ptr,
                dst.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_uint32(frame_bytes * requested),
                ctypes.c_uint32(requested), ctypes.byref(generated),
            )
        if rc != 0:
            detail = self._last_error()
            raise DlssgError(
                f"DLSSG 帧生成失败（返回码 {rc}）"
                + (f"：{detail}" if detail else "")
            )
        produced = int(generated.value)
        if produced <= 0:
            return []
        if produced > requested:
            produced = requested
        # 各帧是同一连续缓冲上的不重叠视图，无额外拷贝；视图持有 dst 的引用。
        return [dst[index] for index in range(produced)]

    def reset(self) -> None:
        """清空时序历史（用于场景切换）。"""
        if self._handle:
            self._reset_fn(self._handle)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._handle:
            try:
                self._destroy_fn(self._handle)
            finally:
                self._handle = None
        self._close_dll_dir()

    def __enter__(self) -> "DlssgSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ------------------------------------------------------------------ 序列逻辑


class DlssgInterpolator:
    """把真实帧序列变成 N × multiplier 帧输出（逐帧 push，最后 finish 补齐尾帧）。

    multiplier = 2（默认）时输出 2N 帧；3/4 时输出 3N / 4N 帧，每对相邻真实帧之间
    生成 multiplier-1 个中间帧（见 DlssgSession.process_multi）。
    输出顺序（multiplier=4）：f0, g1(f0→f1), g2(f0→f1), g3(f0→f1), f1, …, f(N-1), 尾补。
    场景切换（相邻帧灰度差 > 阈值）时不生成跨场景中间帧：
    重置 DLSSG 历史、重复前一帧占位（multiplier-1 个），再以当前帧重新预热。
    """

    def __init__(
        self,
        session,
        scene_change_threshold: float = 0.32,
        multiplier: int | None = None,
    ) -> None:
        try:
            threshold = float(scene_change_threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"场景切换阈值必须是数字，当前为 {scene_change_threshold!r}。"
            ) from exc
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                f"场景切换阈值必须在 0 到 1 之间，当前为 {threshold!r}。"
            )
        chosen = getattr(session, "multiplier", 2) if multiplier is None else multiplier
        if isinstance(chosen, bool) or not isinstance(chosen, int) or chosen < 2:
            raise ValueError(
                f"DLSSG 生成倍率必须是不小于 2 的整数，当前为 {chosen!r}。"
            )
        session_max = getattr(session, "max_multiplier", None)
        if isinstance(session_max, int) and chosen > session_max:
            raise ValueError(
                f"DLSSG 会话仅支持最高 {session_max}x 帧生成，无法使用 {chosen}x。"
            )
        self.session = session
        self.scene_change_threshold = threshold
        self.multiplier = int(chosen)
        self.multi_frame_count = self.multiplier - 1
        self._use_multi_api = callable(getattr(session, "process_multi", None))
        if self.multiplier > 2 and not self._use_multi_api:
            raise ValueError(
                "当前 DLSSG 会话不支持多帧生成（缺少 process_multi），无法使用 "
                f"{self.multiplier}x。"
            )
        self.previous: np.ndarray | None = None
        self.inputs = 0
        self.outputs = 0
        self.cuts = 0
        self.generated = 0
        self.duplicated = 0

    def _generate(
        self,
        frame: np.ndarray,
        motion: np.ndarray | None,
        depth: np.ndarray | None,
    ) -> list[np.ndarray]:
        """向会话提交一帧并返回本次生成的中间帧列表（可能为空 = 预热/补帧）。"""
        kwargs: dict = {}
        if motion is not None:
            kwargs["motion"] = motion
        if depth is not None:
            kwargs["depth"] = depth
        if self._use_multi_api:
            frames = self.session.process_multi(
                frame, count=self.multi_frame_count, **kwargs
            )
            return list(frames)
        result = self.session.process(frame, **kwargs) if kwargs else self.session.process(frame)
        return [] if result is None else [result]

    def push(
        self,
        rgba: np.ndarray,
        motion: np.ndarray | None = None,
        depth: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        """提交一帧；motion/depth 是可选的逐帧外部引导（见 DlssgSession.process）。

        首帧与场景切换后的预热帧不传 motion（新时序还没有上一帧），depth 照常传递。
        返回值长度恒为 multiplier（1 个真实帧 + 此前生成的中间帧）。
        """
        frame = np.ascontiguousarray(rgba, dtype=np.uint8)
        m = self.multiplier
        if self.previous is None:
            # 首帧只建立 DLSSG 时序历史，不产生中间帧。
            self._generate(frame, None, depth)
            produced = [frame]
        else:
            if frame.shape != self.previous.shape:
                raise ValueError(
                    f"相邻帧尺寸不一致：{self.previous.shape} 与 {frame.shape}，无法插帧。"
                )
            difference = scene_difference(self.previous[..., :3], frame[..., :3])
            if difference > self.scene_change_threshold:
                self.cuts += 1
                self.session.reset()
                # 以新场景首帧重建历史（丢弃旧场景的 motion）。
                self._generate(frame, None, depth)
                produced = [self.previous] * (m - 1) + [frame]
                self.duplicated += m - 1
            else:
                middles = self._generate(frame, motion, depth)
                if len(middles) > m - 1:
                    middles = middles[: m - 1]
                missing = (m - 1) - len(middles)
                if missing > 0:
                    # 预热后的第一帧可能没有生成结果：重复当前帧保住时间轴。
                    produced = middles + [frame] * missing + [frame]
                    self.duplicated += missing
                    self.generated += len(middles)
                else:
                    produced = middles + [frame]
                    self.generated += len(middles)
        self.previous = frame
        self.inputs += 1
        self.outputs += len(produced)
        return produced

    def finish(self) -> list[np.ndarray]:
        """每个输入帧对应 multiplier 个输出槽位；若还差，用最后一帧补齐。"""
        if self.previous is None:
            return []
        missing = self.inputs * self.multiplier - self.outputs
        if missing <= 0:
            return []
        self.outputs += missing
        self.duplicated += missing
        return [self.previous] * missing
