# -*- coding: utf-8 -*-
"""NVIDIA DLSS Super Resolution（NGX Feature 1，SuperSampling）原生超分。

分三层：
1. 运行时定位：桥接 DLL（插件自带的 native/qg_dlss_sr_native.dll）与
   NVIDIA 的 nvngx_dlss.dll（通常在 models/DLSS5/runtime）；
2. 会话 SrSession：通过 ctypes 调用桥接 DLL，逐帧把 RGBA8 源图超分成目标尺寸；
3. 节点 QG_DLSS5NativeSR：把 IMAGE 批次逐帧超分后返回 IMAGE（2x / 4x）。

已知限制（来自桥接 DLL 的实际行为）：
- 仅 Windows + 支持 DLSS 超分的 NVIDIA RTX 显卡；
- 桥接层默认用常量深度（0.5）与零运动矢量做空间超分：适合图片与 AI 生成画面，
  不利用光流时序信息；也可逐帧传入 motion（H×W×2 float16，current→previous
  源像素位移）与 depth（H×W float32，归一化逆深度 [0, 1]，越大越近）引导，
  桥接层按 MvecScale=1.0、DepthInverted=1 交给 NGX；
- Alpha 上采样已关闭（输出只消费 RGB），渲染预设按倍率映射
  （2x/Performance→M，4x/UltraPerformance→L）；
- 运行时目录需为纯 ASCII 路径，否则自动把 nvngx_dlss.dll 复制到纯英文回退目录。
"""
from __future__ import annotations

import ctypes
import logging
import os
import shutil
import sys
from pathlib import Path

import numpy as np

from .runtime_locator import PACKAGE_ROOT, _model_roots, find_runtime

logger = logging.getLogger("QG-DLSS5")

SR_BRIDGE_DLL_NAME = "qg_dlss_sr_native.dll"
SR_RUNTIME_DLL = "nvngx_dlss.dll"
SR_ENVS = ("QG_DLSS5_SR_DLL",)
RUNTIME_ENVS = ("QG_DLSS5_SR_RUNTIME_DIR",)
ASCII_FALLBACK_ENV = "QG_DLSS5_SR_ASCII_DIR"
MAX_OUTPUT_SIDE = 16384

RUNTIME_HINT = (
    "请确认 ComfyUI models/DLSS5/runtime 目录内有 NVIDIA 官方 nvngx_dlss.dll"
    "（安装 DLSS 5 运行时时已自带），或在节点 sr_runtime_dir 里填它的目录，"
    "或设置环境变量 QG_DLSS5_SR_RUNTIME_DIR。该目录必须是纯英文（ASCII）路径。"
)


class SrError(RuntimeError):
    """DLSS SR 不可用、初始化失败或逐帧超分失败。"""


# ------------------------------------------------------------------ 运行时定位


def find_bridge(override: str | os.PathLike[str] | None = None) -> Path:
    """定位 DLSS SR 桥接 DLL；显式指定时只检查该路径。"""
    candidates: list[Path] = []
    if override and str(override).strip():
        candidates = [Path(str(override).strip()).expanduser()]
    else:
        for env_name in SR_ENVS:
            value = os.environ.get(env_name)
            if value:
                candidates.append(Path(value).expanduser())
        candidates.append(PACKAGE_ROOT / "native" / SR_BRIDGE_DLL_NAME)
        candidates.append(PACKAGE_ROOT / "runtime" / SR_BRIDGE_DLL_NAME)
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate.resolve()
        except OSError:
            continue
    raise SrError(
        f"未找到 DLSS SR 桥接 DLL（{SR_BRIDGE_DLL_NAME}）。已查找：\n  "
        + "\n  ".join(str(c) for c in candidates or ["（没有可用的候选路径）"])
        + f"\n请确认插件目录下存在 native/{SR_BRIDGE_DLL_NAME}（自带源码构建，见 native/src/），"
        "或用环境变量 QG_DLSS5_SR_DLL 指定。"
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
        for sub in ("DLSS5", "DLSS.5.Visual.Enhancer"):
            candidates.extend(
                (
                    models_root / sub / "runtime",
                    models_root / sub / "bin" / "runtime",
                    models_root / sub,
                )
            )
    try:
        candidates.append(find_runtime().root)
    except Exception:  # DLSS 5 主运行时不存在时不影响 SR 自身查找
        pass
    candidates.append(PACKAGE_ROOT / "runtime")
    return candidates, False


def find_runtime_dir(override: str | os.PathLike[str] | None = None) -> Path:
    """定位含 nvngx_dlss.dll 的运行时目录。"""
    candidates, explicit = _runtime_candidates(override)
    searched: list[str] = []
    for candidate in candidates:
        searched.append(str(candidate))
        try:
            if (candidate / SR_RUNTIME_DLL).is_file():
                return candidate.resolve()
        except OSError:
            continue
    prefix = "指定的 DLSS SR 运行时不可用：" if explicit else "未找到 DLSS SR 运行时："
    raise SrError(
        f"{prefix}已查找以下位置的 {SR_RUNTIME_DLL}：\n  "
        + "\n  ".join(searched or ["（没有可用的候选路径）"])
        + "\n\n"
        + RUNTIME_HINT
    )


def _ascii_fallback_dir() -> Path:
    override = os.environ.get(ASCII_FALLBACK_ENV)
    if override and override.strip():
        candidate = Path(override.strip()).expanduser()
    else:
        candidate = Path(os.environ.get("PUBLIC", r"C:\Users\Public")) / "QG-DLSS5" / "sr_runtime"
    if not str(candidate).isascii():
        raise SrError(
            f"DLSS SR 运行时目录 {candidate} 含非 ASCII 字符；"
            f"请把 {SR_RUNTIME_DLL} 放到纯英文（ASCII）目录，"
            f"或用环境变量 {ASCII_FALLBACK_ENV} 指定一个纯英文目录。"
        )
    return candidate


def ensure_ascii_runtime(runtime_dir: str | os.PathLike[str]) -> Path:
    """桥接 DLL 只接受纯 ASCII 运行时路径；否则复制 DLL 到 ASCII 回退目录。"""
    source = Path(runtime_dir)
    if str(source).isascii():
        return source
    source_dll = source / SR_RUNTIME_DLL
    if not source_dll.is_file():
        raise SrError(
            f"DLSS SR 运行时目录 {source} 里缺少 {SR_RUNTIME_DLL}。\n\n{RUNTIME_HINT}"
        )
    target_dir = _ascii_fallback_dir()
    target_dll = target_dir / SR_RUNTIME_DLL
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        if (
            not target_dll.is_file()
            or target_dll.stat().st_size != source_dll.stat().st_size
        ):
            shutil.copy2(source_dll, target_dll)
    except OSError as exc:
        raise SrError(
            f"无法把 {SR_RUNTIME_DLL} 复制到纯英文目录 {target_dir}：{exc}。"
            f"请手动把它放到纯英文路径（例如 models/DLSS5/runtime），"
            f"或用环境变量 {ASCII_FALLBACK_ENV} 指定一个纯英文目录。"
        ) from exc
    logger.info("QG-DLSS5: DLSS SR 运行时路径含非 ASCII 字符，已改用 %s", target_dir)
    return target_dir


class _VS_FIXEDFILEINFO(ctypes.Structure):
    _fields_ = [
        ("dwSignature", ctypes.c_uint32),
        ("dwStrucVersion", ctypes.c_uint32),
        ("dwFileVersionMS", ctypes.c_uint32),
        ("dwFileVersionLS", ctypes.c_uint32),
        ("dwProductVersionMS", ctypes.c_uint32),
        ("dwProductVersionLS", ctypes.c_uint32),
        ("dwFileFlagsMask", ctypes.c_uint32),
        ("dwFileFlags", ctypes.c_uint32),
        ("dwFileOS", ctypes.c_uint32),
        ("dwFileType", ctypes.c_uint32),
        ("dwFileSubtype", ctypes.c_uint32),
        ("dwFileDateMS", ctypes.c_uint32),
        ("dwFileDateLS", ctypes.c_uint32),
    ]


def _file_version(path: str | os.PathLike[str]) -> str:
    """读取 PE 文件版本号（如 ``310.8.0.0``）；读取失败返回空串，不抛错。"""
    if sys.platform != "win32":
        return ""
    try:
        version = ctypes.WinDLL("version.dll")
        version.GetFileVersionInfoSizeW.argtypes = [
            ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_uint32),
        ]
        version.GetFileVersionInfoSizeW.restype = ctypes.c_uint32
        version.GetFileVersionInfoW.argtypes = [
            ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ]
        version.GetFileVersionInfoW.restype = ctypes.c_int
        version.VerQueryValueW.argtypes = [
            ctypes.c_void_p, ctypes.c_wchar_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint),
        ]
        version.VerQueryValueW.restype = ctypes.c_int
        text = str(Path(path))
        handle = ctypes.c_uint32(0)
        size = version.GetFileVersionInfoSizeW(text, ctypes.byref(handle))
        if not size:
            return ""
        block = ctypes.create_string_buffer(size)
        if not version.GetFileVersionInfoW(text, 0, size, block):
            return ""
        ptr = ctypes.c_void_p()
        length = ctypes.c_uint(0)
        if not version.VerQueryValueW(block, "\\", ctypes.byref(ptr), ctypes.byref(length)):
            return ""
        if not ptr.value or length.value < ctypes.sizeof(_VS_FIXEDFILEINFO):
            return ""
        info = ctypes.cast(ptr, ctypes.POINTER(_VS_FIXEDFILEINFO)).contents
        if info.dwSignature != 0xFEEF04BD:
            return ""
        ms, ls = info.dwFileVersionMS, info.dwFileVersionLS
        return f"{ms >> 16}.{ms & 0xFFFF}.{ls >> 16}.{ls & 0xFFFF}"
    except Exception:  # noqa: BLE001
        return ""


def runtime_version(runtime_dir: str | os.PathLike[str] | None = None) -> str:
    """返回 DLSS SR 运行库 ``nvngx_dlss.dll`` 的文件版本；不可用时返回空串。"""
    try:
        directory = Path(runtime_dir) if runtime_dir is not None else find_runtime_dir()
    except Exception:  # noqa: BLE001
        return ""
    return _file_version(directory / SR_RUNTIME_DLL)


def sr_status() -> str:
    """只读诊断摘要（后端状态 / describe_backend 用），不抛错。"""
    try:
        bridge = find_bridge()
        bridge_text = str(bridge)
    except Exception as exc:  # noqa: BLE001
        bridge_text = f"不可用（{exc}）"
    try:
        runtime = find_runtime_dir()
        runtime_text = str(runtime)
        version = runtime_version(runtime)
        if version:
            runtime_text += f"（版本 {version}）"
        if not str(runtime).isascii():
            runtime_text += "（含非 ASCII 字符，将自动复制到纯英文回退目录）"
    except Exception as exc:  # noqa: BLE001
        runtime_text = f"不可用（{exc}）"
    return f"DLSS SR 桥接：{bridge_text}\nDLSS SR 运行时：{runtime_text}"


# ------------------------------------------------------------------ 会话


class SrSession:
    """一次固定尺寸的 DLSS SR 会话（源 w×h → 目标 out_w×out_h）。

    用法::

        with SrSession(640, 480, 1280, 960) as session:
            big = session.process(rgba)   # (480, 640, 4) uint8 -> (960, 1280, 4) uint8
    """

    def __init__(
        self,
        width: int,
        height: int,
        out_width: int,
        out_height: int,
        *,
        runtime_dir: str | os.PathLike[str] | None = None,
        bridge: str | os.PathLike[str] | None = None,
    ) -> None:
        if sys.platform != "win32":
            raise SrError("DLSS 原生超分仅支持 Windows。")
        self.width = int(width)
        self.height = int(height)
        self.out_width = int(out_width)
        self.out_height = int(out_height)
        if min(self.width, self.height, self.out_width, self.out_height) <= 0:
            raise ValueError(
                f"DLSS SR 尺寸非法：{self.width}x{self.height} → "
                f"{self.out_width}x{self.out_height}。"
            )
        self._dll_dir = None
        self._dll = None
        self._handle = None
        self._closed = False

        bridge_path = find_bridge(bridge)
        runtime = ensure_ascii_runtime(find_runtime_dir(runtime_dir))
        runtime_text = os.path.normpath(str(runtime))
        if not runtime_text.isascii():
            raise SrError(f"DLSS SR 运行时路径仍含非 ASCII 字符：{runtime_text}")
        self.runtime_dir = Path(runtime_text)
        self.runtime_version = runtime_version(runtime_text)
        self.bridge_path = bridge_path

        try:
            self._dll_dir = os.add_dll_directory(runtime_text)
        except OSError as exc:
            raise SrError(f"无法把 DLSS SR 运行时目录加入 DLL 搜索路径：{exc}") from exc
        try:
            self._dll = ctypes.WinDLL(str(bridge_path))
        except OSError as exc:
            self._close_dll_dir()
            raise SrError(f"加载 DLSS SR 桥接 DLL 失败：{bridge_path}：{exc}") from exc

        try:
            self._create = self._bind("qg_sr_create", ctypes.c_void_p, [
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_char_p,
            ])
            self._process_fn = self._bind("qg_sr_process_rgba", ctypes.c_int, [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_uint32, ctypes.c_uint32,
            ])
            self._process_guided_fn = self._optional("qg_sr_process_rgba_guided", ctypes.c_int, [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ])
            self._reset_fn = self._bind("qg_sr_reset", None, [ctypes.c_void_p])
            self._destroy_fn = self._bind("qg_sr_destroy", None, [ctypes.c_void_p])
        except SrError:
            self._dll = None
            self._close_dll_dir()
            raise
        self._info_fn = self._optional("qg_sr_info", ctypes.c_char_p, [ctypes.c_void_p])
        self._last_error_fn = self._optional("qg_sr_last_error", ctypes.c_char_p, [])

        self._handle = self._create(
            self.width, self.height, self.out_width, self.out_height,
            runtime_text.encode("utf-8"),
        )
        if not self._handle:
            detail = self._last_error()
            self._close_dll_dir()
            raise SrError(
                f"DLSS 超分初始化失败：{self.width}x{self.height} → "
                f"{self.out_width}x{self.out_height}"
                + (f"（{detail}）" if detail else "")
                + "。请确认显卡支持 DLSS 超分（NVIDIA RTX）、驱动为较新版本，"
                "且运行时目录中有 NVIDIA 官方 nvngx_dlss.dll。"
            )
        info = ""
        if self._info_fn is not None:
            try:
                raw = self._info_fn(self._handle)
                info = (raw or b"").decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                info = ""
        if self.runtime_version and "runtimeVersion=" not in info:
            info = f"{info}, runtimeVersion={self.runtime_version}" if info else (
                f"runtimeVersion={self.runtime_version}"
            )
        self.info = info
        logger.info(
            "QG-DLSS5: DLSS SR 会话就绪（%dx%d → %dx%d，%s%s%s）",
            self.width, self.height, self.out_width, self.out_height, self.bridge_path,
            f"，运行库 {self.runtime_version}" if self.runtime_version else "",
            f"，{info}" if info else "",
        )

    # -- 绑定辅助 ---------------------------------------------------------

    def _bind(self, name: str, restype, argtypes):
        fn = getattr(self._dll, name, None)
        if fn is None:
            raise SrError(f"DLSS SR 桥接 DLL 缺少导出函数：{name}")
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

    def process(
        self,
        rgba: np.ndarray,
        motion: np.ndarray | None = None,
        depth: np.ndarray | None = None,
    ) -> np.ndarray:
        """提交一帧 RGBA8（H,W,4），返回超分后的 RGBA8（out_h,out_w,4）。

        motion（可选）：(H, W, 2) float16，current → previous 位移（源像素）。
        depth（可选）：(H, W) float32，归一化逆深度 [0, 1]，越大越近。
        不传时走旧的无引导路径（零运动 + 常量深度 0.5）；传入 None 的单项
        会回退到对应的常量默认值。
        """
        if self._closed or not self._handle:
            raise SrError("DLSS SR 会话已关闭，不能再提交帧。")
        frame = np.ascontiguousarray(rgba, dtype=np.uint8)
        expected = (self.height, self.width, 4)
        if frame.shape != expected:
            raise SrError(
                f"DLSS SR 输入帧形状应为 {expected}，实际为 {frame.shape}。"
            )
        motion_array = None
        if motion is not None:
            motion_array = np.asarray(motion)
            if (
                motion_array.shape != (self.height, self.width, 2)
                or motion_array.dtype != np.float16
            ):
                raise SrError(
                    f"DLSS SR 运动矢量应为形状 ({self.height}, {self.width}, 2) 的 float16，"
                    f"实际为 {motion_array.shape} {motion_array.dtype}。"
                )
            motion_array = np.ascontiguousarray(motion_array)
        depth_array = None
        if depth is not None:
            depth_array = np.asarray(depth)
            if (
                depth_array.shape != (self.height, self.width)
                or depth_array.dtype != np.float32
            ):
                raise SrError(
                    f"DLSS SR 深度图应为形状 ({self.height}, {self.width}) 的 float32，"
                    f"实际为 {depth_array.shape} {depth_array.dtype}。"
                )
            depth_array = np.ascontiguousarray(depth_array)
        in_bytes = self.width * self.height * 4
        out_bytes = self.out_width * self.out_height * 4
        # 零拷贝：直接把连续 NumPy 缓冲交给桥接 DLL（src 只读，dst 逐行完整覆盖）。
        src_ptr = frame.ctypes.data_as(ctypes.c_void_p)
        out = np.empty((self.out_height, self.out_width, 4), dtype=np.uint8)
        dst_ptr = out.ctypes.data_as(ctypes.c_void_p)
        if motion_array is None and depth_array is None:
            rc = self._process_fn(
                self._handle, src_ptr, dst_ptr,
                ctypes.c_uint32(in_bytes), ctypes.c_uint32(out_bytes),
            )
        else:
            if self._process_guided_fn is None:
                raise SrError(
                    "当前 DLSS SR 桥接 DLL 不支持引导（缺少 qg_sr_process_rgba_guided），"
                    "请更新 native/qg_dlss_sr_native.dll。"
                )
            motion_ptr = (
                motion_array.ctypes.data_as(ctypes.c_void_p)
                if motion_array is not None else None
            )
            depth_ptr = (
                depth_array.ctypes.data_as(ctypes.c_void_p)
                if depth_array is not None else None
            )
            rc = self._process_guided_fn(
                self._handle, src_ptr, motion_ptr, depth_ptr, dst_ptr,
                ctypes.c_uint32(in_bytes), ctypes.c_uint32(out_bytes),
            )
        if rc != 0:
            detail = self._last_error()
            raise SrError(
                f"DLSS SR 超分失败（返回码 {rc}）"
                + (f"：{detail}" if detail else "")
            )
        return out

    def reset(self) -> None:
        """清空时序历史（下一帧重新以 Reset=1 开始）。"""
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

    def __enter__(self) -> "SrSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
