# -*- coding: utf-8 -*-
"""DLSSG / DLSS SR 外部引导输入：光流（motion）与外部深度图（depth）。

光流有两种后端：
- 硬件 NVOFA（NVIDIA Optical Flow Accelerator，经驱动自带的 nvofapi64.dll + nvcuda.dll，
  默认优先，快且准，适合 RTX 显卡）；
- OpenCV DIS 稠密光流（纯 CPU 回退，不依赖 NVIDIA 光流硬件）。

与 DLSSG / SR 桥接的引导契约一致：
- motion：H×W×2 float16，current → previous 的位移，单位是源像素（静止为 0）；
- depth ：H×W float32，归一化逆相对深度 [0, 1]，值越大越近（Depth Anything 约定）。

光流方向是「当前帧 → 上一帧」（向后运动），与桥接 DLL 传给 NGX 的
MvecScale=1.0 约定一致。深度图由调用方提供（例如 ComfyUI 的深度估计节点），
本模块只做通道/尺寸归一化与可选反相，不做深度估计。
"""
from __future__ import annotations

import ctypes
import logging
import math
import os
import threading

import numpy as np
import torch

from .imaging import cv2, require_cv2

logger = logging.getLogger(__name__)

# 稳定内部键（写入工作流 JSON，不随界面语言变化）；显示文本由 locales/ 与前端扩展切换。
GUIDANCE_OFF = "off"
GUIDANCE_FLOW = "flow"
GUIDANCE_DEPTH = "depth"
GUIDANCE_BOTH = "flow_depth"
GUIDANCE_CHOICES = (GUIDANCE_OFF, GUIDANCE_FLOW, GUIDANCE_DEPTH, GUIDANCE_BOTH)

MIN_FLOW_WIDTH = 128
MAX_FLOW_WIDTH = 2048
MIN_FLOW_SIDE = 32

# 光流后端的稳定内部键（显示文本由 locales/ 与前端扩展切换）。
FLOW_BACKEND_AUTO = "auto"
FLOW_BACKEND_NVOF = "nvof"
FLOW_BACKEND_DIS = "dis"
FLOW_BACKEND_CHOICES = (FLOW_BACKEND_AUTO, FLOW_BACKEND_NVOF, FLOW_BACKEND_DIS)
FLOW_BACKEND_DEFAULT = FLOW_BACKEND_AUTO

# NVOFA 性能档位（稳定键 -> perfLevel 10 / 5 / 20）；时域提示默认关闭。
NVOF_PERF_CHOICES = ("balanced", "quality", "fast")
NVOF_PERF_DEFAULT = "balanced"

# 环境变量：设为 0/false/off/no 可禁用 NVOFA（强制回退 OpenCV DIS）；QG_DLSS5_NVOF_DEVICE 指定 GPU 序号。
NVOF_ENV_DISABLE = "QG_DLSS5_NVOF"
NVOF_ENV_DEVICE = "QG_DLSS5_NVOF_DEVICE"
NVOF_MIN_SIDE = 32
NVOF_MAX_SIDE = 8192
NVOF_API_VERSION = 2 << 4  # NVIDIA Optical Flow API 2.0（驱动向后兼容）
NVOF_GRID_DIVISOR = 32.0  # SHORT2 输出为 S10.5 定点：1 像素 = 32


class FlowBackendError(RuntimeError):
    """光流后端运行失败（NVOFA 会话错误等）。"""


class FlowBackendUnavailable(FlowBackendError):
    """光流后端当前不可用（平台/驱动/尺寸不满足或被环境变量禁用）。"""


def parse_flow_backend(value) -> str:
    """解析 flow_backend 选项，返回 "auto" / "nvof" / "dis"。"""
    text = value.strip() if isinstance(value, str) else None
    table = {
        FLOW_BACKEND_AUTO: "auto",
        "自动": "auto",
        "自动（优先 NVOFA）": "auto",
        "自动（优先硬件光流）": "auto",
        "auto": "auto",
        FLOW_BACKEND_NVOF: "nvof",
        "硬件 NVOFA": "nvof",
        "硬件光流": "nvof",
        "nvof": "nvof",
        FLOW_BACKEND_DIS: "dis",
        "OpenCV DIS": "dis",
        "软件光流": "dis",
        "DIS": "dis",
        "dis": "dis",
    }
    if text in table:
        return table[text]
    raise ValueError(
        f"flow_backend 只能是 {' / '.join(FLOW_BACKEND_CHOICES)}，当前为 {value!r}。"
    )


def parse_nvof_perf(value) -> str:
    """解析性能档位，返回 NVOFA 内部键 quality / balanced / fast（兼容旧英文值）。"""
    text = value.strip().lower() if isinstance(value, str) else None
    table = {
        "高质量": "quality", "quality": "quality", "slow": "quality",
        "均衡": "balanced", "balanced": "balanced", "medium": "balanced",
        "快速": "fast", "fast": "fast",
    }
    if text in table:
        return table[text]
    raise ValueError(
        f"光流性能档位只能是 {' / '.join(NVOF_PERF_CHOICES)}，当前为 {value!r}。"
    )


def parse_guidance(value) -> tuple[bool, bool]:
    """解析 guidance 选项，返回 (是否使用光流, 是否使用深度)。"""
    if not isinstance(value, str):
        raise ValueError(
            f"guidance 只能是 {' / '.join(GUIDANCE_CHOICES)}，当前为 {value!r}。"
        )
    table = {
        GUIDANCE_OFF: (False, False),
        "关闭（DLSSG 自行估计）": (False, False),
        "关闭（自行估计运动）": (False, False),
        "关闭（常量深度 0.5 + 零运动）": (False, False),
        "关闭": (False, False),
        GUIDANCE_FLOW: (True, False),
        "光流": (True, False),
        GUIDANCE_DEPTH: (False, True),
        "深度": (False, True),
        GUIDANCE_BOTH: (True, True),
        "光流 + 深度": (True, True),
    }
    text = value.strip()
    if text not in table:
        raise ValueError(
            f"guidance 只能是 {' / '.join(GUIDANCE_CHOICES)}，当前为 {value!r}。"
        )
    return table[text]


class MotionEstimator:
    """用 OpenCV DIS 稠密光流估计 current → previous 的运动矢量。

    输出 float16 (height, width, 2)，单位是源像素（与输入帧同分辨率）；
    相邻帧的位移方向为「当前帧中的像素去上一帧的位置」，即向后运动。
    """

    backend_label = "OpenCV DIS"

    def __init__(self, width: int, height: int, *, flow_width: int = 960) -> None:
        require_cv2()
        if (
            isinstance(flow_width, bool)
            or not isinstance(flow_width, (int, float))
            or not math.isfinite(float(flow_width))
        ):
            raise ValueError(
                f"光流宽度必须在 {MIN_FLOW_WIDTH} 到 {MAX_FLOW_WIDTH} 之间，当前为 {flow_width!r}。"
            )
        flow_width = int(flow_width)
        if not MIN_FLOW_WIDTH <= flow_width <= MAX_FLOW_WIDTH:
            raise ValueError(
                f"光流宽度必须在 {MIN_FLOW_WIDTH} 到 {MAX_FLOW_WIDTH} 之间，当前为 {flow_width!r}。"
            )
        self.width = int(width)
        self.height = int(height)
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"光流估计尺寸必须为正，当前为 {self.width}x{self.height}。"
            )
        scale = min(1.0, float(flow_width) / float(self.width))
        # 光流在缩小后的偶数网格上计算，再把位移按比例缩放回源像素。
        self.small_width = min(
            self.width,
            max(min(self.width, MIN_FLOW_SIDE), int(round(self.width * scale / 2.0) * 2)),
        )
        self.small_height = min(
            self.height,
            max(min(self.height, MIN_FLOW_SIDE), int(round(self.height * scale / 2.0) * 2)),
        )
        self._engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self._engine.setUseSpatialPropagation(True)

    def estimate(self, current_rgba: np.ndarray, previous_rgba: np.ndarray) -> np.ndarray:
        """返回 current → previous 的 float16 (H, W, 2) 位移（源像素）。"""
        width, height = self.width, self.height
        if current_rgba.shape[:2] != (height, width) or previous_rgba.shape[:2] != (height, width):
            raise ValueError(
                f"光流输入帧尺寸应为 高 {height}×宽 {width}，当前为 "
                f"{tuple(current_rgba.shape[:2])} 与 {tuple(previous_rgba.shape[:2])}。"
            )
        current_gray = cv2.cvtColor(
            np.ascontiguousarray(current_rgba[..., :3]), cv2.COLOR_RGB2GRAY
        )
        previous_gray = cv2.cvtColor(
            np.ascontiguousarray(previous_rgba[..., :3]), cv2.COLOR_RGB2GRAY
        )
        small_size = (self.small_width, self.small_height)
        if small_size != (width, height):
            current_small = cv2.resize(current_gray, small_size, interpolation=cv2.INTER_AREA)
            previous_small = cv2.resize(previous_gray, small_size, interpolation=cv2.INTER_AREA)
        else:
            current_small, previous_small = current_gray, previous_gray
        # OpenCV 约定：calc(from, to) 给出 I_from(x) ≈ I_to(x + flow(x))，即 from → to 位移。
        flow = self._engine.calc(current_small, previous_small, None)
        if small_size != (width, height):
            flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)
            flow[..., 0] *= width / float(self.small_width)
            flow[..., 1] *= height / float(self.small_height)
        return np.ascontiguousarray(flow.astype(np.float16))


# ------------------------------------------------------------------ NVOFA 硬件光流
# 以下结构体/枚举与 NVIDIA Optical Flow SDK 2.0 的 CUDA 接口一致
# （nvOpticalFlowCommon.h / nvOpticalFlowCuda.h），仅做 ctypes 声明，不随插件分发任何驱动文件。
_NVOF_SUCCESS = 0
_NVOF_STATUS_NAMES = (
    "NV_OF_SUCCESS",
    "NV_OF_ERR_OF_NOT_AVAILABLE",
    "NV_OF_ERR_UNSUPPORTED_DEVICE",
    "NV_OF_ERR_DEVICE_DOES_NOT_EXIST",
    "NV_OF_ERR_INVALID_PTR",
    "NV_OF_ERR_INVALID_PARAM",
    "NV_OF_ERR_INVALID_CALL",
    "NV_OF_ERR_INVALID_VERSION",
    "NV_OF_ERR_OUT_OF_MEMORY",
    "NV_OF_ERR_NOT_INITIALIZED",
    "NV_OF_ERR_UNSUPPORTED_FEATURE",
    "NV_OF_ERR_GENERIC",
)
_NVOF_MODE_OPTICALFLOW = 1
_NVOF_USAGE_INPUT, _NVOF_USAGE_OUTPUT, _NVOF_USAGE_COST = 1, 2, 4
_NVOF_FORMAT_ABGR8, _NVOF_FORMAT_SHORT2, _NVOF_FORMAT_UINT8 = 3, 5, 7
_NVOF_CUDA_DEVICEPTR = 2
_NVOF_PERF_LEVELS = {"quality": 5, "slow": 5, "balanced": 10, "medium": 10, "fast": 20}
_CU_MEMORYTYPE_HOST, _CU_MEMORYTYPE_DEVICE = 1, 2


def _nvof_status_text(code: int) -> str:
    if 0 <= code < len(_NVOF_STATUS_NAMES):
        return f"{_NVOF_STATUS_NAMES[code]}（{code}）"
    return f"未知错误码 {code}"


class _NvofInitParams(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("outGridSize", ctypes.c_int),
        ("hintGridSize", ctypes.c_int),
        ("mode", ctypes.c_int),
        ("perfLevel", ctypes.c_int),
        ("enableExternalHints", ctypes.c_int),
        ("enableOutputCost", ctypes.c_int),
        ("hPrivData", ctypes.c_void_p),
        ("disparityRange", ctypes.c_int),
        ("enableRoi", ctypes.c_int),
    ]


class _NvofBufferDesc(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("bufferUsage", ctypes.c_int),
        ("bufferFormat", ctypes.c_int),
    ]


class _NvofExecInput(ctypes.Structure):
    _fields_ = [
        ("inputFrame", ctypes.c_void_p),
        ("referenceFrame", ctypes.c_void_p),
        ("externalHints", ctypes.c_void_p),
        ("disableTemporalHints", ctypes.c_int),
        ("padding", ctypes.c_uint32),
        ("hPrivData", ctypes.c_void_p),
        ("padding2", ctypes.c_uint32),
        ("numRois", ctypes.c_uint32),
        ("roiData", ctypes.c_void_p),
    ]


class _NvofExecOutput(ctypes.Structure):
    _fields_ = [
        ("outputBuffer", ctypes.c_void_p),
        ("outputCostBuffer", ctypes.c_void_p),
        ("hPrivData", ctypes.c_void_p),
    ]


class _NvofStride(ctypes.Structure):
    _fields_ = [
        ("strideXInBytes", ctypes.c_uint32),
        ("strideYInBytes", ctypes.c_uint32),
    ]


class _NvofStrideInfo(ctypes.Structure):
    _fields_ = [
        ("strideInfo", _NvofStride * 3),
        ("numPlanes", ctypes.c_uint32),
    ]


class _NvofFuncList(ctypes.Structure):
    _fields_ = [
        ("nvCreateOpticalFlowCuda", ctypes.c_void_p),
        ("nvOFInit", ctypes.c_void_p),
        ("nvOFCreateGPUBufferCuda", ctypes.c_void_p),
        ("nvOFGPUBufferGetCUarray", ctypes.c_void_p),
        ("nvOFGPUBufferGetCUdeviceptr", ctypes.c_void_p),
        ("nvOFGPUBufferGetStrideInfo", ctypes.c_void_p),
        ("nvOFSetIOCudaStreams", ctypes.c_void_p),
        ("nvOFExecute", ctypes.c_void_p),
        ("nvOFDestroyGPUBufferCuda", ctypes.c_void_p),
        ("nvOFDestroy", ctypes.c_void_p),
        ("nvOFGetLastError", ctypes.c_void_p),
        ("nvOFGetCaps", ctypes.c_void_p),
    ]


class _CudaMemcpy2D(ctypes.Structure):
    _fields_ = [
        ("srcXInBytes", ctypes.c_size_t),
        ("srcY", ctypes.c_size_t),
        ("srcMemoryType", ctypes.c_int),
        ("srcHost", ctypes.c_void_p),
        ("srcDevice", ctypes.c_uint64),
        ("srcArray", ctypes.c_void_p),
        ("srcPitch", ctypes.c_size_t),
        ("dstXInBytes", ctypes.c_size_t),
        ("dstY", ctypes.c_size_t),
        ("dstMemoryType", ctypes.c_int),
        ("dstHost", ctypes.c_void_p),
        ("dstDevice", ctypes.c_uint64),
        ("dstArray", ctypes.c_void_p),
        ("dstPitch", ctypes.c_size_t),
        ("WidthInBytes", ctypes.c_size_t),
        ("Height", ctypes.c_size_t),
    ]


class NvofMotionEstimator:
    """用 NVIDIA NVOFA 硬件光流（驱动自带的 nvofapi64.dll + nvcuda.dll）估计光流。

    接口与 :class:`MotionEstimator` 一致：``estimate(current, previous)`` 返回
    float16 (height, width, 2)，current → previous 位移，单位源像素。

    - 直接在源分辨率上计算（输出网格 4×4 像素一格，双线性放大回全分辨率）；
    - 复用 CUDA primary context（与 PyTorch 共享，操作前后成对 push/pop，不干扰
      PyTorch 的当前上下文）；GPU 缓冲仅数 MB；
    - 每个会话占用一块 NVOF 句柄与缓冲，用完调用 :meth:`close()` 释放。
    """

    backend_label = "NVOFA"

    def __init__(
        self,
        width: int,
        height: int,
        *,
        grid: int = 4,
        perf: str = NVOF_PERF_DEFAULT,
        temporal_hints: bool = False,
        use_cost: bool = False,
        device: int | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._closed = True
        self.width = int(width)
        self.height = int(height)
        if not (
            NVOF_MIN_SIDE <= self.width <= NVOF_MAX_SIDE
            and NVOF_MIN_SIDE <= self.height <= NVOF_MAX_SIDE
        ):
            raise FlowBackendUnavailable(
                f"NVOFA 支持的图像边长范围为 {NVOF_MIN_SIDE}–{NVOF_MAX_SIDE} 像素，"
                f"当前为 {self.width}x{self.height}。"
            )
        if grid not in (1, 2, 4):
            raise ValueError(f"NVOFA 输出网格只能是 1、2 或 4，当前为 {grid!r}。")
        perf_text = parse_nvof_perf(perf)
        self.grid = int(grid)
        self.gw = (self.width + self.grid - 1) // self.grid
        self.gh = (self.height + self.grid - 1) // self.grid
        self.perf = perf_text
        self.temporal_hints = bool(temporal_hints)
        self.use_cost = bool(use_cost)
        self._last_frame = None
        self._last_slot = None

        # 无 OpenCV 时用 numpy 双线性上采样，索引/权重只算一次。
        self._x0 = self._x1 = self._wx = self._y0 = self._y1 = self._wy = None
        if cv2 is None:
            xs = (np.arange(self.width, dtype=np.float32) + 0.5) / self.grid - 0.5
            ys = (np.arange(self.height, dtype=np.float32) + 0.5) / self.grid - 0.5
            np.clip(xs, 0.0, self.gw - 1, out=xs)
            np.clip(ys, 0.0, self.gh - 1, out=ys)
            x0 = np.floor(xs).astype(np.intp)
            y0 = np.floor(ys).astype(np.intp)
            self._x0 = x0
            self._x1 = np.minimum(x0 + 1, self.gw - 1)
            self._y0 = y0
            self._y1 = np.minimum(y0 + 1, self.gh - 1)
            self._wx = (xs - x0)[None, :, None].astype(np.float32)
            self._wy = (ys - y0)[:, None, None].astype(np.float32)

        self.device = self._resolve_device(device)
        self._ctx = None
        self._ctx_retained = False
        self._handle = None
        self._in_handles = []
        self._in_ptrs = []
        self._in_pitches = []
        self._out_handle = None
        self._out_ptr = 0
        self._out_pitch = 0
        self._cost_handle = None
        self._cost_ptr = 0
        self._cost_pitch = 0
        self._in_bytes = self.width * 4

        self._init_native()
        self._closed = False

    # ---- 设备 / 环境
    @staticmethod
    def _resolve_device(device: int | None) -> int:
        raw = device
        if raw is None:
            env = os.environ.get(NVOF_ENV_DEVICE, "").strip()
            if env:
                try:
                    raw = int(env)
                except ValueError as exc:
                    raise FlowBackendUnavailable(
                        f"环境变量 {NVOF_ENV_DEVICE} 必须是整数 GPU 序号，当前为 {env!r}。"
                    ) from exc
        if raw is None:
            return 0
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)) or raw < 0:
            raise FlowBackendUnavailable(f"NVOFA 的 GPU 序号必须是非负整数，当前为 {raw!r}。")
        return int(raw)

    @staticmethod
    def _disabled_by_env() -> bool:
        raw = os.environ.get(NVOF_ENV_DISABLE, "").strip().lower()
        return raw in ("0", "false", "off", "no", "disabled")

    # ---- 底层绑定
    def _set_sig(self, fn, restype, argtypes):
        fn.restype = restype
        fn.argtypes = argtypes
        return fn

    def _cuda_fn(self, name: str, prefer_v2: bool = False):
        fn = None
        if prefer_v2:
            fn = getattr(self._cuda, name + "_v2", None)
        if fn is None:
            fn = getattr(self._cuda, name, None)
        if fn is None:
            raise FlowBackendUnavailable(f"驱动 nvcuda.dll 缺少导出函数 {name}。")
        return fn

    def _cuda_error(self, code: int) -> str:
        try:
            ptr = ctypes.c_char_p()
            if self._cuGetErrorName is not None and self._cuGetErrorName(code, ctypes.byref(ptr)) == 0 and ptr.value:
                return f"{ptr.value.decode('ascii', 'replace')}（{code}）"
        except Exception:  # noqa: BLE001
            pass
        return f"CUDA 错误码 {code}"

    def _nvof_error(self, what: str, code: int) -> str:
        text = f"{what} 失败：{_nvof_status_text(code)}"
        if self._handle and self._last_error is not None:
            buf = ctypes.create_string_buffer(256)
            size = ctypes.c_uint32(256)
            try:
                if self._last_error(self._handle, ctypes.cast(buf, ctypes.c_void_p), ctypes.byref(size)) == _NVOF_SUCCESS:
                    message = buf.value.decode("utf-8", "replace").strip()
                    if message:
                        text += f"；{message}"
            except Exception:  # noqa: BLE001
                pass
        return text

    def _push_ctx(self) -> None:
        code = self._cuCtxPushCurrent(self._ctx)
        if code != 0:
            raise FlowBackendError(f"切换 CUDA 上下文失败：{self._cuda_error(code)}")

    def _pop_ctx(self) -> None:
        out = ctypes.c_void_p()
        try:
            self._cuCtxPopCurrent(ctypes.byref(out))
        except Exception:  # noqa: BLE001
            pass

    def _init_native(self) -> None:
        if self._disabled_by_env():
            raise FlowBackendUnavailable(
                f"已通过环境变量 {NVOF_ENV_DISABLE} 禁用 NVOFA 硬件光流。"
            )
        if os.name != "nt":
            raise FlowBackendUnavailable("NVOFA 硬件光流仅支持 Windows。")
        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is None:
            raise FlowBackendUnavailable("当前 Python 环境不支持加载 Windows DLL。")
        try:
            self._cuda = win_dll("nvcuda.dll")
            self._nvof = win_dll("nvofapi64.dll")
        except OSError as exc:
            raise FlowBackendUnavailable(
                f"加载 nvcuda.dll / nvofapi64.dll 失败（需要 NVIDIA 显卡与驱动）：{exc}"
            ) from exc

        try:
            self._bind_cuda()
            self._bind_nvof_calls()
        except FlowBackendError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise FlowBackendUnavailable(f"加载 NVOFA 导出函数失败：{exc}") from exc

        code = self._cuInit(0)
        if code != 0:
            raise FlowBackendUnavailable(f"CUDA 初始化失败：{self._cuda_error(code)}")
        count = ctypes.c_int(0)
        code = self._cuDeviceGetCount(ctypes.byref(count))
        if code != 0 or count.value <= 0:
            raise FlowBackendUnavailable("未检测到可用的 NVIDIA CUDA 显卡。")
        if self.device >= count.value:
            raise FlowBackendUnavailable(
                f"指定的 GPU 序号 {self.device} 不存在（共检测到 {count.value} 块显卡）。"
            )
        dev = ctypes.c_int(0)
        code = self._cuDeviceGet(ctypes.byref(dev), self.device)
        if code != 0:
            raise FlowBackendUnavailable(f"获取 CUDA 设备失败：{self._cuda_error(code)}")
        ctx = ctypes.c_void_p()
        code = self._cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev)
        if code != 0 or not ctx.value:
            raise FlowBackendUnavailable(f"获取 CUDA 主上下文失败：{self._cuda_error(code)}")
        self._ctx = ctx
        self._ctx_retained = True

        try:
            self._push_ctx()
            try:
                funcs = _NvofFuncList()
                code = self._nvof_create_instance(NVOF_API_VERSION, ctypes.byref(funcs))
                if code != _NVOF_SUCCESS:
                    raise FlowBackendUnavailable(
                        f"NvOFAPICreateInstanceCuda 失败：{_nvof_status_text(code)}"
                    )
                self._bind_nvof(funcs)
                self._create_session()
            finally:
                self._pop_ctx()
        except BaseException:
            self._release_native()
            raise
        self.info = (
            f"nvof=2.0, grid={self.grid}, perf={self.perf}, size={self.width}x{self.height}, "
            f"flow={self.gw}x{self.gh}, device={self.device}, "
            f"temporal={'on' if self.temporal_hints else 'off'}, "
            f"cost={'on' if self.use_cost else 'off'}"
        )

    def _bind_cuda(self) -> None:
        self._cuInit = self._set_sig(self._cuda_fn("cuInit"), ctypes.c_int, [ctypes.c_uint])
        self._cuDeviceGetCount = self._set_sig(
            self._cuda_fn("cuDeviceGetCount"), ctypes.c_int, [ctypes.POINTER(ctypes.c_int)]
        )
        self._cuDeviceGet = self._set_sig(
            self._cuda_fn("cuDeviceGet"), ctypes.c_int,
            [ctypes.POINTER(ctypes.c_int), ctypes.c_int],
        )
        self._cuDevicePrimaryCtxRetain = self._set_sig(
            self._cuda_fn("cuDevicePrimaryCtxRetain"), ctypes.c_int,
            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int],
        )
        self._cuDevicePrimaryCtxRelease = self._set_sig(
            self._cuda_fn("cuDevicePrimaryCtxRelease"), ctypes.c_int, [ctypes.c_int]
        )
        self._cuCtxPushCurrent = self._set_sig(
            self._cuda_fn("cuCtxPushCurrent", True), ctypes.c_int, [ctypes.c_void_p]
        )
        self._cuCtxPopCurrent = self._set_sig(
            self._cuda_fn("cuCtxPopCurrent", True), ctypes.c_int, [ctypes.POINTER(ctypes.c_void_p)]
        )
        self._cuCtxSynchronize = self._set_sig(
            self._cuda_fn("cuCtxSynchronize"), ctypes.c_int, []
        )
        self._cuMemcpy2D = self._set_sig(
            self._cuda_fn("cuMemcpy2D", True), ctypes.c_int, [ctypes.POINTER(_CudaMemcpy2D)]
        )
        try:
            get_name = self._cuda_fn("cuGetErrorName")
            self._cuGetErrorName = self._set_sig(
                get_name, ctypes.c_int, [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
            )
        except FlowBackendUnavailable:
            self._cuGetErrorName = None

    def _bind_nvof_calls(self) -> None:
        create_instance = getattr(self._nvof, "NvOFAPICreateInstanceCuda", None)
        if create_instance is None:
            raise FlowBackendUnavailable("nvofapi64.dll 缺少 NvOFAPICreateInstanceCuda 导出。")
        self._nvof_create_instance = self._set_sig(
            create_instance, ctypes.c_int,
            [ctypes.c_uint32, ctypes.POINTER(_NvofFuncList)],
        )

    def _bind_nvof(self, funcs: _NvofFuncList) -> None:
        win_fn = ctypes.WINFUNCTYPE
        table = {
            "create": ("nvCreateOpticalFlowCuda", ctypes.c_int,
                       [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]),
            "init": ("nvOFInit", ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(_NvofInitParams)]),
            "create_buf": ("nvOFCreateGPUBufferCuda", ctypes.c_int,
                           [ctypes.c_void_p, ctypes.POINTER(_NvofBufferDesc), ctypes.c_int,
                            ctypes.POINTER(ctypes.c_void_p)]),
            "buf_ptr": ("nvOFGPUBufferGetCUdeviceptr", ctypes.c_uint64, [ctypes.c_void_p]),
            "buf_stride": ("nvOFGPUBufferGetStrideInfo", ctypes.c_int,
                           [ctypes.c_void_p, ctypes.POINTER(_NvofStrideInfo)]),
            "execute": ("nvOFExecute", ctypes.c_int,
                        [ctypes.c_void_p, ctypes.POINTER(_NvofExecInput),
                         ctypes.POINTER(_NvofExecOutput)]),
            "destroy_buf": ("nvOFDestroyGPUBufferCuda", ctypes.c_int, [ctypes.c_void_p]),
            "destroy": ("nvOFDestroy", ctypes.c_int, [ctypes.c_void_p]),
            "last_error": ("nvOFGetLastError", ctypes.c_int,
                           [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]),
        }
        for attr, (name, restype, argtypes) in table.items():
            ptr = getattr(funcs, name)
            if not ptr:
                raise FlowBackendUnavailable(f"NVOFA 函数列表缺少 {name}（驱动版本过旧？）。")
            setattr(self, "_" + attr, win_fn(restype, *argtypes)(ptr))

    def _create_buffer(self, width: int, height: int, usage: int, fmt: int,
                       what: str) -> tuple[ctypes.c_void_p, int, int]:
        desc = _NvofBufferDesc(width=width, height=height, bufferUsage=usage, bufferFormat=fmt)
        handle = ctypes.c_void_p()
        code = self._create_buf(self._handle, ctypes.byref(desc), _NVOF_CUDA_DEVICEPTR, ctypes.byref(handle))
        if code != _NVOF_SUCCESS or not handle.value:
            raise FlowBackendUnavailable(f"创建 {what} GPU 缓冲失败：{_nvof_status_text(code)}")
        info = _NvofStrideInfo()
        code = self._buf_stride(handle, ctypes.byref(info))
        if code != _NVOF_SUCCESS:
            self._destroy_buf(handle)
            raise FlowBackendUnavailable(f"读取 {what} GPU 缓冲步长失败：{_nvof_status_text(code)}")
        return handle, int(self._buf_ptr(handle)), int(info.strideInfo[0].strideXInBytes)

    def _create_session(self) -> None:
        handle = ctypes.c_void_p()
        code = self._create(self._ctx, ctypes.byref(handle))
        if code != _NVOF_SUCCESS or not handle.value:
            raise FlowBackendUnavailable(f"nvCreateOpticalFlowCuda 失败：{_nvof_status_text(code)}")
        self._handle = handle
        params = _NvofInitParams(
            width=self.width,
            height=self.height,
            outGridSize=self.grid,
            hintGridSize=0,
            mode=_NVOF_MODE_OPTICALFLOW,
            perfLevel=_NVOF_PERF_LEVELS[self.perf],
            enableExternalHints=0,
            enableOutputCost=1 if self.use_cost else 0,
            hPrivData=None,
            disparityRange=0,
            enableRoi=0,
        )
        code = self._init(handle, ctypes.byref(params))
        if code != _NVOF_SUCCESS:
            raise FlowBackendUnavailable(self._nvof_error("nvOFInit", code))
        for index in range(2):
            bh, ptr, pitch = self._create_buffer(
                self.width, self.height, _NVOF_USAGE_INPUT, _NVOF_FORMAT_ABGR8, f"输入帧 {index + 1}"
            )
            self._in_handles.append(bh)
            self._in_ptrs.append(ptr)
            self._in_pitches.append(pitch)
        self._out_handle, self._out_ptr, self._out_pitch = self._create_buffer(
            self.gw, self.gh, _NVOF_USAGE_OUTPUT, _NVOF_FORMAT_SHORT2, "光流输出"
        )
        if self.use_cost:
            self._cost_handle, self._cost_ptr, self._cost_pitch = self._create_buffer(
                self.gw, self.gh, _NVOF_USAGE_COST, _NVOF_FORMAT_UINT8, "置信度输出"
            )

    # ---- 传输
    def _upload(self, ptr: int, pitch: int, rgba: np.ndarray) -> None:
        row = self._in_bytes
        if pitch == row:
            code = self._cuMemcpyHtoD(ctypes.c_uint64(ptr), rgba.ctypes.data_as(ctypes.c_void_p),
                                      ctypes.c_size_t(row * self.height))
            if code != 0:
                raise FlowBackendError(f"上传帧到 GPU 失败：{self._cuda_error(code)}")
            return
        desc = _CudaMemcpy2D(
            srcXInBytes=0, srcY=0, srcMemoryType=_CU_MEMORYTYPE_HOST,
            srcHost=rgba.ctypes.data_as(ctypes.c_void_p), srcPitch=row,
            dstXInBytes=0, dstY=0, dstMemoryType=_CU_MEMORYTYPE_DEVICE,
            dstDevice=ptr, dstPitch=pitch, WidthInBytes=row, Height=self.height,
        )
        code = self._cuMemcpy2D(ctypes.byref(desc))
        if code != 0:
            raise FlowBackendError(f"上传帧到 GPU 失败：{self._cuda_error(code)}")

    def _download(self, ptr: int, pitch: int, dst: np.ndarray, row: int) -> None:
        height = int(dst.shape[0])
        if pitch == row:
            code = self._cuMemcpyDtoH(dst.ctypes.data_as(ctypes.c_void_p), ctypes.c_uint64(ptr),
                                      ctypes.c_size_t(row * height))
            if code != 0:
                raise FlowBackendError(f"读取光流结果失败：{self._cuda_error(code)}")
            return
        desc = _CudaMemcpy2D(
            srcXInBytes=0, srcY=0, srcMemoryType=_CU_MEMORYTYPE_DEVICE,
            srcDevice=ptr, srcPitch=pitch,
            dstXInBytes=0, dstY=0, dstMemoryType=_CU_MEMORYTYPE_HOST,
            dstHost=dst.ctypes.data_as(ctypes.c_void_p), dstPitch=row,
            WidthInBytes=row, Height=height,
        )
        code = self._cuMemcpy2D(ctypes.byref(desc))
        if code != 0:
            raise FlowBackendError(f"读取光流结果失败：{self._cuda_error(code)}")

    # 便捷别名：让 _upload/_download 也能按名称调用 H2D/D2H
    def _ensure_copy_bindings(self) -> None:
        if hasattr(self, "_cuMemcpyHtoD"):
            return
        self._cuMemcpyHtoD = self._set_sig(
            self._cuda_fn("cuMemcpyHtoD", True), ctypes.c_int,
            [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t],
        )
        self._cuMemcpyDtoH = self._set_sig(
            self._cuda_fn("cuMemcpyDtoH", True), ctypes.c_int,
            [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t],
        )

    # ---- 光流结果
    def _prepare_rgba(self, frame, label: str) -> np.ndarray:
        array = np.asarray(frame)
        if array.ndim != 3 or array.shape[2] not in (3, 4) or array.dtype != np.uint8:
            raise ValueError(
                f"光流输入帧（{label}）必须是 uint8 的 (高, 宽, 3 或 4) 数组，"
                f"当前为 {array.shape} {array.dtype}。"
            )
        if array.shape[:2] != (self.height, self.width):
            raise ValueError(
                f"光流输入帧尺寸应为 高 {self.height}×宽 {self.width}，当前为 {tuple(array.shape[:2])}。"
            )
        if array.shape[2] == 4:
            return np.ascontiguousarray(array)
        rgba = np.empty((self.height, self.width, 4), dtype=np.uint8)
        rgba[..., :3] = array
        rgba[..., 3] = 255
        return rgba

    def _upsample_flow(self, grid_flow: np.ndarray) -> np.ndarray:
        if cv2 is not None:
            wide = cv2.resize(grid_flow, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            return np.ascontiguousarray(wide.astype(np.float16))
        top = grid_flow[self._y0]
        top = top[:, self._x0] * (1.0 - self._wx) + top[:, self._x1] * self._wx
        bottom = grid_flow[self._y1]
        bottom = bottom[:, self._x0] * (1.0 - self._wx) + bottom[:, self._x1] * self._wx
        out = top * (1.0 - self._wy) + bottom * self._wy
        return np.ascontiguousarray(out.astype(np.float16))

    def reset(self) -> None:
        """清除上一帧缓存；启用时域提示时重建 NVOFA 会话以清空硬件时域历史。"""
        with self._lock:
            self._last_frame = None
            self._last_slot = None
            if self.temporal_hints and not self._closed:
                self._release_native()
                self._init_native()

    def estimate(self, current_rgba: np.ndarray, previous_rgba: np.ndarray) -> np.ndarray:
        """返回 current → previous 的 float16 (H, W, 2) 位移（源像素）。"""
        current = self._prepare_rgba(current_rgba, "当前帧")
        with self._lock:
            if self._closed:
                raise FlowBackendError("NVOFA 会话已关闭，不能再估计光流。")
            self._ensure_copy_bindings()
            reuse = previous_rgba is self._last_frame and self._last_slot is not None
            if not reuse:
                previous = self._prepare_rgba(previous_rgba, "上一帧")
            self._push_ctx()
            try:
                cur_slot = 1 - self._last_slot if reuse else 0
                ref_slot = 1 - cur_slot
                self._upload(self._in_ptrs[cur_slot], self._in_pitches[cur_slot], current)
                if not reuse:
                    self._upload(self._in_ptrs[ref_slot], self._in_pitches[ref_slot], previous)
                ein = _NvofExecInput(
                    inputFrame=self._in_handles[cur_slot],
                    referenceFrame=self._in_handles[ref_slot],
                    externalHints=None,
                    disableTemporalHints=0 if self.temporal_hints else 1,
                    padding=0,
                    hPrivData=None,
                    padding2=0,
                    numRois=0,
                    roiData=None,
                )
                eout = _NvofExecOutput(
                    outputBuffer=self._out_handle,
                    outputCostBuffer=self._cost_handle if self.use_cost else None,
                    hPrivData=None,
                )
                code = self._execute(self._handle, ctypes.byref(ein), ctypes.byref(eout))
                if code != _NVOF_SUCCESS:
                    raise FlowBackendError(self._nvof_error("nvOFExecute", code))
                code = self._cuCtxSynchronize()
                if code != 0:
                    raise FlowBackendError(f"等待 NVOFA 计算完成失败：{self._cuda_error(code)}")
                flow_i16 = np.empty((self.gh, self.gw, 2), dtype=np.int16)
                self._download(self._out_ptr, self._out_pitch, flow_i16, self.gw * 4)
                if self.use_cost:
                    cost = np.empty((self.gh, self.gw), dtype=np.uint8)
                    self._download(self._cost_ptr, self._cost_pitch, cost, self.gw)
                self._last_frame = current
                self._last_slot = cur_slot
            finally:
                self._pop_ctx()
        grid_flow = flow_i16.astype(np.float32) / NVOF_GRID_DIVISOR
        return self._upsample_flow(grid_flow)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._release_native()

    def _release_native(self) -> None:
        handle, self._handle = self._handle, None
        if handle:
            already = False
            try:
                if self._ctx and self._ctx.value:
                    self._push_ctx()
                else:
                    already = True
                try:
                    for bh in self._in_handles + [self._out_handle, self._cost_handle]:
                        if bh:
                            self._destroy_buf(bh)
                    self._destroy(handle)
                finally:
                    if not already:
                        self._pop_ctx()
            except Exception:  # noqa: BLE001
                pass
        self._in_handles = []
        self._in_ptrs = []
        self._in_pitches = []
        self._out_handle = None
        self._cost_handle = None
        self._last_frame = None
        if self._ctx_retained:
            try:
                self._cuDevicePrimaryCtxRelease(self.device)
            except Exception:  # noqa: BLE001
                pass
            self._ctx_retained = False
        self._ctx = None

    def __enter__(self) -> "NvofMotionEstimator":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


class FlowEstimator:
    """光流估计门面：按 flow_backend 选择 NVOFA 或 OpenCV DIS。

    - ``auto``：优先 NVOFA；不可用或运行失败时自动回退 OpenCV DIS，并记录回退原因；
    - ``nvof``：只用 NVOFA，不可用时抛中文错误；
    - ``dis`` ：只用 OpenCV DIS。
    """

    def __init__(
        self,
        width: int,
        height: int,
        *,
        flow_width: int = 960,
        backend: str = FLOW_BACKEND_DEFAULT,
        flow_perf: str = NVOF_PERF_DEFAULT,
        temporal_hints: bool = False,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.flow_width = flow_width
        self.requested = parse_flow_backend(backend)
        self.fallback_reason = ""
        self._nvof: NvofMotionEstimator | None = None
        self._dis: MotionEstimator | None = None
        if self.requested in ("auto", "nvof"):
            try:
                self._nvof = NvofMotionEstimator(
                    self.width, self.height, perf=parse_nvof_perf(flow_perf),
                    temporal_hints=temporal_hints,
                )
            except FlowBackendError as exc:
                if self.requested == "nvof":
                    raise FlowBackendError(f"NVOFA 硬件光流不可用：{exc}") from exc
                self.fallback_reason = str(exc)
                logger.info("QG-DLSS5: NVOFA 不可用，回退 OpenCV DIS（%s）", exc)
        if self._nvof is None:
            self._dis = MotionEstimator(self.width, self.height, flow_width=flow_width)
        self._closed = False
        self._label_snapshot = ""

    @property
    def backend_label(self) -> str:
        if self._closed and self._label_snapshot:
            return self._label_snapshot
        if self._nvof is not None:
            return "NVOFA"
        return "OpenCV DIS（回退）" if self.requested == "auto" else "OpenCV DIS"

    @property
    def info(self) -> str:
        return self._nvof.info if self._nvof is not None else ""

    def estimate(self, current_rgba: np.ndarray, previous_rgba: np.ndarray) -> np.ndarray:
        if self._closed:
            raise FlowBackendError("光流估计器已关闭，不能再估计光流。")
        if self._nvof is not None:
            try:
                return self._nvof.estimate(current_rgba, previous_rgba)
            except FlowBackendError as exc:
                if self.requested != "auto":
                    raise
                logger.warning("QG-DLSS5: NVOFA 光流运行失败，回退 OpenCV DIS：%s", exc)
                self.fallback_reason = str(exc)
                try:
                    self._nvof.close()
                except Exception:  # noqa: BLE001
                    pass
                self._nvof = None
                self._dis = None
        if self._dis is None:
            self._dis = MotionEstimator(self.width, self.height, flow_width=self.flow_width)
        return self._dis.estimate(current_rgba, previous_rgba)

    def reset(self) -> None:
        """清除光流时域历史（场景切换时调用）。"""
        if self._nvof is not None:
            try:
                self._nvof.reset()
            except FlowBackendError as exc:
                # 时域提示会话重建失败时回退到无时域提示，避免中断整段视频。
                logger.warning("QG-DLSS5: NVOFA 时域历史重置失败，回退 OpenCV DIS：%s", exc)
                self.fallback_reason = str(exc)
                try:
                    self._nvof.close()
                except Exception:  # noqa: BLE001
                    pass
                self._nvof = None
                self._dis = None

    def close(self) -> None:
        if not self._closed:
            self._label_snapshot = self.backend_label
        self._closed = True
        if self._nvof is not None:
            try:
                self._nvof.close()
            except Exception:  # noqa: BLE001
                pass
            self._nvof = None

    def __enter__(self) -> "FlowEstimator":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False


def create_motion_estimator(
    width: int,
    height: int,
    *,
    flow_width: int = 960,
    backend: str = FLOW_BACKEND_DEFAULT,
    flow_perf: str = NVOF_PERF_DEFAULT,
    temporal_hints: bool = False,
) -> FlowEstimator:
    """按 flow_backend 创建光流估计器（自动模式优先 NVOFA，失败回退 DIS）。"""
    return FlowEstimator(
        width, height, flow_width=flow_width, backend=backend,
        flow_perf=flow_perf, temporal_hints=temporal_hints,
    )


def _depth_plane(frame: torch.Tensor, width: int, height: int, *, invert: bool) -> np.ndarray:
    """把单帧深度张量 (Hd, Wd[, C]) 转成 (height, width) float32 逆深度。"""
    if not torch.is_tensor(frame):
        raise ValueError(
            f"depth_images 的元素必须是张量，当前为 {type(frame).__name__}。"
        )
    if frame.ndim not in (2, 3):
        raise ValueError(
            f"depth_images 单帧必须是二维或三维张量，当前形状为 {tuple(frame.shape)}。"
        )
    array = (
        frame.detach()
        .to(device="cpu", dtype=torch.float32)
        .clamp(0.0, 1.0)
        .numpy()
    )
    if array.ndim == 2:
        plane = array
    else:
        channels = int(array.shape[2])
        if channels == 1:
            plane = array[..., 0]
        elif channels in (3, 4):
            # 灰度深度图通常三通道相同；带视觉信息的深度图取 RGB 均值更稳。
            plane = array[..., :3].mean(axis=2)
        else:
            raise ValueError(
                f"depth_images 通道数必须为 1、3 或 4，当前为 {channels}。"
            )
    if not np.isfinite(plane).all():
        raise ValueError("depth_images 含 NaN 或 Inf，无法作为深度引导。")
    if plane.shape != (height, width):
        require_cv2()
        plane = cv2.resize(
            np.ascontiguousarray(plane, dtype=np.float32),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
    if invert:
        plane = 1.0 - plane
    return np.ascontiguousarray(np.clip(plane, 0.0, 1.0).astype(np.float32))


class DepthSource:
    """把 depth_images（IMAGE 批次）转成逐帧的 float32 深度图。

    支持两种形式：1 帧（所有帧共用）或不少于输入帧数（逐帧取前 count 帧）。
    尺寸与输入帧不同时自动缩放到会话尺寸；``invert=True`` 把「越亮越远」反转成
    「越亮越近」（桥接层要求值越大越近）。
    """

    def __init__(
        self,
        depth_images,
        frame_count: int,
        width: int,
        height: int,
        *,
        invert: bool = False,
    ) -> None:
        if not torch.is_tensor(depth_images):
            raise ValueError(
                "depth_images 必须是 IMAGE 张量 (帧数, 高, 宽, 通道)，"
                f"当前为 {type(depth_images).__name__}。"
            )
        if depth_images.ndim != 4:
            raise ValueError(
                "depth_images 必须是四维张量 (帧数, 高, 宽, 通道)，"
                f"当前形状为 {tuple(depth_images.shape)}。"
            )
        batch = int(depth_images.shape[0])
        if batch <= 0:
            raise ValueError("depth_images 不能为空（至少需要 1 帧）。")
        if frame_count is not None:
            # frame_count=None 表示视频总帧数未知（如流式 VIDEO 输入），此时不预先校验，
            # 逐帧索引时再检查是否越界。
            frame_count = int(frame_count)
            if frame_count <= 0:
                raise ValueError(f"depth_images 对应帧数必须为正，当前为 {frame_count}。")
            if batch != 1 and batch < frame_count:
                raise ValueError(
                    f"depth_images 帧数不足：需要 1 帧（所有帧共用）或至少 {frame_count} 帧"
                    f"（逐帧），当前为 {batch} 帧。"
                )
        self.tensor = depth_images
        self.batch = batch
        self.frame_count = frame_count
        self.width = int(width)
        self.height = int(height)
        self.invert = bool(invert)

    def __call__(self, index: int) -> np.ndarray:
        if self.batch == 1:
            frame = self.tensor[0]
        else:
            if not 0 <= int(index) < self.batch:
                raise ValueError(
                    f"depth_images 帧数不足：第 {int(index) + 1} 帧没有对应深度图"
                    f"（共 {self.batch} 帧）。"
                )
            frame = self.tensor[index]
        return _depth_plane(frame, self.width, self.height, invert=self.invert)


__all__ = [
    "GUIDANCE_OFF",
    "GUIDANCE_FLOW",
    "GUIDANCE_DEPTH",
    "GUIDANCE_BOTH",
    "GUIDANCE_CHOICES",
    "MIN_FLOW_WIDTH",
    "MAX_FLOW_WIDTH",
    "FLOW_BACKEND_AUTO",
    "FLOW_BACKEND_NVOF",
    "FLOW_BACKEND_DIS",
    "FLOW_BACKEND_CHOICES",
    "FLOW_BACKEND_DEFAULT",
    "NVOF_PERF_CHOICES",
    "NVOF_PERF_DEFAULT",
    "FlowBackendError",
    "FlowBackendUnavailable",
    "parse_flow_backend",
    "parse_guidance",
    "parse_nvof_perf",
    "MotionEstimator",
    "NvofMotionEstimator",
    "FlowEstimator",
    "create_motion_estimator",
    "DepthSource",
]
