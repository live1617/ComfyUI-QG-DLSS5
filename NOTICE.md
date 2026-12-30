# NOTICE — 第三方二进制与许可说明

本目录 / 本插件中的二进制与来源、许可状态如下。**本插件不分发 NVIDIA 运行时库。**

## native/qg_dlssg_native.dll（自研，随源码提供）

- **用途**：DLSSG（NVIDIA DLSS Frame Generation，NGX Feature 11）桥接层，供
  `QG_DLSS5DLSSGInterpolate` 节点调用；导出 `qg_fg_create` / `qg_fg_process_rgba_guided` /
  `qg_fg_process_rgba_multi`（3x~6x 多帧生成：单次命令列表录制全部
  `MultiFrameIndex`、独立 readback 槽、单次 GPU fence 等待）/ `qg_fg_multi_frame_max` /
  `qg_fg_reset` / `qg_fg_destroy` / `qg_fg_info` / `qg_fg_last_error`。
  Python 侧直接传递连续 NumPy 缓冲地址（`ctypes.c_void_p`），无中间字节串拷贝。
- **来源**：本插件自写实现的 C++ 源码（`native/src/qg_dlssg_native.cpp`、
  `native/src/qg_ngx_min.h`），用 MinGW-w64 g++ 编译而成（`native/src/build.bat`）。
  运行时它只加载用户本机驱动自带的 NGX 核心（`_nvngx.dll`）与用户自备的
  `nvngx_dlssg.dll`，不包含任何 NVIDIA 代码或二进制。
- **许可状态**：与插件其余自写源码一致，无第三方来源限制。
- **兼容回退**：`qg_dlss5/dlssg.py` 仍识别旧的文件名 `native/te_dlssg_native.dll`
  （导出 `te_fg_*`），仅在用户自行放置时才会加载；本仓库**不再包含**该文件。
- **签名**：该 DLL 未做代码签名，杀毒软件可能拦截；请将插件 `native/` 目录加入信任。

## native/qg_dlss_sr_native.dll（自研，随源码提供）

- **用途**：DLSS Super Resolution（NGX Feature 1，SuperSampling）桥接层，供
  `QG_DLSS5NativeSR` 与 `QG_DLSS5VideoSR` 节点调用；导出 `qg_sr_create` / `qg_sr_process_rgba` /
  `qg_sr_process_rgba_guided` / `qg_sr_reset` / `qg_sr_destroy` / `qg_sr_info` / `qg_sr_last_error`。
- **来源**：本插件自写实现的 C++ 源码（`native/src/qg_dlss_sr_native.cpp`、
  `native/src/qg_ngx_min.h`），用 MinGW-w64 g++ 编译而成（`native/src/build.bat`）。
  运行时只加载用户本机驱动自带的 NGX 核心（`_nvngx.dll`）与用户自备的
  `nvngx_dlss.dll`，不包含任何 NVIDIA 代码或二进制。
- **许可状态**：与插件其余自写源码一致，无第三方来源限制。
- **签名**：该 DLL 未做代码签名，杀毒软件可能拦截；请将插件 `native/` 目录加入信任。

## NVOFA 硬件光流（不随本插件提供）

- 光流引导（`guidance` 含「光流」且 `flow_backend` 为 `自动（优先 NVOFA）` 或 `硬件 NVOFA`）在运行时
  通过 ctypes 调用 NVIDIA 显示驱动自带的 `nvofapi64.dll`（Optical Flow API 2.0 CUDA 接口）与 `nvcuda.dll`
  （CUDA 驱动 API，复用进程内 CUDA 主上下文）。
- 本插件**不包含、不分发**上述任何 NVIDIA 二进制；`qg_dlss5/guidance.py` 中的结构体/枚举为依据
  NVIDIA Optical Flow SDK 2.0 公开头文件（`nvOpticalFlowCommon.h` / `nvOpticalFlowCuda.h`）自行编写的
  ctypes 声明。驱动或显卡不支持时自动回退 OpenCV DIS（`QG_DLSS5_NVOF=0` 可强制禁用）。

## ffmpeg / ffprobe（不随本插件提供）

视频节点、插帧节点与 VIDEO 流式输入在运行时调用用户本机安装（或 DLSS 5 运行时应用自带）的
`ffmpeg` / `ffprobe` 进程；H.264 终稿与多节点串联时的 FFV1 无损中转（v0.12.0）
均使用本机 ffmpeg 自带的编码器，不额外依赖或分发任何第三方二进制。

## NVIDIA 运行时库（不随本插件提供）

- `nvofapi64.dll` / `nvcuda.dll`（驱动自带，NVOFA 硬件光流与 CUDA 驱动）、
  `nvngx.dll` / `_nvngx.dll`（驱动自带 NGX 核心）、`nvngx_dlss.dll`、`nvngx_dlssnr.dll`、
  `dxgi.dll`、`renodx-dlss5.addon64`（DLSS 5 神经渲染运行时）
  以及 `nvngx_dlssg.dll`（DLSSG 帧生成运行库，本机验证版本 310.9.16）均为 NVIDIA / 第三方专有组件，
  **未包含在本插件仓库中**。请从各自官方渠道获取，并遵守其许可（NVIDIA RTX SDK License 等）。
  DLSS SR 节点（`QG_DLSS5NativeSR`）使用用户自备的 `nvngx_dlss.dll`（通常已随游戏/驱动或
  DLSS 5 运行时安装，本机验证版本 310.8.0.0；须放纯英文路径）。
- 推荐放置位置（均为纯英文路径）：
  - DLSS 5 神经渲染：`ComfyUI/models/DLSS5/runtime/`
  - DLSSG：`ComfyUI/models/DLSS5/dlssg/nvngx_dlssg.dll`
  - DLSS SR：复用 `ComfyUI/models/DLSS5/runtime/nvngx_dlss.dll`（或节点 `sr_runtime_dir` 指定）

## 本插件自写代码

其余 Python / JavaScript / C++ 源码均为本插件自写（参考了 `Blueforcer/ComfyUI-DLSS5-Enhancer` 的
MIT 许可文档与协议常量，以及 `tl2012tl/TE-ComfyUI-DLSS5` 的公开节点功能划分；未复制其源码或二进制）。
DLSSG / DLSS SR 桥接的 NGX 调用顺序与参数语义依据公开 NGX SDK 头文件与运行时行为观察实现（互操作用途）；
NVOFA 光流的 ctypes 结构体/函数表依据 NVIDIA Optical Flow SDK 2.0 公开头文件声明（未使用或分发 SDK 二进制）。
