# ComfyUI-QG-DLSS5

## 介绍

把本机已安装的 NVIDIA DLSS 5 神经渲染（NGX feature 18）、DLSSG 帧生成（NGX Feature 11，2x~6x）与 DLSS 超分（NGX Feature 1，2x/4x）接入 ComfyUI，提供 7 个 V3 节点。插件**不下载、不打包 NVIDIA 运行时二进制**：DLSS 5 神经渲染复用用户自己安装的运行时，DLSSG 与 DLSS SR 使用用户自备的官方运行库，视频编解码使用本机 `ffmpeg` / `ffprobe`。仅支持 Windows。

| 节点 ID | 用途 |
| --- | --- |
| `QG_DLSS5Settings` | 集中设置放大倍率、风格、强度、预设、遮罩、运动与运行时路径 |
| `QG_DLSS5EnhanceImages` | 图像增强（逐帧神经渲染，保留 alpha） |
| `QG_DLSS5EnhanceVideo` | 视频增强（`VIDEO` 或 `IMAGE` 批 → H.264 `VIDEO`） |
| `QG_DLSS5InterpolateFrames` | OpenCV DIS 双向光流 2 倍补帧（非 DLSSG） |
| `QG_DLSS5DLSSGInterpolate` | NVIDIA DLSSG 原生 2x~6x 插帧，可选光流/深度引导 |
| `QG_DLSS5NativeSR` | DLSS SR 图像超分（`IMAGE` → `IMAGE`，2x/4x） |
| `QG_DLSS5VideoSR` | DLSS SR 视频超分（流式 `VIDEO` → `VIDEO`） |

主要特点：

- 视频节点支持 ComfyUI 原生 `VIDEO` 流式输入，逐帧解码、处理、编码，内存峰值与片长无关，自动沿用源帧率与音轨。
- 多个本插件视频节点串联时自动使用临时 FFV1 无损 MKV 中转，仅在最终输出做一次 H.264 编码，避免中间有损累积；中转文件在对象释放时自动删除。
- 中/英文界面随 ComfyUI 语言切换；选项值使用稳定内部键，工作流不因语言变化失效。
- 光流引导优先使用驱动自带的 NVOFA 硬件光流，不可用时自动回退 OpenCV DIS；深度引导由外部深度图提供。

## 使用说明

所有节点位于 `QG-DLSS5` 分类，节点标题、端口名与提示随 ComfyUI 界面语言显示中文或英文。

### 基本接法

1. **图像增强**：`加载图像 → QG_DLSS5EnhanceImages → 保存图像`，用 `QG_DLSS5Settings` 统一管理倍率、风格、强度等参数并接入其 `settings` 输出。
2. **视频增强**：`加载视频 → QG_DLSS5EnhanceVideo（video） → 保存视频`，自动沿用源帧率与音轨；也可接 `images` 帧序列并指定 `fps`，两种方式二选一。
3. **DLSSG 插帧**：`加载视频 → QG_DLSS5DLSSGInterpolate（video） → 保存视频`，通过 `multi_frame` 选择 `2x`~`6x`，输出帧率为源帧率 × 倍率（上限 240 fps）。`3x~6x` 需要 RTX 50 系及较新驱动。
4. **光流插帧**：`加载视频 → QG_DLSS5InterpolateFrames → 保存视频`，在相邻帧之间合成 1 帧（N 帧 → 2N-1 帧），输出 2 倍帧率；无需 DLSSG 运行时，可作为无 DLSSG 环境的补帧方式。
5. **超分**：`QG_DLSS5NativeSR` 处理 `IMAGE`（2x/4x，输出 3 通道）；`QG_DLSS5VideoSR` 处理流式 `VIDEO`（2x/4x，帧数不变，自动沿用帧率与音轨）。

### 常用参数

- `QG_DLSS5Settings`：`upscaling_mode`（`1x`/`1.5x`/`1.724x`/`2x`/`3x`，默认 `1x`）、`nr_intensity`（默认 `0.75`）、`nr_style`、`dlss_model_preset`（默认 `Default`）、`automatic_mask`（默认开）、`motion`（自动/光流/关闭）、`verify_neural_rendering`（默认开，校验神经渲染证据）、`release_vram`（默认开，渲染前释放缓存模型）、`runtime_dir`（可选，手动指定 DLSS 5 运行时目录）。
- 视频节点通用：`images` 与 `video` 二选一；`fps`（仅 `images` 输入生效）、`frame_count`（`0` = 全部帧）、`audio`（可选，未连接时自动混入 `video` 自带音轨）、`output_prefix`、`encoder`（默认自动优先 NVENC，失败回退 libx264）、`crf`（默认 `16`）。
- 插帧与超分节点：`multi_frame`（DLSSG 2x~6x）、`scale`（SR 2x/4x）、`guidance`（关闭 / 光流 / 深度 / 光流 + 深度）、`depth_images`（外部深度图，越亮越近）、`flow_backend`（自动优先 NVOFA / 硬件 NVOFA / OpenCV DIS）、`temporal`（SR 连续时序）。
- 节点返回的 `status` 端口输出中文摘要，包含尺寸、帧数、帧率、编码器、音频、引导后端与运行时版本，可用于排查。

### 运行时路径

按以下顺序自动查找 DLSS 5 运行时，命中即止：

1. `QG_DLSS5Settings` 的 `runtime_dir`
2. 环境变量 `QG_DLSS5_RUNTIME_DIR`（其次 `DLSS5_RUNTIME_DIR`）
3. 插件目录 `config.json` 的 `runtime_dir`（可由 `tools/register_runtime.py` 写入）
4. ComfyUI 内置与外挂 models 目录下的 `DLSS5/runtime/`（也兼容 `DLSS5/` 与 `DLSS.5.Visual.Enhancer/bin/runtime/`）
5. 插件目录 `runtime/`
6. 各盘符根目录、`Program Files`、`LOCALAPPDATA` 下名称含 `dlss` 与 `enhancer`/`visual` 的目录

DLSSG 运行库 `nvngx_dlssg.dll` 依次查找节点 `dlssg_runtime_dir`、环境变量 `QG_DLSS5_DLSSG_RUNTIME_DIR`、models 目录下 `DLSS5/dlssg`、已定位的 DLSS 5 运行时下的 `dlssg` 子目录、插件目录 `runtime/dlssg`。DLSS SR 复用 `nvngx_dlss.dll`，可用 `sr_runtime_dir` 或 `QG_DLSS5_SR_RUNTIME_DIR` 指定。

`ffmpeg` 依次查找 `QG_DLSS5_FFMPEG_PATH`、PATH、运行时应用 `bin/ffmpeg/bin`、`imageio_ffmpeg`；`ffprobe` 查找 `QG_DLSS5_FFPROBE_PATH`、ffmpeg 同目录、PATH。

**运行时与 DLL 路径必须为纯英文（ASCII）**。含中文路径时插件会复制运行库到 `C:\Users\Public\QG-DLSS5\` 下回退加载，建议直接放在纯英文目录。

### 常见提示

- 同一时间只允许一个 DLSS 会话；不要与同类 DLSS 插件同时启用，两者共用运行时并独占显卡。
- 输入图像/视频边长不得小于 64 像素；HDR 按 8bit SDR 处理，高光会裁切；终稿 H.264（yuv420p）不保留 alpha 与 HDR 元数据。
- NVENC 对极小画面（宽约小于 145 像素）会拒绝初始化，自动模式会回退 libx264；手动选择 NVENC 时会报错提示改回自动。
- 光流引导默认优先 NVOFA；`QG_DLSS5_NVOF=0` 可强制使用 OpenCV DIS，`QG_DLSS5_NVOF_DEVICE=<n>` 指定 GPU 序号。
- `nvngx.dll` 实际是可执行程序、自研桥接 DLL 未签名，若被杀毒软件隔离，请将运行时目录与插件 `native/` 加入排除列表。

## 安装说明

### 环境要求

- Windows 10/11 x64；NVIDIA RTX 30 / 40 / 50 系列显卡与较新驱动，`nvidia-smi` 在 PATH 中（RTX 20 及更早不支持；RTX 30 为实验路径，需特定 RenoDX DLSS5 + DLSS NR 文件对）。
- DLSSG 插帧需要 RTX 40/50 系；`3x~6x` 需要 RTX 50 系及较新驱动。DLSS SR 需要支持 DLSS 超分的 RTX 显卡。
- ComfyUI 支持 V3 节点 API 与 `VIDEO` / `AUDIO` 类型（已在 0.50.0 验证）。
- Python 依赖 `numpy`、`cv2`（含 DIS 光流），`torch` 由 ComfyUI 提供。
- 本机安装 `ffmpeg` 与 `ffprobe`（ffmpeg 需带 libx264；有 h264_nvenc 时自动优先）。

### 安装步骤

1. 下载 Release 中的 `ComfyUI-QG-DLSS5_v0.12.0.zip`，解压后把整个 `ComfyUI-QG-DLSS5` 目录放入 `ComfyUI/custom_nodes/`。
2. 准备 NVIDIA 运行时文件（**不随本包分发**，请从自己合法安装的软件或 NVIDIA 官方渠道获取），按纯英文路径放置：

```text
ComfyUI/models/DLSS5/
  runtime/
    nvngx.dll  dxgi.dll  renodx-dlss5.addon64  nvngx_dlss.dll  nvngx_dlssnr.dll
  dlssg/
    nvngx_dlssg.dll
```

`ReShade.ini` 可选，缺失时自动生成；`nvngx_dlss.dll` 同时供 DLSS SR 节点复用。外挂 models 目录（由 `extra_model_paths.yaml` 的 `base_path` 指向）同样可用。也可直接设置环境变量 `QG_DLSS5_RUNTIME_DIR` / `QG_DLSS5_DLSSG_RUNTIME_DIR` 指向已有目录。

3. 把 `ffmpeg` / `ffprobe` 加入 PATH；若不在 PATH，设置 `QG_DLSS5_FFMPEG_PATH` 与 `QG_DLSS5_FFPROBE_PATH` 指向可执行文件完整路径。
4. 将运行时目录与插件 `native/` 加入杀毒软件排除列表，避免 `nvngx.dll` 或自研桥接 DLL 被隔离。
5. 重启 ComfyUI，节点出现在 `QG-DLSS5` 分类。

二进制来源与许可说明见 `NOTICE.md`。
