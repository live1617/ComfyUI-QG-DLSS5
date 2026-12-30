# ComfyUI-QG-DLSS5

把本机已安装的 **DLSS 5 Visual Enhancer** 原生神经渲染（NGX feature 18）、
**NVIDIA DLSSG 帧生成**（NGX Feature 11，2x~6x 插帧）与 **NVIDIA DLSS 超分**
（NGX Feature 1，SuperSampling，2x/4x）接进 ComfyUI，
提供自写的协议客户端、节点、视频编码与中文诊断。**不下载、不打包 NVIDIA 运行时二进制**：
DLSS 5 神经渲染复用用户自己安装的运行时；DLSSG 需要用户把 NVIDIA 官方
`nvngx_dlssg.dll` 放到 `models/DLSS5/dlssg`（纯英文路径）；DLSS SR 需要用户自备
`nvngx_dlss.dll`（与 DLSS 5 运行时同名，多数机器已随游戏/驱动附带）；
图形解码/编码与 VIDEO 流式读取使用本机 ffmpeg / ffprobe（不随插件分发）。

v0.12.0 消除多节点串联的中间 MP4 有损累积：四个 VIDEO 输出节点通过 `io.Hidden.prompt` + `io.Hidden.unique_id`
分析工作流图；当本节点输出被**下游另一个 QG-DLSS5 视频处理节点**消费时，自动把中间产物写成系统临时目录里的
**FFV1 无损 MKV**（`bgr0`，逐像素 RGB 无损、奇数尺寸无需 pad；可选音频为 AAC 直拷或 PCM 无损），
并返回绑定 `weakref.finalize` 的 ComfyUI `VIDEO` 对象，对象释放即自动删除中间文件；
终稿节点（下游为 `SaveVideo` 等）仍按 `encoder`/`crf` 输出 H.264 MP4，由 ComfyUI 的 `SaveVideo`
一次性转码（仅终点一次有损）。不污染 `output` 目录，也不影响第三方 VIDEO 节点链路。契约测试新增 12 项（合计 397 项）。

界面语言切换（中/英文）：节点标题、描述、99 个输入/输出端口名与 tooltip 通过 ComfyUI 官方 `locales/en/main.json`、`locales/zh/main.json` 提供翻译，由 `/api/i18n` 下发给前端；71 个下拉选项通过 `js/qg_dlss5_widgets.js` 挂载官方 `widget.options.getOptionLabel`，按 `document.documentElement.lang` 实时显示中文或英文标签。后端选项值统一为**稳定内部键**（如 `2x`/`3x`、`auto`/`nvof`/`dis`、`balanced`/`quality`/`fast`），工作流 JSON 与 `widget.value` 不随语言改变；前端加载存量节点时会把历史英文/中文标签（含全角/半角括号变体，如 `1x (DLAA / 原生)`、`Default`、`自动`）一次性迁移为稳定内部键，避免 ComfyUI 报「无效输入」，后端解析层同时兼容这些旧值。存量工作流刷新页面即自动修复，无需重存。契约测试合计 405 项。

v0.11.0 性能优化与能力扩展：
1. **Python↔DLL 零拷贝**：`qg_dlss5/dlssg.py` 与 `qg_dlss5/sr.py` 直接把连续 NumPy 数组地址
   交给桥接 DLL（输入只读、输出逐行完整覆盖，双方均不依赖零初始化缓冲），去掉 `tobytes`、
   `create_string_buffer`、`dst.raw` 与 `.copy()` 等中间拷贝。640×480 实测含 DLL 与参数去重后
   DLSSG 4x 逐帧耗时从 10.31 ms 降至 6.61 ms（-35.9%），SR 2x 从 14.91 ms 降至 9.94 ms（-33.3%）。
2. **DLSSG 开放 5x/6x + 多帧单次 fence 流水线**：`multi_frame` 选项扩展为 `2x`/`3x`/`4x`/`5x`/`6x`
   （沿用驱动 `DLSSG.MultiFrameCountMax` 能力校验与 240 fps 输出上限）；`qg_dlssg_native.dll` 将同一
   输入帧的全部 `MultiFrameIndex` 合并进**单次命令列表 + 单次 GPU fence 等待**，各生成帧写入独立
   readback 槽，并消除 `push_eval_params` 中约 20 处重复参数 Set。与旧 DLL 的 A/B 对比输出**逐字节
   一致**；640×480 12 帧实测 4x 提速 1.29x、6x 提速 1.69x。真机 6x（3→18 帧 @144 fps）通过。
3. **NVOFA 可选调优**：DLSSG、NativeSR、VideoSR 三节点新增高级项 `flow_perf`
   （`balanced`/`quality`/`fast`）与 `temporal_hints`（默认关闭；开启时用上一帧光流作时域提示，
   场景切换时自动重建 NVOFA 会话清空硬件历史）；默认不再创建/下载未使用的 confidence cost 缓冲。
   契约测试新增 8 项（合计 383 项）。

v0.10.0 扩展两项能力：
1. **DLSSG 3x/4x 多帧生成**：`QG_DLSS5DLSSGInterpolate` 新增 `multi_frame`（`2x` / `3x` / `4x`，默认 `2x`）；桥接 DLL `native/qg_dlssg_native.dll` 新增导出 `qg_fg_process_rgba_multi` 与 `qg_fg_multi_frame_max`，初始化时读取 NGX `DLSSG.MultiFrameCountMax`（本机 RTX 5060 Ti 驱动为 5，即最高 6x；能力不足抛中文错误），同一输入帧只上传一次、按 `DLSSG.MultiFrameIndex=1..N` 依次 EvaluateFeature 并读回 `DLSSG.OutputInterpolated`；输出 `N × multi_frame` 帧、帧率 = 源帧率 × 倍率（上限 240 fps），`DlssgInterpolator` 支持 2/3/4x 的尾帧补齐、场景切换重置与补帧统计。真机实测 3x（3→9 帧 @72 fps）与 4x（3→12 帧 @96 fps，含 VIDEO 输入与 NVOFA 引导）均通过。
2. **SR 视频超分节点**：新增 `QG_DLSS5VideoSR`，直接以 ComfyUI `VIDEO`（或 `images` 帧序列，二选一）流式逐帧调用 DLSS SR 超分并编码为 `VIDEO`（分辨率 ×2/×4、帧数不变、自动沿用源帧率与音轨），默认开启 `temporal` 连续时序，支持光流（NVOFA/DIS）/深度引导、预设映射（2x→M、4x→L）、运行库版本与 `frame_count`。新增测试 34 项（合计 375 项）。

v0.9.0 为三个视频节点（视频增强 / 光流插帧 / DLSSG 插帧）加入 **VIDEO 流式输入**：
`images` 改为可选并新增可选 `video`（二选一；同时连接或都不连会报中文错误），可直接接 ComfyUI
`VIDEO`（加载视频 / 创建视频 / 保存视频等节点的输出）。节点用 ffprobe 探测尺寸、帧率、帧数与音轨，
用 ffmpeg 管道**逐帧解码 → 处理 → 流式编码**，内存峰值与片长无关（不再需要「获取视频组件」把整段
视频解成 IMAGE 张量）；自动采用视频源帧率（DLSSG 源帧率优先级改为：手动 `output_fps` > 视频源 >
`VHS_VIDEOINFO` > `fps` 兜底）；未连接 `audio` 时自动混入视频自带音轨（原音轨为 AAC 时直接复制，
其它编码转 AAC 192k；按视频帧时长裁剪音频，替代旧的 `-shortest`，避免 AAC 音轨略短时把视频末尾
几帧截掉）；支持 `VideoFromFile` 的 trim（`start_time`/`duration`）与 crop；`BytesIO` 视频源写入
临时文件并在关闭后删除；`VideoFromComponents` 等内存帧源回退为逐帧张量。光流插帧节点另新增高级项
`frame_count`。新增测试 32 项（`ffprobe` 探测、trim/crop、BytesIO 清理、内存回退、三节点 VIDEO
端到端与音频直拷）。
v0.8.0 为光流引导引入硬件光流后端：DLSSG 与 DLSS SR 的 `guidance` 含「光流」时默认优先
**NVIDIA NVOFA**（通过驱动自带的 `nvofapi64.dll` + `nvcuda.dll`，ctypes 直接调用 NVIDIA Optical Flow
CUDA API 2.0），不可用或运行失败时自动回退 OpenCV DIS；两节点新增高级项 `flow_backend`
（`自动（优先 NVOFA）` / `硬件 NVOFA` / `OpenCV DIS`）。实测 NVOFA 640×480 约 3.6 ms/帧、
1280×720 约 8.9 ms/帧（含上采样，比 DIS 快约 5 倍），`status` 追加 `| 光流后端 NVOFA` 或
`| 光流后端 OpenCV DIS（回退）`；`QG_DLSS5_NVOF=0` 可禁用 NVOFA，`QG_DLSS5_NVOF_DEVICE` 指定 GPU 序号。
v0.7.0 优化原生 DLSS SR（`QG_DLSS5NativeSR`）：关闭不需要的 `AlphaUpscaling`；
按倍率映射渲染预设（2x→Performance→M，4x→UltraPerformance→L，桥接层保留
DLAA/Quality/Balanced→K）；接入与 DLSSG 同语义的外部引导（`guidance`：
关闭 / 光流 / 深度 / 光流 + 深度，`depth_images`、`flow_width`、`depth_invert`；
光流需开启 `temporal`）；诊断输出 `nvngx_dlss.dll` 文件版本
（`sr_status()`、会话 info 与节点 status 均显示，如 `310.8.0.0`）；
桥接层新增 `qg_sr_process_rgba_guided`，`QG_DLSS5_SR_LOG` 开启时同时记录 NGX 核心日志。
v0.6.2 精简节点菜单：所有节点直接挂在 `QG-DLSS5` 分类下（去掉「神经渲染」子分类），
并移除「QG DLSS5 后端状态」节点（`describe_backend` 诊断函数保留在代码中，仅不再注册为节点）。
v0.6.1 把「QG DLSS5 设置」节点与 `DlssOptions` 的默认值改为 `nr_intensity=0.75`、
`dlss_model_preset=Default`（其余默认不变：`local_structure_strength=1.5`、
`skin_structure_strength=2.0`、`automatic_mask=true` 等），在保留结构增强的同时减轻
默认的偏暗偏暖；旧工作流里已保存的参数不受影响，手动改回 `1.0 / M` 即恢复旧默认行为。
v0.6.0 把 P3 对齐好的引导能力接到节点：`QG_DLSS5DLSSGInterpolate` 新增 `guidance`
（关闭 / 光流 / 深度 / 光流 + 深度）、`depth_images`（外部深度图 IMAGE）、`flow_width` 与
`depth_invert`；光流由插件内置 OpenCV DIS 自估（current→previous 源像素位移），深度由
用户接入深度图（越亮越近的归一化逆深度），桥接层按与 TE 一致的语义传给 NGX。
v0.5.0 全面对齐 `tl2012tl/TE-ComfyUI-DLSS5` 的公开能力：
- **P1 自动帧率**：`QG_DLSS5DLSSGInterpolate` 新增 `video_info`（`VHS_VIDEOINFO`）与 `output_fps`
  输入，可自动读取 VideoHelperSuite 视频的源帧率；旧 `fps` 参数保留为兜底。
- **P2 原生 DLSS SR**：新增自写桥接 `native/qg_dlss_sr_native.dll`（源码 `native/src/qg_dlss_sr_native.cpp`）
  与节点 `QG_DLSS5NativeSR`，支持 2x/4x 超分（RGBA 保留 alpha、支持奇数尺寸）。
- **P3 桥接对齐**：DLSSG 桥接层的运动/深度引导语义（`MvecScale=1.0`、`DepthInverted=1`、
  current→previous 源像素位移）、奇数尺寸、错误串/错误码、`generated` 语义与 `qg_fg_info`
  契约字段均与 TE 行为一致（四种引导组合逐字节对比一致）。
v0.4.0 把 DLSSG 桥接层改为**插件自写实现** `native/qg_dlssg_native.dll`，不再依赖也不包含
TE 的 `te_dlssg_native.dll`；旧文件名仅作为可选的兼容回退保留。DLSS 5 主链路仍走自写的
「子进程 worker + version-4 协议」，NVIDIA 运行库不随仓库分发。

## 节点

分类：`QG-DLSS5`

| 节点 ID | 显示名 | 输入 → 输出 | 说明 |
| --- | --- | --- | --- |
| `QG_DLSS5Settings` | QG DLSS5 设置 | 13 项参数 → `settings` | 集中收集放大倍率、神经渲染风格与强度、模型预设、自动皮肤遮罩、运动估计与运行时路径 |
| `QG_DLSS5EnhanceImages` | QG DLSS5 图像增强 | `images` + `settings` → `images` | 逐帧送进原生 worker 并取回重建帧；保留 4 通道 alpha；支持单图与多帧时序；1 通道自动转 3 通道 |
| `QG_DLSS5EnhanceVideo` | QG DLSS5 视频增强 | `images` 或 `video`（二选一）+ `settings` + `fps` + `frame_count` + 可选 `audio` → `video` + `status` | 逐帧增强后由 ffmpeg 编码为 H.264 MP4（自动优先 NVENC、失败回退 libx264），可选 AAC 混流；`video` 输入走 ffmpeg 管道流式解码（内存与片长无关、自动取源帧率与源音轨）；下游接 QG 视频节点时自动改走 FFV1 无损中转 |
| `QG_DLSS5InterpolateFrames` | QG DLSS5 光流插帧 | `images` 或 `video`（二选一）+ `fps` + `frame_count` + 可选 `audio` → `video` + `status` | OpenCV DIS 双向光流 2 倍补帧（N 帧 → 2N-1 帧），输出 2 倍帧率视频；场景切换处重复前帧防鬼影；`video` 输入流式逐帧处理；下游接 QG 视频节点时自动改走 FFV1 无损中转；**不是 NVIDIA DLSSG** |
| `QG_DLSS5DLSSGInterpolate` | QG DLSS5 DLSSG 插帧 | `images` 或 `video`（二选一）+ `video_info` + `multi_frame` + `output_fps` + `fps` + `guidance` + 可选 `depth_images` / `audio` → `video` + `status` | NVIDIA DLSSG（Frame Generation，Feature 11）原生 2x~6x 插帧（N 帧 → N×`multi_frame` 帧）；3x~6x 多帧需 RTX 50 系与较新驱动；源帧率自动取 video 帧率 / `video_info`；`video` 输入流式逐帧解码与编码；可选外部引导（光流默认 NVOFA，回退 OpenCV DIS / 外部深度图）；下游接 QG 视频节点时自动改走 FFV1 无损中转；需要 `nvngx_dlssg.dll` |
| `QG_DLSS5NativeSR` | QG DLSS5 原生超分（DLSS SR） | `images` + `scale` + `guidance` + 可选 `depth_images` + `temporal` + `sr_runtime_dir` → `images` + `status` | NVIDIA DLSS 超分（SuperSampling，Feature 1）2x/4x 神经超分；关闭 alpha 上采样（输出 3 通道 RGB）；预设按倍率映射（2x→M、4x→L）；可选光流（默认 NVOFA，回退 DIS）/深度引导；运行库版本诊断 |
| `QG_DLSS5VideoSR` | QG DLSS5 视频超分（DLSS SR） | `images` 或 `video`（二选一）+ `scale` + `fps` + `frame_count` + `guidance` + 可选 `depth_images` / `audio` + 高级项 → `video` + `status` | 用 DLSS SR 对视频流式逐帧 2x/4x 超分并编码为 H.264 `VIDEO`（帧数不变、自动沿用源帧率与音轨）；默认 `temporal=True` 连续时序，支持光流/深度引导与预设/运行库版本诊断；下游接 QG 视频节点时自动改走 FFV1 无损中转 |

### 参数与实测行为（来自上游公开测量）

- `upscaling_mode`：`1x（DLAA / 原生）`、`1.5x（Quality）`、`1.724x（Balanced）`、`2x（Performance）`、`3x（Ultra Performance）`，默认 1x。输出尺寸按倍率放大后取最近偶数，长边不超过 7680、短边不超过 4320。
- `dlss_model_preset`：`Default / J / K / L / M`，默认 `Default`。Default、J、K 最柔和，L、M 明显重建更多皮肤与头发纹理；若 worker 报告实际应用了别的预设，会直接报错，此时改回 `Default`。
- `automatic_mask`（默认开）与 `skin_structure_strength`（默认 2.0，-1 交给模型）：关闭遮罩后皮肤强度无效。
- `nr_intensity` 默认 0.75，取值 0–2；当前运行时实测大于 1.0 不再增强，小于 1.0 会向原图回混。
- `nr_preset` 当前运行时各值输出一致；保留是为兼容上游协议字段。
- `local_structure_strength` 默认 1.5，`local_tone_strength` 默认 1.0，`nr_style` 的 `Cinematic` 会加深阴影并改变色调。
- `motion`：`自动` 单图不使用光流、多帧启用；`光流` 强制使用 OpenCV DIS 估计；`关闭` 只适用于连续画面。场景切换用下采样灰度平均差判定（阈值 `scene_change_threshold` 默认 0.24），超过即重置时序历史。
- `verify_neural_rendering`（默认开）：渲染后解析 `ReShade.log`，必须找到三条签名 feature 18 证据，否则报错，视频节点同时删除半成品，避免悄悄退回普通放大。
- `release_vram`（默认开）：渲染前卸载 ComfyUI 缓存模型并清空显存缓存；若画布上后续还要继续用同一批模型可关闭。

### 视频增强节点（`QG_DLSS5EnhanceVideo`）

- `images`（可选）：按播放顺序排列的帧序列，两条边都不得小于 64 像素；与 `video` 二选一。
- `video`（可选，ComfyUI `VIDEO` 类型）：与 `images` 二选一。用 **ffmpeg 管道流式逐帧解码**（RGBA8），逐帧增强并流式编码，**内存峰值与片长无关**；自动采用视频源帧率（`fps` 参数不再生效）；支持 `VideoFromFile` 的 trim（`start_time`/`duration`）与 crop；`BytesIO` 视频源会先落临时文件，结束后删除；`VideoFromComponents` 等内存帧源回退为逐帧张量。`images` 与 `video` 同时连接或都不连接会报中文错误。
- `fps`（默认 30）：输出视频帧率，**仅 `images` 输入时生效**；接「获取视频组件（GetVideoComponents）」的 `fps` 输出即可保持源帧率；连接 `video` 时自动取视频源帧率。
- `frame_count`（默认 0）：`0` = 全部输入帧；大于 0 只处理前 N 帧；`images` 超过输入帧数会报中文错误（`video` 若探测到精确帧数超过也会报错，帧数未知如 trim 后则只读取前 N 帧）。画布上 0 显示为「全部帧」，存储值不变。
- `audio`（可选）：ComfyUI `AUDIO`（`waveform` + `sample_rate`），写成 16bit PCM WAV 后由 ffmpeg 编码为 AAC 192k。**未连接 `audio` 而 `video` 自带音轨时自动混入原视频音轨**（AAC 原音轨直接复制，其它编码转 AAC 192k）。音频统一按视频帧时长（帧数 ÷ 帧率，留半帧余量）裁剪上限，不再使用 `-shortest`（AAC 音轨常比画面略短，`-shortest` 会截掉视频末尾的帧）。
- `output_prefix`（默认 `QG-DLSS5/video`）：相对 ComfyUI `output` 目录的前缀，自动编号为 `video_00001_.mp4`；禁止绝对路径、盘符与 `..`，路径越界会直接报错。
- `encoder`（默认 `自动（NVENC 优先）`）：先按目标尺寸真实试编码一次 `h264_nvenc`，成功才使用；失败（显卡被占、尺寸过小等）自动回退 `libx264`。显式选 `NVENC` 不可用时直接报错提示改回自动。`crf`（默认 16，0–51）：NVENC 下作 QP，libx264 下作 CRF。
- 奇数宽高会自动补 1 像素黑边到偶数（`yuv420p` 要求），输出文件尺寸以 2 对齐后的为准。
- 输出：`video` 为 ComfyUI `VIDEO` 对象（可接「保存视频」或继续处理），`status` 为中文摘要（尺寸、帧数、帧率、编码器、音频、路径）。

典型链路：`加载视频 → 获取视频组件` →（`images` / `fps` / `audio`）→ `QG_DLSS5EnhanceVideo` → `保存视频`；
或直接 `加载视频 → QG_DLSS5EnhanceVideo（video） → 保存视频`（流式解码，无需把整段视频解成帧张量；音频自动跟随）。

### 光流插帧节点（`QG_DLSS5InterpolateFrames`）

- `images`（可选）与 `video`（可选，ComfyUI `VIDEO`）二选一；`video` 走 ffmpeg 管道流式逐帧解码、逐帧插帧、流式编码（内存峰值与片长无关），自动采用视频源帧率（`fps` 参数不再生效），支持 trim/crop，未连接 `audio` 时自动混入视频自带音轨（AAC 直拷 / 其它转 AAC 192k）。
- 在每对相邻帧之间用 OpenCV DIS 双向稠密光流合成 1 帧，N 帧输入得到 2N-1 帧输出；`fps` 是**输入帧率**（`images` 输入时），输出视频以 `2 × fps` 编码，保持播放时长不变。
- `scene_change_threshold`（默认 0.32）：相邻帧缩小灰度图的平均绝对差超过阈值时视为场景切换，不合成跨场景中间帧而重复前帧，避免鬼影；`status` 会报告切换次数。
- `flow_width`（默认 960）：光流计算的最大宽度，越大越准也越慢；遮挡/新露出区域（双向 warp 差异大）退回交叉淡化。
- 同样支持可选 `audio`、`output_prefix`、`encoder`、`crf` 与高级项 `frame_count`（0 = 全部帧，大于 0 只取前 N 帧，至少 2 帧），输出 `VIDEO` + `status`，奇数尺寸自动补偶。
- 说明：这是独立的运动补偿插帧，不是神经网络插帧；若本机具备 DLSSG 运行时与 RTX 40/50 系显卡，建议改用下方的 **DLSSG 插帧**节点，或把本节点当作无 DLSSG 环境下的回退。

### DLSSG 插帧节点（`QG_DLSS5DLSSGInterpolate`）

- 调用 NVIDIA **DLSS Frame Generation（NGX Feature 11）** 在每两帧真实画面之间生成 1~5 帧，由 `multi_frame` 决定：`2x` 每对生成 1 帧（N → 2N）、`3x` 生成 2 帧（N → 3N）、`4x` 生成 3 帧（N → 4N）、`5x` 生成 4 帧（N → 5N）、`6x` 生成 5 帧（N → 6N）；首帧只建立时序历史，结尾按最后一帧补齐保持时长；输出视频以 **源帧率 × multi_frame** 编码（上限 240 fps）。
- **多帧生成契约（v0.11.0 优化）**：`DlssgSession(multiplier=2..6)` 初始化时通过 `qg_fg_multi_frame_max` 读取驱动 `DLSSG.MultiFrameCountMax`（本机 RTX 5060 Ti + 310.9.16 驱动为 5，即最高 6x），若 `multiplier - 1` 超过该值会抛中文错误并提示降低倍率。桥接层 `qg_fg_process_rgba_multi` 对同一输入帧只上传一次，将 `DLSSG.MultiFrameCount = multiplier - 1` 与 `DLSSG.MultiFrameIndex = 1..count` 的全部评估录入**单次命令列表**，各索引写入独立 readback 槽后**只等一次 GPU fence**，再从 `DLSSG.OutputInterpolated` 读回中间帧；`push_eval_params` 已去除约 20 处重复 Set；Python 侧以零拷贝 NumPy 缓冲传参/收帧。与逐索引 fence 版本 A/B 对比输出逐字节一致，640×480 12 帧 4x 提速 1.29x、6x 提速 1.69x；`status` 在 3x~6x 时追加 `| 多帧生成 6x，驱动上限 6x`，并统计 `DLSSG 生成 N 帧 | 补帧 M 帧`。
- **输入**：`images`（IMAGE 帧批次）与 `video`（ComfyUI `VIDEO`，可选）二选一；`video` 走 ffmpeg 管道流式逐帧解码、插帧、流式编码，内存峰值与片长无关，支持 trim/crop，未连接 `audio` 时自动混入视频自带音轨。
- **源帧率优先级**：`output_fps`（手动值，> 0 生效，0 = 自动）→ `video` 输入自带的源帧率（`status` 标注 `来自 视频源`）→ `video_info`（`VHS_VIDEOINFO`，依次读取 `loaded_fps` / `fps` / `source_fps` / `frame_rate` 中的首个有效正值）→ 旧 `fps` 参数兜底（默认 30，1–120）。`output_fps` 合法范围 0–240，超界或非数字会报中文错误；源帧率乘 `multi_frame` 后超过 240 fps 也会报中文错误。
- 接法：① 原生 VIDEO 流式：`加载视频 → QG_DLSS5DLSSGInterpolate（video） → 保存视频`，自动取源帧率与音轨；② VHS 帧序列：把「加载视频（VideoHelperSuite）」的 `VIDEOINFO` 输出连到 `video_info`、再连 `images`（`FPS` 输出可留空，`output_fps=0` 时自动读取），保持源帧率乘 `multi_frame` 输出。
- 与光流插帧的区别：DLSSG 是 NVIDIA 训练的光流/帧生成神经网络，运动边界与遮挡处理通常更稳；它**默认自行估计运动**（`guidance=关闭（DLSSG 自行估计）`）；也可选择外部引导（见下）。
- `scene_change_threshold`（默认 0.32）：相邻帧灰度平均差超过阈值视为场景切换，调用 DLSSG 重置时序历史，并重复前一帧占位（不生成跨场景中间帧），`status` 报告切换次数。
- 其余输入与光流插帧一致：可选 `audio`（AAC 混流；连接时优先于 video 自带音轨）、`output_prefix`（默认 `QG-DLSS5/dlssg`）、`encoder`（自动优先 NVENC，失败回退 libx264）、`crf`（默认 16）；另有高级项 `frame_count`（0 = 全部帧；video 帧数未知时限制读取前 N 帧）与 `dlssg_runtime_dir`（可选，手动指定 `nvngx_dlssg.dll` 所在目录）。
- 奇数宽高会先补 1 像素黑边到偶数再交给编码器（`yuv420p` 编码要求；桥接 DLL 本身已原生支持奇数尺寸），输出尺寸按补偶后的为准，`status` 会标注（如 `63x65 → 64x66`）。
- `depth_images` 与 `video` 配合：1 帧共用，或不少于视频帧数时逐帧取用；视频帧数未知（如 trim 后）时不预先校验，逐帧取用越界会报 `depth_images 帧数不足：第 N 帧没有对应深度图`。
- **外部引导（`guidance`）**：默认 `关闭（DLSSG 自行估计）`，此时与旧版完全一致（不向桥接层传 motion/depth）。
  - **光流**：默认优先 **NVIDIA NVOFA 硬件光流**（驱动自带的 `nvofapi64.dll` + `nvcuda.dll`，CUDA API 2.0；按源分辨率计算，4×4 网格 S10.5 定点输出经双线性放大回全分辨率），直接给出「当前帧 → 上一帧」的源像素位移；NVOFA 不可用（非 NVIDIA 显卡/驱动缺失/尺寸不在 32–8192/被环境变量禁用）或运行失败时自动回退 **OpenCV DIS**（`flow_width` 默认 960、范围 128–2048，仅 DIS 生效，越大越准也越慢）。`flow_backend` 可强制 `auto` / `nvof` / `dis`（界面按语言显示为「自动（优先硬件光流）」/「硬件光流（NVOFA）」/「软件光流（OpenCV DIS）」或对应英文）（强制硬件但不可用时抛中文错误）。以**源像素**为单位、`H×W×2 float16` 传给桥接层（`MvecScale=1.0`）；首帧与场景切换后的预热帧不发 motion（由 DLSSG 重建时序）。
  - **深度**：必须连接 `depth_images`（IMAGE）：归一化逆深度 [0, 1]，**越亮越近**（Depth Anything 输出约定）；1 帧则所有帧共用，或不少于输入帧数时逐帧取用；尺寸与输入不同会自动缩放；深度图通道为 1/3/4（多通道取 RGB 均值）；`depth_invert` 打开可把「越亮越远」反相。以 `H×W float32` 传给桥接层（`DepthInverted=1`）。
  - **光流 + 深度**：两者同时传入。插件**不内置深度估计模型**——深度图由工作流里的深度估计节点（如 Depth Anything）或已有 depth 素材接到 `depth_images`；`guidance` 不含「深度」时 `depth_images` 会被忽略。
  - 实测（RTX 5060 Ti，640×480 3 帧）：四种模式均可正常生成视频；光流引导输出与无引导不同；仅深度引导与无引导输出一致（与 TE 对比时的现象一致，该素材下深度单独不改变结果），光流 + 深度与仅光流也不同。
  - 引导数据契约：`motion` 为 `H×W×2 float16`（current→previous，源像素）；`depth` 为 `H×W float32` 归一化逆深度 [0,1]（越大越近）。`status` 在启用引导时会追加 `| 引导 光流` 与 `| 光流后端 NVOFA`（或 `| 光流后端 OpenCV DIS（回退）`）等标注。
  - **NVOFA 可选调优（v0.11.0）**：三个含光流的节点（DLSSG / NativeSR / VideoSR）另提供高级项 `flow_perf`（`balanced` 默认 / `quality` / `fast`）与 `temporal_hints`（默认关闭）。开启 `temporal_hints` 后 NVOFA 使用上一帧光流作时域提示，场景切换时自动重建 NVOFA 会话清空硬件时域历史；`status` 标注形如 `光流后端 NVOFA（fast，时域提示开）`。默认不再创建与下载未使用的 confidence cost 缓冲。OpenCV DIS 回退时这两项忽略。
  - 成本（RTX 5060 Ti，含光流计算与上采样）：NVOFA 640×480 约 3.6 ms/帧、1280×720 约 8.9 ms/帧，首次初始化约 0.1 s（进程内首次 CUDA 初始化另计）；回退的 OpenCV DIS 640×480 约 18 ms/帧、720p 约 43 ms/帧（`flow_width=960`）。
- 需要：Windows、支持 DLSS Frame Generation 的 NVIDIA 显卡（RTX 40/50 系，本机在 RTX 5060 Ti 实测）、较新驱动、NVIDIA 官方 `nvngx_dlssg.dll`（放 `models/DLSS5/dlssg`，**纯英文路径**）以及插件自带的 `native/qg_dlssg_native.dll`（自研桥接，源码见 `native/src/`）。
- 首次初始化 DLSSG 会话约需数秒（依赖驱动编译/缓存），逐帧生成约数毫秒；若运行时缺失或显卡不支持，会抛出中文错误并提示放置路径（不会静默回退到光流插帧）。
- 状态摘要形如：`QG DLSS5 DLSSG 插帧完成：xxx.mp4 | 3 → 6 帧 @ 48 fps（源 24 fps ×2，来自 fps 参数） | 场景切换 0 处 | DLSSG 生成 2 帧 | 补帧 1 帧 | 编码器 NVENC | 音频无 | 输出 ...`；`multi_frame=3x~6x` 时追加 `| 多帧生成 6x，驱动上限 6x`。
- **桥接层错误契约**（与 TE 一致，供调试）：`qg_fg_create` 失败返回空指针，`qg_fg_last_error` 为 `invalid create arguments` / `LoadNvngxDlssg` / `CreateGpuResources` 之一（详细原因写日志，设环境变量 `QG_DLSS5_DLSSG_LOG=<路径>` 开启）；`qg_fg_process_rgba_guided` 与 `qg_fg_process_rgba_multi` 返回码 `0` 成功、`6` 空句柄、`87` 空指针/尺寸不符/`multi_frame_count` 超出 `DLSSG.MultiFrameCountMax`、`21` 会话未就绪、`31` 评估失败；`generated` 仅在成功时写入（0=预热帧，否则为本次生成帧数）。`qg_fg_multi_frame_max` 返回驱动 `DLSSG.MultiFrameCountMax`；`qg_fg_info` 返回 `bridge=qg-dlssg-native-1, feature=11, init=ngx-core, size=WxH, multiplier=2x, multiFrameMax=5, motion=estimated, depth=optional, motionContract=current-to-previous/source-pixels, runtime=…`（`multiplier=2x` 为基础倍率，3x~6x 由 `process_rgba_multi` 的 `multi_frame_count` 决定）。

### 原生 DLSS 超分节点（`QG_DLSS5NativeSR`）

- 调用 NVIDIA **DLSS Super Resolution（NGX Feature 1）** 把 `images` 按 `scale` 放大：`2x` 或 `4x`（默认 `2x`）；只接受 1/3/4 通道，1 通道自动转 3 通道，输出恒为 3 通道 RGB（0..1 浮点）。
- **Alpha 上采样关闭**：节点与桥接只消费 RGB，创建 DLSS 特征时不启用 `AlphaUpscaling`（NGX 日志确认 `Alpha Upscaling Enabled 0`）；输出纹理的 alpha 沿用输入值，不参与网络计算。
- **渲染预设按倍率映射**：NVIDIA DLSS 5 推荐档位为 DLAA/Quality/Balanced→K、Performance→M、UltraPerformance→L；本节点 2x 走 Performance→**M**、4x 走 UltraPerformance→**L**。预设通过 NGX 参数 `DLSS.Hint.Render.Preset.*` 设置（NGX 日志确认 `Using App hint Preset M/L`）。
- `temporal`（默认关）：打开后多帧按连续视频处理、保留 DLSS 内部时序历史（首帧自动 Reset）；关闭则每帧前调用一次重置，做逐帧独立超分。
- **外部引导（`guidance`）**：默认 `关闭（常量深度 0.5 + 零运动）`，此时与旧版一致（不向桥接层传 motion/depth）。
  - **深度**：必须连接 `depth_images`（IMAGE）：归一化逆深度 [0, 1]，**越亮越近**（Depth Anything 约定）；1 帧则所有帧共用，或不少于输入帧数时逐帧取用；尺寸与输入不同自动缩放；通道为 1/3/4（多通道取 RGB 均值）；`depth_invert` 可把「越亮越远」反相。以 `H×W float32` 传给桥接层（创建标志 `DepthInverted=1`，与 DLSSG 语义一致）。单帧/逐帧独立模式也可使用深度引导。
  - **光流**：默认优先 **NVIDIA NVOFA 硬件光流**，不可用或运行失败时回退 **OpenCV DIS**（`flow_backend` 可选 自动/硬件 NVOFA/OpenCV DIS；`flow_width` 仅 DIS 生效）；以源像素为单位、`H×W×2 float16` 传给桥接层（`MV.Scale.X/Y=1.0`）；**必须开启 `temporal` 且至少 2 帧**（否则报中文错误），首帧不传 motion（零运动）。
  - **光流 + 深度**：两者同时传入；`guidance` 不含「深度」时 `depth_images` 会被忽略。桥接层在同一会话中从引导切回默认（传 NULL / 不传）时会自动恢复零运动与常量深度 0.5，不残留上一帧引导。
  - 实测（RTX 5060 Ti，256×192→512×384）：深度引导与光流引导均能改变输出（与无引导输出最大差 70+ 灰阶）；光流方向与 `guidance.py` 约定一致（方块右移 → flow_x 为负）。
- `sr_runtime_dir`（高级项，可留空）：手动指定 `nvngx_dlss.dll` 所在目录或文件；留空按下方发现顺序自动查找。
- 输入输出尺寸限制：单边 ≤ 16384（输出超出会报中文错误）；奇数输入尺寸原生支持。质量档位按倍率自动选择：1x→DLAA、≤1.55x→MaxQuality、≤1.9x→Balanced、≤2.2x→MaxPerformance（2x）、更高→UltraPerformance（4x）。
- **实测耗时（RTX 5060 Ti，310.8.0.0 运行库，`SrSession.process` 单帧稳态）**：320×240 → 640×480 约 3 ms/帧；640×480 → 1280×960 约 7–8.5 ms/帧（含 CPU 上传/读回，轮次间有 ±1–2 ms 波动）；1920×1080 → 3840×2160 约 45–50 ms/帧。关闭 alpha 上采样的 A/B 对照（唯一差异为标志位）在 1080p 下为 45–47 ms vs 旧版 46–49 ms，差异落在轮次波动范围内；NGX 日志已确认标志与预设生效，但本机未复现文档中 15–25% 的整帧提速（该数字针对 GPU 内核时间，端到端主要耗时在上传/读回）。
- **诊断**：`sr_status()`、`describe_backend()`、`SrSession.info`（追加 `runtimeVersion=`）与节点 `status` 会显示 `nvngx_dlss.dll` 的文件版本（如 `310.8.0.0`）；`describe_backend()` 即 `QG-DLSS5 后端状态` 的替代只读诊断。
- 状态摘要形如：`QG DLSS5 原生超分完成：2 帧 | 320x240 → 640x480（2x） | 时序：逐帧独立 | 预设 M | 桥接 qg_dlss_sr_native.dll | 运行库 310.8.0.0`；启用引导时在「预设」后追加 `| 引导 光流 | 光流后端 NVOFA` 等。
- **桥接层错误契约**：`qg_sr_create` 失败返回空指针，`qg_sr_last_error` 为 `invalid create arguments` / `LoadNvngxDlss` / `CreateGpuResources`；`qg_sr_process_rgba` 与 `qg_sr_process_rgba_guided(handle, src, motion, depth, dst, in_bytes, out_bytes)` 返回码 `0` 成功、`6` 空句柄、`87` 空指针或字节数不符、`21` 未就绪、`31` 执行失败。`qg_sr_info` 返回 `bridge=qg-sr-native-1, feature=1, featureName=SuperSampling, init=ngx-core, size=WxH, output=OWxOH, multiplier=2.00x, perfQuality=N, preset=M, color=R8G8B8A8_UNORM, depth=guided-or-constant-0.5, motion=guided-or-zero, alphaUpscaling=off, depthInverted=1, runtime=…`。设 `QG_DLSS5_SR_LOG=<路径>` 开启桥接日志并同时捕获 NGX 核心日志到该文件（会显著变慢，仅供诊断）。
- 需要：Windows、支持 DLSS 超分的 RTX 显卡、较新驱动、NVIDIA 官方 `nvngx_dlss.dll`（本机已验证版本 `310.8.0.0`，**不随本仓库分发**）以及插件自带的 `native/qg_dlss_sr_native.dll`（自研桥接，源码见 `native/src/`）。
- 首帧创建会话约需数秒（依赖驱动初始化）；AI 生成图或非游戏画面若出现纹理过锐/伪影，可尝试换用 2x 或改用 `QG_DLSS5EnhanceImages`（DLSS 5 神经渲染）。

### 视频超分节点（`QG_DLSS5VideoSR`，v0.10.0 新增）

- 把 ComfyUI `VIDEO`（`images` 与 `video` 二选一）逐帧送进 DLSS SR 并按 `scale`（`2x`/`4x`）放大后编码成 H.264 `VIDEO`：帧数不变，输出分辨率 = 源分辨率 × 倍率，帧率自动沿用视频源帧率（接 `images` 时用 `fps`，默认 30）；未连接 `audio` 时自动混入视频自带音轨，手动 `audio` 优先。
- `video` 输入走 ffmpeg 管道流式逐帧解码 → 超分 → 编码，内存峰值与片长无关，支持 trim/crop 与 `frame_count`（0 = 全部帧）。
- `temporal` 默认 **开启**：连续视频帧保留 DLSS 时序历史；关闭则每帧 `reset()` 逐帧独立超分。共享 `QG_DLSS5NativeSR` 的 `guidance`（关闭 / 光流 / 深度 / 光流 + 深度）、`depth_images`、`flow_backend`、`flow_width`、`flow_perf`、`temporal_hints`、`depth_invert`、`sr_runtime_dir` 与预设映射（2x→M、4x→L），光流引导需 `temporal=True`。
- 输出尺寸单边 ≤ 16384（由 DLSS SR 会话上限限制；2x/4x 后必为偶数，满足 yuv420p 编码）；状态摘要形如：`QG DLSS5 视频超分完成：video_sr_00001_.mp4 | 2 帧 | 320x240 → 640x480（2x）@ 24 fps | 时序：连续视频帧 | 预设 M | 引导 光流 | 光流后端 NVOFA | 桥接 qg_dlss_sr_native.dll | 运行库 310.8.0.0 | 编码器 NVENC | 音频无 | 输出 ...`。
- 真机实测（RTX 5060 Ti，320×240 → 640×480，2 帧 @24 fps，NVOFA 光流引导 + NVENC）：约 6 s（含约 5 s 会话初始化），输出尺寸/帧数/帧率经 ffprobe 验证一致。

### 多节点无损中转（v0.12.0）

- **问题**：早期 `LoadVideo → DLSSG → VideoSR → SaveVideo` 串联时，每个 QG 节点都把中间结果编码成有损 H.264 MP4，下一节点再解码处理，导致多道 YUV420 色度抽样与量化误差累积。
- **机制**：四个 VIDEO 输出节点声明 `hidden=[io.Hidden.prompt, io.Hidden.unique_id]`，由 `media.has_downstream_video_node()` 判断本节点输出是否被 `QG_DLSS5EnhanceVideo` / `QG_DLSS5InterpolateFrames` / `QG_DLSS5DLSSGInterpolate` / `QG_DLSS5VideoSR` 之一消费：
  - **是（中间节点）**：写到系统临时目录 `%TEMP%\qg_dlss5_intermediate\qg_<uuid>.mkv`，编码器 FFV1 level 3 / `bgr0` / 4 slices（逐像素 RGB 无损，奇数尺寸无需 pad，忽略 `encoder`/`crf`）；自带音频为 AAC 时直拷，手动 `AUDIO` 或非 AAC 音轨转 `pcm_s16le` 无损；`status` 追加 `| 无损中转 FFV1（仅下游终点编码为 H.264）`。
  - **否（终稿节点、单独运行或下游是第三方节点）**：沿用原有 `output_prefix` 与 H.264 MP4 编码（NVENC 优先，失败回退 libx264），行为与 v0.11.0 完全一致。
- **回收**：中转 `VIDEO` 对象挂 `weakref.finalize`，ComfyUI 释放节点输出后自动删除 `.mkv`；`cleanup_stale_intermediates()` 在每次新建中转前兜底清理超过 24 小时的孤儿文件，不污染 `output` 目录。
- **终点一次性有损**：最后一个 QG 节点（下游为 `SaveVideo`）输出 FFV1 中转，官方 `SaveVideo` 的 `VideoFromFile.save_to()` 检测到 MKV/FFV1 与 MP4/H.264 不匹配后走 PyAV 逐帧转码，**只在终点做一次 H.264 有损编码**（音频转 AAC）；实测 `64×48 3 帧 @24 fps（含 AAC）→ DLSSG 3x → VideoSR 2x → SaveVideo` 输出 `128×96 9 帧 @72 fps`，时长 0.125 s 守恒，音轨保留。
- 中转文件体积约为同素材 H.264 CRF16 的 3–8 倍（取决于画面复杂度），仅短时存在于系统临时目录；端到端内存峰值仍与片长无关。

### 诊断函数（`describe_backend`，不注册为节点）

v0.6.2 起不再提供「QG DLSS5 后端状态」节点；只读诊断函数 `qg_dlss5.nodes_video.describe_backend(runtime_dir)` 仍保留，可在 Python 中直接调用，返回运行时目录、显卡、ffmpeg/编码器、OpenCV、DLSSG 与 DLSS SR 桥接/运行时状态文本（含 `nvngx_dlss.dll` 文件版本），不启动渲染也不占用显卡会话。

## 运行时发现顺序

1. 设置节点的 `runtime_dir`（留空则往下）
2. 环境变量 `QG_DLSS5_RUNTIME_DIR`，其次 `DLSS5_RUNTIME_DIR`
3. 插件目录 `config.json` 的 `runtime_dir`
4. **ComfyUI models 目录下的 `DLSS5`**：包括内置 `ComfyUI/models`，以及 `extra_model_paths.yaml` 外部挂载的 models 目录（如 `E:/ComfyUI/models`、`F:/models`）。可放成 `models/DLSS5/runtime/`（推荐），或把 5 个文件直接放在 `models/DLSS5/`；也兼容 `models/DLSS.5.Visual.Enhancer/bin/runtime/`
5. 插件目录下的 `runtime/`
6. 自动浅层扫描各盘符根目录与 `Program Files`、`Program Files (x86)`、`LOCALAPPDATA` 下名称同时含 `dlss` 与 `enhancer`/`visual` 的目录

填写的路径可以是 models 目录本身、`DLSS5` 目录、runtime 目录本身，也可以是应用根目录（例如 `D:/DLSS.5.Visual.Enhancer`，会自动落到其 `bin/runtime`）。必需文件：`nvngx.dll`、`dxgi.dll`、`renodx-dlss5.addon64`、`nvngx_dlss.dll`、`nvngx_dlssnr.dll`。

推荐把运行时放在 models 目录，便于随模型盘统一管理并被自动发现：

```text
ComfyUI/models/DLSS5/runtime/
  nvngx.dll  dxgi.dll  renodx-dlss5.addon64  nvngx_dlss.dll  nvngx_dlssnr.dll  ReShade.ini
```

外挂挂载的 models 目录（`extra_model_paths.yaml` 里 `base_path` 指向的 models 根）同样会被扫描：把 `DLSS5` 文件夹放到任意一个挂载的 models 根下即可。`ReShade.ini` 可选，不存在时由 worker 按默认参数生成。

### DLSSG 运行时发现顺序（`nvngx_dlssg.dll`）

1. 节点参数 `dlssg_runtime_dir`（显式指定时只检查该目录）
2. 环境变量 `QG_DLSS5_DLSSG_RUNTIME_DIR`
3. ComfyUI **内置 models 与外挂 models 目录**下的 `DLSS5/dlssg`、`DLSS5/runtime/dlssg`、`DLSS.5.Visual.Enhancer/dlssg`
4. 已定位的 DLSS 5 运行时目录下的 `dlssg` 子目录
5. 插件目录 `runtime/dlssg`

目录里只需要一个文件：NVIDIA 官方签名的 `nvngx_dlssg.dll`（从 NVIDIA 官方 Streamline SDK 或 DLSS SDK 获取，本机验证版本 310.9.16；**不随本仓库分发**）。推荐布局：

```text
ComfyUI/models/DLSS5/
  runtime/            # DLSS 5 神经渲染（5 个文件，见上）
  dlssg/
    nvngx_dlssg.dll   # DLSSG 帧生成
```

> **路径必须纯英文（ASCII）**：桥接 DLL 在加载 `nvngx_dlssg.dll` 时无法处理中文路径（实测 `D:\插件开发\...中文...` 会报 `LoadNvngxDlssg`）。若 `dlssg` 目录路径含非 ASCII 字符，插件会自动把 `nvngx_dlssg.dll` 复制到纯英文回退目录（默认 `C:\Users\Public\QG-DLSS5\dlssg_runtime`，可用环境变量 `QG_DLSS5_DLSSG_ASCII_DIR` 改写）再加载。

桥接 DLL 默认取插件目录的 `native/qg_dlssg_native.dll`（自研桥接，源码在 `native/src/`，可用 `native/src/build.bat` 重新编译）；若该文件不存在，会回退查找旧的 `native/te_dlssg_native.dll`（导出名 `te_fg_*`，需自行放置）。也可用环境变量 `QG_DLSS5_DLSSG_DLL` 指定桥接 DLL。

也可运行 `tools/register_runtime.py` 把本机已装运行时写入 `config.json`：

```
LCM-Python/python.exe tools/register_runtime.py
```

### DLSS SR 运行时发现顺序（`nvngx_dlss.dll`）

1. 节点参数 `sr_runtime_dir`（显式指定时只检查该目录）
2. 环境变量 `QG_DLSS5_SR_RUNTIME_DIR`
3. ComfyUI **内置 models 与外挂 models 目录**下的 `DLSS5/runtime`、`DLSS5/bin/runtime`、`DLSS5`（及 `DLSS.5.Visual.Enhancer/...` 对应位置）
4. 已定位的 DLSS 5 运行时目录
5. 插件目录 `runtime/`

通常无需额外放置：DLSS 5 神经渲染运行时里已经带有 `nvngx_dlss.dll`，SR 节点会直接复用。该目录中的 `nvngx_dlss.dll` 若位于含中文的路径，插件会自动复制到纯英文回退目录（默认 `C:\Users\Public\QG-DLSS5\sr_runtime`，可用 `QG_DLSS5_SR_ASCII_DIR` 改写）。桥接 DLL 默认为 `native/qg_dlss_sr_native.dll`，也可用环境变量 `QG_DLSS5_SR_DLL` 指定。

ffmpeg 发现顺序：环境变量 `QG_DLSS5_FFMPEG_PATH` → `PATH` → 运行时应用根目录的 `bin/ffmpeg/bin` → `imageio_ffmpeg` 包。

ffprobe 发现顺序：环境变量 `QG_DLSS5_FFPROBE_PATH` → 与 ffmpeg 同目录 → `PATH`。

## 环境要求

- Windows 10/11；NVIDIA RTX 30 / 40 / 50 系列（RTX 30 为实验路径，要求 RenoDX DLSS5 v4.70 + DLSS NR 310.8.SF-v2 文件对，插件会校验哈希；RTX 20 及更早拒绝）。
- **DLSSG 插帧**需要 RTX 40/50 系（DLSS Frame Generation 硬件要求）与较新驱动；**DLSS SR 超分**需要支持 DLSS 超分的 RTX 显卡与 `nvngx_dlss.dll`。DLSS 5 神经渲染、DLSSG、DLSS SR 可分别缺失，各自报错。
- **NVOFA 硬件光流**（光流引导的默认后端）需要 Windows 与较新的 NVIDIA 驱动（使用驱动自带的 `nvofapi64.dll` 与 `nvcuda.dll`）；不可用时自动回退 OpenCV DIS。
- 较新的 NVIDIA 驱动，`nvidia-smi` 在 PATH 中。
- ComfyUI 含 V3 节点 API 与 `VIDEO` / `AUDIO` 类型（已在 0.50.0、前端 1.59.1 验证）。
- ffmpeg 与 ffprobe（ffmpeg 带 libx264；有 h264_nvenc 时自动优先使用），用于视频节点、插帧节点与 `video` 输入的流式解码（ffprobe 探测尺寸/帧率/帧数/音轨，ffmpeg 管道逐帧解码）。
- Python 依赖：`numpy`；OpenCV（`cv2`，含 DIS 光流）用于补边、光流导引与插帧，ComfyUI 便携版通常已自带；`torch` 由 ComfyUI 提供。**不依赖 PyAV、不依赖 `imageio-ffmpeg`（仅作最后兜底）**。

## 安装

1. 把整个 `ComfyUI-QG-DLSS5` 目录放进 `ComfyUI/custom_nodes/`（或本机已有链接）。
2. 把 DLSS 5 运行时放到 `models/DLSS5/runtime/`（内置 models 或任一外挂 models 目录均可，见上节），或保留本机已安装的 DLSS 5 Visual Enhancer 供自动回退；确认 `ffmpeg` 在 PATH 中（或设置 `QG_DLSS5_FFMPEG_PATH`）；如需固定运行时路径执行一次 `tools/register_runtime.py`。
   如需 DLSSG 插帧，把 NVIDIA 官方 `nvngx_dlssg.dll` 放到 `models/DLSS5/dlssg/`（纯英文路径；外挂 models 目录同样可放）。DLSS SR 节点会复用 `models/DLSS5/runtime/` 里已有的 `nvngx_dlss.dll`，通常无需另放。
3. 重启 ComfyUI，节点出现在 `QG-DLSS5` 分类。

## 验证命令

```
# 契约测试（假 worker / 假 DLSSG 与 SR 会话 + 真 ffmpeg/ffprobe，不依赖显卡，强制关闭 NVOFA 以覆盖 DIS 回退；397 项）
LCM-Python/python.exe tests/test_contracts.py

# 直连真实运行时的烟雾测试（会短暂占用显卡，输出对比图到 tests/smoke_out/）
LCM-Python/python.exe tests/smoke_worker.py --width 640 --height 480 --frames 1

# 真实 GPU 的 DLSSG 插帧冒烟（需要 models/DLSS5/dlssg/nvngx_dlssg.dll；输出到 tests/smoke_out_dlssg/）
LCM-Python/python.exe tests/smoke_dlssg.py
# 带外部引导（off / flow / depth / both）；flow/both 默认优先 NVOFA，可加 --flow-backend nvof|dis 指定
LCM-Python/python.exe tests/smoke_dlssg.py --guidance both --flow-width 640
# VIDEO 流式输入（先用帧生成源视频再以 VIDEO 传给节点，自动取源帧率 24 → 48 fps）
LCM-Python/python.exe tests/smoke_dlssg.py --source video
LCM-Python/python.exe tests/smoke_dlssg.py --source video --guidance flow
# 3x~6x 多帧生成（需 RTX 50 系与较新驱动；可与 --source video / --guidance / --flow-backend 组合）
LCM-Python/python.exe tests/smoke_dlssg.py --multi-frame 3x
LCM-Python/python.exe tests/smoke_dlssg.py --multi-frame 5x --source video
LCM-Python/python.exe tests/smoke_dlssg.py --multi-frame 6x --guidance flow --flow-backend nvof --flow-perf fast --temporal-hints

# 真实 GPU 的 DLSS SR 超分冒烟（复用运行时里的 nvngx_dlss.dll；覆盖 2x/4x 与光流/深度/两者引导；输出到 tests/smoke_out_sr/）
LCM-Python/python.exe tests/smoke_sr.py
# 指定光流后端（auto 默认优先 NVOFA；nvof 强制硬件；dis 强制 OpenCV）与 NVOFA 档位/时域提示
LCM-Python/python.exe tests/smoke_sr.py --flow-backend nvof --flow-perf quality --temporal-hints
# 追加视频超分节点 QG_DLSS5VideoSR 冒烟（VIDEO → VIDEO，输出到 tests/smoke_out_sr/video/）
LCM-Python/python.exe tests/smoke_sr.py --video --flow-perf quality --temporal-hints
```

## 与 TE-ComfyUI-DLSS5 的对照

| 维度 | TE-ComfyUI-DLSS5 | 本插件 QG-DLSS5 v0.12.0 |
| --- | --- | --- |
| 图片增强 | 有（单图，返回 IMAGE + status） | 有（支持批次/单图，保留 alpha） |
| 视频增强 | 有（IMAGE 批 → VIDEO，音频混流，NVENC 优先） | 有（同样形态，多功能由 Settings 节点统一管理；另支持 `video` 输入流式逐帧解码/编码） |
| VIDEO 流式输入 | 无（视频需先经「获取视频组件」解成 IMAGE 批） | **有**：四个视频节点的 `video` 输入用 ffprobe 探测 + ffmpeg 管道逐帧解码/编码，内存峰值与片长无关，自动取源帧率与音轨（AAC 直拷） |
| 帧率插值 | DLSSG 2x（依赖自研 DLL 与 NGX Feature 11），支持 `video_info`/`output_fps` 自动帧率 | **DLSSG 2x~6x 原生插帧**（自写桥接 `native/qg_dlssg_native.dll` + NVIDIA 官方 nvngx_dlssg.dll，多帧走 `qg_fg_process_rgba_multi` 与 `DLSSG.MultiFrameIndex`，单次命令列表 + 单次 fence + 独立 readback 槽，Python↔DLL 零拷贝）；支持 `video` 输入流式、`video_info`（`VHS_VIDEOINFO`）/ `output_fps` 自动帧率，旧 `fps` 兜底；另保留 OpenCV DIS 光流插帧作回退 |
| 原生 DLSS SR 2x/4x | 有（`te_dlss_sr_native.dll`） | **有**：自写桥接 `native/qg_dlss_sr_native.dll` + 节点 `QG_DLSS5NativeSR`（IMAGE→IMAGE）与 `QG_DLSS5VideoSR`（VIDEO→VIDEO 流式超分），2x/4x、奇数尺寸、关闭 alpha 上采样、预设按倍率映射（2x→M、4x→L）、支持光流/深度引导、运行库版本诊断；另保留运行时内置倍率 1x–3x（含 1.5x/1.724x） |
| 深度引导 | CUDA NVOF（内置 `te_nvof_cuda.dll`）+ Depth Anything V2（插件内置深度估计与权重） | **节点已接入外部引导**：DLSSG 与 DLSS SR 的 `guidance` 均可选光流（**默认优先硬件 NVOFA**，经驱动自带的 `nvofapi64.dll` + `nvcuda.dll`，失败回退 OpenCV DIS，`flow_backend` 可指定，另可选 `flow_perf` 档位与 `temporal_hints` 时域提示）/ 深度 / 两者，语义一致（`MvecScale=1.0`、`DepthInverted=1`、current→previous 源像素位移）；深度图由外部深度估计节点提供（`depth_images`），插件不内置深度模型；SR 的光流引导需开启 `temporal`（单图可用深度引导）；DLSS SR 预设映射与运行库版本见上 |
| 多节点中转画质 | 每节点中间 H.264 有损编码，串联会累积压缩损失 | **FFV1 无损中转**：图感知判定下游为 QG 视频节点时写 `%TEMP%` 下的 FFV1 MKV（`bgr0` 逐像素无损，对象释放自动回收），终点 `SaveVideo` 一次性转 H.264；第三方节点链路保持 H.264 |
| 接入方式 | ctypes 直接加载 4 个未签名闭源 DLL，与 PyTorch 同进程 | DLSS 5 走子进程 worker + 自写 v4 协议；DLSSG / DLSS SR 走自写 ctypes 桥接 DLL（同进程） |
| 后端状态节点 | 有 | 无（v0.6.2 移除节点，保留 `describe_backend` 诊断函数） |
| 第三方二进制 | 仓库附带 DLL，运行时与权重走网盘；无 LICENSE | 不再分发 NVIDIA 运行库（DLSS5 运行时、nvngx_dlssg.dll、nvngx_dlss.dll 由用户自备）；`native/qg_dlssg_native.dll` 与 `native/qg_dlss_sr_native.dll` 均为本插件自写源码编译（源码在 `native/src/`），不依赖任何 TE 二进制 |

## 已知限制与注意事项

- 仅 Windows；worker 是原生 D3D12 进程，依赖第三方闭源二进制。
- `nvngx.dll` 实际是可执行程序，Windows Defender / 杀毒软件可能隔离它，需要把运行时目录加入排除列表。
- 同一时间只应有一个 DLSS 会话运行；也**不要在同一条工作流里同时使用官方 `ComfyUI-DLSS5-Enhancer` 与本插件**——两者共用同一个运行时目录、都要求独占显卡。
- **视频输入方式**：走 `images`（IMAGE 批）时仍受 ComfyUI 帧张量内存限制（整段视频帧一次性驻留）；改接 `video`（ComfyUI `VIDEO`）则用 ffmpeg 管道流式逐帧解码/处理/编码，内存峰值与片长无关，适合长视频。`video` 的 `get_stream_source` 由 ComfyUI 的 VIDEO 实现决定：`VideoFromComponents` 等只提供内存帧的源会回退为逐帧张量（非流式），`VideoFromList` 等会先在内存合成 MP4 再流式读取；`BytesIO` 源会写入系统临时目录并在节点结束后删除。
- 高分辨率或很长的批次会按「批次 × 输出分辨率」占用内存（图像节点结果张量一次性分配），长序列建议分段处理。
- HDR 素材按 8bit SDR 处理且不做色调映射，高光会裁切。
- 输入两边都不得小于 64 像素（图像、视频节点在执行前校验；worker 握手还会再校验渲染尺寸）。
- NVENC 对极小画面（约宽 < 145 像素）会拒绝初始化，因此自动模式会按目标尺寸探测并回退 libx264；显式选 NVENC 时会给出中文报错。
- 终稿视频编码统一为 H.264（yuv420p），不保留 alpha、不保留 HDR 元数据；音频统一为 AAC（手动 `AUDIO` 编码为 AAC 192k；`video` 自带音轨为 AAC 时直接复制，其它编码转 AAC 192k；按视频帧时长裁剪，`audio` 优先于视频自带音轨）。v0.12.0 起本插件多节点串联的内部中转改用临时 FFV1 MKV（逐像素无损、音频 AAC 直拷或 PCM 无损），仅在终点输出 H.264；中转体积约为终稿的 3–8 倍。
- `video` 输入沿用 ComfyUI 的 trim/crop 信息（`get_active_trim_window` / `get_active_crop_rect`）；裁剪或容器缺 `nb_frames` 时总帧数未知，进度条按时长×帧率估算，`frame_count` 超过实际帧数的校验只在精确帧数可知时提前报错。
- 光流插帧（OpenCV DIS）在快速运动与复杂遮挡下可能出现拖影/断裂；`flow_width` 越大越准但越慢。
- **音频裁剪**（v0.9.0 修复）：混流改为以视频帧时长（帧数 ÷ 帧率 + 半帧余量）用 `-t` 限制音频，不再使用 `-shortest`——AAC 音轨常比画面略短（首尾编码延迟），旧逻辑会按较短音轨截掉视频末尾的帧。
- **NVOFA 硬件光流**（v0.8.0）：仅 Windows + NVIDIA 驱动（`nvofapi64.dll`、`nvcuda.dll` 随驱动提供，本插件不分发）；输入边长需在 32–8192 像素；会复用进程内 CUDA 主上下文（与 PyTorch 共享，GPU 缓冲仅数 MB，首次初始化会有约 0.1 s 停顿，上下文会常驻显存）；`QG_DLSS5_NVOF=0` 可禁用，`QG_DLSS5_NVOF_DEVICE=<n>` 指定 GPU 序号；自动模式失败静默回退 OpenCV DIS（`status` 标注），强制 `nvof` 时失败抛中文错误。
- **DLSSG 插帧**：运行时目录必须为纯英文（ASCII）路径（含中文时自动复制到 `C:\Users\Public\QG-DLSS5\dlssg_runtime` 回退）；`2x` 需要 RTX 40/50 系与较新驱动，`3x~6x` 多帧生成需要驱动 `DLSSG.MultiFrameCountMax ≥ 2~5`（RTX 50 系 + 较新驱动；本机 RTX 5060 Ti 实测为 5），且输出帧率不超过 240 fps；首次初始化会话约数秒；DLSSG 模型针对游戏画面训练，真人视频/非游戏素材的效果需自行评估；与 PyTorch 同进程使用显卡，显存紧张时可能竞争（必要时先卸载 ComfyUI 缓存模型）。桥接 DLL 未签名，杀毒软件可能拦截，请把插件 `native/` 加入信任。
- **DLSS-FG「Preset B」与 NGX 参数名（实测结论）**：只读枚举本机 NVIDIA 官方 `nvngx_dlssg.dll`（NGX 310.9）得到 138 个 `DLSSG.*` 参数，其中**不存在** `DLSSG.Preset` / `DLSSG.Hint.Render.Preset.*` 一类预设键（对比 `nvngx_dlss.dll` 中确有 `DLSS.Hint.Render.Preset.*` 与 `Preset_A..E`）；将 15 个候选预设名及 `DLSSG.ModelVersion`（基线 512，设为 0~3/513/514）分别在 `CreateFeature` 前与 `EvaluateFeature` 前注入，输出帧与基线逐字节一致。DLSS 4.5 的 FG「Preset B」由 NVIDIA App / DRS 在外部覆盖，且依赖游戏引擎额外提供 Hudless/UI 缓冲，本插件直连 NGX Feature 11、仅输入纯 RGB 视频帧（`DLSSG.HUDLess` / `UI` / `UIAlpha` 为空），因此无法通过 NGX 参数启用。实测唯一能改变 FG 模型输出的候选开关为 `DLSSG.LiteCandidateBlendingEnabled=1`（FG Lite 候选融合，需 `UserInterfaceRecompositionEnabled=0`）；因官方未公开其画质/性能契约且存在压缩画质风险，桥接层在 `CreateFeature` 前**显式固定 `DLSSG.LiteCandidateBlendingEnabled=0`**，不暴露为节点参数、也不触碰 `DLSSG.UserInterfaceRecompositionEnabled`，以防驱动或外部配置默认开启该融合；新旧 DLL 在 2x/3x 下的生成帧逐字节一致，画质基线不变。
- **DLSS SR 超分**：默认（`guidance=off`）仍用常量深度 0.5 与零运动矢量，属于空间超分（`temporal` 仅保留 DLSS 内部时序状态）；也可选深度/光流引导（光流需 `temporal` 且至少 2 帧）。对 AI 生成图/二次元插画可能偏锐或有振铃，建议 2x 起步；显存占用按输出分辨率翻倍（4x 输出为 16 倍像素）。Alpha 上采样已关闭，输出 alpha 为输入 alpha 原样（节点输出恒为 3 通道）。运行时目录同样要求纯英文路径（含中文时自动复制到 `C:\Users\Public\QG-DLSS5\sr_runtime` 回退）；与 DLSSG、DLSS 5 一样与 PyTorch 同进程使用显卡，显存紧张时先卸载缓存模型。`QG_DLSS5_SR_LOG` 开启 NGX 核心日志后会显著变慢，诊断完请关闭。
- 本插件不修改 QG-tools，也不依赖其代码。

## 许可与合规

- 本插件源码为自写实现。协议格式（version 4 的魔数、结构布局）与参数语义参考了公开仓库
  `Blueforcer/ComfyUI-DLSS5-Enhancer`（MIT 许可）的公开文档/实现，以及
  `Merserk/dlss5-visual-enhancer` 公开源码中的协议常量；**未复制其源码，也未包含或再分发任何二进制**。
- 参考了 `tl2012tl/TE-ComfyUI-DLSS5`（无 LICENSE，保留全部权利）的公开节点功能划分与编码器自动回退思路，
  **未复制其源码或二进制**；DLSSG 桥接 `native/qg_dlssg_native.dll` 为本插件自写实现
  （源码在 `native/src/`），通过驱动自带的 NGX 核心（`_nvngx.dll`）调用 NVIDIA 官方 `nvngx_dlssg.dll`。
- `qg_dlss5/dlssg.py` 仍兼容旧文件名 `native/te_dlssg_native.dll`（导出 `te_fg_*`）作为可选回退，
  但本仓库不再包含该文件；如需使用请自行从上游获取并评估其许可。
- DLSSG 节点运行所需的 NVIDIA `nvngx_dlssg.dll` **不包含在本仓库中**，请从 NVIDIA 官方
  Streamline SDK 或 DLSS SDK 获取并放到 `models/DLSS5/dlssg/`。
- 实际执行神经渲染的 NVIDIA DLSS / NGX、ReShade、RenoDX DLSS 5 add-on 与上游 worker
  均为第三方组件，各自遵循其自身许可（其中上游为 source-available 专有许可，禁止再分发）。
  请只使用自己合法安装的运行时；NVIDIA DLSS 用于游戏外通用图像处理的授权边界请自行评估。
- NVOFA 硬件光流在运行时通过 ctypes 调用 NVIDIA 驱动自带的 `nvofapi64.dll` 与 `nvcuda.dll`，
  结构体/枚举依据 NVIDIA Optical Flow SDK 2.0 公开头文件（`nvOpticalFlowCommon.h` / `nvOpticalFlowCuda.h`）
  自行声明，**不分发任何 NVIDIA 二进制**；未复制 TE / RH 插件的源码。
- 请只从 `Blueforcer` 官方仓库及 `Merserk` 官方发布页获取相关组件，谨防仿冒仓库。

## 文件结构

```
ComfyUI-QG-DLSS5/
  __init__.py                 插件入口（注册 7 个节点，版本 0.12.0，WEB_DIRECTORY=./js）
  NOTICE.md                   二进制来源与许可说明
  native/qg_dlssg_native.dll  DLSSG 桥接 DLL（自写源码编译，v0.11.0 多帧单次 fence + 多 readback 槽 + 参数去重；显式关闭 FG Lite 候选融合）
  native/qg_dlss_sr_native.dll DLSS SR 超分桥接 DLL（自写源码编译，v0.7.0：引导/预设/关闭 alpha）
  native/src/                 桥接 DLL 源码（qg_dlssg_native.cpp / qg_dlss_sr_native.cpp / qg_ngx_min.h / build.bat）
  js/qg_dlss5_widgets.js      按 ComfyUI 语言切换下拉显示文本（getOptionLabel），加载存量节点时仅将历史标签迁移为稳定键；frame_count=0 显示「全部帧」/「All Frames」
  locales/en/main.json        ComfyUI 官方英文节点/端口/tooltip 翻译包
  locales/zh/main.json        ComfyUI 官方中文节点/端口/tooltip 翻译包
  qg_dlss5/
    protocol.py               version-4 二进制协议打包/拆包
    session.py                worker 生命周期、握手、逐帧提交、关闭与中止
    settings.py               参数校验、稳定内部键标签（兼容旧值）、倍率与输出尺寸
    runtime_locator.py        本机 DLSS 5 运行时发现与文件完整性校验
    diagnostics.py            GPU 代际检测、哈希指纹、feature 18 校验、失败诊断
    motion.py                 OpenCV DIS 光流导引与场景切换重置
    imaging.py                张量与 RGBA8 互转、居中补边、alpha 缩放
    media.py                  ffmpeg/ffprobe 发现、编码器选择与探测、H.264 MP4 / FFV1 无损中转写出与混流、临时中转回收与图感知判定、VIDEO 流式读取（ffprobe 探测 + ffmpeg 管道逐帧解码 + VideoInputFrames）
    interpolate.py            OpenCV DIS 双向光流插帧与场景切换判定
    dlssg.py                  DLSSG 运行时定位、ctypes 零拷贝会话、2x~6x 帧序列与场景切换逻辑
    guidance.py               外部引导：NVOFA 硬件光流（NvofMotionEstimator）/ OpenCV DIS（MotionEstimator）/ flow_backend 门面（FlowEstimator）与深度源（DepthSource）
    sr.py                     DLSS SR 运行时定位、版本读取、ctypes 零拷贝会话、逐帧/时序超分与引导
    nodes_settings.py         QG_DLSS5Settings
    nodes_enhance.py          QG_DLSS5EnhanceImages
    nodes_video.py            QG_DLSS5EnhanceVideo / QG_DLSS5InterpolateFrames（含 images/video 二选一帧源与流式处理；另含 describe_backend 诊断函数）
    nodes_dlssg.py            QG_DLSS5DLSSGInterpolate（含 video 流式输入、multi_frame 2x~6x、video_info/output_fps 自动帧率、NVOFA 档位/时域提示）
    nodes_sr.py               QG_DLSS5NativeSR / QG_DLSS5VideoSR（含引导、NVOFA 档位/时域提示、预设/版本状态、流式视频超分）
    nodes.py                  注册表汇总
  tools/register_runtime.py   把已装运行时写入 config.json
  tests/test_contracts.py     契约测试（405 项，含 i18n 完整性与历史标签兼容校验）
  tests/_fake_worker.py       测试用假 worker（实现 v4 协议）
  tests/smoke_worker.py       真实运行时烟雾测试
  tests/smoke_dlssg.py        真实 GPU 的 DLSSG 插帧烟雾测试（--guidance off|flow|depth|both，--flow-backend auto|nvof|dis，--source images|video，--multi-frame 2x|3x|4x|5x|6x，--flow-perf，--temporal-hints）
  tests/smoke_sr.py           真实 GPU 的 DLSS SR 超分烟雾测试（2x/4x + 光流/深度/两者引导，--flow-backend auto|nvof|dis，--video）
```
