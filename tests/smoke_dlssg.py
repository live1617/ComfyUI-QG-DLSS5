# -*- coding: utf-8 -*-
"""真实 GPU 的 DLSSG 端到端冒烟测试（需要本机已有 nvngx_dlssg.dll 与桥接 DLL）。

用法（ComfyUI 解释器）：
    LCM-Python/python.exe tests/smoke_dlssg.py
    LCM-Python/python.exe tests/smoke_dlssg.py --guidance flow
    LCM-Python/python.exe tests/smoke_dlssg.py --guidance depth --flow-width 640
    LCM-Python/python.exe tests/smoke_dlssg.py --guidance both
    LCM-Python/python.exe tests/smoke_dlssg.py --guidance off
    LCM-Python/python.exe tests/smoke_dlssg.py --guidance flow --flow-backend nvof
    LCM-Python/python.exe tests/smoke_dlssg.py --source video
    LCM-Python/python.exe tests/smoke_dlssg.py --source video --guidance flow
    LCM-Python/python.exe tests/smoke_dlssg.py --multi-frame 3x
    LCM-Python/python.exe tests/smoke_dlssg.py --multi-frame 4x --source video

--guidance 选择外部引导：off（默认，关闭）/ flow（光流）/
depth（用帧亮度构造的逆深度图，越亮越近）/ both（光流 + 深度）；
--flow-backend 选择光流后端：auto（默认，优先 NVOFA，失败回退 DIS）/
nvof（硬件 NVOFA）/ dis（OpenCV DIS）；
--source 选择输入方式：images（默认，IMAGE 帧批次）/ video（先用帧生成一段
H.264 源视频，再把 ComfyUI VIDEO 对象交给节点流式解码，帧率自动取源视频）。
默认按 ComfyUI models/DLSS5/dlssg 自动发现运行时；也可先用环境变量
QG_DLSS5_DLSSG_RUNTIME_DIR 指定其它纯英文目录。
输出写入 tests/smoke_out_dlssg/，不占用 ComfyUI 的 output 目录。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
COMFY = Path(r"D:/Leopard-cat-meow-ComfyUI-v5/ComfyUI")
if not COMFY.is_dir():
    COMFY = ROOT.parents[1] / "Leopard-cat-meow-ComfyUI-v5" / "ComfyUI"
sys.path.insert(0, str(COMFY))
sys.path.insert(0, str(ROOT))
os.chdir(COMFY)

import qg_dlss5.media as media  # noqa: E402
from qg_dlss5.dlssg import dlssg_status  # noqa: E402
from qg_dlss5.guidance import (  # noqa: E402
    FLOW_BACKEND_AUTO,
    FLOW_BACKEND_DIS,
    FLOW_BACKEND_NVOF,
    GUIDANCE_BOTH,
    GUIDANCE_DEPTH,
    GUIDANCE_FLOW,
    GUIDANCE_OFF,
)
from qg_dlss5.nodes_dlssg import QGDLSS5DLSSGInterpolate  # noqa: E402
from comfy_api.latest import InputImpl  # noqa: E402

OUT_DIR = ROOT / "tests" / "smoke_out_dlssg"
media.output_directory = lambda: OUT_DIR

GUIDANCE_BY_MODE = {
    "off": GUIDANCE_OFF,
    "flow": GUIDANCE_FLOW,
    "depth": GUIDANCE_DEPTH,
    "both": GUIDANCE_BOTH,
}
FLOW_BACKEND_BY_MODE = {
    "auto": FLOW_BACKEND_AUTO,
    "nvof": FLOW_BACKEND_NVOF,
    "dis": FLOW_BACKEND_DIS,
}


def build_frames() -> torch.Tensor:
    frames = torch.zeros(3, 480, 640, 3)
    yy = torch.linspace(0.0, 1.0, 480)[:, None]
    xx = torch.linspace(0.0, 1.0, 640)[None, :]
    base = torch.zeros(480, 640, 3)
    base[..., 0] = 0.15 + 0.35 * xx
    base[..., 1] = 0.20 + 0.25 * yy
    base[..., 2] = 0.45
    for index, shift in enumerate((0, 40, 80)):
        frame = base.clone()
        frame[140:340, 180 + shift : 320 + shift] = 0.92
        frames[index] = frame
    return frames


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="QG-DLSS5 DLSSG 真机冒烟测试")
    parser.add_argument(
        "--guidance",
        choices=tuple(GUIDANCE_BY_MODE),
        default="off",
        help="外部引导模式：off / flow / depth / both（默认 off）",
    )
    parser.add_argument(
        "--flow-width",
        type=int,
        default=640,
        help="OpenCV DIS 光流最大估计宽度（仅 flow/both 且走 DIS 时生效，默认 640）",
    )
    parser.add_argument(
        "--flow-backend",
        choices=tuple(FLOW_BACKEND_BY_MODE),
        default="auto",
        help="光流后端：auto（默认，优先 NVOFA，失败回退 DIS）/ nvof / dis",
    )
    parser.add_argument(
        "--source",
        choices=("images", "video"),
        default="images",
        help="输入方式：images（默认，IMAGE 帧批次）/ video（VIDEO 流式逐帧解码）",
    )
    parser.add_argument(
        "--multi-frame",
        choices=("2x", "3x", "4x", "5x", "6x"),
        default="2x",
        help="生成倍率：2x（默认）/ 3x~6x（多帧生成，需 RTX 50 系与较新驱动）",
    )
    parser.add_argument(
        "--flow-perf",
        choices=("balanced", "quality", "fast"),
        default="balanced",
        help="NVOFA 性能档位：balanced（默认）/ quality / fast",
    )
    parser.add_argument(
        "--temporal-hints",
        action="store_true",
        help="开启 NVOFA 时域提示（场景切换时自动重置历史）",
    )
    args = parser.parse_args(argv)

    guidance = GUIDANCE_BY_MODE[args.guidance]
    flow_backend = FLOW_BACKEND_BY_MODE[args.flow_backend]
    factor = int(args.multi_frame[0])
    tag = args.guidance if args.flow_backend == "auto" else f"{args.guidance}_{args.flow_backend}"
    if factor > 2:
        tag = f"m{factor}_{tag}"
    if args.source == "video":
        tag += "_video"
    if args.flow_perf != "balanced":
        tag += f"_perf{args.flow_perf}"
    if args.temporal_hints:
        tag += "_th"
    frames = build_frames()
    depth_images = None
    if guidance in (GUIDANCE_DEPTH, GUIDANCE_BOTH):
        # 用帧亮度构造逆深度图（越亮越近）；3 帧逐帧对应。
        depth_images = frames.mean(dim=-1, keepdim=True).repeat(1, 1, 1, 3)

    video_input = None
    if args.source == "video":
        # 先把 3 帧写成 24 fps 的 H.264 源视频，模拟「加载视频 → VIDEO」链路；
        # 节点应自动取源视频帧率（24 → 48 fps）并流式逐帧解码。
        source_dir = OUT_DIR / "source"
        source_dir.mkdir(parents=True, exist_ok=True)
        source_path = source_dir / "src.mp4"
        with media.VideoWriter(
            path=source_path, width=640, height=480, fps=24.0,
            encoder=media.ENCODER_X264, crf=18,
        ) as writer:
            for index in range(frames.shape[0]):
                writer.write((frames[index].numpy() * 255.0).round().astype("uint8"))
        video_input = InputImpl.VideoFromFile(str(source_path))
        print(f"video source: {source_path} ({source_path.stat().st_size} bytes, 3 帧 @ 24 fps)")

    print(dlssg_status())
    started = time.perf_counter()
    _video, status = QGDLSS5DLSSGInterpolate.execute(
        images=None if video_input is not None else frames,
        video=video_input,
        video_info=None,
        multi_frame=args.multi_frame,
        output_fps=0.0,
        fps=24.0,
        guidance=guidance,
        depth_images=depth_images,
        audio=None,
        output_prefix=f"smoke_dlssg/{tag}",
        scene_change_threshold=0.32,
        frame_count=0,
        flow_width=args.flow_width,
        flow_backend=flow_backend,
        flow_perf=args.flow_perf,
        temporal_hints=args.temporal_hints,
        depth_invert=False,
        encoder=media.ENCODER_AUTO,
        crf=18,
        dlssg_runtime_dir="",
    ).result
    print(status)
    print(f"elapsed: {time.perf_counter() - started:.2f}s")
    output = OUT_DIR / "smoke_dlssg" / f"{tag}_00001_.mp4"
    ok = output.is_file() and output.stat().st_size > 0
    ok = ok and f"3 → {3 * factor} 帧 @ {24 * factor} fps" in status
    if video_input is not None:
        ok = ok and "来自 视频源" in status
    print(f"output: {output} exists={output.is_file()} size={output.stat().st_size if output.is_file() else 0}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
