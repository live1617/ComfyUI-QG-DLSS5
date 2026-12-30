# -*- coding: utf-8 -*-
"""真实 GPU 的 DLSS SR 端到端冒烟测试（需要本机 models/DLSS5/runtime/nvngx_dlss.dll）。

用法（ComfyUI 解释器）：
    LCM-Python/python.exe tests/smoke_sr.py

覆盖：默认 2x/4x（常量深度 + 零运动、逐帧独立）、深度引导、光流引导（temporal）、
光流 + 深度引导，以及运行库版本/预设/引导状态输出。
用法：LCM-Python/python.exe tests/smoke_sr.py [--flow-backend auto|nvof|dis]
（auto = 优先硬件 NVOFA，失败回退 OpenCV DIS）。
输出 PNG 写入 tests/smoke_out_sr/，不占用 ComfyUI 的 output 目录。
加 --video 可额外跑「视频超分 → VIDEO 输出」真机冒烟（写入 tests/smoke_out_sr/video/）。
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

from qg_dlss5.guidance import (  # noqa: E402
    FLOW_BACKEND_AUTO,
    FLOW_BACKEND_DIS,
    FLOW_BACKEND_NVOF,
    GUIDANCE_BOTH,
    GUIDANCE_DEPTH,
    GUIDANCE_FLOW,
)
from qg_dlss5.nodes_sr import QGDLSS5NativeSR  # noqa: E402
from qg_dlss5.sr import runtime_version, sr_status  # noqa: E402

OUT_DIR = ROOT / "tests" / "smoke_out_sr"


def build_frames() -> torch.Tensor:
    height, width = 240, 320
    yy = torch.linspace(0.0, 1.0, height)[:, None]
    xx = torch.linspace(0.0, 1.0, width)[None, :]
    base = torch.zeros(height, width, 3)
    base[..., 0] = 0.1 + 0.8 * xx
    base[..., 1] = 0.1 + 0.8 * yy
    base[..., 2] = 0.5
    frames = base.repeat(2, 1, 1, 1)
    frames[0, 60:120, 80:160] = 0.95
    frames[1, 60:120, 100:180, 0] = 0.95
    return frames


def build_depth(height: int = 240, width: int = 320) -> torch.Tensor:
    """合成逆深度：左半近（亮），右半远（暗），1 帧广播给所有帧。"""
    depth = torch.full((1, height, width, 3), 0.15)
    depth[..., : width // 2, :] = 0.85
    return depth


def save_outputs(images: torch.Tensor, tag: str) -> bool:
    import numpy as np
    from PIL import Image

    ok = True
    for index in range(images.shape[0]):
        array = (images[index].clamp(0, 1).numpy() * 255.0 + 0.5).astype(np.uint8)
        path = OUT_DIR / f"sr_{tag}_{index}.png"
        Image.fromarray(array).save(path)
        print(f"  saved {path.name} size={path.stat().st_size}")
        ok = ok and path.stat().st_size > 0
    return ok


FLOW_BACKEND_BY_MODE = {
    "auto": FLOW_BACKEND_AUTO,
    "nvof": FLOW_BACKEND_NVOF,
    "dis": FLOW_BACKEND_DIS,
}


def smoke_video_sr(flow_backend: str, flow_perf: str = "balanced",
                   temporal_hints: bool = False) -> bool:
    """视频超分 → VIDEO 输出真机冒烟（先用帧生成源视频，再以 VIDEO 流式输入）。"""
    import numpy as np
    import qg_dlss5.media as media
    from comfy_api.latest import InputImpl
    from qg_dlss5.guidance import GUIDANCE_FLOW
    from qg_dlss5.nodes_sr import QGDLSS5VideoSR

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    video_root = OUT_DIR / "video"
    video_root.mkdir(parents=True, exist_ok=True)
    prev_out = media.output_directory
    media.output_directory = lambda: video_root
    try:
        source_path = video_root / "src.mp4"
        frames = build_frames()
        with media.VideoWriter(
            path=source_path, width=320, height=240, fps=24.0,
            encoder=media.ENCODER_X264, crf=18,
        ) as writer:
            for index in range(frames.shape[0]):
                writer.write((frames[index].numpy() * 255.0).round().astype("uint8"))
        video_input = InputImpl.VideoFromFile(str(source_path))
        started = time.perf_counter()
        _video, status = QGDLSS5VideoSR.execute(
            video=video_input, scale="2x", fps=24.0, frame_count=0,
            guidance=GUIDANCE_FLOW, flow_width=256, flow_backend=flow_backend,
            flow_perf=flow_perf, temporal_hints=temporal_hints,
            output_prefix="smoke_video_sr/video_sr", sr_runtime_dir="",
        ).result
        elapsed = time.perf_counter() - started
        print("[video_sr] " + status)
        print(f"  elapsed={elapsed:.2f}s")
        out_path = video_root / "smoke_video_sr/video_sr_00001_.mp4"
        info = media.probe_video(out_path)
        print(f"  output={out_path} info={info}")
        ok = (
            out_path.is_file() and info.width == 640 and info.height == 480
            and info.frame_count == 2 and abs(info.fps - 24.0) < 0.05
            and "2 帧 | 320x240 → 640x480（2x）@ 24 fps" in status
            and "引导 光流" in status
        )
        return bool(ok)
    finally:
        media.output_directory = prev_out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="QG-DLSS5 原生超分真机冒烟测试")
    parser.add_argument(
        "--flow-backend",
        choices=tuple(FLOW_BACKEND_BY_MODE),
        default="auto",
        help="光流后端：auto（默认，优先 NVOFA，失败回退 DIS）/ nvof / dis",
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="额外运行视频超分节点 QG_DLSS5VideoSR（VIDEO → VIDEO）",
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
    flow_backend = FLOW_BACKEND_BY_MODE[args.flow_backend]
    print(sr_status())
    print("runtime version:", runtime_version() or "未知")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ok = True
    frames = build_frames()
    depth = build_depth()
    cases = [
        ("2x", dict(scale="2x", temporal=False, sr_runtime_dir="")),
        ("4x", dict(scale="4x", temporal=False, sr_runtime_dir="")),
        (
            "2x_depth",
            dict(scale="2x", guidance=GUIDANCE_DEPTH, depth_images=depth,
                 temporal=False, sr_runtime_dir=""),
        ),
        (
            "2x_flow",
            dict(scale="2x", guidance=GUIDANCE_FLOW, temporal=True,
                 flow_width=256, flow_backend=flow_backend,
                 flow_perf=args.flow_perf, temporal_hints=args.temporal_hints,
                 sr_runtime_dir=""),
        ),
        (
            "2x_both",
            dict(scale="2x", guidance=GUIDANCE_BOTH, depth_images=depth,
                 temporal=True, flow_width=256, flow_backend=flow_backend,
                 sr_runtime_dir=""),
        ),
    ]
    for tag, kwargs in cases:
        started = time.perf_counter()
        images, status = QGDLSS5NativeSR.execute(images=frames, **kwargs).result
        elapsed = time.perf_counter() - started
        print(f"[{tag}] {status}")
        print(f"  tensor={tuple(images.shape)} dtype={images.dtype} "
              f"range=[{float(images.min()):.3f}, {float(images.max()):.3f}] elapsed={elapsed:.2f}s")
        ok = ok and "预设" in status and "运行库" in status
        if "guidance" in kwargs:
            ok = ok and "引导" in status
        if "flow_backend" in kwargs:
            ok = ok and "光流后端" in status
        ok = ok and save_outputs(images, tag)
    if args.video:
        ok = ok and smoke_video_sr(flow_backend, args.flow_perf, args.temporal_hints)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
