# -*- coding: utf-8 -*-
"""直连本机真实 DLSS 5 运行时做一次烟雾测试（不经过 ComfyUI 服务）。

用法：
    LCM-Python/python.exe tests/smoke_worker.py
    LCM-Python/python.exe tests/smoke_worker.py --runtime-dir D:/DLSS.5.Visual.Enhancer
    LCM-Python/python.exe tests/smoke_worker.py --width 640 --height 480 --frames 2

会短暂占用显卡几秒钟；输出前后对比图到 tests/smoke_out/。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 与真实 ComfyUI 进程一致地加载 folder_paths 与 extra_model_paths，
# 这样自动发现能覆盖内置与外挂的 models 目录。
_COMFY_CANDIDATES = (
    os.environ.get("QG_COMFYUI_DIR", ""),
    r"D:/Leopard-cat-meow-ComfyUI-v5/ComfyUI",
    str(ROOT.parent / "ComfyUI"),
    str(ROOT.parent / ".." / "ComfyUI"),
)
for _candidate in _COMFY_CANDIDATES:
    if not _candidate:
        continue
    _candidate = os.path.abspath(_candidate)
    if os.path.isfile(os.path.join(_candidate, "folder_paths.py")):
        if _candidate not in sys.path:
            sys.path.insert(0, _candidate)
        break

from qg_dlss5.imaging import require_cv2  # noqa: E402
from qg_dlss5.runtime_locator import find_runtime  # noqa: E402
from qg_dlss5.session import DlssSession  # noqa: E402
from qg_dlss5.settings import DlssOptions  # noqa: E402


def save_rgb(path: Path, frame: np.ndarray) -> bool:
    """用 PIL 保存 PNG，避免 OpenCV 在中文路径下静默失败。"""
    try:
        from PIL import Image

        Image.fromarray(frame[..., :3], mode="RGB").save(path)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"保存图片失败 {path}：{exc}")
        return False


def synthetic_frame(width: int, height: int, seed: int = 0) -> np.ndarray:
    """生成带渐变、纹理与人脸样式圆斑的合成 RGBA 帧。"""
    require_cv2()
    import cv2

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base = np.zeros((height, width, 4), dtype=np.uint8)
    base[..., 0] = (xx / max(1, width - 1) * 180 + 40).astype(np.uint8)
    base[..., 1] = (yy / max(1, height - 1) * 150 + 50).astype(np.uint8)
    base[..., 2] = (120 + 40 * np.sin((xx + seed * 37) / 23.0)).astype(np.uint8)
    base[..., 3] = 255
    cx, cy = width // 2, int(height * 0.45)
    radius = max(8, min(width, height) // 6)
    cv2.circle(base, (cx, cy), radius, (210, 170, 140, 255), -1, cv2.LINE_AA)
    cv2.circle(base, (cx - radius // 3, cy - radius // 4), max(2, radius // 8), (40, 30, 25, 255), -1, cv2.LINE_AA)
    cv2.circle(base, (cx + radius // 3, cy - radius // 4), max(2, radius // 8), (40, 30, 25, 255), -1, cv2.LINE_AA)
    return base


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-dir", default=None)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--mode", default="1x（DLAA / 原生）")
    parser.add_argument("--out", default=str(ROOT / "tests" / "smoke_out"))
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        layout = find_runtime(args.runtime_dir)
    except Exception as exc:
        print("运行时查找失败：", exc)
        return 1
    print("运行时目录：", layout.root)

    options = DlssOptions.create(
        upscaling_mode=args.mode,
        motion_mode="自动",
    )
    started = time.time()
    try:
        with DlssSession(
            layout,
            options,
            input_width=args.width,
            input_height=args.height,
            frame_count=args.frames,
        ) as session:
            print(
                f"握手成功：渲染 {session.render_width}x{session.render_height} -> "
                f"输出 {session.output_width}x{session.output_height}；"
                f"GPU {session.gpu['name']} / 驱动 {session.gpu['driver']}"
            )
            motion = np.zeros((session.render_height, session.render_width, 2), dtype=np.float16)
            for index in range(args.frames):
                frame = synthetic_frame(session.render_width, session.render_height, seed=index)
                if index == 0:
                    save_rgb(out_dir / "before.png", frame)
                enhanced, pts = session.submit(
                    index=index,
                    rgba=frame,
                    motion=motion,
                    reset=(index == 0),
                    pts=index,
                )
                if index == 0:
                    save_rgb(out_dir / "after.png", enhanced)
                    diff = np.abs(
                        enhanced[..., :3].astype(np.float32) - frame[..., :3].astype(np.float32)
                    )
                    print(
                        f"第 0 帧输出 {enhanced.shape[1]}x{enhanced.shape[0]}，"
                        f"与输入平均绝对差 {float(diff.mean()):.2f}，"
                        f"最大差 {float(diff.max()):.0f}，pts={pts}"
                    )
        report = session.feature_report()
        print("feature 18 证据：", "已确认" if report["verified"] else "未确认")
        print("native_fallback：", report["native_fallback"])
        for line in report["evidence"][-5:]:
            print("  ", line.strip())
        print(f"耗时约 {time.time() - started:.1f} 秒；对比图在 {out_dir}")
        return 0
    except Exception as exc:
        print("烟雾测试失败：", type(exc).__name__, str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
