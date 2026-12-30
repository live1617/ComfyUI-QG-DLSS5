# -*- coding: utf-8 -*-
"""把本机已安装的 DLSS 5 Visual Enhancer 注册到插件 config.json。

用法：
    python tools/register_runtime.py                       # 自动查找（优先 models/DLSS5）
    python tools/register_runtime.py "D:/DLSS.5.Visual.Enhancer"
    python tools/register_runtime.py "F:/models/DLSS5"

只写插件目录下的 config.json，不复制、不下载任何文件。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qg_dlss5.runtime_locator import find_runtime, write_config  # noqa: E402


def main() -> int:
    override = sys.argv[1] if len(sys.argv) > 1 else None
    try:
        layout = find_runtime(override)
    except Exception as exc:
        print(f"失败：{exc}")
        return 1
    path = write_config(layout.root)
    print(f"已注册运行时：{layout.root}")
    print(f"已写入配置：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
