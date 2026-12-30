# -*- coding: utf-8 -*-
"""显卡兼容检查、运行指纹与原生 worker 失败诊断。"""
from __future__ import annotations

import hashlib
import re
import subprocess
import threading
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO

from .runtime_locator import RuntimeLayout

# 上游仅验证过的 RTX 30（Ampere）实验性文件对。
AMPERE_ADDON_SHA256 = "D5ADF82EB44B065F4C590AC91FE824BAB07AFEA0EB9F994BDE936710C8593952"
AMPERE_NEURAL_SHA256 = "6EB209E764F39872625DEBD6ABAF45E2BB6322F6F270F781F70C059AE30B3927"

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

FEATURE_18_MARKERS = (
    ("signed DLSSNR runtime initialized", re.compile(r"signed DLSSNR [\d.]+ D3D12 runtime initialized")),
    ("feature 18 created via the signed snippet", re.compile(r"feature 18 created via the signed snippet")),
    ("inline feature 18 evaluation succeeded", re.compile(r"inline feature 18 evaluation succeeded")),
)

_INTERESTING = (
    "error",
    "exception",
    "failed",
    "dlssnr",
    "feature 18",
    "profile applied",
    "model preset",
    "dlss 5 add-on",
    "carrier ready",
)


@dataclass(slots=True)
class LogRing:
    """有界日志缓冲：保留尾部，同时把最早的关键诊断行钉住。"""

    lines: deque[str] = field(default_factory=lambda: deque(maxlen=500))
    important: list[str] = field(default_factory=list)
    dropped: int = 0
    max_important: int = 120
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, line: str) -> None:
        text = line.rstrip()
        if not text:
            return
        lowered = text.lower()
        with self._lock:
            if self.lines.maxlen is not None and len(self.lines) == self.lines.maxlen:
                self.dropped += 1
            self.lines.append(text)
            if len(self.important) < self.max_important and any(
                token in lowered for token in _INTERESTING
            ):
                self.important.append(text)

    def snapshot(self) -> list[str]:
        with self._lock:
            tail = list(self.lines)
            important = list(self.important)
            dropped = self.dropped
        prefix = [line for line in important if line not in tail]
        if dropped:
            prefix.append(f"[前面还有 {dropped} 行 worker 日志已省略]")
        return prefix + tail


def drain(stream: BinaryIO, ring: LogRing) -> None:
    """持续读走 worker 的 stderr，避免管道写满阻塞。"""
    try:
        for raw in iter(stream.readline, b""):
            ring.add(raw.decode("utf-8", errors="replace"))
    except (OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def parse_gpu_line(line: str) -> dict[str, Any] | None:
    """解析一行 nvidia-smi 输出，识别 RTX 代际。"""
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 4 or "RTX" not in parts[0].upper():
        return None
    name, driver, memory, capability = parts[:4]
    generation = _generation(name, capability)
    try:
        memory_mb = int(float(memory))
    except ValueError:
        memory_mb = 0
    return {
        "name": name,
        "driver": driver,
        "memory_mb": memory_mb,
        "compute_capability": capability,
        "generation": generation,
        "beta": generation == 30,
    }


def _generation(name: str, capability: str) -> int:
    """优先看名称里的两位 RTX 型号，其次看计算能力（兼容 RTX PRO 等写法）。"""
    match = re.search(r"RTX\s+(\d{2})", name.upper())
    if match:
        return int(match.group(1))
    try:
        cap = float(capability)
    except (TypeError, ValueError):
        return 0
    if cap >= 12.0:
        return 50
    if cap >= 8.9:
        return 40
    if cap >= 8.6:
        return 30
    return 0


@lru_cache(maxsize=1)
def detect_gpu() -> dict[str, Any]:
    """调用 nvidia-smi 检测显卡，拒绝 RTX 30 以下的型号。"""
    command = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(
            "无法调用 nvidia-smi：DLSS 5 需要受支持的 NVIDIA RTX 显卡（30/40/50 系列）"
            "以及较新的显卡驱动，请确认驱动已安装且 nvidia-smi 在 PATH 中。"
        ) from exc

    for line in result.stdout.splitlines():
        gpu = parse_gpu_line(line)
        if gpu is None:
            continue
        if gpu["generation"] not in (30, 40, 50):
            raise RuntimeError(
                f"{gpu['name']} 不在支持范围内：本插件仅支持 RTX 30 / 40 / 50 系列"
                "（RTX 30 为实验路径，需要匹配的 RenoDX 与 DLSS NR 文件对）。"
            )
        return gpu
    raise RuntimeError(
        "未检测到受支持的 NVIDIA RTX 显卡（需要 RTX 30/40/50 系列）。"
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


@lru_cache(maxsize=8)
def _cached_sha256(path: str, size: int, mtime_ns: int) -> str:
    return file_sha256(Path(path))


def fingerprint(path: Path) -> str:
    """按文件尺寸与修改时间缓存哈希，避免每次渲染重复读大文件。"""
    try:
        stat = path.stat()
    except OSError:
        return ""
    return _cached_sha256(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def inspect_bundle(layout: RuntimeLayout) -> dict[str, Any]:
    """给当前安装的神经组件算指纹，出错时能直接报出来。"""
    addon = fingerprint(layout.addon)
    neural = fingerprint(layout.neural_runtime)
    return {
        "addon_sha256": addon,
        "neural_sha256": neural,
        "known_ampere_pair": addon == AMPERE_ADDON_SHA256 and neural == AMPERE_NEURAL_SHA256,
    }


def ensure_supported(layout: RuntimeLayout) -> tuple[dict[str, Any], dict[str, Any]]:
    """启动会话前同时校验显卡与运行时文件组合。"""
    gpu = detect_gpu()
    bundle = inspect_bundle(layout)
    if gpu["generation"] == 30 and not bundle["known_ampere_pair"]:
        raise RuntimeError(
            f"{gpu['name']} 属于 RTX 30 实验路径，必须使用经过验证的 "
            "RenoDX DLSS5 v4.70 + DLSS NR 310.8.SF-v2 文件对。"
            f"当前安装：add-on {bundle['addon_sha256']}，"
            f"neural runtime {bundle['neural_sha256']}。"
        )
    return gpu, bundle


def relevant_lines(reshade_log: str, limit: int = 300) -> list[str]:
    """从 ReShade 日志里挑出与神经渲染相关的行。"""
    lines = reshade_log.splitlines()
    picked = [
        line
        for line in lines
        if "DLSS 5 Neural Rendering" in line
        or "DLSSNR" in line
        or "feature 18" in line
        or "exception" in line.lower()
        or "failed" in line.lower()
    ]
    return (picked or lines)[-limit:]


def verify_feature_18(reshade_log: str) -> dict[str, Any]:
    """确认 ReShade 日志里真的出现了签名 feature 18 的执行证据。"""
    missing = [
        name
        for name, pattern in FEATURE_18_MARKERS
        if not pattern.search(reshade_log)
    ]
    if missing:
        evidence = "\n".join(relevant_lines(reshade_log, limit=40))
        raise RuntimeError(
            "帧已渲染完成，但未能在 ReShade 日志中确认签名 DLSSNR feature 18 "
            "真的执行过。缺少以下证据：\n  "
            + "\n  ".join(missing)
            + "\n\n最常见的原因是渲染时还有别的进程在占用显卡（例如另一个任务队列或游戏），"
            "请等显卡空闲后重试。"
            + ("\n\n日志摘录：\n" + evidence if evidence else "")
        )
    return {
        "verified": True,
        "native_fallback": "NR upscaling fell back to native" in reshade_log,
        "evidence": [
            line
            for line in reshade_log.splitlines()
            if "signed DLSSNR" in line
            or "feature 18 created" in line
            or "feature 18 evaluation succeeded" in line
            or "NR upscaling fell back" in line
        ][-20:],
    }


def describe_worker_failure(
    *,
    exit_code: int | None,
    frame_index: int,
    worker_logs: list[str],
    reshade_lines: list[str],
    gpu: dict[str, Any],
    bundle: dict[str, Any],
) -> str:
    """把 worker 异常退出翻译成可直接操作的中文诊断。"""
    evidence = "\n".join([*worker_logs, *reshade_lines])
    access_violation = "0xC0000005" in evidence or (
        exit_code is not None and (exit_code & 0xFFFFFFFF) == 0xC0000005
    )
    if access_violation:
        headline = f"原生 DLSS worker 在评估 feature 18 时崩溃（访问冲突），发生在第 {frame_index} 帧。"
    else:
        headline = f"原生 DLSS worker 在第 {frame_index} 帧停止运行（退出码 {exit_code}）。"
    hint = ""
    if access_violation and gpu.get("generation") == 30:
        hint = (
            "\nRTX 30 属于实验路径，RenoDX 与 DLSS NR 文件对必须严格匹配，且仍可能不稳定。"
        )
    elif access_violation:
        hint = (
            "\n请更新 NVIDIA 驱动，并确认运行时文件来自版本匹配的 RenoDX DLSS5 与 DLSS NR。"
        )
    return (
        f"{headline}{hint}\n"
        f"显卡：{gpu.get('name', '未知')}（驱动 {gpu.get('driver', '未知')}）\n"
        f"Add-on 哈希：{bundle.get('addon_sha256', '未知')}\n"
        f"Neural runtime 哈希：{bundle.get('neural_sha256', '未知')}\n\n"
        + "\n".join([*worker_logs[-40:], *reshade_lines[-40:]])
    )
