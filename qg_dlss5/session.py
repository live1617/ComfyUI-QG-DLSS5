# -*- coding: utf-8 -*-
"""一次原生 DLSS 5 渲染会话的生命周期管理。"""
from __future__ import annotations

import subprocess
import threading
import time
from typing import Any, NoReturn

import numpy as np

from . import protocol
from .diagnostics import (
    LogRing,
    describe_worker_failure,
    drain,
    ensure_supported,
    relevant_lines,
    verify_feature_18,
)
from .runtime_locator import RuntimeLayout
from .settings import DLSS_MODEL_PRESETS, DlssOptions, resolve_output_size


def _preset_label(value: int) -> str:
    for name, number in DLSS_MODEL_PRESETS.items():
        if number == value:
            return f"{name}（{value}）"
    return str(value)


class DlssSession:
    """与原生 feature-18 worker 的一条帧流。

    每次渲染只启动一次 worker：先握手协商渲染与输出尺寸，再按顺序逐帧提交。
    进程工作目录必须是运行时目录，否则 ReShade 载体无法加载。
    """

    def __init__(
        self,
        layout: RuntimeLayout,
        options: DlssOptions,
        *,
        input_width: int,
        input_height: int,
        frame_count: int,
        _worker_command: list[str] | None = None,
    ) -> None:
        self.layout = layout
        self.options = options
        self.input_width = int(input_width)
        self.input_height = int(input_height)
        self.gpu, self.bundle = ensure_supported(layout)
        self.output_width, self.output_height = resolve_output_size(
            self.input_width, self.input_height, options.upscaling_factor
        )

        self._logs = LogRing()
        self._log_thread: threading.Thread | None = None
        self._closed = False
        self._frames_submitted = 0
        # 文件系统时间戳可能比时钟略滞后，留出 1 秒余量。
        self._started_at = time.time() - 1.0

        command = _worker_command or [str(layout.worker), "--video"]
        try:
            self._worker = subprocess.Popen(
                command,
                cwd=str(layout.root),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise RuntimeError(
                f"无法启动原生 DLSS worker（{layout.worker}）：{exc}。"
                "该文件虽然是 .dll 后缀，实际是可执行程序，杀毒软件常会拦截或隔离它；"
                "请把运行时目录加入杀毒软件与 Windows Defender 的排除列表。"
            ) from exc

        try:
            self._log_thread = threading.Thread(
                target=drain,
                args=(self._worker.stderr, self._logs),
                name="qg-dlss5-worker-log",
                daemon=True,
            )
            self._log_thread.start()
            self.setup = self._handshake(frame_count)
        except BaseException:
            self.abort()
            raise

    # -- 握手 ---------------------------------------------------------------

    def _handshake(self, frame_count: int) -> protocol.SetupResponse:
        native = self.options.native()
        header = protocol.pack_video_header(
            input_width=self.input_width,
            input_height=self.input_height,
            output_width=self.output_width,
            output_height=self.output_height,
            warmup_frames=max(0, int(self.options.warmup_frames)),
            frame_count=max(1, int(frame_count)),
            perf_quality=int(self.options.mode["perf_quality"]),
            native=native,
        )
        try:
            self._worker.stdin.write(header)
            self._worker.stdin.flush()
            payload = protocol.read_exact(
                self._worker.stdout, protocol.SETUP_RESPONSE.size
            )
        except (EOFError, BrokenPipeError, OSError) as exc:
            try:
                code = self._worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                code = None
            self._join_log_thread()
            details = "\n".join(self.worker_logs[-60:]) or "worker 没有任何输出。"
            raise RuntimeError(
                "原生 worker 在 DLSS 初始化阶段失败，或不是 version-4 协议"
                f"（退出码 {code}）。已安装的运行时可能不是 v3.0 版本，"
                "也可能是显卡被其他进程占用。\n"
                f"{details}"
            ) from exc

        setup = protocol.SetupResponse.unpack(payload)
        mode_name = self.options.mode["name"]
        if not setup.ok:
            details = "\n".join(self.worker_logs[-40:])
            raise RuntimeError(
                f"当前显卡或驱动不支持 {mode_name} 模式输出 "
                f"{self.output_width}x{self.output_height}"
                f"（NGX 0x{setup.result:08X}）。请改用更低的放大倍率，"
                "或更新 NVIDIA 驱动。"
                + (f"\n{details}" if details else "")
            )
        if (setup.output_width, setup.output_height) != (
            self.output_width,
            self.output_height,
        ):
            raise RuntimeError(
                f"worker 协商出的输出尺寸 {setup.output_width}x{setup.output_height} "
                f"与请求的 {self.output_width}x{self.output_height} 不一致。"
            )
        requested_preset = int(native["dlss_model_preset"])
        if setup.applied_model_preset != requested_preset:
            raise RuntimeError(
                "worker 实际应用的模型预设是 "
                f"{_preset_label(setup.applied_model_preset)}，而不是请求的 "
                f"{self.options.dlss_model_preset}。该运行时可能不支持所选模型，"
                "请把模型预设改回 Default。"
            )
        if setup.render_width < 64 or setup.render_height < 64:
            raise RuntimeError(
                f"worker 返回的渲染尺寸 {setup.render_width}x{setup.render_height} 不可用，"
                "两条边都必须不小于 64 像素。"
            )
        return setup

    # -- 属性 ---------------------------------------------------------------

    @property
    def render_width(self) -> int:
        return self.setup.render_width

    @property
    def render_height(self) -> int:
        return self.setup.render_height

    @property
    def worker_logs(self) -> list[str]:
        return self._logs.snapshot()

    @property
    def frames_submitted(self) -> int:
        return self._frames_submitted

    def reshade_log(self) -> str:
        """读取本次会话的 ReShade 日志。

        ReShade 启动时会截断日志，退出时才完整落盘，因此只认会话开始后
        被写过的文件，避免误读上一次渲染遗留的内容。
        """
        path = self.layout.reshade_log
        try:
            if path.stat().st_mtime < self._started_at:
                return ""
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def feature_report(self) -> dict[str, Any]:
        """确认签名 feature 18 真的执行过；必须在 close() 之后调用。"""
        if not self._closed:
            raise RuntimeError("feature-18 报告只有在会话关闭之后才能读取。")
        return verify_feature_18(self.reshade_log())

    # -- 逐帧提交 -----------------------------------------------------------

    def _raise_worker_failure(self, index: int, cause: BaseException) -> NoReturn:
        try:
            exit_code = self._worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            exit_code = None
        self._join_log_thread()
        raise RuntimeError(
            describe_worker_failure(
                exit_code=exit_code,
                frame_index=index,
                worker_logs=self.worker_logs,
                reshade_lines=relevant_lines(self.reshade_log(), limit=60),
                gpu=self.gpu,
                bundle=self.bundle,
            )
        ) from cause

    def submit(
        self,
        *,
        index: int,
        rgba: np.ndarray,
        motion: np.ndarray,
        reset: bool,
        pts: int,
    ) -> tuple[np.ndarray, int]:
        """提交一帧渲染尺寸的 RGBA 与运动矢量，返回增强后的 RGBA 与时间戳。"""
        if self._closed:
            raise RuntimeError("当前 DLSS 会话已经关闭，不能继续提交帧。")
        stdin, stdout = self._worker.stdin, self._worker.stdout
        try:
            stdin.write(protocol.pack_frame_header(index, reset, pts))
            stdin.write(protocol.payload_bytes(rgba, np.dtype(np.uint8)))
            stdin.write(protocol.payload_bytes(motion, np.dtype(np.float16)))
            stdin.flush()
            header = protocol.ResultHeader.unpack(
                protocol.read_exact(stdout, protocol.RESULT_HEADER.size)
            )
        except (EOFError, BrokenPipeError, OSError, RuntimeError) as exc:
            self._raise_worker_failure(index, exc)

        expected = self.output_width * self.output_height * 4
        if not header.ok or header.index != index or header.byte_count != expected:
            raise RuntimeError(
                f"worker 对第 {index} 帧返回了无效响应（序号 {header.index}，"
                f"字节数 {header.byte_count}，期望 {expected}）。"
            )
        if header.ngx_result != 1:
            raise RuntimeError(
                f"第 {index} 帧的 feature-18 评估失败：0x{header.ngx_result:08X}。"
            )

        output = np.empty((self.output_height, self.output_width, 4), dtype=np.uint8)
        try:
            protocol.read_into(stdout, output)
        except (EOFError, OSError) as exc:
            # 大帧会跨多个管道缓冲区，中途崩溃通常在这里暴露。
            self._raise_worker_failure(index, exc)
        self._frames_submitted += 1
        return output, header.pts

    # -- 收尾 ---------------------------------------------------------------

    def close(self) -> None:
        """结束帧流并要求 worker 正常退出。"""
        if self._closed:
            return
        if self._worker.stdin and not self._worker.stdin.closed:
            self._worker.stdin.close()
        try:
            exit_code = self._worker.wait(timeout=60)
        except subprocess.TimeoutExpired as exc:
            self.abort()
            raise RuntimeError("原生 DLSS worker 在 60 秒内没有退出，已被强制结束。") from exc
        self._closed = True
        self._close_pipes()
        self._join_log_thread()
        if exit_code:
            raise RuntimeError(
                f"原生 DLSS worker 异常退出（退出码 {exit_code}）：\n"
                + "\n".join(self.worker_logs[-40:])
            )

    def _join_log_thread(self, timeout: float = 2.0) -> None:
        if self._log_thread is not None and self._log_thread.ident is not None:
            self._log_thread.join(timeout=timeout)

    def _close_pipes(self) -> None:
        for pipe in (self._worker.stdin, self._worker.stdout):
            if pipe is not None and not pipe.closed:
                try:
                    pipe.close()
                except OSError:
                    pass

    def abort(self) -> None:
        """不抛出异常地结束 worker，用于取消与错误清理。"""
        if self._closed:
            return
        self._closed = True
        if self._worker.poll() is None:
            try:
                self._worker.terminate()
                self._worker.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    self._worker.kill()
                except OSError:
                    pass
        self._close_pipes()
        self._join_log_thread()

    def __enter__(self) -> "DlssSession":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if exc_type is None:
            try:
                self.close()
            except BaseException:
                self.abort()
                raise
        else:
            self.abort()
