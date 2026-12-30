# -*- coding: utf-8 -*-
"""ffmpeg 发现、H.264 编码参数、音频混流、视频写出与 VIDEO 流式读取。"""
from __future__ import annotations

import functools
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import wave
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FFMPEG_ENV = "QG_DLSS5_FFMPEG_PATH"
FFPROBE_ENV = "QG_DLSS5_FFPROBE_PATH"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# 稳定内部键（写入工作流 JSON，不随界面语言变化）；ffmpeg 参数不变。
ENCODER_AUTO = "auto"
ENCODER_NVENC = "nvenc"
ENCODER_X264 = "x264"
ENCODER_CHOICES = [ENCODER_AUTO, ENCODER_NVENC, ENCODER_X264]
# 历史中文/英文标签 -> 稳定内部键，仅用于输入兼容。
ENCODER_LEGACY = {
    "自动（NVENC 优先）": ENCODER_AUTO,
    "自动（硬件编码优先）": ENCODER_AUTO,
    "自动": ENCODER_AUTO,
    "auto": ENCODER_AUTO,
    "NVENC": ENCODER_NVENC,
    "硬件编码": ENCODER_NVENC,
    "nvenc": ENCODER_NVENC,
    "libx264": ENCODER_X264,
    "软件编码": ENCODER_X264,
    "x264": ENCODER_X264,
}

DEFAULT_OUTPUT_PREFIX = "QG-DLSS5/video"
ENCODER_FFV1 = "FFV1"

# 多节点串联时的无损中转：临时目录 + 自动清理阈值
INTERMEDIATE_DIR_NAME = "qg_dlss5_intermediate"
INTERMEDIATE_MAX_AGE_SECONDS = 24 * 3600


class MediaError(RuntimeError):
    """ffmpeg 调用、编码或输出路径出错。"""


# -- ffmpeg 定位与编码器探测 ---------------------------------------------------


def _fallback_ffmpeg_candidates():
    """PATH 里没有 ffmpeg 时，尝试运行时自带与常见 Python 包。"""
    try:
        from .runtime_locator import find_runtime

        layout = find_runtime(None)
        app_root = layout.root.parent.parent
        yield app_root / "bin" / "ffmpeg" / "bin" / "ffmpeg.exe"
    except Exception:  # 运行时未安装或扫描失败都不应阻断 PATH 探测
        pass
    try:
        import imageio_ffmpeg

        yield Path(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass


def find_ffmpeg() -> str:
    """按「环境变量 → PATH → 运行时自带/常见包」的顺序定位 ffmpeg。"""
    override = os.environ.get(FFMPEG_ENV, "").strip()
    if override:
        candidate = Path(override).expanduser()
        if not candidate.is_file():
            raise MediaError(
                f"环境变量 {FFMPEG_ENV} 指向的 ffmpeg 不存在：{candidate}"
            )
        return str(candidate)
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in _fallback_ffmpeg_candidates():
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise MediaError(
        "未找到 ffmpeg：请把 ffmpeg 加入 PATH，或设置环境变量 "
        f"{FFMPEG_ENV} 指向 ffmpeg.exe 的完整路径。"
    )


@functools.lru_cache(maxsize=8)
def _ffmpeg_encoders(ffmpeg: str) -> str:
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=20,
            creationflags=CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise MediaError(f"无法调用 ffmpeg（{ffmpeg}）：{exc}") from exc
    return (proc.stdout or "") + (proc.stderr or "")


def has_encoder(ffmpeg: str, name: str) -> bool:
    """检查 ffmpeg 是否编译了指定编码器。"""
    return name in _ffmpeg_encoders(ffmpeg)


@functools.lru_cache(maxsize=32)
def _nvenc_probe(ffmpeg: str, width: int, height: int) -> bool:
    if not has_encoder(ffmpeg, "h264_nvenc"):
        return False
    if width < 2 or height < 2 or width > 7680 or height > 4352:
        return False
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=black:s={width}x{height}:r=10:d=0.3",
        "-c:v", "h264_nvenc", "-preset", "p5", "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            timeout=30,
            creationflags=CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


def nvenc_works(ffmpeg: str, width: int | None = None, height: int | None = None) -> bool:
    """真实编码两帧测试 NVENC：只查编码器列表不够，驱动/会话占用/最小尺寸都可能失败。

    给定 width/height 时会按该尺寸（补成偶数）实测，因为 h264_nvenc 对过小的画面
    （例如宽度小于 145 像素）会直接拒绝初始化。
    """
    if width is None or height is None:
        return _nvenc_probe(ffmpeg, 256, 256)
    probe_w = max(2, int(width) + int(width) % 2)
    probe_h = max(2, int(height) + int(height) % 2)
    return _nvenc_probe(ffmpeg, probe_w, probe_h)


def choose_encoder(
    choice: str,
    *,
    crf: int = 16,
    ffmpeg: str | None = None,
    width: int | None = None,
    height: int | None = None,
) -> tuple[str, list[str]]:
    """把界面选项翻译成 (实际编码器名, ffmpeg 参数)。

    「自动」先做一次真实 NVENC 试编码，成功才用 h264_nvenc，否则回退 libx264。
    """
    ffmpeg = ffmpeg or find_ffmpeg()
    if isinstance(choice, str):
        choice = ENCODER_LEGACY.get(choice, choice)
    if choice not in ENCODER_CHOICES:
        raise MediaError(
            f"未知的编码器选项 {choice!r}，可选：{'、'.join(ENCODER_CHOICES)}。"
        )
    if isinstance(crf, bool) or not isinstance(crf, (int, np.integer)):
        raise MediaError(f"crf 必须是 0 到 51 的整数，当前为 {crf!r}。")
    crf = int(crf)
    if not 0 <= crf <= 51:
        raise MediaError(f"crf 必须在 0 到 51 之间，当前为 {crf}。")

    if choice == ENCODER_NVENC and not nvenc_works(ffmpeg, width, height):
        raise MediaError(
            "当前 ffmpeg、显卡或画面尺寸无法使用硬件编码，请把编码器改为「自动」或「软件编码」。"
        )
    if choice == ENCODER_X264 and not has_encoder(ffmpeg, "libx264"):
        raise MediaError("当前 ffmpeg 没有软件编码（libx264），请换用带 libx264 的 ffmpeg 构建。")

    use_nvenc = choice == ENCODER_NVENC or (
        choice == ENCODER_AUTO and nvenc_works(ffmpeg, width, height)
    )
    if use_nvenc:
        return ENCODER_NVENC, [
            "-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq",
            "-rc", "constqp", "-qp", str(crf), "-pix_fmt", "yuv420p",
        ]
    return ENCODER_X264, [
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
    ]


# -- 输出路径与音频 ------------------------------------------------------------


def output_directory() -> Path:
    """ComfyUI 的 output 目录；取不到时给出中文提示。"""
    try:
        import folder_paths

        return Path(folder_paths.get_output_directory())
    except Exception as exc:
        raise MediaError(f"无法获取 ComfyUI 的输出目录：{exc}") from exc


def allocate_output_path(
    prefix: str,
    *,
    width: int = 0,
    height: int = 0,
    output_dir: str | Path | None = None,
    extension: str = "mp4",
) -> Path:
    """校验前缀并把输出文件分配到 ComfyUI 风格的「前缀_00001_.mp4」。"""
    raw = (prefix or "").strip() or DEFAULT_OUTPUT_PREFIX
    normalized = raw.replace("\\", "/")
    if "\x00" in normalized:
        raise MediaError("output_prefix 含有非法字符。")
    if os.path.isabs(normalized) or normalized.startswith("/") or ":" in normalized:
        raise MediaError("output_prefix 必须是 ComfyUI 输出目录下的相对路径，不能是绝对路径或带盘符。")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise MediaError("output_prefix 不能包含 ..，避免写到输出目录之外。")
    normalized = "/".join(parts)
    directory = str(output_dir) if output_dir is not None else str(output_directory())
    try:
        import folder_paths

        folder, filename, counter, _subfolder, _prefix = folder_paths.get_save_image_path(
            normalized, directory, int(width), int(height)
        )
        target_dir = Path(folder)
    except ImportError:
        target_dir = Path(directory) / Path(normalized).parent
        filename = Path(normalized).name
        counter = 1
    target_dir.mkdir(parents=True, exist_ok=True)
    while True:
        candidate = target_dir / f"{filename}_{counter:05d}_.{extension}"
        try:
            # 以独占方式占位，避免并发执行的两个任务选到同一个文件名。
            with open(candidate, "xb"):
                pass
            return candidate
        except FileExistsError:
            counter += 1


# -- 多节点无损中转 ------------------------------------------------------------


def intermediate_directory() -> Path:
    """系统临时目录下的无损中转专用目录（不污染 ComfyUI output 目录）。"""
    path = Path(tempfile.gettempdir()) / INTERMEDIATE_DIR_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def cleanup_stale_intermediates(max_age_seconds: float = INTERMEDIATE_MAX_AGE_SECONDS) -> int:
    """清理超过时限的孤儿中转文件（异常退出导致 finalize 未执行时兜底）。"""
    directory = Path(tempfile.gettempdir()) / INTERMEDIATE_DIR_NAME
    if not directory.is_dir():
        return 0
    cutoff = time.time() - max(0.0, float(max_age_seconds))
    removed = 0
    for entry in directory.glob("qg_*.mkv"):
        try:
            if entry.is_file() and entry.stat().st_mtime < cutoff:
                entry.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def allocate_intermediate_path() -> Path:
    """分配一个唯一的无损中转文件路径（FFV1 MKV）。"""
    cleanup_stale_intermediates()
    return intermediate_directory() / f"qg_{uuid.uuid4().hex}.mkv"


def _unlink_quiet(path_text: str) -> None:
    try:
        Path(path_text).unlink(missing_ok=True)
    except OSError:
        pass


def attach_intermediate_cleanup(video: Any, path: str | Path) -> None:
    """把中转文件的删除绑定到返回的 VIDEO 对象上，对象释放即自动回收。"""
    try:
        weakref.finalize(video, _unlink_quiet, str(path))
    except TypeError:  # 对象不支持弱引用时由 cleanup_stale_intermediates 兜底
        pass


def hidden_value(cls: Any, name: str, default: Any = None) -> Any:
    """安全读取 ComfyNode 的 hidden 输入（独立调用 execute 时可能未注入）。"""
    holder = getattr(cls, "hidden", None)
    return getattr(holder, name, default) if holder is not None else default


def has_downstream_video_node(
    prompt: Any,
    unique_id: Any,
    video_node_ids: Any,
) -> bool:
    """判断当前节点的输出是否被下游的 VIDEO 处理节点消费。

    prompt 为 ComfyUI 的工作流字典（``{node_id: {"class_type": ..., "inputs": ...}}``），
    unique_id 为当前节点 ID。只有下游确实是本插件的 VIDEO 处理节点时才启用无损中转，
    避免第三方 VIDEO 节点不认识 FFV1 MKV。
    """
    if not isinstance(prompt, dict) or unique_id is None:
        return False
    uid = str(unique_id)
    allowed = set(video_node_ids)
    for node in prompt.values():
        if not isinstance(node, dict) or node.get("class_type") not in allowed:
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for value in inputs.values():
            if isinstance(value, (list, tuple)) and len(value) >= 2 and str(value[0]) == uid:
                return True
            if isinstance(value, str) and value == uid:
                return True
    return False


def write_audio_wav(audio: Any, path: Path) -> bool:
    """把 ComfyUI AUDIO（waveform + sample_rate）写成 16bit PCM WAV。"""
    if audio is None:
        return False
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise MediaError("音频输入必须是 ComfyUI AUDIO 字典（waveform + sample_rate）。")
    waveform = audio["waveform"]
    if hasattr(waveform, "detach"):
        waveform = waveform.detach().to(device="cpu", dtype=None).float().numpy()
    array = np.asarray(waveform, dtype=np.float32)
    if array.ndim == 2:
        array = array[None]
    if array.ndim != 3 or array.shape[2] == 0:
        raise MediaError(
            f"音频 waveform 形状应为 (batch, channels, samples) 且长度非零，实际为 {tuple(array.shape)}。"
        )
    sample_rate = int(audio["sample_rate"])
    if sample_rate <= 0:
        raise MediaError(f"音频采样率非法：{sample_rate}。")
    array = array[0]
    channels, samples = int(array.shape[0]), int(array.shape[1])
    if channels <= 0:
        raise MediaError("音频没有通道。")
    pcm = np.rint(np.clip(array, -1.0, 1.0) * 32767.0).astype(np.int16)
    interleaved = np.ascontiguousarray(pcm.T)  # (samples, channels)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(interleaved.tobytes())
    return True


# -- 视频写出 ------------------------------------------------------------------


class VideoWriter:
    """把 RGB8 帧流经 ffmpeg 管道编码为 H.264 MP4 或 FFV1 无损 MKV，可选混音。

    ``intermediate=True`` 时写出 FFV1（bgr0/gbr 逐像素无损，忽略 encoder/crf），
    用于本插件多节点串联的中间产物；终稿节点仍按 encoder/crf 写 H.264 MP4。

    用法::

        with VideoWriter(path=..., width=..., height=..., fps=..., audio=...) as writer:
            writer.write(rgb_frame)   # HxWx3 uint8
    """

    def __init__(
        self,
        *,
        path: str | Path,
        width: int,
        height: int,
        fps: float,
        encoder: str = ENCODER_AUTO,
        crf: int = 16,
        intermediate: bool = False,
        audio: Any = None,
        audio_source: str | Path | None = None,
        audio_source_start: float = 0.0,
        audio_source_duration: float = 0.0,
        audio_source_codec: str | None = None,
        ffmpeg: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        if self.width <= 0 or self.height <= 0:
            raise MediaError(f"视频尺寸非法：{self.width}x{self.height}。")
        if not 0.01 <= self.fps <= 240.0:
            raise MediaError(f"视频帧率必须在 0.01 到 240 之间，当前为 {self.fps:g}。")
        self.encoder_choice = encoder
        self.crf = crf
        self.intermediate = bool(intermediate)
        self.audio = audio
        # audio_source：从另一个媒体文件（通常是 VIDEO 输入的原视频）取第一条音轨混入。
        # ComfyUI AUDIO（audio）优先；两者都未给时不混音。
        self.audio_source = str(audio_source) if audio_source else None
        self.audio_source_start = max(0.0, float(audio_source_start or 0.0))
        self.audio_source_duration = max(0.0, float(audio_source_duration or 0.0))
        self.audio_source_codec = (audio_source_codec or "").lower() or None
        self.ffmpeg_path = ffmpeg or find_ffmpeg()
        self.used_encoder = ""
        self.audio_attached = False
        self.frames_written = 0
        self._process: subprocess.Popen | None = None
        self._stderr_lines: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        suffix = self.path.suffix or ".mp4"
        self._tmp_video = self.path.with_name(self.path.stem + ".video.tmp" + suffix)
        self._tmp_audio = self.path.with_name(self.path.stem + ".audio.tmp.wav")

    # -- 生命周期 ---------------------------------------------------------

    def __enter__(self) -> "VideoWriter":
        if self.intermediate:
            # FFV1 bgr0 为逐像素 RGB 无损编码，无 4:2:0 偶数尺寸限制；
            # 终稿节点接 SaveVideo 时由 PyAV 一次性转码为 H.264。
            self.used_encoder = ENCODER_FFV1
            encoder_args = [
                "-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1",
                "-slices", "4", "-threads", "0", "-pix_fmt", "bgr0",
            ]
            filters: list[str] = []
        else:
            probe_w = self.width + self.width % 2
            probe_h = self.height + self.height % 2
            self.used_encoder, encoder_args = choose_encoder(
                self.encoder_choice,
                crf=self.crf,
                ffmpeg=self.ffmpeg_path,
                width=probe_w,
                height=probe_h,
            )
            filters = []
            if self.width % 2 or self.height % 2:
                # yuv420p 要求偶数尺寸；奇数时补 1 像素黑边。
                filters.append("pad=ceil(iw/2)*2:ceil(ih/2)*2")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for leftover in (self._tmp_video, self._tmp_audio):
            try:
                leftover.unlink()
            except OSError:
                pass
        command = [
            self.ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{self.width}x{self.height}", "-r", f"{self.fps:g}", "-i", "-",
            "-an",
        ]
        if filters:
            command += ["-vf", ",".join(filters)]
        if self.intermediate:
            command += encoder_args + [str(self._tmp_video)]
        else:
            command += encoder_args + ["-movflags", "+faststart", str(self._tmp_video)]
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=CREATE_NO_WINDOW,
            )
        except OSError as exc:
            raise MediaError(f"无法启动 ffmpeg（{self.ffmpeg_path}）：{exc}") from exc
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, name="qg-dlss5-ffmpeg-log", daemon=True
        )
        self._stderr_thread.start()
        return self

    def _drain_stderr(self) -> None:
        process = self._process
        if process is None or process.stderr is None:
            return
        for raw in iter(process.stderr.readline, b""):
            text = raw.decode("utf-8", "replace").rstrip()
            if text:
                self._stderr_lines.append(text)

    def _tail_log(self, limit: int = 12) -> str:
        lines = [line for line in self._stderr_lines if line.strip()]
        return "\n".join(lines[-limit:]) or "ffmpeg 没有输出错误信息。"

    def _wait_ffmpeg(self, timeout: float = 600.0) -> int:
        process = self._process
        if process is None:
            return 0
        try:
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
        except OSError:
            pass
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            raise MediaError(f"ffmpeg 编码超时（{timeout:g} 秒未完成），已强制结束。")
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2.0)
        return code

    def write(self, rgb: np.ndarray | bytes | bytearray) -> None:
        """写一帧 RGB8。非连续、尺寸不符会立即报错。"""
        if self._process is None:
            raise MediaError("VideoWriter 尚未在 with 语句中启动。")
        if isinstance(rgb, (bytes, bytearray, memoryview)):
            payload = bytes(rgb)
        else:
            array = np.asarray(rgb)
            if array.dtype != np.uint8:
                raise MediaError(f"视频帧必须是 uint8，当前为 {array.dtype}。")
            if array.shape != (self.height, self.width, 3):
                raise MediaError(
                    f"视频帧形状 {array.shape} 与写出器要求的 "
                    f"{(self.height, self.width, 3)} 不一致。"
                )
            payload = np.ascontiguousarray(array).tobytes()
        expected = self.width * self.height * 3
        if len(payload) != expected:
            raise MediaError(f"视频帧字节数 {len(payload)} 不等于期望的 {expected}。")
        try:
            self._process.stdin.write(payload)
        except (BrokenPipeError, OSError) as exc:
            raise MediaError("ffmpeg 编码进程提前退出：\n" + self._tail_log()) from exc
        self.frames_written += 1

    def _mux_audio(self) -> None:
        if self.audio is not None:
            if not write_audio_wav(self.audio, self._tmp_audio):
                os.replace(self._tmp_video, self.path)
                return
            audio_input = ["-i", str(self._tmp_audio)]
            audio_codec_args = (
                ["-c:a", "pcm_s16le"] if self.intermediate
                else ["-c:a", "aac", "-b:a", "192k"]
            )
        elif self.audio_source:
            source_path = Path(self.audio_source)
            if not source_path.is_file():
                raise MediaError(f"音频来源文件不存在：{source_path}")
            audio_input = []
            if self.audio_source_start > 0.0:
                audio_input += ["-ss", f"{self.audio_source_start:.6f}"]
            if self.audio_source_duration > 0.0:
                audio_input += ["-t", f"{self.audio_source_duration:.6f}"]
            audio_input += ["-i", str(source_path)]
            # AAC 原音轨直接复制（不重编码、不丢质量）；其它编码转为 AAC，
            # 无损中转时统一转 PCM 以避免音频二次有损。
            if self.audio_source_codec == "aac":
                audio_codec_args = ["-c:a", "copy"]
            elif self.intermediate:
                audio_codec_args = ["-c:a", "pcm_s16le"]
            else:
                audio_codec_args = ["-c:a", "aac", "-b:a", "192k"]
        else:
            os.replace(self._tmp_video, self.path)
            return
        # 以视频实际时长为上限裁剪音频（不能用 -shortest：AAC 音轨常比画面略短，
        # -shortest 会按较短的音频截掉视频末尾的帧）。留半帧余量避免浮点舍入丢最后一帧。
        limit_seconds = (self.frames_written + 0.5) / self.fps
        command = [
            self.ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(self._tmp_video),
            *audio_input,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", *audio_codec_args,
            "-t", f"{limit_seconds:.6f}",
        ]
        if not self.intermediate:
            command += ["-movflags", "+faststart"]
        command += [str(self.path)]
        try:
            proc = subprocess.run(
                command,
                capture_output=True,
                timeout=600,
                creationflags=CREATE_NO_WINDOW,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise MediaError(f"音频混流失败：{exc}") from exc
        if proc.returncode != 0:
            tail = (proc.stderr or b"").decode("utf-8", "replace").strip()[-800:]
            raise MediaError(
                f"音频混流失败（退出码 {proc.returncode}）：\n{tail or 'ffmpeg 没有输出错误信息。'}"
            )
        self.audio_attached = True

    def close(self) -> Path:
        """结束输入、校验编码结果并（如有音频）混流，返回最终路径。"""
        if self._process is None:
            return self.path
        try:
            code = self._wait_ffmpeg()
            if code != 0:
                raise MediaError(
                    f"ffmpeg 编码失败（退出码 {code}，编码器 {self.used_encoder}）：\n{self._tail_log()}"
                )
            if self.frames_written == 0:
                raise MediaError("没有写出任何帧，无法生成视频。")
            self._mux_audio()
            return self.path
        finally:
            self._cleanup_temp()
            self._process = None

    def abort(self) -> None:
        """出错/取消时终止 ffmpeg 并清理半成品。"""
        process = self._process
        if process is not None:
            if process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=10)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        process.kill()
                    except OSError:
                        pass
            for pipe in (process.stdin, process.stderr):
                if pipe is not None and not pipe.closed:
                    try:
                        pipe.close()
                    except OSError:
                        pass
            self._process = None
        self._cleanup_temp()

    def _cleanup_temp(self) -> None:
        for leftover in (self._tmp_video, self._tmp_audio):
            try:
                leftover.unlink()
            except OSError:
                pass

    def __exit__(self, exc_type, exc, traceback) -> None:
        if exc_type is None:
            try:
                self.close()
            except BaseException:
                self.abort()
                raise
        else:
            self.abort()


# -- 视频读取（VIDEO 输入流式解码）---------------------------------------------


@dataclass
class VideoInfo:
    """ffprobe 探测结果（宽高为显示方向；带旋转元数据的视频已交换宽高）。"""

    width: int
    height: int
    fps: float
    frame_count: int | None
    duration: float
    has_audio: bool
    codec: str | None = None
    audio_codec: str | None = None


def find_ffprobe(ffmpeg: str | None = None) -> str:
    """按「环境变量 → ffmpeg 同目录 → PATH」顺序定位 ffprobe。"""
    override = os.environ.get(FFPROBE_ENV, "").strip()
    if override:
        candidate = Path(override).expanduser()
        if not candidate.is_file():
            raise MediaError(f"环境变量 {FFPROBE_ENV} 指向的 ffprobe 不存在：{candidate}")
        return str(candidate)
    ffmpeg_path = ffmpeg or find_ffmpeg()
    sibling = Path(ffmpeg_path).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
    if sibling.is_file():
        return str(sibling)
    found = shutil.which("ffprobe")
    if found:
        return found
    raise MediaError(
        "未找到 ffprobe：请与 ffmpeg 一起安装并加入 PATH，或设置环境变量 "
        f"{FFPROBE_ENV} 指向 ffprobe.exe 的完整路径。"
    )


def _parse_rate(text: Any) -> float:
    """把 ffprobe 的分数帧率（如 24000/1001）转成浮点；无效返回 0。"""
    if text is None:
        return 0.0
    raw = str(text).strip()
    if not raw or raw in ("0/0", "N/A"):
        return 0.0
    try:
        if "/" in raw:
            num_text, _, den_text = raw.partition("/")
            numerator, denominator = float(num_text), float(den_text)
            value = numerator / denominator if denominator != 0.0 else 0.0
        else:
            value = float(raw)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0
    return value if math.isfinite(value) and value > 0.0 else 0.0


def _probe_rotation(video_stream: dict) -> int:
    """读取显示矩阵旋转角（度），无旋转返回 0。"""
    for item in video_stream.get("side_data_list") or []:
        if isinstance(item, dict) and "rotation" in item:
            try:
                return int(round(float(item["rotation"])))
            except (TypeError, ValueError):
                continue
    tags = video_stream.get("tags") or {}
    try:
        return int(round(float(tags.get("rotate", 0))))
    except (TypeError, ValueError):
        return 0


def probe_video(path: str | Path, ffprobe: str | None = None) -> VideoInfo:
    """用 ffprobe 读取视频尺寸、帧率、帧数、时长与音轨信息。"""
    tool = ffprobe or find_ffprobe()
    command = [
        tool, "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    try:
        proc = subprocess.run(
            command, capture_output=True, timeout=120, creationflags=CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise MediaError(f"无法调用 ffprobe（{tool}）：{exc}") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or b"").decode("utf-8", "replace").strip()[-400:]
        raise MediaError(
            f"无法解析视频信息（ffprobe 退出码 {proc.returncode}）：\n{tail or 'ffprobe 没有输出错误信息。'}"
        )
    try:
        data = json.loads((proc.stdout or b"").decode("utf-8", "replace"))
    except (TypeError, ValueError) as exc:
        raise MediaError(f"ffprobe 输出无法解析为 JSON：{exc}") from exc
    streams = data.get("streams") or []
    video_stream = next(
        (item for item in streams if isinstance(item, dict) and item.get("codec_type") == "video"),
        None,
    )
    if video_stream is None:
        raise MediaError(f"视频文件里没有视频流：{path}")
    try:
        width = int(video_stream["width"])
        height = int(video_stream["height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise MediaError(f"ffprobe 没有返回有效的视频尺寸：{path}") from exc
    if width <= 0 or height <= 0:
        raise MediaError(f"视频尺寸非法（{width}x{height}）：{path}")
    rotation = _probe_rotation(video_stream) % 360
    if rotation in (90, 270):
        width, height = height, width

    fps = _parse_rate(video_stream.get("avg_frame_rate")) or _parse_rate(
        video_stream.get("r_frame_rate")
    )
    raw_frames = video_stream.get("nb_frames")
    frame_count = None
    try:
        if raw_frames is not None and str(raw_frames).strip().isdigit():
            value = int(str(raw_frames).strip())
            if value > 0:
                frame_count = value
    except (TypeError, ValueError):
        frame_count = None
    fmt = data.get("format") or {}
    duration = 0.0
    for raw_duration in (fmt.get("duration"), video_stream.get("duration")):
        try:
            value = float(raw_duration)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0.0:
            duration = value
            break
    audio_stream = next(
        (item for item in streams if isinstance(item, dict) and item.get("codec_type") == "audio"),
        None,
    )
    audio_codec = None
    if audio_stream is not None:
        audio_codec = str(audio_stream.get("codec_name") or "").lower() or None
    return VideoInfo(
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration=duration,
        has_audio=audio_stream is not None,
        codec=str(video_stream.get("codec_name") or "").lower() or None,
        audio_codec=audio_codec,
    )


class VideoReader:
    """用 ffmpeg 管道逐帧解码为 RGBA8 数组（H×W×4 uint8），内存占用与片长无关。

    参数 start_time/duration 为裁剪窗口（秒，duration=0 表示到结尾）；crop 为显示方向上的
    (x, y, 宽, 高)。迭代一次，读完或出错时由 close() 回收 ffmpeg 进程。
    """

    def __init__(
        self,
        path: str | Path,
        *,
        ffmpeg: str | None = None,
        ffprobe: str | None = None,
        info: VideoInfo | None = None,
        start_time: float = 0.0,
        duration: float = 0.0,
        crop: tuple[int, int, int, int] | None = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise MediaError(f"视频文件不存在：{self.path}")
        self._ffmpeg = ffmpeg
        self._ffprobe = ffprobe
        self._info = info
        self.start_time = max(0.0, float(start_time or 0.0))
        self.duration = max(0.0, float(duration or 0.0))
        self.crop = tuple(int(v) for v in crop) if crop else None
        self.width = 0
        self.height = 0
        self.fps = 0.0
        self._process: subprocess.Popen | None = None
        self._stderr_lines: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        self._finished = False
        self.frames_read = 0

    # -- 生命周期 ---------------------------------------------------------

    def _resolve(self) -> VideoInfo:
        if self._info is None:
            self._info = probe_video(self.path, self._ffprobe)
        return self._info

    def start(self) -> "VideoReader":
        if self._process is not None:
            return self
        info = self._resolve()
        width, height = info.width, info.height
        crop_filter = None
        if self.crop is not None:
            x, y, crop_w, crop_h = self.crop
            if crop_w <= 0 or crop_h <= 0 or x < 0 or y < 0 or x + crop_w > width or y + crop_h > height:
                raise MediaError(
                    f"视频裁剪区域非法：({x}, {y}, {crop_w}, {crop_h}) 超出视频尺寸 {width}x{height}。"
                )
            width, height = crop_w, crop_h
            crop_filter = f"crop={crop_w}:{crop_h}:{x}:{y}"
        self.width, self.height, self.fps = width, height, info.fps
        ffmpeg_path = self._ffmpeg or find_ffmpeg()
        command = [ffmpeg_path, "-hide_banner", "-nostdin", "-loglevel", "error"]
        if self.start_time > 0.0:
            command += ["-ss", f"{self.start_time:.6f}"]
        command += ["-i", str(self.path)]
        if self.duration > 0.0:
            command += ["-t", f"{self.duration:.6f}"]
        command += ["-map", "0:v:0", "-an", "-sn", "-dn"]
        if crop_filter is not None:
            command += ["-vf", crop_filter]
        command += ["-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"]
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=1024 * 1024 * 8,
                creationflags=CREATE_NO_WINDOW,
            )
        except OSError as exc:
            raise MediaError(f"无法启动 ffmpeg 解码视频（{ffmpeg_path}）：{exc}") from exc
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, name="qg-dlss5-ffmpeg-reader", daemon=True
        )
        self._stderr_thread.start()
        return self

    def _drain_stderr(self) -> None:
        process = self._process
        if process is None or process.stderr is None:
            return
        for raw in iter(process.stderr.readline, b""):
            text = raw.decode("utf-8", "replace").rstrip()
            if text:
                self._stderr_lines.append(text)

    def _tail_log(self, limit: int = 12) -> str:
        lines = [line for line in self._stderr_lines if line.strip()]
        return "\n".join(lines[-limit:]) or "ffmpeg 没有输出错误信息。"

    def _join_log(self) -> None:
        thread = self._stderr_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def _read_exact(self, size: int) -> bytearray | None:
        process = self._process
        if process is None or process.stdout is None:
            raise MediaError("VideoReader 尚未启动。")
        buf = bytearray(size)
        view = memoryview(buf)
        got = 0
        while got < size:
            chunk = process.stdout.read(size - got)
            if not chunk:
                break
            view[got : got + len(chunk)] = chunk
            got += len(chunk)
        if got == 0:
            return None
        if got < size:
            raise MediaError(
                f"读取视频帧失败：解码流提前结束（第 {self.frames_read + 1} 帧只读到 {got}/{size} 字节）。\n"
                + self._tail_log()
            )
        return buf

    def _finish_process(self) -> None:
        """stdout 已到 EOF：等 ffmpeg 退出并检查退出码。"""
        process = self._process
        if process is None:
            return
        try:
            code = process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            code = process.returncode
        self._join_log()
        if code != 0:
            raise MediaError(
                f"ffmpeg 解码视频失败（退出码 {code}）：\n{self._tail_log()}"
            )

    def read(self) -> np.ndarray | None:
        """读下一帧 RGBA8；读完返回 None。"""
        if self._process is None:
            raise MediaError("VideoReader 尚未启动，请先调用 start() 或使用 with/迭代。")
        if self._finished:
            return None
        size = self.width * self.height * 4
        buf = self._read_exact(size)
        if buf is None:
            self._finish_process()
            self._finished = True
            return None
        self.frames_read += 1
        return np.frombuffer(buf, dtype=np.uint8).reshape(self.height, self.width, 4)

    def __iter__(self):
        if self._process is None and not self._finished:
            self.start()
        while True:
            frame = self.read()
            if frame is None:
                break
            yield frame

    def close(self) -> None:
        """停止解码并回收 ffmpeg 进程（幂等，不抛错）。"""
        process = self._process
        self._finished = True
        self._process = None
        if process is not None:
            if process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        process.kill()
                    except OSError:
                        pass
            for pipe in (process.stdout, process.stderr):
                if pipe is not None and not pipe.closed:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        self._join_log()

    def __enter__(self) -> "VideoReader":
        return self.start()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class VideoInputFrames:
    """把 ComfyUI VIDEO 输入统一成逐帧 RGBA8 帧流。

    - 文件源（VideoFromFile 等自定义 get_stream_source 的实现）：ffmpeg 管道逐帧解码，
      内存峰值与片长无关；BytesIO 源先写临时文件，关闭时自动删除。
    - 内存源（VideoFromComponents 等只提供默认 get_stream_source 的张量源）：回退为
      逐帧张量转换，自带音频以 ComfyUI AUDIO 字典形式提供。

    只允许迭代一次；用完必须 close()（可用 with）。节点在 VideoWriter 关闭之后再
    close()，因为 audio_source 直拷音频时临时文件要保持可用。
    """

    def __init__(self, video, *, ffmpeg: str | None = None, ffprobe: str | None = None) -> None:
        if video is None:
            raise MediaError("video 输入为空。")
        self._ffmpeg = ffmpeg
        self._ffprobe = ffprobe
        self._reader: VideoReader | None = None
        self._memory_images = None
        self._temp_path: Path | None = None
        self._used = False
        self._closed = False
        self.width = 0
        self.height = 0
        self.fps = 0.0
        self.frame_count: int | None = None
        self.duration = 0.0
        self.streamed = False
        self.has_audio = False
        self.codec: str | None = None
        self.audio: Any = None
        self.audio_source: str | None = None
        self.audio_start = 0.0
        self.audio_duration = 0.0
        self.audio_codec: str | None = None

        components = None
        stream_fn = getattr(type(video), "get_stream_source", None)
        uses_default_stream = stream_fn is None or getattr(
            stream_fn, "__qualname__", ""
        ) == "VideoInput.get_stream_source"
        if uses_default_stream and callable(getattr(video, "get_components", None)):
            try:
                components = video.get_components()
            except Exception as exc:
                raise MediaError(f"无法读取 VIDEO 输入（get_components 失败）：{exc}") from exc
        if components is not None and self._init_memory(components):
            return

        get_source = getattr(video, "get_stream_source", None)
        if not callable(get_source):
            raise MediaError(
                "video 输入必须是 ComfyUI VIDEO 对象（缺少 get_stream_source / get_components）。"
            )
        try:
            source = get_source()
        except Exception as exc:
            raise MediaError(f"无法获取 VIDEO 输入的视频源：{exc}") from exc
        path = self._materialize(source)
        try:
            self._init_file(video, path)
        except BaseException:
            self._cleanup_temp()
            raise

    # -- 初始化 -----------------------------------------------------------

    def _init_memory(self, components) -> bool:
        images = getattr(components, "images", None)
        shape = getattr(images, "shape", None)
        if shape is None or len(shape) != 4:
            return False
        count, height, width, channels = (int(v) for v in shape)
        if count <= 0:
            raise MediaError("VIDEO 输入不含任何帧。")
        if channels not in (1, 3, 4):
            raise MediaError(f"VIDEO 输入的帧通道数不支持：{channels}（仅支持 1、3、4 通道）。")
        self._memory_images = images
        self.width, self.height = width, height
        self.frame_count = count
        try:
            rate = float(getattr(components, "frame_rate", 0.0) or 0.0)
        except (TypeError, ValueError):
            rate = 0.0
        self.fps = rate if math.isfinite(rate) and rate > 0.0 else 0.0
        audio = getattr(components, "audio", None)
        if audio is not None:
            self.audio = audio
            self.has_audio = True
        self.streamed = False
        return True

    def _materialize(self, source) -> Path:
        if isinstance(source, (str, os.PathLike)):
            path = Path(source)
            if not path.is_file():
                raise MediaError(f"VIDEO 输入的视频文件不存在：{path}")
            return path
        if hasattr(source, "read"):
            if hasattr(source, "seek"):
                try:
                    source.seek(0)
                except Exception:  # noqa: BLE001 - 源不可 seek 时按当前位置读取
                    pass
            fd, name = tempfile.mkstemp(prefix="qg_dlss5_video_", suffix=".mp4")
            try:
                with os.fdopen(fd, "wb") as handle:
                    shutil.copyfileobj(source, handle)
            except BaseException:
                try:
                    os.unlink(name)
                except OSError:
                    pass
                raise
            self._temp_path = Path(name)
            return self._temp_path
        raise MediaError(f"无法识别的 VIDEO 视频源类型：{type(source).__name__}。")

    def _init_file(self, video, path: Path) -> None:
        info = probe_video(path, self._ffprobe)
        start, duration = 0.0, 0.0
        trim_fn = getattr(video, "get_active_trim_window", None)
        if callable(trim_fn):
            try:
                trim = trim_fn()
                start = float(trim[0] or 0.0)
                duration = float(trim[1] or 0.0)
            except Exception:  # noqa: BLE001 - trim 接口异常时按未裁剪处理
                start, duration = 0.0, 0.0
            if not math.isfinite(start) or start < 0.0:
                start = 0.0
            if not math.isfinite(duration) or duration < 0.0:
                duration = 0.0
        crop = None
        crop_fn = getattr(video, "get_active_crop_rect", None)
        if callable(crop_fn):
            try:
                rect = crop_fn()
                if rect:
                    x, y, crop_w, crop_h = (int(v) for v in rect)
                    crop = (x, y, crop_w, crop_h)
            except Exception:  # noqa: BLE001 - crop 接口异常时按未裁剪处理
                crop = None
        width, height = info.width, info.height
        if crop is not None:
            x, y, crop_w, crop_h = crop
            if crop_w <= 0 or crop_h <= 0 or x < 0 or y < 0 or x + crop_w > width or y + crop_h > height:
                raise MediaError(
                    f"VIDEO 裁剪区域非法：{crop} 超出视频尺寸 {width}x{height}。"
                )
            width, height = crop_w, crop_h
        trimmed = start > 0.0 or duration > 0.0
        self.width, self.height = width, height
        self.fps = info.fps
        self.frame_count = None if trimmed else info.frame_count
        self.duration = duration if duration > 0.0 else max(0.0, info.duration - start)
        self.streamed = True
        self.has_audio = info.has_audio
        self.codec = info.codec
        self.audio_source = str(path)
        self.audio_start = start
        self.audio_duration = duration
        self.audio_codec = info.audio_codec
        self._reader = VideoReader(
            path,
            ffmpeg=self._ffmpeg,
            ffprobe=self._ffprobe,
            info=info,
            start_time=start,
            duration=duration,
            crop=crop,
        )

    # -- 属性与迭代 -------------------------------------------------------

    @property
    def estimated_frames(self) -> int | None:
        """可用于进度条的估计总帧数：优先精确帧数，其次时长×帧率。"""
        if self.frame_count:
            return self.frame_count
        if self.fps > 0.0 and self.duration > 0.0:
            return max(1, int(round(self.duration * self.fps)))
        return None

    def frames(self):
        """逐帧产出 RGBA8 数组；只能迭代一次。"""
        if self._closed:
            raise MediaError("VIDEO 帧流已关闭。")
        if self._used:
            raise MediaError("VIDEO 帧流只能迭代一次。")
        self._used = True
        if self._memory_images is not None:
            from .imaging import tensor_to_rgba

            images = self._memory_images
            for index in range(int(images.shape[0])):
                yield tensor_to_rgba(images[index])
            return
        if self._reader is None:
            return
        for frame in self._reader:
            yield frame

    def _cleanup_temp(self) -> None:
        temp = self._temp_path
        self._temp_path = None
        if temp is not None:
            try:
                temp.unlink()
            except OSError:
                pass

    def close(self) -> None:
        """关闭解码进程并清理临时文件（幂等）。"""
        self._closed = True
        if self._reader is not None:
            self._reader.close()
        self._cleanup_temp()

    def __enter__(self) -> "VideoInputFrames":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
