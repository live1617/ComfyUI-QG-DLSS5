# -*- coding: utf-8 -*-
"""QG-DLSS5 原生 worker 二进制协议（version 4）。

worker 是宿主 ReShade 与 RenoDX DLSS 5 插件的原生 D3D12 进程，通过
stdin/stdout 与本插件交换小端、紧凑排列的结构：

    客户端 -> worker：会话头（一次）             <14I4f>
    worker -> 客户端：握手应答（一次）           <12I>
    客户端 -> worker：帧头 <4Iq> + RGBA8 像素 + FP16 运动矢量 (H, W, 2)
    worker -> 客户端：结果头 <5Iq> + RGBA8 像素

本模块只负责打包与拆包，不做任何文件或进程操作。
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import BinaryIO

import numpy as np

VIDEO_MAGIC = 0x34563544
SETUP_MAGIC = 0x34505553
FRAME_MAGIC = 0x314D5246
RESULT_MAGIC = 0x3154554F

VIDEO_HEADER = struct.Struct("<14I4f")
SETUP_RESPONSE = struct.Struct("<12I")
FRAME_HEADER = struct.Struct("<4Iq")
RESULT_HEADER = struct.Struct("<5Iq")


def pack_video_header(
    *,
    input_width: int,
    input_height: int,
    output_width: int,
    output_height: int,
    warmup_frames: int,
    frame_count: int,
    perf_quality: int,
    native: dict,
) -> bytes:
    """把一次会话的参数打成 72 字节的会话头。"""
    return VIDEO_HEADER.pack(
        VIDEO_MAGIC,
        int(input_width),
        int(input_height),
        int(output_width),
        int(output_height),
        int(warmup_frames),
        int(frame_count),
        int(perf_quality),
        int(native["dlss_model_preset"]),
        int(native["profile"]),
        int(native["preset"]),
        int(native["style"]),
        int(native["auto_mask"]),
        int(native["ui_correction"]),
        float(native["intensity"]),
        float(native["local_tone"]),
        float(native["local_structure"]),
        float(native["skin_structure"]),
    )


@dataclass(frozen=True, slots=True)
class SetupResponse:
    """worker 协商出的渲染尺寸、输出尺寸与模型预设。"""

    ok: int
    result: int
    render_width: int
    render_height: int
    output_width: int
    output_height: int
    minimum_width: int
    minimum_height: int
    maximum_width: int
    maximum_height: int
    applied_model_preset: int

    @classmethod
    def unpack(cls, payload: bytes) -> "SetupResponse":
        fields = SETUP_RESPONSE.unpack(payload)
        if fields[0] != SETUP_MAGIC:
            raise RuntimeError(
                "原生 worker 没有返回 version-4 握手应答（魔数不匹配）。"
                "已安装的运行时与本插件不兼容，请使用 v3.0 版本的 "
                "DLSS 5 Visual Enhancer 运行时。"
            )
        return cls(*fields[1:])


@dataclass(frozen=True, slots=True)
class ResultHeader:
    """每帧返回的确认头。"""

    index: int
    ok: int
    byte_count: int
    ngx_result: int
    pts: int

    @classmethod
    def unpack(cls, payload: bytes) -> "ResultHeader":
        magic, index, ok, byte_count, ngx_result, pts = RESULT_HEADER.unpack(payload)
        if magic != RESULT_MAGIC:
            raise RuntimeError("原生 worker 返回了格式错误的帧结果头（魔数不匹配）。")
        return cls(index, ok, byte_count, ngx_result, pts)


def pack_frame_header(index: int, reset: bool, pts: int) -> bytes:
    """把一帧的序号、时序重置标志与时间戳打成 24 字节帧头。"""
    return FRAME_HEADER.pack(FRAME_MAGIC, int(index), int(bool(reset)), 0, int(pts))


def read_exact(stream: BinaryIO, size: int) -> bytes:
    """从管道精确读满 size 字节；读到 EOF 说明 worker 提前退出。"""
    buffer = bytearray(size)
    view = memoryview(buffer)
    offset = 0
    while offset < size:
        count = stream.readinto(view[offset:])
        if not count:
            raise EOFError(f"worker 在读取 {size} 字节时只返回了 {offset} 字节")
        offset += count
    return bytes(buffer)


def read_into(stream: BinaryIO, target: np.ndarray) -> None:
    """直接把管道数据填入连续数组，避免中间拷贝。"""
    view = memoryview(target).cast("B")
    offset = 0
    while offset < len(view):
        count = stream.readinto(view[offset:])
        if not count:
            raise EOFError(f"worker 在读取 {len(view)} 字节时只返回了 {offset} 字节")
        offset += count


def payload_bytes(array: np.ndarray, dtype: np.dtype) -> memoryview:
    """返回数组的字节视图，必要时才做类型转换与连续化。"""
    return memoryview(np.ascontiguousarray(array, dtype=dtype)).cast("B")
