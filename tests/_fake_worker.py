# -*- coding: utf-8 -*-
"""按 version-4 协议运行的假 worker，仅用于契约测试。

通过环境变量 QG_FAKE_WORKER_MODE 控制故障注入：
ok / bad_setup_magic / bad_output / wrong_preset / setup_fail /
ngx_fail / bad_bytecount / crash_mid
"""
from __future__ import annotations

import os
import struct
import sys

import numpy as np

VIDEO_HEADER = struct.Struct("<14I4f")
SETUP_RESPONSE = struct.Struct("<12I")
FRAME_HEADER = struct.Struct("<4Iq")
RESULT_HEADER = struct.Struct("<5Iq")

VIDEO_MAGIC = 0x34563544
SETUP_MAGIC = 0x34505553
FRAME_MAGIC = 0x314D5246
RESULT_MAGIC = 0x3154554F
MODE = os.environ.get("QG_FAKE_WORKER_MODE", "ok")


def read_exact(stream, size: int) -> bytes:
    data = b""
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise EOFError
        data += chunk
    return data


def main() -> int:
    stdout = sys.stdout.buffer
    stdin = sys.stdin.buffer
    sys.stderr.write("fake-worker ready\n")
    sys.stderr.flush()

    header = read_exact(stdin, VIDEO_HEADER.size)
    fields = VIDEO_HEADER.unpack(header)
    if fields[0] != VIDEO_MAGIC:
        return 2
    in_w, in_h, out_w, out_h = fields[1], fields[2], fields[3], fields[4]
    frame_count = fields[6]
    requested_preset = fields[8]

    setup_magic = 0xDEADBEEF if MODE == "bad_setup_magic" else SETUP_MAGIC
    ok = 0 if MODE == "setup_fail" else 1
    result = 0xBAD00001 if MODE == "setup_fail" else 0
    applied_preset = requested_preset
    if MODE == "wrong_preset":
        applied_preset = requested_preset + 1
    setup_out_w, setup_out_h = out_w, out_h
    if MODE == "bad_output":
        setup_out_w, setup_out_h = out_w + 2, out_h + 2

    stdout.write(
        SETUP_RESPONSE.pack(
            setup_magic,
            ok,
            result,
            in_w,
            in_h,
            setup_out_w,
            setup_out_h,
            64,
            64,
            8192,
            8192,
            applied_preset,
        )
    )
    stdout.flush()
    if not ok:
        return 0

    rows = np.arange(out_h) * in_h // out_h
    cols = np.arange(out_w) * in_w // out_w
    for _ in range(frame_count):
        frame_header = read_exact(stdin, FRAME_HEADER.size)
        magic, index, _reset, _zero, pts = FRAME_HEADER.unpack(frame_header)
        if magic != FRAME_MAGIC:
            return 3
        rgba = np.frombuffer(read_exact(stdin, in_w * in_h * 4), dtype=np.uint8)
        rgba = rgba.reshape(in_h, in_w, 4)
        read_exact(stdin, in_h * in_w * 2 * 2)  # FP16 运动矢量
        if MODE == "crash_mid":
            return 7

        out = np.empty((out_h, out_w, 4), dtype=np.uint8)
        out[:] = rgba[rows][:, cols]
        pixels = out.tobytes()
        header_ok = 0 if MODE == "bad_bytecount" else 1
        byte_count = len(pixels) - 4 if MODE == "bad_bytecount" else len(pixels)
        ngx_result = 2 if MODE == "ngx_fail" else 1
        stdout.write(
            RESULT_HEADER.pack(RESULT_MAGIC, index, header_ok, byte_count, ngx_result, pts)
        )
        if MODE in ("bad_bytecount", "ngx_fail"):
            stdout.flush()
            return 0
        stdout.write(pixels)
        stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
