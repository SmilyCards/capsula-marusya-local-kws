"""Experimental offline frontend benchmark for Unix MicroPython on ARM64.

Usage: micropython frontend_device_probe.py TABLES PCM OUTPUT [NATIVE_LIB]
PCM must be headerless 16 kHz, signed 16-bit little-endian mono. OUTPUT must
not exist. Produces complete [8,40] float32 blocks, usable by the model probe.
No microphone, network or voice-agent is used.
"""
import array
import ffi
import math
import os
import struct
import sys
import time
import uctypes

if len(sys.argv) not in (4, 5):
    raise SystemExit("usage: micropython frontend_device_probe.py TABLES PCM OUTPUT [NATIVE_LIB]")
try:
    os.stat(sys.argv[3])
except OSError:
    pass
else:
    raise SystemExit("refusing to overwrite output")

with open(sys.argv[1], "rb") as f:
    tables = f.read()
if len(tables) != (640 + 40 * 1025) * 4:
    raise ValueError("unexpected table size")
window = array.array("f", tables[:640 * 4])
bank = array.array("f", tables[640 * 4:])

if len(sys.argv) == 5:
    native = ffi.open(sys.argv[4])
    create = native.func("p", "capsula_frontend_create", "p")
    frame_fn = native.func("i", "capsula_frontend_frame", "ppp")
    destroy = native.func("v", "capsula_frontend_destroy", "p")
    table_array = array.array("f", tables)
    handle = create(uctypes.addressof(table_array))
    if not handle:
        raise RuntimeError("could not create native frontend")
    try:
        with open(sys.argv[2], "rb") as source:
            pcm = source.read()
        if len(pcm) % 2:
            raise ValueError("odd PCM byte count")
        samples = array.array("h", pcm)
        complete = max(0, (len(samples) - 640) // 160 + 1) // 8 * 8
        if not complete:
            raise ValueError("PCM too short")
        started = time.ticks_ms()
        block = array.array("f", [0.0] * 320)
        with open(sys.argv[3], "wb") as output:
            for frame in range(complete):
                pcm_ptr = uctypes.addressof(samples) + frame * 160 * 2
                out_ptr = uctypes.addressof(block) + (frame % 8) * 40 * 4
                if frame_fn(handle, pcm_ptr, out_ptr):
                    raise RuntimeError("frontend frame failed")
                if frame % 8 == 7:
                    output.write(block)
        print("native frames", complete, "audio_ms", complete * 10,
              "elapsed_ms", time.ticks_diff(time.ticks_ms(), started))
    finally:
        destroy(handle)
    raise SystemExit(0)

fftlib = ffi.open("libfftw3f.so.3")
plan_create = fftlib.func("p", "fftwf_plan_dft_r2c_1d", "ippi")
execute = fftlib.func("v", "fftwf_execute", "p")
plan_destroy = fftlib.func("v", "fftwf_destroy_plan", "p")
fftin = array.array("f", [0.0] * 2048)
fftout = array.array("f", [0.0] * (1025 * 2))
plan = plan_create(2048, uctypes.addressof(fftin), uctypes.addressof(fftout), 64)
if not plan:
    raise RuntimeError("could not create FFT plan")

# Only nonzero triangle weights are iterated; table layout matches numpy.
triangles = []
for mel in range(40):
    row = bank[mel * 1025:(mel + 1) * 1025]
    nz = [i for i in range(1025) if row[i] > 0]
    triangles.append((nz[0], row[nz[0]:nz[-1] + 1]))

with open(sys.argv[2], "rb") as source:
    pcm = source.read()
if len(pcm) % 2:
    raise ValueError("odd PCM byte count")
samples = array.array("h", pcm)
frames = max(0, (len(samples) - 640) // 160 + 1)
complete = frames // 8 * 8
if not complete:
    raise ValueError("PCM too short")

started = time.ticks_ms()
try:
    with open(sys.argv[3], "wb") as output:
        feats = array.array("f")
        for frame in range(complete):
            start = frame * 160
            for j in range(640):
                fftin[j] = samples[start + j] * (1.0 / 32768.0) * window[j]
            execute(plan)
            powers = array.array("f", [0.0] * 1025)
            for j in range(1025):
                re, im = fftout[j * 2], fftout[j * 2 + 1]
                powers[j] = re * re + im * im
            for first, weights in triangles:
                value = 0.0
                for j in range(len(weights)):
                    value += powers[first + j] * weights[j]
                feats.append(10.0 * math.log10(max(value, 1e-10)))
            if frame % 8 == 7:
                output.write(feats)
                feats = array.array("f")
finally:
    plan_destroy(plan)
elapsed = time.ticks_diff(time.ticks_ms(), started)
print("frames", complete, "audio_ms", complete * 10, "elapsed_ms", elapsed)
