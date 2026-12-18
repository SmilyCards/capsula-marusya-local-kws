"""Feed the local wake-word detector while the voice assistant is idle.

Microphone audio is sent only to a local FIFO and is never saved here.
The stream is closed before the assistant takes over for a button request.
"""
import json
import os
import time

BASE = "/data/capsula-control"
FIFO = "/tmp/capsula-kws.pcm"
ENABLE = "/data/capsula-control/kws.enabled"
VOICE_STATUS = "/tmp/capsula-voice-status.json"
VOICE_REQUEST = "/tmp/capsula-voice-request"
VOICE_PID = "/tmp/capsula-voice.pid"
MIC_READY = "/tmp/capsula-kws-mic-ready"
MIC_MUTED = BASE + "/mic.muted"


def exists(path):
    try:
        os.stat(path)
        return True
    except OSError:
        return False


def can_listen():
    try:
        os.stat(MIC_MUTED)
        return False
    except OSError as exc:
        if getattr(exc, "errno", None) != 2:
            return False
    if not exists(ENABLE) or exists(VOICE_REQUEST):
        return False
    try:
        with open(VOICE_PID, "r") as f:
            pid = int(f.read().strip())
        if pid <= 1 or not exists("/proc/%d" % pid):
            return False
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            if b"voice_service.py" not in f.read():
                return False
        with open(VOICE_STATUS, "r") as f:
            return json.loads(f.read()).get("state") == "idle"
    except Exception:
        return False


def wait_until_listening():
    # Keep the write side of the FIFO open while the assistant is busy. This
    # lets the detector stay calibrated without capturing microphone audio.
    while exists(ENABLE) and not can_listen():
        time.sleep(0.1)
    return exists(ENABLE)


def write_all(pipe, data):
    # MicroPython streams can return partial writes.
    view = memoryview(data)
    offset = 0
    while offset < len(view):
        count = pipe.write(view[offset:])
        if count is None:
            count = len(view) - offset
        if count <= 0:
            raise OSError("wake detector pipe closed")
        offset += count


def open_mic():
    from micro_hal import hal_common, hal_mic, hal_pulse, lib_mic
    hal_common.require_va_stopped("микрофоном")
    server = hal_pulse.server()
    if server:
        os.putenv("PULSE_SERVER", server)
    helper = hal_mic.library(BASE + "/micro_hal/bins/libc_mic.so")
    stream = hal_mic.Stream(source="mics", rate=16000, channels=4, lib=helper)
    mic = lib_mic.MicStream(stream=stream, ring_seconds=0)
    mic.open()
    return mic


def main():
    print("KWS microphone worker ready")
    while True:
        if not exists(ENABLE):
            return
        if not can_listen():
            time.sleep(0.1)
            continue
        mic = None
        try:
            # Opening the FIFO blocks until the detector is ready; the
            # microphone is still closed while waiting for the reader.
            with open(FIFO, "wb") as pipe:
                while True:
                    if not wait_until_listening():
                        return
                    from micro_hal import hal_common
                    hal_common.require_va_stopped("микрофоном")
                    # Send a local-only boundary marker so the detector drops
                    # any partial utterance when returning from assistant use.
                    write_all(pipe, b"\x55\xaa" * 320)
                    try:
                        with open(MIC_READY, "w") as f:
                            f.write("opening")
                        if not can_listen():
                            continue
                        mic = open_mic()
                        print("KWS microphone open")
                        while can_listen():
                            chunk = mic.read()
                            if not chunk:
                                raise OSError("empty microphone read")
                            if not can_listen():
                                break
                            write_all(pipe, chunk)
                    finally:
                        try:
                            if mic is not None:
                                mic.close()
                                mic = None
                                print("KWS microphone closed")
                                # Mark the exact end of this audio stream.
                                write_all(pipe, b"\x55\xaa" * 320)
                        finally:
                            try:
                                os.remove(MIC_READY)
                            except OSError:
                                pass
        except Exception as exc:
            print("KWS microphone error", type(exc).__name__, exc)
            if not exists(FIFO):
                raise
            time.sleep(1)
        finally:
            if mic is not None:
                mic.close()
            try:
                os.remove(MIC_READY)
            except OSError:
                pass


if __name__ == "__main__":
    main()
