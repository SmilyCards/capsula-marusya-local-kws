"""Experimental local factory-model detector, dry-run by default.

No sockets, no HTTP, no voice-agent and no audio recording. In dry-run mode
it logs confidence scores but never requests the assistant. The mic must be
provided as an already-open local raw PCM stream or by the device HAL.
"""
import array
import ffi
import os
import time
import uctypes

FRAME = 640
HOP = 160
BLOCK = 8
MELS = 40
RESUME_MARKER = b"\x55\xaa" * 320
REQUEST = "/tmp/capsula-voice-request"
VOICE_PID = "/tmp/capsula-voice.pid"
VOICE_STATUS = "/tmp/capsula-voice-status.json"
ENABLE = "/data/capsula-control/kws.enabled"
MIC_MUTED = "/data/capsula-control/mic.muted"
MODEL_PATH = os.getenv("KWS_MODEL_PATH") or "/usr/share/voice-agent/model.bin"


class TriggerGate:
    """One event per score excursion; rearm only after sustained quiet.

    Timings are expressed in 80-ms model blocks, so a noisy score cannot
    generate repeated events without first dropping below the rearm threshold.
    """
    def __init__(self, threshold=0.994, intent=0.2, rearm=0.8, rearm_blocks=10,
                 initially_armed=True, warmup_blocks=0, cooldown_blocks=0):
        self.threshold = threshold
        self.intent = intent
        self.rearm = rearm
        self.rearm_blocks = rearm_blocks
        self.armed = initially_armed
        self.quiet_blocks = 0
        self.warmup_blocks = warmup_blocks
        self.cooldown_blocks = cooldown_blocks

    def feed(self, score, intent):
        if self.warmup_blocks > 0:
            self.warmup_blocks -= 1
            self.quiet_blocks = 0
            return False
        if self.cooldown_blocks > 0:
            self.cooldown_blocks -= 1
            self.quiet_blocks = 0
            return False
        if self.armed:
            if score >= self.threshold and intent >= self.intent:
                self.armed = False
                self.quiet_blocks = 0
                return True
            return False
        if score < self.rearm:
            self.quiet_blocks += 1
            if self.quiet_blocks >= self.rearm_blocks:
                self.armed = True
                self.quiet_blocks = 0
        else:
            self.quiet_blocks = 0
        return False

    def suspend(self, warmup_blocks=25, cooldown_blocks=0):
        """Disarm across microphone interruptions and model resets."""
        self.armed = False
        self.quiet_blocks = 0
        self.warmup_blocks = warmup_blocks
        self.cooldown_blocks = cooldown_blocks


class Frontend:
    def __init__(self, path, tables):
        self.lib = ffi.open(path)
        self.create = self.lib.func("p", "capsula_frontend_create", "p")
        self.frame = self.lib.func("i", "capsula_frontend_frame", "ppp")
        self.destroy = self.lib.func("v", "capsula_frontend_destroy", "p")
        with open(tables, "rb") as f:
            data = f.read()
        if len(data) != (640 + 40 * 1025) * 4:
            raise ValueError("bad frontend tables")
        self.tables = array.array("f", data)
        self.handle = self.create(uctypes.addressof(self.tables))
        if not self.handle:
            raise RuntimeError("could not create frontend")

    def close(self):
        if self.handle:
            self.destroy(self.handle)
            self.handle = 0


class Model:
    def __init__(self, library, model_path):
        self.lib = ffi.open(library)
        def fn(name, result, args):
            return self.lib.func(result, name, args)
        self.model_delete = fn("TfLiteModelDelete", "v", "p")
        self.opts_delete = fn("TfLiteInterpreterOptionsDelete", "v", "p")
        self.interp_delete = fn("TfLiteInterpreterDelete", "v", "p")
        self.copy_in = fn("TfLiteTensorCopyFromBuffer", "i", "ppL")
        self.copy_out = fn("TfLiteTensorCopyToBuffer", "i", "ppL")
        self.invoke = fn("TfLiteInterpreterInvoke", "i", "p")
        model_create = fn("TfLiteModelCreateFromFile", "p", "s")
        opts_create = fn("TfLiteInterpreterOptionsCreate", "p", "")
        opts_threads = fn("TfLiteInterpreterOptionsSetNumThreads", "v", "pi")
        interp_create = fn("TfLiteInterpreterCreate", "p", "pp")
        allocate = fn("TfLiteInterpreterAllocateTensors", "i", "p")
        input_tensor = fn("TfLiteInterpreterGetInputTensor", "p", "pi")
        output_count = fn("TfLiteInterpreterGetOutputTensorCount", "i", "p")
        output_tensor = fn("TfLiteInterpreterGetOutputTensor", "p", "pi")
        tensor_size = fn("TfLiteTensorByteSize", "L", "p")
        tensor_name = fn("TfLiteTensorName", "s", "p")
        self.model = model_create(model_path)
        self.options = 0
        self.interp = 0
        if not self.model:
            raise RuntimeError("could not load model")
        try:
            self.options = opts_create()
            if not self.options:
                raise RuntimeError("could not create options")
            opts_threads(self.options, 1)
            self.interp = interp_create(self.model, self.options)
            if not self.interp or allocate(self.interp):
                raise RuntimeError("could not create interpreter")
            self.inp = input_tensor(self.interp, 0)
            if tensor_size(self.inp) != BLOCK * MELS * 4:
                raise ValueError("unexpected model input")
            outputs = [output_tensor(self.interp, n) for n in range(output_count(self.interp))]
            names = [tensor_name(o) for o in outputs]
            sizes = [tensor_size(o) for o in outputs]
            if names != ["StatefulPartitionedCall:1", "StatefulPartitionedCall:0",
                         "StatefulPartitionedCall:2"] or sizes != [32, 64, 64]:
                raise ValueError("unexpected model outputs")
            self.intent = outputs[1]
            self.positive = outputs[2]
            self.posbuf = array.array("f", [0.0] * 16)
            self.intentbuf = array.array("f", [0.0] * 16)
        except Exception:
            self.close()
            raise

    def score(self, features):
        if self.copy_in(self.inp, uctypes.addressof(features), 1280) or self.invoke(self.interp):
            raise RuntimeError("model inference failed")
        if (self.copy_out(self.positive, uctypes.addressof(self.posbuf), 64) or
                self.copy_out(self.intent, uctypes.addressof(self.intentbuf), 64)):
            raise RuntimeError("model output failed")
        best = 1
        for i in range(3, 16, 2):
            if self.posbuf[i] > self.posbuf[best]:
                best = i
        return self.posbuf[best], self.intentbuf[best]

    def close(self):
        if self.interp:
            self.interp_delete(self.interp)
            self.interp = 0
        if self.options:
            self.opts_delete(self.options)
            self.options = 0
        if self.model:
            self.model_delete(self.model)
            self.model = 0


class Detector:
    def __init__(self, frontend, model):
        self.frontend = frontend
        self.model = model
        self.pcm = bytearray()
        self.features = array.array("f", [0.0] * (BLOCK * MELS))
        self.frames = 0
        self.blocks = 0

    def feed(self, pcm):
        if len(pcm) % 2:
            raise ValueError("unaligned PCM")
        self.pcm.extend(pcm)
        results = []
        while len(self.pcm) >= FRAME * 2:
            dst = uctypes.addressof(self.features) + self.frames * MELS * 4
            if self.frontend.frame(self.frontend.handle, uctypes.addressof(self.pcm), dst):
                raise RuntimeError("frontend failed")
            self.pcm = self.pcm[HOP * 2:]
            self.frames += 1
            if self.frames == BLOCK:
                self.frames = 0
                self.blocks += 1
                results.append(self.model.score(self.features))
        return results


def dryrun_pcm(frontend, model, source):
    detector = Detector(frontend, model)
    best = (-1.0, 0.0)
    started = time.ticks_ms()
    while True:
        data = source.read(640)
        if not data:
            break
        for score in detector.feed(data):
            if score[0] > best[0]:
                best = score
    print("blocks", detector.blocks, "max_pos", round(best[0], 6),
          "related", round(best[1], 6),
          "elapsed_ms", time.ticks_diff(time.ticks_ms(), started))


def dryrun_restart(frontend, library, path):
    """Reproduce an interrupted mic stream without requests or live audio."""
    # First pass recognizes a known word; each later pass simulates a fresh
    # mic stream after ASR times out, with silence only and a cold model.
    for session in range(4):
        model = Model(library, MODEL_PATH)
        gate = TriggerGate(initially_armed=False, warmup_blocks=25,
                           cooldown_blocks=38 if session else 0)
        detector = Detector(frontend, model)
        events = 0
        peak = 0.0
        try:
            data = [bytes(640)] * 160
            if session == 0:
                with open(path, "rb") as f:
                    word = f.read()
                data += [word[n:n + 640] for n in range(0, len(word) - 639, 640)]
            for block in data:
                for score, intent in detector.feed(block):
                    peak = max(peak, score)
                    events += gate.feed(score, intent)
        finally:
            model.close()
        print("restart test", session, "events", events, "peak", round(peak, 6))
        if events != (1 if session == 0 else 0):
            raise RuntimeError("unexpected repeated activation")


def dryrun_live(frontend, model, seconds):
    # Explicit, bounded test only. Audio stays in RAM; no request is created.
    # Fail closed if the assistant is not in its idle state.
    import json
    from micro_hal import hal_common, hal_mic, hal_pulse, lib_mic
    status = "/tmp/capsula-voice-status.json"
    request = "/tmp/capsula-voice-request"

    def idle():
        try:
            os.stat(request)
            return False
        except OSError:
            pass
        try:
            with open(status, "r") as f:
                return json.loads(f.read()).get("state") == "idle"
        except Exception:
            return False

    if seconds <= 0 or seconds > 120 or not idle():
        raise RuntimeError("invalid duration or assistant is not idle")
    hal_common.require_va_stopped("микрофоном")
    server = hal_pulse.server()
    if server:
        os.putenv("PULSE_SERVER", server)
    helper = hal_mic.library("/data/capsula-control/micro_hal/bins/libc_mic.so")
    stream = hal_mic.Stream(source="mics", rate=16000, channels=4, lib=helper)
    mic = lib_mic.MicStream(stream=stream, ring_seconds=0)
    detector = Detector(frontend, model)
    best = (-1.0, 0.0)
    above = 0
    count_998 = 0
    count_999 = 0
    count_9995 = 0
    gate = TriggerGate()
    events = 0
    worst_ms = 0
    started = time.ticks_ms()
    prev_report = started
    interval_best = (-1.0, 0.0)
    mic.open()
    try:
        print("dry-run listening", seconds, "seconds; no requests or recording")
        while time.ticks_diff(time.ticks_ms(), started) < seconds * 1000:
            if not idle():
                print("dry-run stopped: assistant no longer idle")
                break
            data = mic.read()
            before = time.ticks_ms()
            for score in detector.feed(data):
                if score[0] > best[0]:
                    best = score
                if score[0] > interval_best[0]:
                    interval_best = score
                if score[0] >= 0.994 and score[1] >= 0.2:
                    above += 1
                if score[1] >= 0.2:
                    count_998 += score[0] >= 0.998
                    count_999 += score[0] >= 0.999
                    count_9995 += score[0] >= 0.9995
                if gate.feed(score[0], score[1]):
                    events += 1
                    print("dry-run event", events, round(score[0], 6), round(score[1], 6))
            now = time.ticks_ms()
            if time.ticks_diff(now, prev_report) >= 5000:
                print("dry-run", time.ticks_diff(now, started) // 1000, "s max", round(interval_best[0], 6),
                      "related", round(interval_best[1], 6))
                interval_best = (-1.0, 0.0)
                prev_report = now
            elapsed = time.ticks_diff(time.ticks_ms(), before)
            if elapsed > worst_ms:
                worst_ms = elapsed
    finally:
        mic.close()
    print("dry-run summary blocks", detector.blocks, "max_pos", round(best[0], 6),
          "related", round(best[1], 6), "candidate_blocks", above,
          "blocks_998", count_998, "blocks_999", count_999,
          "blocks_9995", count_9995, "events", events, "max_processing_ms", worst_ms)


def exists(path):
    try:
        os.stat(path)
        return True
    except OSError:
        return False


def assistant_idle():
    import json
    try:
        os.stat(MIC_MUTED)
        return False
    except OSError as exc:
        if getattr(exc, "errno", None) != 2:
            return False
    if not exists(ENABLE) or exists(REQUEST):
        return False
    try:
        with open(VOICE_PID, "r") as f:
            pid = int(f.read().strip())
        if pid <= 1:
            return False
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            if b"voice_service.py" not in f.read():
                return False
        with open(VOICE_STATUS, "r") as f:
            return json.loads(f.read()).get("state") == "idle"
    except Exception:
        return False


def request_assistant():
    # O_EXCL makes the request atomic: never overwrite a button request.
    # Use libc because MicroPython's os.open/link are not necessarily present.
    if not assistant_idle():
        return False
    return create_request_exclusive(REQUEST)


def create_request_exclusive(path):
    libc = ffi.open("libc.so.6")
    open_fn = libc.func("i", "open", "sii")
    close_fn = libc.func("i", "close", "i")
    # Linux O_WRONLY | O_CREAT | O_EXCL, mode 0644. The reader only needs
    # existence of the file, so an empty atomically created file is enough.
    fd = open_fn(path, 1 | 64 | 128, 0o644)
    if fd < 0:
        return False
    close_fn(fd)
    return True


def read_block(source, size):
    # FIFO reads may return fewer bytes than requested; preserve framing.
    data = bytearray()
    while len(data) < size:
        part = source.read(size - len(data))
        if not part:
            if data:
                raise RuntimeError("truncated microphone block")
            return b""
        data.extend(part)
    return data


def note_trigger(path, now_ms):
    # Bounded diagnostic state in RAM-backed /tmp; no audio or transcripts.
    try:
        with open(path, "r") as f:
            previous = f.read().splitlines()[-31:]
    except OSError:
        previous = []
    with open(path + ".new", "w") as f:
        f.write("\n".join(previous + [str(now_ms)]) + "\n")
    os.rename(path + ".new", path)


def run_worker(frontend, library, fifo):
    """Consume local PCM FIFO; never opens mic/network or saves audio."""
    print("factory KWS worker starting")
    gate = TriggerGate(initially_armed=False, warmup_blocks=25)
    while exists(ENABLE):
        model = None
        try:
            # Reset state on each producer connection. Fresh state is also
            # mandatory after microphone pauses indicated by RESUME_MARKER.
            model = Model(library, MODEL_PATH)
            detector = Detector(frontend, model)
            ready = False
            saw_marker = False
            with open(fifo, "rb") as source:
                print("factory KWS waiting for microphone")
                while exists(ENABLE):
                    chunk = read_block(source, 640)
                    if not chunk:
                        break
                    if chunk == RESUME_MARKER:
                        if saw_marker:
                            model.close()
                            model = Model(library, MODEL_PATH)
                        detector = Detector(frontend, model)
                        gate.suspend(warmup_blocks=25, cooldown_blocks=gate.cooldown_blocks)
                        saw_marker = True
                        ready = True
                        print("factory KWS listening")
                        continue
                    if not ready:
                        continue
                    if not assistant_idle():
                        # A physical button request also interrupts the mic;
                        # any queued PCM must not arm a future wake event.
                        ready = False
                        gate.suspend(warmup_blocks=25, cooldown_blocks=gate.cooldown_blocks)
                        continue
                    for score, intent in detector.feed(chunk):
                        if gate.feed(score, intent) and assistant_idle():
                            if request_assistant():
                                # Stop consuming buffered mic audio until the
                                # producer sends a resume marker, which also
                                # resets model and frontend stream state.
                                ready = False
                                try:
                                    note_trigger("/tmp/capsula-kws-triggers.log", time.ticks_ms())
                                except OSError:
                                    pass
                                gate.suspend(warmup_blocks=25, cooldown_blocks=38)
                                print("factory KWS triggered", round(score, 6), round(intent, 6))
        except Exception as exc:
            print("factory KWS error", type(exc).__name__, str(exc))
            time.sleep(1)
        finally:
            if model:
                model.close()
            gate.suspend(warmup_blocks=25, cooldown_blocks=gate.cooldown_blocks)
        if exists(ENABLE):
            time.sleep(0.2)


def main():
    import sys
    if len(sys.argv) != 6 or sys.argv[1] not in ("dryrun-pcm", "dryrun-live", "dryrun-restart", "worker"):
        raise SystemExit("usage: factory_kws.py dryrun-pcm|dryrun-live|dryrun-restart|worker FRONTEND TABLES TFLITE PCM|SECONDS|FIFO")
    frontend = Frontend(sys.argv[2], sys.argv[3])
    try:
        if sys.argv[1] == "worker":
            run_worker(frontend, sys.argv[4], sys.argv[5])
            return
        if sys.argv[1] == "dryrun-restart":
            dryrun_restart(frontend, sys.argv[4], sys.argv[5])
            return
        model = Model(sys.argv[4], MODEL_PATH)
        try:
            if sys.argv[1] == "dryrun-pcm":
                with open(sys.argv[5], "rb") as source:
                    dryrun_pcm(frontend, model, source)
            else:
                dryrun_live(frontend, model, int(sys.argv[5]))
        finally:
            model.close()
    finally:
        frontend.close()


if __name__ == "__main__":
    main()
