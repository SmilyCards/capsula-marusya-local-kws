"""Grid-search the factory VK KWS frontend on real recordings.

The factory model (model.bin) is a streaming TFLite net: input [1, 8, 40],
outputs kw_loc / pos_neg_probs / int_unint_probs. Device telemetry gave the
frontend skeleton: sampleRate 16000, nFft 2048, frameSize 640, frameStep 160,
nMels 40, fragSize 1280 (80 ms = 8 frames).

Still unknown: mel range, window shape, log scaling and feature
normalisation. This script tries combinations and reports how well real
"Маруся" recordings separate from negatives.
"""
import argparse
import math
import wave
from pathlib import Path

import numpy as np

RATE = 16000
CHUNK = 8


def read_wav(path):
    with wave.open(str(path), "rb") as f:
        channels, width, rate, count = (
            f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes())
        if width != 2 or not channels or not rate:
            raise ValueError("unsupported WAV: " + str(path))
        x = np.frombuffer(f.readframes(count), dtype="<i2").astype(np.float32)
    x = x[:len(x) - len(x) % channels].reshape(-1, channels).mean(axis=1) / 32768.0
    if rate != RATE:
        n = max(1, int(len(x) * RATE / rate))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


def mel_bank(nmel, nfft, fmin, fmax):
    hz2mel = lambda hz: 2595.0 * math.log10(1.0 + hz / 700.0)
    mel2hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), nmel + 2)
    freqs = np.fft.rfftfreq(nfft, 1.0 / RATE)
    fb = np.zeros((nmel, len(freqs)), np.float32)
    for i in range(nmel):
        lo, centre, hi = mel2hz(mels[i:i + 3])
        fb[i] = np.maximum(0, np.minimum((freqs - lo) / (centre - lo),
                                        (hi - freqs) / (hi - centre)))
    return fb


def features(x, fb, nfft, win, hop, window, preemph, logmode):
    if preemph:
        y = np.empty_like(x)
        y[0] = x[0]
        y[1:] = x[1:] - preemph * x[:-1]
        x = y
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    if window == "sym":
        w = np.hanning(win).astype(np.float32)
    else:
        w = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)).astype(np.float32)
    power = np.abs(np.fft.rfft(frames * w, nfft, axis=1)) ** 2
    mel = power @ fb.T
    if logmode == "ln":
        return np.log(mel + 1e-9).astype(np.float32)
    if logmode == "log10":
        return np.log10(mel + 1e-9).astype(np.float32)
    if logmode == "db":
        return (10.0 * np.log10(np.maximum(mel, 1e-10))).astype(np.float32)
    return mel.astype(np.float32)


def normalise(f, mode):
    if mode == "none":
        return f
    if mode == "file":
        return ((f - f.mean(axis=0)) / (f.std(axis=0) + 1e-6)).astype(np.float32)
    if mode == "file_clip":
        z = (f - f.mean(axis=0)) / (f.std(axis=0) + 1e-6)
        return np.clip(z, -3.0, 3.0).astype(np.float32)
    if mode == "block":
        out = f.copy()
        for s in range(0, len(out) - CHUNK + 1, CHUNK):
            b = out[s:s + CHUNK]
            out[s:s + CHUNK] = (b - b.mean()) / (b.std() + 1e-6)
        return out.astype(np.float32)
    return f


def stream_score(model_path, feats):
    # A fresh interpreter isolates recordings. Resolve outputs from signature
    # metadata, not position or the misleading StatefulPartitionedCall suffix.
    from ai_edge_litert import interpreter
    interp = interpreter.Interpreter(
        str(model_path), num_threads=1,
        experimental_op_resolver_type=interpreter.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interp.allocate_tensors()
    input_index = interp.get_input_details()[0]["index"]
    outputs = interp.get_output_details()
    if [tuple(x["shape"]) for x in outputs] != [(1, 8, 1, 1), (1, 8, 1, 2), (1, 8, 1, 2)]:
        raise ValueError("unexpected model output shapes")
    signature_outputs = interp._get_full_signature_list()["serving_default"]["outputs"]
    score_index = signature_outputs["pos_neg_probs"]
    top = 0.0
    for s in range(0, len(feats) - CHUNK + 1, CHUNK):
        block = feats[s:s + CHUNK][None, :, :].astype(np.float32)
        interp.set_tensor(input_index, block)
        interp.invoke()
        # The factory Spotter compares class 1 of pos_neg_probs to its
        # threshold; kw_loc is used to calculate the keyword offset.
        value = float(interp.get_tensor(score_index)[..., 1].max())
        if value > top:
            top = value
    return top


RANGES = ((0.0, 8000.0), (60.0, 7600.0), (125.0, 7500.0))
WINDOWS = ("sym", "per")
PREEMPH = (0.0, 0.97)
LOGS = ("db",)
NORMS = ("none",)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--positives", type=Path, required=True)
    p.add_argument("--negatives", type=Path, required=True)
    p.add_argument("--limit", type=int, default=6)
    args = p.parse_args()

    pos_files = []
    for name in ("pos1", "pos2", "pos3", "pos4"):
        folder = args.positives / name
        if folder.is_dir():
            pos_files.extend(sorted(folder.glob("*.wav"))[:args.limit])
    neg_files = []
    for folder in sorted(args.negatives.glob("*/negative_held")) + sorted(args.negatives.glob("negative_held")):
        if folder.is_dir():
            neg_files.extend(sorted(folder.glob("*.wav"))[:args.limit])
    neg_files = neg_files[:args.limit * 2]
    if not pos_files or not neg_files:
        raise SystemExit("no WAV files found")
    print("positives %d  negatives %d" % (len(pos_files), len(neg_files)), flush=True)

    pos_audio = [read_wav(f) for f in pos_files]
    neg_audio = [read_wav(f) for f in neg_files]

    results = []
    for fmin, fmax in RANGES:
        fb = mel_bank(40, 2048, fmin, fmax)
        for window in WINDOWS:
            for preemph in PREEMPH:
                for logmode in LOGS:
                    pos_feats = [features(x, fb, 2048, 640, 160, window, preemph, logmode) for x in pos_audio]
                    neg_feats = [features(x, fb, 2048, 640, 160, window, preemph, logmode) for x in neg_audio]
                    for norm in NORMS:
                        pos = [stream_score(args.model, normalise(f, norm)) for f in pos_feats]
                        neg = [stream_score(args.model, normalise(f, norm)) for f in neg_feats]
                        label = "%s-%s pe%.2f %s %s %s" % (int(fmin), int(fmax), preemph, window, logmode, norm)
                        results.append((min(pos) - max(neg), label, min(pos), float(np.median(pos)), max(neg), float(np.median(neg))))
                        print("%7.4f  %-42s pos min %.4f med %.4f | neg max %.4f med %.4f" % results[-1], flush=True)

    print("\nBEST BY SEPARATION")
    for sep, label, pmin, pmed, nmax, nmed in sorted(results, reverse=True):
        print("  %7.4f  %-42s pos min %.4f | neg max %.4f" % (sep, label, pmin, nmax))


if __name__ == "__main__":
    main()
