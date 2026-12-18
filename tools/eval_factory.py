"""Evaluate the factory VK keyword-spotting TFLite model.

The model is a streaming KWS net: input [1, 8, 40] mel frames, outputs
kw_loc (keyword position), pos_neg_probs and int_unint_probs. State variables
live inside the interpreter; create a new interpreter for each file.

Run with a litert/tflite interpreter installed:
    python eval_factory.py --model model.bin --recordings <dir> \
        --negatives <dir> [--config LABEL]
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


def logmel(x, fb, win, hop, nfft, mode):
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    frames = frames * np.hanning(win).astype(np.float32)
    power = np.abs(np.fft.rfft(frames, nfft, axis=1)) ** 2
    mel = power @ fb.T
    if mode == "log":
        return np.log(mel + 1e-9).astype(np.float32)
    if mode == "log10":
        return np.log10(mel + 1e-9).astype(np.float32)
    if mode == "db":
        return (10.0 * np.log10(mel + 1e-9)).astype(np.float32)
    return mel.astype(np.float32)


def keyword_score(model_path, feats, normalise):
    """Highest positive-class probability, using a fresh streaming state."""
    from ai_edge_litert import interpreter
    model = interpreter.Interpreter(
        str(model_path), num_threads=1,
        experimental_op_resolver_type=interpreter.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    model.allocate_tensors()
    input_index = model.get_input_details()[0]["index"]
    outputs = model.get_output_details()
    if [tuple(x["shape"]) for x in outputs] != [(1, 8, 1, 1), (1, 8, 1, 2), (1, 8, 1, 2)]:
        raise ValueError("unexpected model output shapes")
    score_index = model._get_full_signature_list()["serving_default"]["outputs"]["pos_neg_probs"]
    top = 0.0
    for start in range(0, max(1, len(feats) - CHUNK + 1), CHUNK):
        block = feats[start:start + CHUNK]
        if len(block) < CHUNK:
            block = np.pad(block, ((0, CHUNK - len(block)), (0, 0)), mode="edge")
        block = block[None, :, :].astype(np.float32)
        if normalise:
            block = (block - block.mean()) / (block.std() + 1e-6)
        model.set_tensor(input_index, block)
        model.invoke()
        top = max(top, float(model.get_tensor(score_index)[..., 1].max()))
    return top


CONFIGS = {
    "a: 125-7500 nfft512 win400": dict(fmin=125.0, fmax=7500.0, nfft=512, win=400, hop=160, mode="log"),
    "b: 70-6500 nfft512 win400": dict(fmin=70.0, fmax=6500.0, nfft=512, win=400, hop=160, mode="log"),
    "c: 20-8000 nfft512 win400": dict(fmin=20.0, fmax=8000.0, nfft=512, win=400, hop=160, mode="log"),
    "d: 125-7500 nfft512 win512": dict(fmin=125.0, fmax=7500.0, nfft=512, win=512, hop=160, mode="log"),
    "e: 125-7500 nfft512 win400 hop320": dict(fmin=125.0, fmax=7500.0, nfft=512, win=400, hop=320, mode="log"),
    "f: 0-8000 nfft256 win400": dict(fmin=0.0, fmax=8000.0, nfft=256, win=400, hop=160, mode="log"),
    "g: 125-7500 linear": dict(fmin=125.0, fmax=7500.0, nfft=512, win=400, hop=160, mode="linear"),
    "h: factory 0-8000 nfft2048 win640": dict(fmin=0.0, fmax=8000.0, nfft=2048, win=640, hop=160, mode="log"),
    "i: factory 60-7600 nfft2048 win640": dict(fmin=60.0, fmax=7600.0, nfft=2048, win=640, hop=160, mode="log"),
    "j: factory 125-7500 nfft2048 win640": dict(fmin=125.0, fmax=7500.0, nfft=2048, win=640, hop=160, mode="log"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--recordings", type=Path, required=True)
    p.add_argument("--negatives", type=Path, required=True)
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--config", default="")
    args = p.parse_args()

    positives = []
    for name in ("pos1", "pos2", "pos3", "pos4"):
        folder = args.recordings / name
        if folder.is_dir():
            positives.extend(sorted(folder.glob("*.wav"))[:args.limit])
    negatives = sorted(args.negatives.glob("*.wav"))[:args.limit * 2]
    if not positives or not negatives:
        raise SystemExit("no WAV files found")
    print("positives %d  negatives %d" % (len(positives), len(negatives)))

    selected = ([args.config] if args.config else list(CONFIGS))
    for label in selected:
        cfg = CONFIGS[label]
        fb = mel_bank(40, cfg["nfft"], cfg["fmin"], cfg["fmax"])
        cache = {}

        def score(path):
            if path not in cache:
                feats = logmel(read_wav(path), fb, cfg["win"], cfg["hop"], cfg["nfft"], cfg["mode"])
                cache[path] = feats
            return keyword_score(args.model, cache[path], normalise=False)

        pos = [score(f) for f in positives]
        neg = [score(f) for f in negatives]
        print("\n%s" % label)
        print("  pos: median %.4f  min %.4f  max %.4f" % (np.median(pos), min(pos), max(pos)))
        print("  neg: median %.4f  min %.4f  max %.4f" % (np.median(neg), min(neg), max(neg)))
        for thr in (0.990, 0.993, 0.994, 0.995, 0.997, 0.999):
            print("    thr %.3f -> pos %d/%d  false %d/%d" % (
                thr, sum(v >= thr for v in pos), len(pos),
                sum(v >= thr for v in neg), len(neg)))


if __name__ == "__main__":
    main()
