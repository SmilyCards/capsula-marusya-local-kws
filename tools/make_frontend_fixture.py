"""Produce an offline feature fixture for testing TFLite on the device.

This contains speech-derived features, so treat it like the source recording.
Only complete 8-frame blocks are written, in little-endian float32 order.
The preprocessing is experimental, not a reconstruction of the factory code.
"""
import argparse
from pathlib import Path

import numpy as np

import eval_frontend as frontend


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("refusing to overwrite: %s" % args.output)
    samples = frontend.read_wav(args.wav)
    bank = frontend.mel_bank(40, 2048, 0, 8000)
    features = frontend.features(samples, bank, 2048, 640, 160, "sym", 0, "db")
    blocks = len(features) // 8
    if not blocks:
        raise SystemExit("recording too short: requires at least eight frames")
    features[:blocks * 8].astype("<f4").tofile(args.output)
    print("wrote %d blocks (%d bytes)" % (blocks, blocks * 8 * 40 * 4))


if __name__ == "__main__":
    main()
