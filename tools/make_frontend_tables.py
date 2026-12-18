"""Generate immutable tables for the experimental local mel frontend."""
import argparse
from pathlib import Path
import numpy as np
import eval_frontend as f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit("refusing to overwrite: %s" % args.output)
    bank = f.mel_bank(40, 2048, 0, 8000).astype("<f4")
    window = np.hanning(640).astype("<f4")
    args.output.write_bytes(window.tobytes() + bank.tobytes())
    print("wrote", args.output.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
