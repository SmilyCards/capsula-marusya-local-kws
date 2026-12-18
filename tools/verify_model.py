"""Verify the model image studied by this project, without executing it."""
import argparse
import hashlib
from pathlib import Path

EXPECTED = "8b33272b9fa8569f85630fd6208f475021ea806a7d79168e070a374569732f3b"
parser = argparse.ArgumentParser()
parser.add_argument("model", nargs="?", type=Path,
                    default=Path(__file__).resolve().parent.parent / "models" / "model.bin")
args = parser.parse_args()
data = args.model.read_bytes()
digest = hashlib.sha256(data).hexdigest()
print("bytes:", len(data))
print("SHA-256:", digest)
print("TFLite signature:", data[4:8].decode("ascii", errors="replace"))
if len(data) != 1224560 or digest != EXPECTED or data[4:8] != b"TFL3":
    raise SystemExit("model does not match the tested image")
print("verified")
