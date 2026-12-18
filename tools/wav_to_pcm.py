"""Convert a 16 kHz, mono, signed-16 WAV to raw PCM without overwriting."""
import argparse
import wave
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("wav", type=Path)
parser.add_argument("pcm", type=Path)
args = parser.parse_args()
with wave.open(str(args.wav), "rb") as wav:
    if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, 16000, "NONE"):
        raise SystemExit("expected 16 kHz mono uncompressed signed-16 WAV")
    data = wav.readframes(wav.getnframes())
with args.pcm.open("xb") as output:
    output.write(data)
print("wrote", len(data), "bytes")
