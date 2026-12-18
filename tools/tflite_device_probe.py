"""One-shot, offline TFLite smoke test for the Capsula's Unix MicroPython.

Usage: micropython tflite_device_probe.py LIBRARY MODEL [FEATURES]
Loads a local library and model. Without FEATURES, infers one all-zero block;
otherwise reads little-endian float32 [1,8,40] blocks and reports aggregate
scores and elapsed time. No microphone, network or voice-agent is used.
"""
import array
import ffi
import sys
import time
import uctypes

if len(sys.argv) not in (3, 4):
    raise SystemExit("usage: micropython tflite_device_probe.py LIBRARY MODEL [FEATURES]")
lib = ffi.open(sys.argv[1])


def fn(name, result, args):
    return lib.func(result, name, args)


version = fn("TfLiteVersion", "s", "")
model_create = fn("TfLiteModelCreateFromFile", "p", "s")
model_delete = fn("TfLiteModelDelete", "v", "p")
opts_create = fn("TfLiteInterpreterOptionsCreate", "p", "")
opts_delete = fn("TfLiteInterpreterOptionsDelete", "v", "p")
opts_threads = fn("TfLiteInterpreterOptionsSetNumThreads", "v", "pi")
interp_create = fn("TfLiteInterpreterCreate", "p", "pp")
interp_delete = fn("TfLiteInterpreterDelete", "v", "p")
allocate = fn("TfLiteInterpreterAllocateTensors", "i", "p")
input_tensor = fn("TfLiteInterpreterGetInputTensor", "p", "pi")
output_count = fn("TfLiteInterpreterGetOutputTensorCount", "i", "p")
output_tensor = fn("TfLiteInterpreterGetOutputTensor", "p", "pi")
tensor_size = fn("TfLiteTensorByteSize", "L", "p")
tensor_name = fn("TfLiteTensorName", "s", "p")
copy_in = fn("TfLiteTensorCopyFromBuffer", "i", "ppL")
copy_out = fn("TfLiteTensorCopyToBuffer", "i", "ppL")
invoke = fn("TfLiteInterpreterInvoke", "i", "p")

model = model_create(sys.argv[2])
if not model:
    raise RuntimeError("could not load model")
options = opts_create()
opts_threads(options, 1)
interp = interp_create(model, options)
if not interp:
    raise RuntimeError("could not create interpreter")
try:
    if allocate(interp) != 0:
        raise RuntimeError("allocation failed")
    inp = input_tensor(interp, 0)
    size = tensor_size(inp)
    if size != 1 * 8 * 40 * 4:
        raise RuntimeError("unexpected input size: %d" % size)
    outputs = [output_tensor(interp, n) for n in range(output_count(interp))]
    names = [tensor_name(out) for out in outputs]
    lengths = [tensor_size(out) for out in outputs]
    # Verified against this model's TFLite signature metadata: kw_loc is
    # output 0, int_unint_probs output 1, pos_neg_probs output 2. Tensor names
    # alone are misleading because their numeric suffixes are not positions.
    if names != ["StatefulPartitionedCall:1", "StatefulPartitionedCall:0",
                 "StatefulPartitionedCall:2"] or lengths != [32, 64, 64]:
        raise RuntimeError("unexpected output shapes: %s" % lengths)
    print("TFLite", version(), "input bytes", size)
    if len(sys.argv) == 3:
        chunks = [bytes(size)]
        source = None
    else:
        source = open(sys.argv[3], "rb")
        chunks = None
    blocks = 0
    maximum = -1.0
    related = 0.0
    started = time.ticks_ms()
    while True:
        chunk = chunks.pop() if chunks else (source.read(size) if source else b"")
        if not chunk:
            break
        if len(chunk) != size:
            raise RuntimeError("truncated feature block")
        if copy_in(inp, uctypes.addressof(chunk), size) != 0 or invoke(interp) != 0:
            raise RuntimeError("inference failed")
        values = []
        for out, outsize in zip(outputs, lengths):
            result = array.array("f", [0.0] * (outsize // 4))
            if copy_out(out, uctypes.addressof(result), outsize) != 0:
                raise RuntimeError("output copy failed")
            values.append(result)
        for frame in range(8):
            score = values[2][2 * frame + 1]
            if score > maximum:
                maximum = score
                related = values[1][2 * frame + 1]
        blocks += 1
    elapsed = time.ticks_diff(time.ticks_ms(), started)
    if source:
        source.close()
    if not blocks:
        raise RuntimeError("empty feature file")
    print("outputs", names)
    print("blocks", blocks, "audio_ms", blocks * 80, "elapsed_ms", elapsed,
          "max_class1", round(maximum, 6), "related_class1", round(related, 6))
finally:
    interp_delete(interp)
    opts_delete(options)
    model_delete(model)
