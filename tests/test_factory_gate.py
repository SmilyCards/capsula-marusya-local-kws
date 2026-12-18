"""Exercise the local detector's event latch without loading device FFI."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path

sys.modules.setdefault("ffi", types.ModuleType("ffi"))
sys.modules.setdefault("uctypes", types.ModuleType("uctypes"))
spec = importlib.util.spec_from_file_location("factory_kws", Path(__file__).parent.parent / "src" / "factory_kws.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class GateTest(unittest.TestCase):
    def test_one_event_for_a_sustained_peak(self):
        gate = module.TriggerGate()
        self.assertEqual(sum(gate.feed(.999, .9) for _ in range(100)), 1)

    def test_rearm_requires_ten_consecutive_quiet_blocks(self):
        gate = module.TriggerGate()
        self.assertTrue(gate.feed(.999, .9))
        for _ in range(9):
            self.assertFalse(gate.feed(.01, .9))
        self.assertFalse(gate.feed(.999, .9))
        for _ in range(10):
            self.assertFalse(gate.feed(.01, .9))
        self.assertTrue(gate.feed(.999, .9))

    def test_both_thresholds_required(self):
        gate = module.TriggerGate()
        self.assertFalse(gate.feed(.999, .1))
        self.assertFalse(gate.feed(.9, .9))
        self.assertTrue(gate.feed(.999, .9))

    def test_suspend_blocks_startup_peaks_until_warm_and_quiet(self):
        gate = module.TriggerGate()
        self.assertTrue(gate.feed(.999, .9))
        gate.suspend(warmup_blocks=3, cooldown_blocks=2)
        for _ in range(5):
            self.assertFalse(gate.feed(.9999, .9))
        for _ in range(9):
            self.assertFalse(gate.feed(.01, .9))
        self.assertFalse(gate.feed(.9999, .9))
        for _ in range(10):
            self.assertFalse(gate.feed(.01, .9))
        self.assertTrue(gate.feed(.9999, .9))

    def test_multiple_suspensions_keep_gate_disarmed(self):
        gate = module.TriggerGate(initially_armed=False, warmup_blocks=2)
        gate.suspend(warmup_blocks=2, cooldown_blocks=3)
        gate.suspend(warmup_blocks=2, cooldown_blocks=gate.cooldown_blocks)
        for _ in range(30):
            self.assertFalse(gate.feed(.9999, .9))

    def test_fifo_short_reads_are_reassembled(self):
        class ShortReader:
            def __init__(self):
                self.chunks = [b"ab", b"c", b"de", b""]

            def read(self, size):
                return self.chunks.pop(0)

        source = ShortReader()
        self.assertEqual(module.read_block(source, 5), b"abcde")
        self.assertEqual(module.read_block(source, 5), b"")

    def test_fifo_truncated_block_fails_closed(self):
        class Truncated:
            def __init__(self):
                self.chunks = [b"ab", b""]

            def read(self, size):
                return self.chunks.pop(0)

        with self.assertRaises(RuntimeError):
            module.read_block(Truncated(), 5)


if __name__ == "__main__":
    unittest.main()
