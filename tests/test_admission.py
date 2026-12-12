"""No model or GPU required. Exercise backpressure, deadline, release and timing."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep, time

from serving.admission import BurstGate, Settings
from serving.switching import SwitchingGate


def result():
    return {
        "ok": True,
        "started_unix": time(),
        "ttft_s": 0.01,
        "e2e_s": 0.02,
        "tpot_s": 0.01,
        "stream_events": [{"t_s": 0.01}, {"t_s": 0.02}],
    }


def send(gate, long=True, timeout=2):
    return gate("url", "model", [1, 2] if long else [1], 2, 1, timeout)


class TestAdmission(unittest.TestCase):
    def test_switching_uses_history_and_restores_counts(self):
        cfg = Settings(threshold=2, lookahead_s=0, quiet_s=0.04, defer_s=0.4, drain_to=0)
        g = SwitchingGate(lambda *x: result(), cfg)
        self.assertEqual(send(g)["release_reason"], "uncontended")
        send(g, False)
        self.assertEqual(send(g)["release_reason"], "sparse_fifo")
        send(g, False)
        send(g, False)
        self.assertEqual(send(g)["release_reason"], "burst_drained")
        self.assertEqual((g.long_active, g.short_active, len(g.pending)), (0, 0, 0))

    def test_short_bypass_and_timing(self):
        sent = Event()
        complete = Event()

        def backend(*args):
            if len(args[2]) == 1:
                sent.set()
                complete.wait(1)
            return result()

        gate = BurstGate(backend, Settings(threshold=2, lookahead_s=0, quiet_s=0.01, drain_to=0))
        with ThreadPoolExecutor(max_workers=2) as pool:
            short = pool.submit(send, gate, False)
            self.assertTrue(sent.wait(1))
            long = pool.submit(send, gate)
            sleep(0.04)
            self.assertFalse(long.done())
            complete.set()
            self.assertEqual(short.result()["release_reason"], "short")
            row = long.result()
        self.assertEqual(row["release_reason"], "quiet")
        self.assertGreater(row["admission_wait_s"], 0.02)
        self.assertAlmostEqual(row["ttft_s"] - row["backend_start_offset_s"], 0.01)
        self.assertAlmostEqual(row["stream_events"][-1]["t_s"] - row["ttft_s"], 0.01)
        self.assertEqual((gate.long_active, gate.short_active, len(gate.pending)), (0, 0, 0))

    def test_expiry_then_next_request(self):
        gate = BurstGate(lambda *x: result(), Settings(threshold=2, lookahead_s=1, defer_s=0.05))
        with self.assertRaises(TimeoutError):
            send(gate, timeout=0.01)
        self.assertEqual(len(gate.pending), 0)
        self.assertEqual(send(gate)["release_reason"], "age_limit")

    def test_backend_failure(self):
        def fail(*args):
            raise OSError("failed backend")

        gate = BurstGate(fail, Settings(threshold=2, lookahead_s=0, quiet_s=0))
        for long in (False, True):
            with self.assertRaises(OSError):
                send(gate, long)
        self.assertEqual((gate.long_active, gate.short_active, len(gate.pending)), (0, 0, 0))

    def test_queued_limit(self):
        gate = BurstGate(
            lambda *x: result(), Settings(threshold=2, lookahead_s=1, defer_s=0.2, max_pending=1)
        )
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(send, gate)
            end = monotonic() + 1
            while not gate.pending and monotonic() < end:
                sleep(0.001)
            with self.assertRaises(OverflowError):
                send(gate)
            self.assertEqual(send(gate, False)["release_reason"], "short")
            self.assertEqual(first.result()["release_reason"], "age_limit")


if __name__ == "__main__":
    unittest.main()
