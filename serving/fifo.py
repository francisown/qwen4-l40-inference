"""Application-layer FIFO long-request admission; queue time remains user-visible."""

import collections
import threading
import time


class LongAdmission:
    def __init__(self, backend, threshold=32768):
        self.backend = backend
        self.threshold = threshold
        self.condition = threading.Condition()
        self.waiting = collections.deque()
        self.active = False

    def __call__(self, url, model, ids, output_length, request_id, timeout=900):
        started = time.perf_counter()
        arrived = time.time()
        long = len(ids) >= self.threshold
        ticket = object()
        if long:
            with self.condition:
                self.waiting.append(ticket)
                ready = self.condition.wait_for(
                    lambda: not self.active and self.waiting[0] is ticket, timeout=timeout
                )
                if not ready:
                    self.waiting.remove(ticket)
                    self.condition.notify_all()
                    raise TimeoutError("FIFO admission timed out")
                self.waiting.popleft()
                self.active = True
        admitted = time.perf_counter()
        queued = admitted - started
        try:
            if queued >= timeout:
                raise TimeoutError("deadline expired before dispatch")
            row = self.backend(url, model, ids, output_length, request_id, timeout - queued)
            backend_start = row["started_unix"]
            shift = max(0, backend_start - arrived)
            row["backend_timing"] = {
                k: row[k] for k in ["started_unix", "ttft_s", "e2e_s", "tpot_s"] if k in row
            }
            row.update(
                started_unix=arrived,
                admission_wait_s=queued,
                backend_start_offset_s=shift,
                admission_policy="fifo-one-long" if long else "short-pass-through",
            )
            row["e2e_s"] += shift
            if row.get("ok"):
                row["ttft_s"] += shift
                row["stream_events"] = [
                    {**e, "t_s": e["t_s"] + shift} for e in row["stream_events"]
                ]
            return row
        finally:
            if long:
                with self.condition:
                    self.active = False
                    self.condition.notify_all()
