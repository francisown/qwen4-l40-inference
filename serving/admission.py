"""A bounded short-burst guard for a synchronous inference client."""

from collections import deque
from dataclasses import dataclass
from threading import Condition
from time import monotonic, time


@dataclass(frozen=True)
class Settings:
    threshold: int = 32768
    lookahead_s: float = 0.35
    quiet_s: float = 0.40
    defer_s: float = 4.0
    max_pending: int = 32
    drain_to: int = 64


class BurstGate:
    """Short requests pass through. Defer the head long job until a quiet interval or age limit.

    No knowledge of the future schedule. There is a small collection delay when a long
    job arrives first. No wait for an earlier long job to finish after release.
    """

    def __init__(self, backend, settings=None):
        self.backend = backend
        self.settings = settings or Settings()
        self.cv = Condition()
        self.pending = deque()
        self.last_short = float("-inf")
        self.short_active = 0
        self.long_active = 0

    def _acquire(self, long, now, deadline):
        with self.cv:
            if not long:
                self.short_active += 1
                self.last_short = now
                self.cv.notify_all()
                return "short"
            cfg = self.settings
            if len(self.pending) >= cfg.max_pending:
                raise OverflowError("long admission queue full")
            ticket = object()
            self.pending.append(ticket)
            # Collect new arrivals only at the start of an idle period.
            collect = now if self.long_active or self.short_active else now + cfg.lookahead_s
            force = now + cfg.defer_s
            try:
                while True:
                    t = monotonic()
                    if t >= deadline:
                        raise TimeoutError("deadline expired in admission")
                    wake = deadline
                    if self.pending[0] is ticket:
                        quiet = max(collect, self.last_short + cfg.quiet_s)
                        if t >= force:
                            reason = "age_limit"
                            break
                        if t >= quiet and self.short_active <= cfg.drain_to:
                            reason = "quiet"
                            break
                        wake = min(deadline, force, quiet if quiet > t else force)
                    self.cv.wait(timeout=max(0.0, wake - t))
                self.long_active += 1
                return reason
            finally:
                self.pending.remove(ticket)
                self.cv.notify_all()

    def __call__(self, url, model, ids, output_length, request_id, timeout=900):
        start, wall = monotonic(), time()
        is_long = len(ids) >= self.settings.threshold
        reason = self._acquire(is_long, start, start + timeout)
        try:
            waited = monotonic() - start
            if waited >= timeout:
                raise TimeoutError("deadline expired before dispatch")
            # Keep the complete adapter wait in all user-facing latency fields.
            row = self.backend(url, model, ids, output_length, request_id, timeout - waited)
            shift = max(waited, row["started_unix"] - wall)
            row["backend_timing"] = {
                k: row[k] for k in ("started_unix", "ttft_s", "e2e_s", "tpot_s") if k in row
            }
            row.update(
                started_unix=wall,
                admission_wait_s=waited,
                backend_start_offset_s=shift,
                admission_policy="burst_guard",
                release_reason=reason,
            )
            row["e2e_s"] += shift
            if row.get("ok"):
                row["ttft_s"] += shift
                row["stream_events"] = [dict(e, t_s=e["t_s"] + shift) for e in row["stream_events"]]
            return row
        finally:
            with self.cv:
                if is_long:
                    self.long_active -= 1
                else:
                    self.short_active -= 1
                self.cv.notify_all()
