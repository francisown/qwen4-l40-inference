"""Use the observed inter-arrival gap to avoid draining the short queue on sparse traffic."""

from time import monotonic

from serving.admission import BurstGate, Settings


class SwitchingGate(BurstGate):
    def __init__(self, backend, settings=None):
        super().__init__(
            backend, settings or Settings(lookahead_s=0.38, quiet_s=0.5, defer_s=7, drain_to=0)
        )
        self.dense = False
        self.previous_short = float("-inf")

    def _acquire(self, long, now, deadline):
        cfg = self.settings
        with self.cv:
            if not long:
                self.previous_short = self.last_short
                gap = now - self.last_short
                self.dense = gap <= cfg.quiet_s or (
                    self.dense and self.short_active > 0 and gap <= 1
                )
                return super()._acquire(False, now, deadline)
            if len(self.pending) >= cfg.max_pending:
                raise OverflowError("long admission queue full")
            ticket = object()
            self.pending.append(ticket)
            collect = (
                now + cfg.lookahead_s if not self.short_active and not self.long_active else now
            )
            force = now + cfg.defer_s
            try:
                while True:
                    t = monotonic()
                    if t >= deadline:
                        raise TimeoutError("deadline expired in admission")
                    wake = deadline
                    if self.pending[0] is ticket:
                        if t >= force:
                            decision = "age_limit"
                            break
                        idle = t - self.last_short
                        if self.dense:
                            ready = self.last_short + cfg.quiet_s
                            if idle >= cfg.quiet_s and self.short_active == 0:
                                decision = "burst_drained"
                                break
                        else:
                            # Observe the second short arrival before selecting a mode.
                            # Once two widely spaced shorts are observed, use single-long FIFO.
                            if self.previous_short == float("-inf"):
                                ready = max(collect, self.last_short + cfg.quiet_s)
                            else:
                                ready = now
                            if t >= ready and (
                                not self.long_active or (idle >= 2 and self.short_active == 0)
                            ):
                                decision = "sparse_fifo" if idle < 2 else "uncontended"
                                break
                            if t >= ready and not self.short_active:
                                ready = self.last_short + 2
                        wake = min(deadline, force, ready if ready > t else force)
                    self.cv.wait(timeout=max(0, wake - t))
                self.long_active += 1
                return decision
            finally:
                self.pending.remove(ticket)
                self.cv.notify_all()

    def __call__(self, *args, **kwargs):
        row = super().__call__(*args, **kwargs)
        row["admission_policy"] = "switching"
        return row
