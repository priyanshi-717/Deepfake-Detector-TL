import time
from collections import defaultdict
from contextlib import contextmanager


class StageTimer:
    """Accumulates wall-clock ms per named stage."""
    def __init__(self):
        self.samples = defaultdict(list)

    @contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.samples[name].append((time.perf_counter() - t0) * 1e3)

    def add(self, name: str, ms: float):
        self.samples[name].append(ms)

    def total(self, name: str) -> float:
        return float(sum(self.samples.get(name, ())))


def peak_memory_mb() -> float:
    import psutil
    mi = psutil.Process().memory_info()
    peak = getattr(mi, "peak_wset", None)          # Windows: true peak working set
    if peak is None:
        try:
            import resource                        # Linux (Colab/Kaggle), KB units
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        except ImportError:
            peak = mi.rss
    return peak / 2**20