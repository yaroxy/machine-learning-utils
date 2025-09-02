"""

"""

import time
import functools


class Timer:
    """
    Simple context manager for measuring execution time.

    Example:
        >>> with Timer() as t:
        ...     sum(range(10**6))
        >>> print(t.interval)
        0.0325
    """

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.end = time.perf_counter()
        self.interval = self.end - self.start

    def elapsed(self) -> float:
        """Return elapsed time in seconds (if still running)."""
        return time.perf_counter() - self.start


def timeit(func):
    """
    Decorator to measure execution time of a function.

    Example:
        >>> @timeit
        ... def slow_function():
        ...     sum(range(10**6))
        ...
        >>> slow_function()
        [TIMEIT] slow_function executed in 0.0312s
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        interval = end - start
        print(f"[TIMEIT] {func.__name__} executed in {interval:.4f}s")
        return result

    return wrapper