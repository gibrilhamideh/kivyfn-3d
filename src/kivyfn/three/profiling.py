"""Opt-in frame diagnostics. No clock reads on uninstrumented objects."""

from __future__ import annotations

import time
from collections import deque
from contextlib import contextmanager
from functools import wraps
from statistics import fmean, median, quantiles


def _summary(samples):
    if not samples:
        return None
    p95 = samples[0]
    if len(samples) > 1:
        p95 = quantiles(samples, n=20, method="inclusive")[-1]
    return dict(
        mean_ms=fmean(samples),
        median_ms=median(samples),
        p95_ms=p95,
        max_ms=max(samples),
    )


class FrameProfiler:
    """Collect inclusive, per-frame CPU time over a bounded sample window."""

    def __init__(self, capacity=300, *, clock=None):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Expected a positive integer capacity.")
        self._clock = clock or getattr(time, "thread_time_ns", None)
        if self._clock is None:
            self._clock = time.process_time_ns
        self._history = deque(maxlen=capacity)
        self._frame = None
        self._hooks = []
        self._closed = False

    def begin_frame(self):
        if self._closed or self._frame is not None:
            raise RuntimeError("Profiler is closed or frame already active.")
        self._frame = {}

    def end_frame(self):
        if self._frame is None:
            raise RuntimeError("No active frame.")
        self._history.append(self._frame)
        self._frame = None

    def _add(self, frame, name, start):
        elapsed = self._clock() - start
        if frame is not self._frame:
            raise RuntimeError("A measurement crossed a frame boundary.")
        ns, count = frame.get(name, (0, 0))
        frame[name] = ns + elapsed, count + 1

    @contextmanager
    def scope(self, name):
        """Measure a synchronous section entirely inside a frame."""
        frame = self._frame
        if frame is None:
            raise RuntimeError("No active frame.")
        start = self._clock()
        try:
            yield
        finally:
            self._add(frame, name, start)

    def watch(self, target, method, name=None):
        """Temporarily wrap one regular method on one writable instance."""
        if self._closed:
            raise RuntimeError("Profiler is closed.")
        if any(t is target and key == method for t, key, *_ in self._hooks):
            raise ValueError("Method already watched.")
        original = getattr(target, method)
        if not callable(original):
            raise TypeError("Expected a callable method.")
        local = method in vars(target)
        label = name or method

        @wraps(original)
        def measured(*args, **kwargs):
            frame = self._frame
            if frame is None:
                return original(*args, **kwargs)
            start = self._clock()
            try:
                return original(*args, **kwargs)
            finally:
                self._add(frame, label, start)

        setattr(target, method, measured)
        self._hooks.append((target, method, measured, local, original))

    def summary(self):
        """Include zero-cost frames in averages for intermittent work."""
        names = sorted({key for frame in self._history for key in frame})
        sections = {}
        for name in names:
            rows = [frame.get(name, (0, 0)) for frame in self._history]
            sections[name] = dict(
                calls=sum(c for _, c in rows),
                active_frames=sum(c > 0 for _, c in rows),
                **_summary([ns / 1e6 for ns, _ in rows]),
            )
        return {
            "clock": getattr(self._clock, "__name__", "custom"),
            "frames": len(self._history),
            "inclusive": sections,
        }

    def close(self):
        """Discard any unfinished frame and restore prior instance methods."""
        self._closed = True
        self._frame = None
        while self._hooks:
            obj, key, wrapper, local, original = self._hooks.pop()
            if vars(obj).get(key) is wrapper:
                if local:
                    setattr(obj, key, original)
                else:
                    delattr(obj, key)

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Profiler is closed.")
        return self

    def __exit__(self, *_):
        self.close()
