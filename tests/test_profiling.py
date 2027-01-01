"""Frame boundaries, restoration, delayed queries and capability fallback."""

from unittest import TestCase
from unittest.mock import Mock, patch

from kivyfn.three import FrameProfiler, GpuTimer
from kivyfn.three.graphics.gl import timing


class _Actor:
    def move(self, x):
        return 2 * x


class ProfileTests(TestCase):
    def test_window_and_inactive_frames(self):
        clock = Mock(side_effect=[0, 1000000, 2000000, 5000000])
        actor = _Actor()
        with FrameProfiler(2, clock=clock) as profiler:
            profiler.watch(actor, "move", "physics")
            self.assertEqual(actor.move(2), 4)
            clock.assert_not_called()
            profiler.begin_frame()
            profiler.end_frame()
            profiler.begin_frame()
            actor.move(3)
            actor.move(5)
            profiler.end_frame()
            profiler.begin_frame()
            profiler.end_frame()
        physics = profiler.summary()["inclusive"]["physics"]
        self.assertEqual(physics["calls"], 2)
        self.assertEqual(physics["active_frames"], 1)
        self.assertEqual(physics["max_ms"], 4)
        self.assertEqual(physics["mean_ms"], 2)
        self.assertNotIn("move", vars(actor))
        self.assertIs(actor.move.__func__, _Actor.move)
        self.assertEqual(actor.move(4), 8)
        self.assertEqual(clock.call_count, 4)

    def test_exception_restores_local_override(self):
        actor = _Actor()
        actor.move = override = Mock(side_effect=LookupError)
        with self.assertRaises(LookupError):
            with FrameProfiler() as profiler:
                profiler.watch(actor, "move")
                profiler.begin_frame()
                actor.move(1)
        self.assertIs(actor.move, override)
        self.assertEqual(profiler.summary()["frames"], 0)

    def test_nested_scopes(self):
        clock = iter([0, 1000000, 3000000, 4000000]).__next__
        with FrameProfiler(clock=clock) as profiler:
            profiler.begin_frame()
            with profiler.scope("update"):
                with profiler.scope("animation"):
                    pass
            profiler.end_frame()
        rows = profiler.summary()["inclusive"]
        self.assertEqual(rows["update"]["mean_ms"], 4)
        self.assertEqual(rows["animation"]["mean_ms"], 2)

    def test_invalid_use(self):
        with self.assertRaises(ValueError):
            FrameProfiler(0)
        actor = _Actor()
        with FrameProfiler() as profiler:
            profiler.watch(actor, "move")
            with self.assertRaises(ValueError):
                profiler.watch(actor, "move")
            with self.assertRaises(RuntimeError):
                profiler.end_frame()
            profiler.begin_frame()
            with self.assertRaises(RuntimeError):
                profiler.begin_frame()
        with self.assertRaises(RuntimeError):
            profiler.begin_frame()

    def test_unavailable(self):
        with patch.object(timing, "_Queries", side_effect=OSError("no GL")):
            timer = GpuTimer()
        timer.begin()
        timer.end()
        report = timer.summary()
        self.assertFalse(report["supported"])
        self.assertEqual(report["reason"], "no GL")
        self.assertIsNone(report["timing"])
        timer.close()

    def test_nonblocking_and_bounded(self):
        gl = Mock(ids=[1, 2, 3, 4])
        gl.sample.return_value = None
        with patch.object(timing, "_Queries", return_value=gl):
            timer = GpuTimer()
        for _ in range(3):
            timer.begin()
            timer.end()
        pending = timer.summary()
        self.assertEqual(pending["pending"], 2)
        self.assertEqual(pending["skipped"], 1)
        self.assertEqual(gl.stamp.call_count, 4)
        gl.sample.side_effect = [3000000, -1]
        result = timer.summary()
        self.assertEqual(result["timing"]["mean_ms"], 3)
        self.assertEqual(result["invalid"], 1)
        timer.close()
        timer.close()
        gl.close.assert_called_once()

    def test_context_change(self):
        gl = Mock(ids=[1, 2])
        gl.current.side_effect = [True, False]
        with patch.object(timing, "_Queries", return_value=gl):
            timer = GpuTimer()
        timer.begin()
        timer.end()
        self.assertFalse(timer.summary()["supported"])
        self.assertEqual(gl.stamp.call_count, 1)
        timer.close()
        gl.close.assert_not_called()
