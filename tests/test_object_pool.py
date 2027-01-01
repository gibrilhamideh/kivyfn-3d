"""Ownership, bounded growth, explicit teardown and handler failures."""

from unittest import TestCase
from unittest.mock import Mock

from kivyfn.three import ObjectPool


class ObjectPoolTests(TestCase):
    def test_limit_and_reset(self):
        with ObjectPool(list, capacity=2, reset=list.clear) as pool:
            pool.prewarm(1)
            first = pool.acquire()
            pool.prewarm(2)
            other = pool.acquire()
            self.assertIsNot(other, first)
            first.append("live")
            self.assertIsNone(pool.try_acquire())
            with self.assertRaises(RuntimeError):
                pool.acquire()
            self.assertEqual(first, ["live"])
            pool.release(first)
            item = pool.acquire()
            self.assertIs(item, first)
            self.assertEqual(item, [])
            self.assertEqual(pool.peak_active, 2)
            self.assertEqual(pool.created, 2)
            self.assertEqual(pool.reused, 3)
            pool.release(item)
            pool.release(other)
        self.assertTrue(pool.closed)
        self.assertEqual(pool.idle_count, 0)

    def test_ownership(self):
        pool = ObjectPool(list, capacity=2, reset=list.clear)
        item = pool.acquire()
        with self.assertRaises(ValueError):
            pool.release([])
        pool.release(item)
        with self.assertRaises(ValueError):
            pool.release(item)
        self.assertEqual((pool.active_count, pool.idle_count), (0, 1))

    def test_clear_and_deferred_close(self):
        retired = []
        pool = ObjectPool(
            list, capacity=3, reset=list.clear, dispose=retired.append
        )
        pool.prewarm(2)
        item = pool.acquire()
        pool.clear()
        self.assertEqual(len(retired), 1)
        pool.prewarm(3)
        pool.close()
        pool.close()
        self.assertEqual(len(retired), 3)
        with self.assertRaises(RuntimeError):
            pool.try_acquire()
        pool.release(item)
        self.assertIs(retired[-1], item)
        self.assertEqual(pool.active_count, 0)

    def test_bad_factory(self):
        one = []
        factory = Mock(side_effect=[OSError, None, one, one, one])
        pool = ObjectPool(factory, capacity=2, reset=list.clear)
        with self.assertRaises(OSError):
            pool.acquire()
        with self.assertRaises(ValueError):
            pool.acquire()
        with self.assertRaises(ValueError):
            pool.prewarm(2)
        self.assertIs(pool.acquire(), one)
        with self.assertRaises(ValueError):
            pool.acquire()
        self.assertEqual(pool.created, 1)
        pool.release(one)
        pool.close()

    def test_bad_reset_discards_item(self):
        retired = []
        reset = Mock(side_effect=[OSError, None])
        pool = ObjectPool(
            list, capacity=1, reset=reset, dispose=retired.append
        )
        item = pool.acquire()
        with self.assertRaises(OSError):
            pool.release(item)
        self.assertIs(retired[0], item)
        self.assertEqual((pool.active_count, pool.idle_count), (0, 0))
        fresh = pool.acquire()
        self.assertIsNot(fresh, item)
        pool.release(fresh)
        pool.close()

    def test_disposal_failure_drains_remaining_objects(self):
        dispose = Mock(side_effect=[OSError, None])
        pool = ObjectPool(list, capacity=2, reset=list.clear, dispose=dispose)
        pool.prewarm(2)
        with self.assertRaises(OSError):
            pool.close()
        self.assertEqual(dispose.call_count, 2)
        self.assertEqual(pool.idle_count, 0)
        pool.close()

    def test_recursive_callback_cannot_overfill(self):
        pool = ObjectPool(list, capacity=1, reset=lambda _: pool.acquire())
        with self.assertRaises(RuntimeError):
            pool.release(pool.acquire())
        self.assertEqual((pool.active_count, pool.idle_count), (0, 0))

    def test_validation(self):
        for size in (True, 0, -1, 2.5):
            with self.assertRaises(ValueError):
                ObjectPool(list, capacity=size, reset=list.clear)
        pool = ObjectPool(list, capacity=1, reset=list.clear)
        for count in (False, -1, 2):
            with self.assertRaises(ValueError):
                pool.prewarm(count)
