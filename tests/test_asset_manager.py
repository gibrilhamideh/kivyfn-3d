"""Ownership, generation changes, eviction and recovery."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from kivyfn.three import AssetManager
from kivyfn.three.parsers.glb import GlbParser


class AssetTests(TestCase):
    def test_pin_and_invalidate(self):
        manager = AssetManager()
        deleted = []
        first = manager.acquire("a", object, dispose=deleted.append)
        shared = manager.acquire("a", object)
        item = first.value
        self.assertIs(item, shared.value)
        self.assertTrue(manager.unload("a"))
        new = manager.acquire("a", object, dispose=deleted.append)
        next_item = new.value
        self.assertIsNot(next_item, item)
        first.close()
        first.close()
        with self.assertRaises(RuntimeError):
            _ = first.value
        self.assertFalse(deleted)
        manager.close()
        self.assertEqual(manager.references, 2)
        with self.assertRaises(RuntimeError):
            shared.share()
        shared.close()
        new.close()
        self.assertEqual(deleted, [item, next_item])
        self.assertEqual(manager.references, 0)

    def test_bounded_idle_cache(self):
        deleted = []
        with AssetManager(idle_limit=2) as manager:
            for key in "abac":
                with manager.acquire(key, lambda: key, dispose=deleted.append):
                    pass
            self.assertEqual(deleted, ["b"])
            self.assertEqual(manager.cached_count, 2)
        self.assertCountEqual(deleted, "abc")

    def test_failed_load_can_retry(self):
        manager = AssetManager()
        with self.assertRaises(RuntimeError):
            manager.acquire("a", lambda: manager.acquire("a", object))
        with self.assertRaises(OSError):
            manager.acquire("a", Mock(side_effect=OSError))
        self.assertEqual(manager.cached_count, 0)
        with manager.acquire("a", lambda: 10) as result:
            self.assertEqual(result, 10)
        self.assertEqual(manager.references, 0)

    def test_release_error_still_drains_other_entries(self):
        manager = AssetManager(idle_limit=2)
        manager.acquire("a", object, dispose=Mock(side_effect=OSError)).close()
        release = Mock()
        manager.acquire("b", object, dispose=release).close()
        with self.assertRaises(OSError):
            manager.close()
        release.assert_called_once()
        self.assertEqual(manager.cached_count, 0)

    def test_glb_revisions_and_options(self):
        with TemporaryDirectory() as folder, AssetManager() as manager:
            path = Path(folder) / "a.glb"
            path.write_bytes(b"abc")
            models = [Mock() for _ in range(3)]
            with patch.object(GlbParser, "parse", side_effect=models) as load:
                lease = manager.load_glb(path)
                other = manager.load_glb(str(path))
                clone = lease.share()
                with manager.load_glb(path, flip_v=True) as variant:
                    self.assertIs(variant, models[1])
                path.write_bytes(b"changed")
                with manager.load_glb(path) as fresh:
                    self.assertIs(fresh, models[2])
                self.assertEqual(load.call_count, 3)
                self.assertTrue(load.call_args.kwargs["reload_textures"])
                lease.close()
                other.close()
                models[0].release_textures.assert_not_called()
                clone.close()
            for model in models:
                model.release_textures.assert_called_once_with()
