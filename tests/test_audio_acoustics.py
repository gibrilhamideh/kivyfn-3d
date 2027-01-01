"""Check audio effects on the mixer's sample clock, without an SDL device."""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from kivyfn.three import AudioClip, BoxCollider, CollisionWorld3D, SpatialAudio
from kivyfn.three.math.vector import Vector3

RIGHT = Vector3(1, 0, 0)
LOOK = Vector3(0, 0, -1)


class AcousticsTests(TestCase):
    def setUp(self):
        self.audio = SpatialAudio()
        self.addCleanup(self.audio.close)
        self.clip = AudioClip([0.5, -0.5])

    def test_effects_need_both_send_and_return(self):
        def render(send, level):
            self.audio.stop_all()
            self.audio.reverb = level
            self.audio.play(self.clip, RIGHT, reverb_send=send)
            return self.audio.mix(8192)

        plain = render(0, 0)
        np.testing.assert_array_equal(render(1, 0), plain)
        np.testing.assert_array_equal(render(0, 1), plain)
        self.assertFalse(self.audio.reverb_active)
        wet = render(1, 1)
        np.testing.assert_array_equal(wet[:700], plain[:700])
        self.assertTrue(wet[700:, 0].any() and wet[700:, 1].any())

    def test_spatial_queries_only_hit_intervening_solid_layers(self):
        world = CollisionWorld3D()
        size = Vector3(1, 2, 2)
        world.add(BoxCollider(RIGHT, size, is_trigger=True))
        wall = world.add(BoxCollider(RIGHT * 2, size, layer=2))
        world.add(BoxCollider(RIGHT * 5, size))
        v = self.audio.play(self.clip, RIGHT * 4, loop=True)
        ambient = self.audio.play(self.clip, occlusion=0.6)
        self.assertEqual(self.audio.update_occlusion(world), 1)
        self.assertEqual(v.occlusion, 1)
        self.audio.update_occlusion(world, ignore=wall)
        self.assertEqual(v.occlusion, 0)
        self.audio.update_occlusion(world, layer_mask=1)
        self.assertEqual(v.occlusion, 0)
        self.audio.update_occlusion(world, layer_mask=4)
        self.assertEqual(v.occlusion, 1)
        self.audio.set_listener(RIGHT * 3, LOOK)
        self.audio.update_occlusion(world)
        self.assertEqual(v.occlusion, 0)
        v.occlusion = 1
        self.assertEqual(self.audio.update_occlusion(None), 0)
        self.assertEqual(v.occlusion, 0)
        self.assertEqual(ambient.occlusion, 0.6)

    def test_queries_are_explicit_and_skip_inaudible_voices(self):
        world = Mock()
        play = self.audio.play
        play(self.clip, RIGHT * 30, loop=True)
        play(self.clip, RIGHT * 0.01, loop=True)
        play(self.clip, RIGHT, loop=True, volume=0)
        play(self.clip, RIGHT, loop=True).pause()
        play(self.clip, loop=True)
        self.assertEqual(self.audio.update_occlusion(world), 0)
        v = play(self.clip, RIGHT * 2, loop=True)
        self.audio.pause()
        self.assertEqual(self.audio.update_occlusion(world), 0)
        self.audio.resume()
        self.audio.mix(500)
        world.raycast.assert_not_called()
        self.assertEqual(self.audio.update_occlusion(world), 1)
        self.audio.mix(500)
        world.raycast.assert_called_once()
        self.assertEqual(v.occlusion, 1)
        v.position = None
        self.assertEqual(v.occlusion, 0)

    def test_obstruction_reduces_high_frequencies_more_than_bass(self):
        def ratio(frequency, amount):
            self.audio.stop_all()
            t = np.arange(4800) / 48000
            clip = AudioClip(0.5 * np.sin(2 * np.pi * frequency * t))
            self.audio.play(clip, RIGHT, occlusion=amount)
            pcm = self.audio.mix(4800)[100:]
            self.assertFalse(pcm[:, 0].any())
            return np.max(np.abs(pcm[:, 1])) / 16384

        self.assertAlmostEqual(ratio(100, 1), 0.32, delta=0.01)
        self.assertLess(ratio(10000, 1), 0.05)
        self.assertAlmostEqual(ratio(100, 0.5), 0.66, delta=0.01)

    def test_filter_send_and_return_keep_history_between_blocks(self):
        def render(blocks):
            self.audio.stop_all()
            self.audio.reverb = 0.5
            rng = np.random.default_rng(18)
            clip = AudioClip(rng.uniform(-0.4, 0.4, 199))
            v = self.audio.play(clip, RIGHT, loop=True, reverb_send=1)
            pcm = [self.audio.mix(901)]
            for occ, send, level in ((1, 0, 0.8), (0.5, 1, 0.2), (0, 0, 0)):
                v.occlusion, v.reverb_send = occ, send
                self.audio.reverb = level
                pcm.extend(self.audio.mix(n) for n in blocks)
            return np.vstack(pcm)

        a = render([1200])
        b = render([1, 0, 57, 29, 79, 199, 480, 355])
        np.testing.assert_allclose(a, b, atol=1)
        self.assertFalse(self.audio.reverb_active)

    def test_occlusion_changes_ramp_both_ways(self):
        v = self.audio.play(AudioClip([0.5]), RIGHT, loop=True)
        clear = self.audio.mix(1)[0, 1]
        v.occlusion = 1
        down = self.audio.mix(241)[:, 1]
        self.assertLess(abs(clear - down[0]), 100)
        self.assertLess(down[-1], clear * 0.33)
        v.occlusion = 0
        up = self.audio.mix(241)[:, 1]
        self.assertLess(abs(up[0] - down[-1]), 100)
        self.assertEqual(up[-1], clear)

    def test_silent_sources_do_not_excite_room(self):
        self.audio.reverb = 1
        self.audio.play(self.clip, RIGHT * 30, reverb_send=1)
        self.audio.play(self.clip, volume=0, reverb_send=1)
        self.assertFalse(self.audio.mix(3000).any())
        self.assertFalse(self.audio.reverb_active)

    def test_tail_outlives_slot_and_respects_pause_mute_and_reset(self):
        a = self.audio
        a.reverb = 1
        a.play(self.clip, reverb_send=1)
        a.mix(2)
        self.assertEqual(a.active_count, 0)
        self.assertTrue(a.reverb_active)
        a.pause()
        self.assertFalse(a.mix(96000).any())
        a.resume()
        self.assertTrue(a.mix(1200).any())
        a.volume = 0
        self.assertFalse(a.mix(2400)[240:].any())
        a.volume = 1
        self.assertTrue(a.mix(2400).any())
        a.stop_all()
        self.assertFalse(a.reverb_active)
        self.assertFalse(a.mix(2400).any())

    def test_tail_retires_and_stop_and_close_have_distinct_semantics(self):
        a = self.audio
        a.reverb = 0.8
        v = a.play(self.clip, reverb_send=0.8, loop=True)
        a.mix(512)
        v.stop()
        self.assertTrue(a.reverb_active)
        self.assertTrue(a.mix(96000).any())
        self.assertFalse(a.reverb_active)
        a.play(self.clip, reverb_send=1)
        a.mix(2)
        a.close()
        self.assertFalse(a.reverb_active)
        with self.assertRaises(RuntimeError):
            a.update_occlusion(None)

    def test_validation_before_stealing(self):
        with self.assertRaises(ValueError):
            SpatialAudio(reverb_decay=0)
        a = SpatialAudio(max_voices=1)
        self.addCleanup(a.close)
        v = a.play(self.clip)
        for bad in (-0.1, 1.1, float("nan"), float("inf"), False):
            for key in ("occlusion", "reverb_send"):
                with self.assertRaises((ValueError, TypeError)):
                    a.play(self.clip, priority=1, **{key: bad})
                with self.assertRaises((ValueError, TypeError)):
                    setattr(v, key, bad)
            with self.assertRaises((ValueError, TypeError)):
                a.reverb = bad
        self.assertTrue(v.playing)
        self.assertEqual(a.stolen, 0)
