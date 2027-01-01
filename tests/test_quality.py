import os
from dataclasses import FrozenInstanceError
from unittest import TestCase
from unittest.mock import patch

with patch.dict(os.environ, KIVY_DOC="1"):
    from kivyfn.three import QualitySettings


class QualityTests(TestCase):
    def test_independent_settings(self):
        preset = QualitySettings.preset
        self.assertEqual(preset("high"), QualitySettings())
        custom = preset("low", decals=True, lod_bias=1)
        self.assertTrue(custom.decals)
        self.assertFalse(preset("low").decals)
        with self.assertRaises(FrozenInstanceError):
            custom.fxaa = True

    def test_device_limits(self):
        ultra = QualitySettings.preset("ultra")
        self.assertEqual(ultra.shadow_sizes(1900), (1024, 512))
        self.assertEqual(ultra.shadow_sizes(500), ())
        self.assertEqual(QualitySettings.preset("low").shadow_sizes(4096), ())
        self.assertEqual(QualitySettings().shadow_sizes(4096)[0], 2048)

    def test_counts(self):
        low = QualitySettings.preset("low")
        self.assertEqual(low.particle_budget(0), 0)
        self.assertEqual(low.particle_budget(1), 1)
        self.assertEqual(low.particle_budget(100), 35)
        self.assertEqual(
            QualitySettings.preset("medium").particle_budget(100), 65
        )
        with self.assertRaises(ValueError):
            low.particle_budget(-1)

    def test_invalid_policy(self):
        with self.assertRaises(TypeError):
            QualitySettings(fxaa=1)
        with self.assertRaises(ValueError):
            QualitySettings.preset("unknown")
        for value in (True, 0, 2.01, float("nan")):
            with self.assertRaises(ValueError):
                QualitySettings(lod_bias=value)
        with self.assertRaises(ValueError):
            QualitySettings(shadow_size=1025)
