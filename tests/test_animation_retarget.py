"""Rest axes, proportions, animation timelines and target node IDs."""

from unittest import TestCase

from test_animation_graph import clip
from test_skinning import make_model

from kivyfn.three import AnimationGraph, AnimationRetargeter
from kivyfn.three.animations.channel import AnimationChannel
from kivyfn.three.animations.clip import AnimationClip
from kivyfn.three.animations.interpolation import AnimationInterpolation
from kivyfn.three.animations.keyframe import AnimationKeyframe
from kivyfn.three.animations.sampler import AnimationSampler
from kivyfn.three.math.quaternion import Quaternion
from kivyfn.three.math.transform import Transform
from kivyfn.three.math.vector import Vector3
from kivyfn.three.parsers.glb.parser.animations import _CubicSampler
from kivyfn.three.skinning.skeleton import Skeleton

X = Vector3(1, 0, 0)
Y = Vector3(0, 1, 0)
Z = Vector3(0, 0, 1)
turn = Quaternion.from_axis_angle


def rig():
    return Skeleton(
        "source",
        ("Root", "helper", "Wrist"),
        (42, 99, 7),
        (-1, 0, 1),
        (
            Transform(rotation=turn(Z, 90), scale=Vector3.one() * 2),
            Transform(),
            Transform(X, turn(X, 20)),
        ),
    )


def rotation(target, start, end, mode="linear"):
    keys = AnimationKeyframe(0, start), AnimationKeyframe(1, end)
    sampler = AnimationSampler(keys, mode, AnimationInterpolation.quaternion)
    return AnimationChannel(target, "rotation", sampler)


class RetargetTests(TestCase):
    def setUp(self):
        self.a = rig()
        self.model = make_model()
        self.b = self.model.skin.skeleton
        self.names = {"Root": "arm", "Wrist": "hand"}

    def test_parent_basis_and_lengths_on_the_bound_model(self):
        src = turn(X, 20)
        track = rotation(7, src, turn(X, 60))
        move = clip(1, 3, target=7).channels[0]
        original = AnimationClip("test", (track, move))
        converter = AnimationRetargeter(self.a, self.b, self.names)
        self.names.clear()
        result = converter.clip(original)
        self.assertEqual(len(result.channels), 1)
        self.assertEqual(result.channels[0].target, 1)
        graph = AnimationGraph("move")
        graph.add_state("move", result)
        player = graph.bind(self.model)
        self.assertAlmostEqual(player.tick(0)[1].rotation.w, 1)
        hand = player.tick(0.5)[1]
        self.assertAlmostEqual(abs(hand.rotation.dot(turn(Y, 20))), 1)
        self.assertEqual(hand.translation, Y * 2)
        self.assertEqual(track.target, 7)
        self.assertEqual(tuple(track.sampler.sample(0)), tuple(src))

    def test_translation_uses_rest_origin_parent_units_and_alignment(self):
        converter = AnimationRetargeter(
            self.a,
            self.b,
            self.names,
            translations={"Wrist": 1.5},
            alignment=turn(Z, -90),
        )
        self.a.bone_local_transforms[2].translation.x = 99
        sampler = (
            converter.clip(clip(1, 3, target="Wrist")).channels[0].sampler
        )
        self.assertEqual(sampler.sample(0), Y * 2)
        self.assertEqual(sampler.sample(0.5), Y * 2 + X * 3)

    def test_target_rest_roll_and_noncontiguous_gltf_indices(self):
        target = AnimationRetargeter(
            self.b, self.a, {"arm": "Root", "hand": "Wrist"}
        )
        track = rotation("hand", turn(Y, 0), turn(Y, 40))
        out = target.clip(AnimationClip("w", (track,))).channels[0]
        self.assertEqual(out.target, 7)
        self.assertAlmostEqual(abs(out.sampler.sample(1).dot(turn(X, 60))), 1)

    def test_default_names_step_and_duration_from_skipped_tracks(self):
        track = rotation("arm", turn(X, 0), turn(X, 90), "step")
        extra = clip(0, target=77, duration=3).channels[0]
        data = AnimationClip("hold", (track, extra))
        result = AnimationRetargeter(self.b, self.b).clip(data)
        sampler = result.channels[0].sampler
        self.assertEqual(result.duration, 3)
        self.assertAlmostEqual(sampler.sample(0.9).w, 1)
        self.assertAlmostEqual(sampler.sample(2).dot(turn(X, 90)), 1)
        self.assertEqual(track.sampler.times, (0, 1))

    def test_cubic_derivatives_transform_without_normalization(self):
        base = rotation(7, turn(X, 20), turn(X, 60)).sampler
        tangents = ((0.12, 0, 0, 0.2), (-0.3, 0, 0, 0))
        sampler = _CubicSampler(
            base.keyframes,
            "cubic_spline",
            base.interpolator,
            tangents,
            tangents,
        )
        other = clip(0, target=88, duration=2).channels[0]
        keys = AnimationChannel(7, "rotation", sampler), other
        converter = AnimationRetargeter(self.a, self.b, self.names)
        new = converter.clip(AnimationClip("cubic", keys)).channels[0].sampler
        for t in (0, 0.2, 0.75, 1, 1.3, 2):
            change = sampler.sample(t) * turn(X, -20)
            expected = turn(Z, 90) * change * turn(Z, -90)
            self.assertAlmostEqual(abs(expected.dot(new.sample(t))), 1)

    def test_incompatible_mapping_and_invalid_geometry(self):
        for names in (
            {},
            {"missing": "arm"},
            {"Root": "unknown"},
            {"Root": "hand", "Wrist": "arm"},
            {"Root": "arm", "Wrist": "arm"},
        ):
            with self.assertRaises(ValueError):
                AnimationRetargeter(self.a, self.b, names)
        self.a.bone_local_transforms[0].scale.z = 0.5
        with self.assertRaises(ValueError):
            AnimationRetargeter(self.a, self.b, self.names)

    def test_explicit_motion_only_and_duplicate_track_validation(self):
        converter = AnimationRetargeter(self.a, self.b, self.names)
        with self.assertRaises(ValueError):
            converter.clip(clip(0, target=7))
        a = rotation(7, turn(X, 0), turn(X, 10))
        with self.assertRaises(ValueError):
            converter.clip(AnimationClip("bad", (a, a)))
        for scales in ({"Wrist": 0}, {"Wrist": float("nan")}, {"foo": 1}):
            with self.assertRaises(ValueError):
                AnimationRetargeter(
                    self.a, self.b, self.names, translations=scales
                )
