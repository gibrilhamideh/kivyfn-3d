"""Ragdoll segments in flat skeleton order, independent of asset node IDs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import hypot
from numbers import Integral

from kivyfn.three.math._validation import number, vector
from kivyfn.three.math.vector import Vector3
from kivyfn.three.skinning.skeleton import Skeleton


@dataclass(frozen=True, slots=True)
class RagdollBone:
    """The segment follows start. End defines its length and direction.

    Mass is a relative weight. Radius and extension past the end are
    fractions of segment length. An optional joint axis is local to start.
    Angular limits are in degrees relative to the activation pose.
    """

    name: str
    start: int
    end: int
    mass: float
    radius: float
    joint: str = "ball"
    limits: tuple[float, float] | None = None
    swing_limit: float | None = None
    axis: Vector3 | None = None
    extension: float = 0.0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Expected a nonempty segment name.")
        for i in (self.start, self.end):
            if isinstance(i, bool) or not isinstance(i, Integral):
                raise TypeError("Expected a flat integer bone index.")
        if not 0 <= self.start < self.end:
            raise ValueError("The segment end must follow its start.")
        if number(self.mass) <= 0 or number(self.radius) <= 0:
            raise ValueError("Expected positive mass and radius.")
        if number(self.extension) < 0:
            raise ValueError("Extension cannot be negative.")
        if self.joint not in ("root", "ball", "hinge", "fixed"):
            raise ValueError(f"Unknown joint type {self.joint!r}.")
        if self.joint in ("root", "fixed"):
            if self.axis is not None or self.limits is not None:
                raise ValueError("Only ball and hinge joints use an axis.")
        if self.limits is not None:
            low, high = map(number, self.limits)
            if not -180 <= low <= 0 <= high <= 180:
                raise ValueError("Limits must span zero within ±180 degrees.")
            object.__setattr__(self, "limits", (low, high))
        if self.swing_limit is not None:
            swing = number(self.swing_limit)
            if self.joint != "ball" or not 0 <= swing <= 180:
                raise ValueError("Only balls allow swing limits in [0, 180].")
        if self.axis is not None:
            axis = Vector3(*vector(self.axis))
            length = hypot(*axis)
            if not length:
                raise ValueError("A joint axis cannot be zero.")
            object.__setattr__(self, "axis", axis * (1.0 / length))


def _layout(skeleton):
    if not isinstance(skeleton, Skeleton):
        raise TypeError("Expected a Skeleton.")
    names = tuple(skeleton.bone_names)
    parents = tuple(map(int, skeleton.parent_bone_indices))
    if len(parents) != len(names) or any(
        not -1 <= p < i for i, p in enumerate(parents)
    ):
        raise ValueError("Expected a parent-first skeleton.")
    return names, parents


@dataclass(frozen=True, slots=True, init=False)
class RagdollRig:
    """Validated segment definitions and their physical parent indices."""

    bones: tuple[RagdollBone, ...]
    parents: tuple[int, ...]
    _layout: tuple

    def __init__(self, skeleton: Skeleton, bones: Iterable[RagdollBone]):
        layout = _layout(skeleton)
        _, parents = layout
        supplied = tuple(bones)
        if not all(isinstance(s, RagdollBone) for s in supplied):
            raise TypeError("Expected RagdollBone definitions.")
        ordered = tuple(sorted(supplied, key=lambda s: s.start))
        if len({s.name for s in ordered}) != len(ordered):
            raise ValueError("Segment names must be unique.")
        starts = {s.start: i for i, s in enumerate(ordered)}
        if len(starts) != len(ordered):
            raise ValueError("Each segment needs a unique start bone.")
        if sum(s.joint == "root" for s in ordered) != 1:
            raise ValueError("A rig requires one root segment.")

        # At each skeleton bone, record the closest mapped ancestor,
        # excluding the bone itself. Helpers inherit their parent's owner.
        above = []
        for parent in parents:
            owner = -1 if parent < 0 else starts.get(parent, above[parent])
            above.append(owner)
        attached = []
        for i, bone in enumerate(ordered):
            if bone.end >= len(parents) or above[bone.end] != i:
                raise ValueError(f"Invalid descendant for {bone.name!r}.")
            parent = above[bone.start]
            if (parent < 0) != (bone.joint == "root"):
                raise ValueError(f"Disconnected segment {bone.name!r}.")
            attached.append(parent)

        object.__setattr__(self, "bones", ordered)
        object.__setattr__(self, "parents", tuple(attached))
        object.__setattr__(self, "_layout", layout)

    def validate(self, skeleton: Skeleton) -> None:
        """Allow reuse on another instance with the same skeleton layout."""
        if _layout(skeleton) != self._layout:
            raise ValueError("Ragdoll bone names or parent indices differ.")

    @classmethod
    def humanoid(
        cls,
        skeleton: Skeleton,
        *,
        joints: Mapping[str, str] | None = None,
    ) -> RagdollRig:
        """Fit a humanoid from common labels with optional exact overrides."""
        indices = _humanoid_indices(skeleton, joints)
        return cls(skeleton, _humanoid_bones(indices))


_LIMBS = {
    "upper_arm": ("upperarm", "arm"),
    "forearm": ("forearm", "lowerarm"),
    "hand": ("hand", "wrist"),
    "thigh": ("thigh", "upleg", "upperleg"),
    "shin": ("shin", "leg", "lowerleg", "calf"),
    "foot": ("foot", "ankle"),
}
_SIDES = ("left", "right")


def _label(name):
    short = name.rsplit(":", 1)[-1]
    return "".join(c for c in short.casefold() if c.isalnum())


def _humanoid_indices(skeleton, joints):
    names, parents = _layout(skeleton)
    labels = tuple(map(_label, names))
    aliases = {
        "pelvis": ("hips", "pelvis"),
        "neck": ("neck", "neck01"),
        "head": ("head",),
        "head_end": ("headend", "headtip"),
        "spine": (),
    }
    for side in _SIDES:
        for role, parts in _LIMBS.items():
            aliases[f"{side}_{role}"] = {
                key
                for part in parts
                for key in (side + part, side[0] + part, part + side[0])
            }

    overrides = {} if joints is None else joints
    if not isinstance(overrides, Mapping):
        raise TypeError("Expected a joint role to bone name mapping.")
    unknown = overrides.keys() - aliases.keys()
    if unknown:
        raise ValueError(f"Unknown humanoid joint roles {unknown!r}.")
    found = {}
    for role, options in aliases.items():
        if role in overrides:
            name = overrides[role]
            matches = [i for i, n in enumerate(names) if n == name and name]
        elif role == "spine":
            continue
        else:
            matches = [i for i, n in enumerate(labels) if n in options]
            if not matches and role == "head_end":
                continue
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous joint for {role!r}.")
        found[role] = matches[0]

    # Numbering may run either direction. Choose the lowest named spine
    # along the actual pelvis-to-neck path, regardless of suffix order.
    i = parents[found["neck"]]
    path = []
    while i >= 0 and i != found["pelvis"]:
        path.append(i)
        i = parents[i]
    if i < 0:
        raise ValueError("Neck must descend from pelvis.")
    if "spine" not in found:
        for i in reversed(path):
            if labels[i].rstrip("0123456789") in ("spine", "chest", "torso"):
                found["spine"] = i
                break
    if found.get("spine") not in path:
        raise ValueError("Expected a spine between pelvis and neck.")
    indices = set(found.values())
    if len(indices) != len(found):
        raise ValueError("Humanoid joint roles must refer to distinct bones.")

    def expect(child, parent):
        i = parents[found[child]]
        while i >= 0 and i not in indices:
            i = parents[i]
        if i != found[parent]:
            raise ValueError(f"Expected {child!r} below {parent!r}.")

    expect("head", "neck")
    if "head_end" in found:
        expect("head_end", "head")
    for side in _SIDES:
        expect(f"{side}_upper_arm", "spine")
        expect(f"{side}_thigh", "pelvis")
    return found


def _humanoid_bones(ids):
    hips, spine, neck = ids["pelvis"], ids["spine"], ids["neck"]
    yield RagdollBone("pelvis", hips, spine, 13, 0.98, "root")
    yield RagdollBone(
        "torso", spine, neck, 22, 0.36, limits=(-25, 25), swing_limit=25
    )
    if "head_end" in ids:
        tip, size, extra = ids["head_end"], 0.33, 0
    else:
        tip, size, extra = ids["head"], 1.1, 1.6
    yield RagdollBone(
        "head", neck, tip, 5, size, limits=(-45, 45), swing_limit=35,
        extension=extra,
    )
    for side in _SIDES:
        arm, elbow = ids[f"{side}_upper_arm"], ids[f"{side}_forearm"]
        hip, knee = ids[f"{side}_thigh"], ids[f"{side}_shin"]
        hand, foot = ids[f"{side}_hand"], ids[f"{side}_foot"]
        yield RagdollBone(
            f"{side}_upper_arm", arm, elbow, 2, 0.18,
            limits=(-55, 55), swing_limit=85,
        )
        yield RagdollBone(
            f"{side}_forearm", elbow, hand, 1.5, 0.17, "hinge",
            limits=(-20, 95), extension=0.35,
        )
        yield RagdollBone(
            f"{side}_thigh", hip, knee, 7, 0.19,
            limits=(-35, 35), swing_limit=60,
        )
        yield RagdollBone(
            f"{side}_shin", knee, foot, 4.5, 0.15, "hinge",
            limits=(-20, 95), extension=0.22,
        )
