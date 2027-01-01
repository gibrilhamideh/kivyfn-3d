"""Resolve named humanoid joints once in the skeleton's flat pose order."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .skeleton import Skeleton

_LEGS = (
    "left_thigh",
    "left_shin",
    "left_foot",
    "right_thigh",
    "right_shin",
    "right_foot",
)


@dataclass(frozen=True, slots=True)
class HumanoidJointMap:
    """Validated indices for two direct leg chains under a shared pelvis."""

    pelvis_path: tuple[int, ...]
    left_leg: tuple[int, int, int]
    right_leg: tuple[int, int, int]

    @property
    def pelvis(self) -> int:
        return self.pelvis_path[-1]

    @classmethod
    def resolve(
        cls,
        skeleton: Skeleton,
        joints: Mapping[str, str] | None = None,
        *,
        aliases: Mapping[str, tuple[str, ...]] | None = None,
    ) -> HumanoidJointMap | None:
        """Resolve exact names first, using aliases only for omitted roles.

        Alias comparisons ignore case and any colon-delimited namespace.
        Each leg runs from thigh to shin to foot. The common parent of
        the thighs supplies the pelvis unless an explicit name is required.
        Return None if the mapping cannot be applied unambiguously.
        """
        joints = {} if joints is None else joints
        aliases = {} if aliases is None else aliases
        if any(role not in _LEGS and role != "pelvis" for role in joints):
            return None

        names = skeleton.bone_names
        short = [name.rsplit(":", 1)[-1].casefold() for name in names]

        def find(role):
            if role in joints:
                name = joints[role]
                if not name or names.count(name) != 1:
                    return None
                return names.index(name)
            options = {name.casefold() for name in aliases.get(role, ())}
            found = [i for i, name in enumerate(short) if name in options]
            return found[0] if len(found) == 1 else None

        indices = [find(role) for role in _LEGS]
        if None in indices or len(set(indices)) != len(_LEGS):
            return None
        left, right = tuple(indices[:3]), tuple(indices[3:])
        parents = skeleton.parent_bone_indices
        for thigh, shin, foot in (left, right):
            if parents[foot] != shin or parents[shin] != thigh:
                return None
        pelvis = int(parents[left[0]])
        if pelvis < 0 or parents[right[0]] != pelvis:
            return None
        if "pelvis" in joints and find("pelvis") != pelvis:
            return None

        path = [pelvis]
        while parents[path[-1]] >= 0:
            path.append(int(parents[path[-1]]))
        return cls(tuple(reversed(path)), left, right)
