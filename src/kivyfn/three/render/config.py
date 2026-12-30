# kivyfn/three/render/config.py

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from kivy.graphics.opengl import GL_MAX_TEXTURE_IMAGE_UNITS

from kivyfn.three.graphics.capabilities import (
    GraphicsCapabilityError,
    get_graphics_capabilities,
)
from kivyfn.three.graphics.gl.core import GL


@dataclass(frozen=True, slots=True)
class RenderInstanceConfig:
    use_material: bool = True
    use_textures: bool = True
    use_render_id: bool = False


TEXTURE_SLOTS: dict[str, int] = {
    "base_color_texture": 1,
    "normal_texture": 2,
    "emissive_texture": 3,
    "metallic_roughness_texture": 4,
    "occlusion_texture": 5,
    "roughness_texture": 6,
    "metallic_texture": 7,
    "specular_texture": 8,
    "displacement_texture": 9,
}


def require_texture_slots(*slots: int) -> None:
    if not slots:
        return
    if any(type(slot) is not int or slot <= 0 for slot in slots):
        raise ValueError("Texture slots must be positive integers.")
    if len(set(slots)) != len(slots):
        raise ValueError("Material texture slots must be unique.")
    limit = GL.get_int(GL_MAX_TEXTURE_IMAGE_UNITS)
    highest = max(slots)
    if highest >= limit:
        raise GraphicsCapabilityError(
            "texture binding",
            get_graphics_capabilities(),
            f"Requested slot {highest} with only {limit} texture units.",
        )


def material_slots(
    slots: dict[str, int] | None, enabled: bool
) -> Mapping[str, int]:
    """Snapshot the shader layout before any draw or shadow pass uses it."""
    if slots is None:
        return TEXTURE_SLOTS
    if not enabled or not slots:
        return MappingProxyType({})
    if slots.keys() - TEXTURE_SLOTS.keys():
        raise ValueError("Expected Material texture names.")
    require_texture_slots(*slots.values())
    return MappingProxyType(slots.copy())
