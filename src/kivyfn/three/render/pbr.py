"""Opt-in glTF metallic-roughness lighting for opaque and masked surfaces."""

from typing import ClassVar

from kivyfn.three.paths import THREE_SHADER_PATH

from .config import TEXTURE_SLOTS
from .skinning import SkinShader


class PBRShader(SkinShader):
    """Single directional light, linear lighting and sRGB output.

    Set lighting with stage.apply_uniform(). Light direction follows the
    rays. Factors are linear. Color and emission textures are sRGB. Normal
    maps require v_uv and v_tangent, including the handedness component.
    Set max_joints to enable GPU skinning and skinned directional shadows.
    Set wind=True to read flexibility from the fourth color component.
    Enable wet_surfaces for WetSurface.apply(). Enable planar_reflections
    as well to receive an optional PlanarReflection texture.
    """

    texture_slots: ClassVar[dict[str, int]] = {
        name: TEXTURE_SLOTS[name]
        for name in (
            "base_color_texture",
            "normal_texture",
            "emissive_texture",
            "metallic_roughness_texture",
            "occlusion_texture",
        )
    }

    def __init__(
        self,
        *,
        vertex_colors: bool = False,
        max_joints: int = 0,
        wind: bool = False,
        decals: bool = False,
        wet_surfaces: bool = False,
        planar_reflections: bool = False,
        **kwargs,
    ):
        options = decals, wet_surfaces, planar_reflections
        if not all(type(v) is bool for v in options):
            raise TypeError("Surface options must be bools.")
        if planar_reflections and not wet_surfaces:
            raise ValueError("Planar reflections require wet_surfaces.")
        self.decals = decals
        self.wet_surfaces = wet_surfaces
        self.planar_reflections = planar_reflections
        self._flags = "#define KIVYFN_VERTEX_COLORS\n" if vertex_colors else ""
        path = THREE_SHADER_PATH / "lit/pbr"
        super().__init__(
            "pbr", path, max_joints=max_joints, wind=wind, **kwargs
        )

    @property
    def vertex_attributes(self) -> int:
        """Attribute slots before the three optional instance rows."""
        return 4 + bool(self._flags or self.wind) + 2 * bool(self.max_joints)

    @property
    def vertex_source(self) -> str:
        return self._flags + super().vertex_source

    @property
    def fragment_source(self) -> str:
        return self._surface_source(self._flags + super().fragment_source)

    def _surface_source(self, source: str) -> str:
        library = ""
        if self.wet_surfaces:
            path = self.paths[1].with_name("wet.frag")
            library = path.read_text(encoding="utf-8")
            if self.planar_reflections:
                library = "#define KIVYFN_PLANAR\n" + library
        if self.decals:
            path = self.paths[1].with_name("decals.frag")
            library += "\n" + path.read_text(encoding="utf-8")
        return source.replace("#pragma kivyfn wetness", library)

    @property
    def fragment_library(self) -> str:
        """PBR functions without main, for a custom linear lighting pass."""
        prefix = "#define KIVYFN_CUSTOM_FRAGMENT\n"
        source = prefix + self._flags + super().fragment_source + "\n"
        return self._surface_source(source)

    def environment_source(self, source: str) -> str:
        return self._lighting_library(source, "environment")

    def irradiance_source(self, source: str) -> str:
        return self._lighting_library(source, "irradiance")

    def _lighting_library(self, source: str, name: str) -> str:
        marker = f"#pragma kivyfn {name}"
        if source.count(marker) != 1:
            raise ValueError(f"Expected one {name} pragma.")
        path = self.paths[1].with_name(f"{name}.frag")
        return source.replace(marker, path.read_text(encoding="utf-8"))

    @property
    def default_uniforms(self):
        return {
            "light_direction": [0.35, -0.8, -0.5],
            "light_color": [1.0, 1.0, 1.0],
            "light_intensity": 3.0,
            "ambient_color": [0.12, 0.12, 0.12],
            "sky_specular": [0.0, 0.0, 0.0],
        }
