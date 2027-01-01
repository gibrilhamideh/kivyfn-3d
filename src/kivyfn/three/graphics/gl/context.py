# kivyfn/three/graphics/gl/context.py

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kivy.graphics import InstructionGroup, Callback
from kivy.graphics.context import get_context
from kivy.graphics.context_instructions import ChangeState
from kivy.graphics.transformation import Matrix
from kivy.graphics.opengl import (
    GL_CURRENT_PROGRAM,
    GL_FALSE,
    glDisableVertexAttribArray,
    glEnableVertexAttribArray,
    glGetAttribLocation,
    glGetUniformLocation,
    glUniformMatrix4fv,
)

from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.math.matrix import Matrix3, Matrix4

if TYPE_CHECKING:
    from kivyfn.three.assets.material import Material
    from kivyfn.three.graphics.gl.texture import Texture2D, TextureCube


__all__ = (
    "BindUniform",
    "BindTransform",
    "BindGeometry",
    "BindMorph",
    "BindSkin",
    "BindMaterial",
    "BindObjectId",
    "BindTexture",
)


# =================================== #
# Bind Uniform
# =================================== #


class BindUniform(ChangeState):
    """
    Bind one uniform/state value to the active RenderContext.

    This is the basic per-object context instruction.
    It does not need RenderStage.
    """

    def __init__(
        self,
        name: str,
        value: Any,
        **kwargs: Any,
    ) -> None:
        self.name = name

        super().__init__(
            **{
                name: value,
            },
            **kwargs,
        )

    def sync(
        self,
        value: Any,
    ) -> None:
        self.changes = {
            self.name: value,
        }

        self.flag_data_update()


class UniformLocations:
    """Cache raw GL locations for one stage, including inactive uniforms."""

    def __init__(self, shader, *, skinning: bool = False) -> None:
        self._shader = shader
        self._key = None
        self._locations: dict[str, int] = {}
        self._skinning = skinning
        self._skin_slots: tuple[int, ...] = ()
        self._rows: tuple[int, ...] | None = None
        self._context = get_context()
        self._context.add_reload_observer(self.clear, before=True)

    def clear(self, *_: Any) -> None:
        self._key = self._rows = None
        self._skin_slots = ()
        self._locations.clear()

    def close(self) -> None:
        self._context.remove_reload_observer(self.clear, before=True)
        self.clear()

    def _select(self, program: int) -> None:
        # Direct edits to the Kivy shader can relink the same program ID.
        key = program, self._shader.vs, self._shader.fs
        if self._key != key:
            self.clear()
            self._key = key

    def disable_optional_arrays(self, *_) -> None:
        # Kivy can leave arrays enabled across stages, even after their
        # VBOs are deleted. A rigid draw can fetch stale joint data despite
        # use_skinning=0. Reset once per pass, before Mesh binds its format.
        program = GL.get_int(GL_CURRENT_PROGRAM)
        if not program:
            return
        self._select(program)
        if self._rows is None:
            self._rows = tuple(
                glGetAttribLocation(program, f"kfn_row{i}".encode())
                for i in range(3)
            ) + (glGetAttribLocation(program, b"kfn_fade"),)
            if self._skinning:
                self._skin_slots = tuple(
                    slot for name in (b"v_joints", b"v_weights")
                    if (slot := glGetAttribLocation(program, name)) >= 0
                )
        for row in self._rows:
            if row >= 0:
                glDisableVertexAttribArray(row)
        for slot in self._skin_slots:
            glDisableVertexAttribArray(slot)

    def enable_skin_arrays(self) -> None:
        # Repeated draws of the same Mesh reuse Kivy's vertex format.
        # Restore both arrays even if Kivy skips its format binding.
        for slot in self._skin_slots:
            glEnableVertexAttribArray(slot)

    def get(self, program: int, name: str) -> int:
        self._select(program)
        location = self._locations.get(name)
        if location is None:
            location = glGetUniformLocation(program, name.encode("utf-8"))
            self._locations[name] = location
        return location


class BindMatrix4ArrayCallback(Callback):
    def __init__(
        self,
        *,
        uniform: str,
        data: bytes,
        count: int,
        locations: UniformLocations | None = None,
        **kwargs: Any,
    ) -> None:
        self.locations = locations
        self.uniform = uniform
        self.data = data
        self.count = count

        super().__init__(
            self.apply,
            **kwargs,
        )

    def sync(
        self,
        *,
        data: bytes,
        count: int,
    ) -> None:
        self.data = data
        self.count = count
        self.ask_update()

    def apply(
        self,
        *_: Any,
    ) -> None:
        if self.count <= 0:
            return

        program = GL.get_int(
            GL_CURRENT_PROGRAM,
        )

        if program == 0:
            return

        if self.locations is None:
            location = glGetUniformLocation(program, self.uniform.encode())
        else:
            location = self.locations.get(program, self.uniform)

        if location < 0:
            return

        if self.locations is not None:
            self.locations.enable_skin_arrays()
        glUniformMatrix4fv(
            location,
            self.count,
            GL_FALSE,
            self.data,
        )


class BindMatrix4Array(InstructionGroup):
    def __init__(
        self,
        *,
        uniform: str,
        data: bytes,
        count: int,
        locations: UniformLocations | None = None,
    ) -> None:
        super().__init__()
        self.uniform = uniform
        self._locations = locations
        self._callback: BindMatrix4ArrayCallback | None = None
        if count or data:
            self.sync(data=data, count=count)

    @property
    def bind_callback(self) -> BindMatrix4ArrayCallback:
        if self._callback is None:
            self._callback = BindMatrix4ArrayCallback(
                uniform=self.uniform,
                data=b"",
                count=0,
                locations=self._locations,
            )
        return self._callback

    def sync(self, *, data: bytes, count: int) -> None:
        if self._callback is None and not count and not data:
            return
        callback = self.bind_callback
        active = callback.count > 0
        callback.sync(data=data, count=count)
        if active != (count > 0):
            if active:
                self.remove(callback)
            else:
                self.add(callback)


# =================================== #
# Bind Morph
# =================================== #


class BindMorph(InstructionGroup):
    def __init__(
        self,
        *,
        weights: tuple[float, ...] = (),
    ) -> None:
        super().__init__()

        self.use_morphing = BindUniform(
            "use_morphing",
            self._encode_bool(bool(weights)),
        )

        self.morph_weights = BindUniform(
            "morph_weights",
            list(weights),
        )

        self.add(
            self.use_morphing,
        )
        self.add(
            self.morph_weights,
        )

    @staticmethod
    def _encode_bool(
        value: bool,
    ) -> int:
        return 1 if value else 0

    def sync(
        self,
        *,
        weights: tuple[float, ...],
    ) -> None:
        self.use_morphing.sync(
            self._encode_bool(bool(weights)),
        )

        self.morph_weights.sync(
            list(weights),
        )


# =================================== #
# Bind Skin
# =================================== #


class BindSkin(InstructionGroup):
    def __init__(
        self,
        *,
        data: bytes = b"",
        count: int = 0,
        locations: UniformLocations | None = None,
        flag: BindUniform | None = None,
    ) -> None:
        super().__init__()

        # A render instance already has this flag in its geometry group.
        # Standalone bindings own the flag themselves.
        if flag is None:
            flag = BindUniform("use_skinning", int(count > 0))
            self.add(flag)
        elif flag.changes["use_skinning"] != int(count > 0):
            flag.sync(int(count > 0))
        self.use_skinning = flag
        self.joint_matrices = BindMatrix4Array(
            uniform="joint_matrices",
            data=data,
            count=count,
            locations=locations,
        )
        self.add(self.joint_matrices)

    def sync(self, *, data: bytes, count: int) -> None:
        enabled = int(count > 0)
        if self.use_skinning.changes["use_skinning"] != enabled:
            self.use_skinning.sync(enabled)
        self.joint_matrices.sync(data=data, count=count)


# =================================== #
# Bind Transform
# =================================== #


class BindTransform(InstructionGroup):
    def __init__(
        self,
        *,
        model_mat: Matrix4 | None = None,
        normal_mat: Matrix3 | None = None,
    ) -> None:
        super().__init__()

        self.model_mat = BindUniform(
            "model_mat",
            model_mat.to_uniform() if model_mat is not None else Matrix(),
        )

        self.normal_mat = BindUniform(
            "normal_mat",
            normal_mat.to_uniform() if normal_mat is not None else Matrix(),
        )

        self.add(self.model_mat)
        self.add(self.normal_mat)

    def sync(
        self,
        *,
        model_mat: Matrix4,
        normal_mat: Matrix3,
    ) -> None:
        self.sync_uniforms(model_mat.to_uniform(), normal_mat.to_uniform())

    def sync_uniforms(self, model_mat: Matrix, normal_mat: Matrix) -> None:
        # Only the values are shared. Each stage owns its instructions.
        self.model_mat.sync(model_mat)
        if self.normal_mat.changes.get("normal_mat") is not normal_mat:
            self.normal_mat.sync(normal_mat)


# =================================== #
# Bind Geometry
# =================================== #


class BindGeometry(InstructionGroup):
    def __init__(
        self,
        *,
        use_tangents: bool,
        use_skinning: bool,
        use_colors: bool,
    ) -> None:
        super().__init__()

        self.use_tangents = BindUniform(
            "use_tangents",
            self._encode_bool(use_tangents),
        )

        self.use_skinning = BindUniform(
            "use_skinning",
            self._encode_bool(use_skinning),
        )

        self.use_colors = BindUniform(
            "use_colors",
            self._encode_bool(use_colors),
        )

        self.add(self.use_tangents)
        self.add(self.use_skinning)
        self.add(self.use_colors)

    @staticmethod
    def _encode_bool(
        value: bool,
    ) -> int:
        return 1 if value else 0

    def sync(
        self,
        *,
        use_tangents: bool,
        use_skinning: bool,
        use_colors: bool,
    ) -> None:
        self.use_tangents.sync(
            self._encode_bool(use_tangents),
        )

        self.use_skinning.sync(
            self._encode_bool(use_skinning),
        )

        self.use_colors.sync(
            self._encode_bool(use_colors),
        )


# =================================== #
# Bind Material
# =================================== #


class BindMaterial(InstructionGroup):
    def __init__(
        self,
        *,
        material: Material,
        disabled_flags: tuple[str, ...] = (),
        mask_only: bool = False,
        wind_mask: bool | None = None,
    ) -> None:
        super().__init__()

        self.material = material
        self._disabled_flags = disabled_flags
        self._mask_only = mask_only
        self.wind_mask = wind_mask
        self.uniforms: dict[str, BindUniform] = {}

        self.sync(
            material=material,
        )

    def sync(
        self,
        *,
        material: Material | None = None,
    ) -> None:
        if material is not None:
            self.material = material

        if self._mask_only:
            # Reset all three components for opaque objects after a cutout.
            mat = self.material
            mask = [1.0, 0.0, 0.0]
            if mat.alpha_mode == "mask":
                mapped = (
                    mat.base_color_texture is not None
                    and "use_base_color_texture" not in self._disabled_flags
                )
                mask = [
                    float(mat.base_color[3]),
                    float(mat.alpha_cutoff),
                    float(mapped),
                ]
            wanted = {"shadow_alpha": mask}
        else:
            wanted = {
                name: value
                for name, value in self.material.uniforms.items()
                if value is not None
            }
            for name in self._disabled_flags:
                wanted[name] = 0

        if self.wind_mask is not None:
            # RGB attributes supply a default alpha of one in GL. Only an
            # authored fourth component may drive displacement.
            response = [0.0, 0.0]
            if self.wind_mask:
                mat = self.material
                response = [float(mat.wind_strength), float(mat.bend_strength)]
            wanted["wind_response"] = response

        for name in list(self.uniforms):
            if name not in wanted:
                uniform = self.uniforms.pop(name)
                self.remove(uniform)

        for name, value in wanted.items():
            uniform = self.uniforms.get(name)

            if uniform is None:
                uniform = BindUniform(
                    name,
                    value,
                )

                self.uniforms[name] = uniform
                self.add(uniform)

                continue

            uniform.sync(value)

    def set_material(
        self,
        material: Material,
    ) -> None:
        self.sync(
            material=material,
        )


# =================================== #
# Bind Object ID
# =================================== #


class BindObjectId(InstructionGroup):
    def __init__(
        self,
        *,
        render_id: int,
        uniform: str,
    ) -> None:
        super().__init__()

        self.render_id = render_id
        self.uniform = uniform

        self.state = BindUniform(
            uniform,
            self.encode(render_id),
        )

        self.add(self.state)

    @staticmethod
    def encode(
        render_id: int,
    ) -> list[float]:
        r = (render_id >> 16) & 0xFF
        g = (render_id >> 8) & 0xFF
        b = render_id & 0xFF

        return [
            r / 255.0,
            g / 255.0,
            b / 255.0,
            1.0,
        ]

    def sync(
        self,
        *,
        render_id: int | None = None,
    ) -> None:
        if render_id is not None:
            self.render_id = render_id

        self.state.sync(
            self.encode(self.render_id),
        )


# =================================== #
# Bind Texture
# =================================== #


class BindTextureCallback(Callback):
    def __init__(
        self,
        *,
        texture: Texture2D | TextureCube,
        slot: int,
        **kwargs: Any,
    ) -> None:
        self.texture = texture
        self.slot = int(slot)

        super().__init__(
            self.apply,
            **kwargs,
        )

    def sync(
        self,
        *,
        texture: Texture2D | TextureCube | None = None,
        slot: int | None = None,
    ) -> None:
        if texture is not None:
            self.texture = texture

        if slot is not None:
            self.slot = int(slot)

        self.ask_update()

    def apply(
        self,
        *_: Any,
    ) -> None:
        self.texture.bind_to(
            self.slot,
        )

        GL.active_texture(
            0,
        )


class BindTexture(InstructionGroup):
    def __init__(
        self,
        *,
        uniform: str,
        texture: Texture2D | TextureCube,
        slot: int,
    ) -> None:
        super().__init__()

        self.uniform = uniform

        self.bind_callback = BindTextureCallback(
            texture=texture,
            slot=slot,
        )

        self.sampler = BindUniform(
            uniform,
            int(slot),
        )

        self.add(
            self.bind_callback,
        )

        self.add(
            self.sampler,
        )

    @property
    def texture(
        self,
    ) -> Texture2D | TextureCube:
        return self.bind_callback.texture

    @texture.setter
    def texture(
        self,
        texture: Texture2D | TextureCube,
    ) -> None:
        self.bind_callback.sync(
            texture=texture,
        )

    @property
    def slot(
        self,
    ) -> int:
        return self.bind_callback.slot

    @slot.setter
    def slot(
        self,
        slot: int,
    ) -> None:
        slot = int(slot)

        self.bind_callback.sync(
            slot=slot,
        )

        self.sampler.sync(
            slot,
        )

    def sync(
        self,
        *,
        texture: Texture2D | TextureCube | None = None,
        slot: int | None = None,
    ) -> None:
        if texture is not None:
            self.texture = texture

        if slot is not None:
            self.slot = slot



