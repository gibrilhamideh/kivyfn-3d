# kivyfn/three/render/instances.py

from __future__ import annotations

from collections import defaultdict
from typing import overload

from kivy.event import EventDispatcher
from kivy.graphics import (
    Callback,
    InstructionGroup,
    Mesh,
)
from kivy.graphics import opengl as gl
from kivy.graphics.transformation import Matrix

from kivyfn.three.assets.geometry import Geometry
from kivyfn.three.assets.instanced_mesh import InstancedMesh3D
from kivyfn.three.assets.material import Material
from kivyfn.three.assets.object3d import Object3D
from kivyfn.three.graphics.gl.context import (
    BindGeometry,
    BindMaterial,
    BindMorph,
    BindObjectId,
    BindSkin,
    BindTexture,
    BindTransform,
)
from kivyfn.three.math.matrix import Matrix3, Matrix4
from kivyfn.three.render.skinning import SkinShader
from kivyfn.three.render.stage import RenderStage
from kivyfn.three.skinning.palette import SkinPalette
from kivyfn.three.skinning.skinned_mesh import SkinnedMesh3D


class RenderInstanceManager:
    """
    Owns render instances for object/stage pairs.

    A render instance is:

        Object3D + RenderStage -> RenderInstance

    Each instance owns the concrete Kivy graphics instruction group needed
    to render one object in one stage.

    This manager does NOT decide which objects belong to which stages.
    That belongs to Renderer and the render registries.
    """

    def __init__(
        self,
    ) -> None:
        super().__init__()

        self._instances_by_object: defaultdict[int, dict[str, RenderInstance]] = (
            defaultdict(dict)
        )
        self._instances_by_stage: defaultdict[str, dict[int, RenderInstance]] = (
            defaultdict(dict)
        )

        self._objects: dict[int, Object3D] = {}
        self._bound_objects: set[int] = set()
        self._normal_cache: dict[int, tuple[bytes, Matrix]] = {}
        self._last_normal: tuple[bytes, Matrix] | None = None

    # =================================== #
    # Lookup
    # =================================== #

    @overload
    def instances_of(
        self,
        *,
        object3d: Object3D,
        stage_name: None = None,
    ) -> dict[str, RenderInstance]:
        ...

    @overload
    def instances_of(
        self,
        *,
        object3d: None = None,
        stage_name: str,
    ) -> dict[int, RenderInstance]:
        ...

    def instances_of(
        self,
        *,
        object3d: Object3D | None = None,
        stage_name: str | None = None,
    ) -> dict[str, RenderInstance] | dict[int, RenderInstance]:
        if object3d is None and stage_name is None:
            raise ValueError(
                "instances_of() requires either 'object3d' or 'stage_name'."
            )

        if object3d is not None and stage_name is not None:
            raise ValueError(
                "instances_of() accepts either 'object3d' or 'stage_name', "
                "not both."
            )

        if object3d is not None:
            return self._instances_by_object.get(
                id(object3d),
                {},
            )

        assert stage_name is not None

        return self._instances_by_stage.get(
            stage_name,
            {},
        )

    # =================================== #
    # Create
    # =================================== #

    def create(
        self,
        object3d: Object3D,
        stage: RenderStage,
    ) -> RenderInstance:
        object_id = id(object3d)
        stage_name = stage.name

        existing = self._instances_by_object[object_id].get(
            stage_name,
        )
        if existing is not None:
            return existing

        instance = RenderInstance(
            geometry=object3d.geometry,
            material=object3d.material,
            source=object3d if isinstance(object3d, InstancedMesh3D) else None,
            render_id=object3d.require_render_id()
            if stage.use_render_id
            else None,
            stage=stage,
        )

        # A late stage or retag can create a binding while the pose is held.
        if isinstance(object3d, SkinnedMesh3D):
            palette = object3d.skin_palette
            if palette.joint_count:
                instance.sync_skin(skin_palette=palette)

        stage.add(
            instance.group,
        )

        self._objects[object_id] = object3d
        self._instances_by_object[object_id][stage_name] = instance
        self._instances_by_stage[stage_name][object_id] = instance

        return instance

    # =================================== #
    # Remove
    # =================================== #

    def remove(
        self,
        object3d: Object3D,
        stage: RenderStage | None = None,
    ) -> None:
        if stage is not None:
            self._remove_instance(
                object3d=object3d,
                stage_name=stage.name,
            )
            return

        for stage_name in list(
            self.instances_of(
                object3d=object3d,
            )
        ):
            self._remove_instance(
                object3d=object3d,
                stage_name=stage_name,
            )

    def _remove_instance(
        self,
        object3d: Object3D,
        stage_name: str,
    ) -> None:
        object_id = id(object3d)

        stage_map = self._instances_by_object.get(
            object_id,
        )
        if stage_map is None:
            return

        instance = stage_map.pop(
            stage_name,
            None,
        )
        if instance is None:
            return

        instance.stage.remove(
            instance.group,
        )
        instance.destroy()

        object_map = self._instances_by_stage.get(
            stage_name,
        )
        if object_map is not None:
            object_map.pop(
                object_id,
                None,
            )

            if not object_map:
                self._instances_by_stage.pop(
                    stage_name,
                    None,
                )

        if not stage_map:
            if self._normal_cache.pop(object_id, None) is self._last_normal:
                self._last_normal = None
            self._instances_by_object.pop(
                object_id,
                None,
            )
            self._objects.pop(
                object_id,
                None,
            )

    # =================================== #
    # Sync
    # =================================== #

    def sync_transform(
        self,
        object3d: Object3D,
    ) -> None:
        object_id = id(object3d)
        instances = self._instances_by_object.get(object_id)
        if not instances:
            return

        world = object3d.world_matrix
        # World matrices change in place. Snapshot the linear part after
        # parent composition so translations can reuse the normal matrix.
        linear = world.values[:3, :3].tobytes()
        cached = self._normal_cache.get(object_id)
        if cached is None or cached[0] != linear:
            # Treat converted values as snapshots. Reusing the same Kivy
            # Matrix lets consecutive objects skip identical normal uploads.
            cached = self._last_normal
            if cached is None or cached[0] != linear:
                cached = linear, world.to_normal().to_uniform()
                self._last_normal = cached
            self._normal_cache[object_id] = cached
        normal = cached[1]

        model = world.to_uniform()
        for instance in instances.values():
            instance.bind_transform.sync_uniforms(model, normal)
            draw = instance.instanced
            if draw is not None and draw.visibility is not None:
                draw.visibility.set_model(object3d, model)

    def sync_material(
        self,
        object3d: Object3D,
    ) -> None:
        for instance in self.instances_of(
            object3d=object3d,
        ).values():
            instance.set_material(
                object3d.material,
            )

    def sync_visibility(
        self,
        object3d: Object3D,
    ) -> None:
        for instance in self.instances_of(
            object3d=object3d,
        ).values():
            if object3d.visible_in_tree:
                instance.show()
            else:
                instance.hide()

    def sync_morph(
        self,
        object3d: Object3D,
    ) -> None:
        for instance in self.instances_of(
            object3d=object3d,
        ).values():
            instance.sync_morph(
                weights=tuple(object3d.morph_weights),
            )

    def sync_skin(
        self,
        mesh: SkinnedMesh3D,
    ) -> None:
        for instance in self.instances_of(
            object3d=mesh,
        ).values():
            instance.sync_skin(
                skin_palette=mesh.skin_palette,
            )

    # =================================== #
    # Visibility
    # =================================== #

    def show(
        self,
        object3d: Object3D,
    ) -> None:
        for instance in self.instances_of(
            object3d=object3d,
        ).values():
            instance.show()

    def hide(
        self,
        object3d: Object3D,
    ) -> None:
        for instance in self.instances_of(
            object3d=object3d,
        ).values():
            instance.hide()


class RenderInstance(EventDispatcher):
    _validated_joints = 0

    def __init__(
        self,
        *,
        geometry: Geometry,
        material: Material,
        render_id: int | None,
        stage: RenderStage,
        source: InstancedMesh3D | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.stage = stage
        self.geometry = geometry
        self.material = material
        self.render_id = render_id
        self.visible = True

        self.group = InstructionGroup()

        self.texture_group = InstructionGroup()
        self.texture_binders: dict[str, BindTexture] = {}

        self.bind_transform = BindTransform()

        self.bind_geometry = BindGeometry(
            use_tangents=geometry.has_tangents,
            # Skinning becomes active when the joint palette is available.
            use_skinning=False,
            use_colors=geometry.has_colors,
        )

        self.bind_morph = BindMorph()
        self.bind_skin = BindSkin(
            locations=stage._uniform_locations,
            flag=self.bind_geometry.use_skinning,
        )
        self._bind_material: BindMaterial | None = None
        self._two_sided = False

        self.bind_object_id: BindObjectId | None = None

        if stage.use_render_id:
            if render_id is None:
                raise ValueError(
                    f"Render stage {stage.name!r} requires render_id."
                )

            target = stage.require_target(
                "render-pass",
            )

            self.bind_object_id = BindObjectId(
                render_id=render_id,
                uniform=target.attach_as,
            )

        self.instanced = None
        if source is None:
            self.mesh = self._make_mesh(geometry)
        else:
            from .instanced import InstancedDraw

            self.instanced = InstancedDraw(source, stage)
            self.mesh = self.instanced.callback

        self.instructions = []

        if stage.use_textures:
            self._sync_texture_binders()
        self.rebuild()

    @staticmethod
    def _make_mesh(geometry: Geometry) -> Mesh:
        return Mesh(
            vertices=geometry.vertices,
            indices=geometry.indices,
            fmt=geometry.fmt,
            mode=geometry.mode,
        )

    def refresh_geometry(self, geometry: Geometry) -> None:
        """Refresh a source mesh after an explicit static batch rebuild."""
        self.geometry = geometry
        if self.instanced is None:
            self.mesh = self._make_mesh(geometry)
        else:
            self.instanced.buffers.release()
        self.bind_geometry.use_tangents.sync(int(geometry.has_tangents))
        self.bind_geometry.use_colors.sync(int(geometry.has_colors))
        wind_mask = self._wind_mask
        if self._bind_material is not None and wind_mask is not None:
            self._bind_material.wind_mask = wind_mask
            self._bind_material.sync()
        self.rebuild()
        self.stage.ask_update()

    @property
    def _wind_mask(self) -> bool | None:
        shader = self.stage.shader
        if isinstance(shader, SkinShader) and shader.wind:
            rgba = (b"v_color", 4, "float")
            return self.geometry.has_colors and rgba in self.geometry.fmt
        return None

    @property
    def bind_material(self) -> BindMaterial:
        # Depth, ID and custom passes can omit the whole material group.
        if self._bind_material is None:
            self._bind_material = BindMaterial(
                material=self.material,
                disabled_flags=self.stage.disabled_texture_flags,
                mask_only=self.stage.shader.mask_only,
                wind_mask=self._wind_mask,
            )
        return self._bind_material

    # =================================== #
    # Build
    # =================================== #

    def build_instructions(
        self,
    ) -> list:
        instructions = [
            self.bind_transform,
            self.bind_geometry,
            self.bind_morph,
            self.bind_skin,
        ]

        if self.stage.use_material:
            instructions.append(
                self.bind_material,
            )

        if self.bind_object_id is not None:
            instructions.append(
                self.bind_object_id,
            )

        if self.stage.use_textures:
            instructions.append(
                self.texture_group,
            )

        self._two_sided = self._needs_two_sides()
        if self._two_sided:
            instructions.append(Callback(self._begin_two_sides))
        instructions.append(self.mesh)
        if self._two_sided:
            instructions.append(Callback(self._end_two_sides))
        return instructions

    def _needs_two_sides(self) -> bool:
        return (
            self.stage.use_material
            and self.material.double_sided
            and not self.stage.shader.mask_only
        )

    def _begin_two_sides(self, *_):
        # A host canvas can enable face culling around a KivyFN scene.
        self._was_culling = gl.glIsEnabled(gl.GL_CULL_FACE)
        if self._was_culling:
            gl.glDisable(gl.GL_CULL_FACE)

    def _end_two_sides(self, *_):
        if self._was_culling:
            gl.glEnable(gl.GL_CULL_FACE)

    def rebuild(
        self,
    ) -> None:
        self.group.clear()
        self.instructions.clear()

        if not self.visible:
            return

        self.instructions.extend(
            self.build_instructions(),
        )

        for instruction in self.instructions:
            if instruction is not None:
                self.group.add(
                    instruction,
                )

    # =================================== #
    # Sync
    # =================================== #

    def sync_morph(
        self,
        *,
        weights: tuple[float, ...],
    ) -> None:
        self.bind_morph.sync(
            weights=weights,
        )

    def sync_skin(
        self,
        *,
        skin_palette: SkinPalette,
    ) -> None:
        count = skin_palette.joint_count
        if count and count != self._validated_joints:
            shader = self.stage.shader
            if isinstance(shader, SkinShader) and shader.max_joints:
                shader.validate_skin(self.geometry, count)
            self._validated_joints = count
        self.bind_skin.sync(data=skin_palette.bytes, count=count)

    def sync_transform(
        self,
        model_mat: Matrix4,
        normal_mat: Matrix3,
    ) -> None:
        self.bind_transform.sync(
            model_mat=model_mat,
            normal_mat=normal_mat,
        )

    def sync_uniforms(
        self,
        *_,
    ) -> None:
        if self.stage.use_material:
            self.bind_material.sync(
                material=self.material,
            )

        if self.bind_object_id is not None:
            self.bind_object_id.sync()

    def sync_textures(
        self,
        *_,
        rebuild: bool = True,
    ) -> None:
        _ = rebuild
        self._sync_texture_binders()
        if self.stage.use_material:
            self.bind_material.sync(material=self.material)

    def _sync_texture_binders(self) -> None:
        if not self.stage.use_textures:
            self.clear_texture_binders(
                rebuild=False,
            )
            return

        if self.stage.shader.mask_only and self.material.alpha_mode != "mask":
            self.clear_texture_binders(rebuild=False)
            return
        textures = self.material.textures

        for name, slot in self.stage.texture_slots.items():
            texture = textures.get(
                name,
            )

            binder = self.texture_binders.get(
                name,
            )

            if texture is None:
                if binder is not None:
                    self.texture_binders.pop(
                        name,
                    )

                    self.texture_group.remove(
                        binder,
                    )

                continue

            if binder is None:
                binder = BindTexture(
                    uniform=name,
                    texture=texture,
                    slot=slot,
                )

                self.texture_binders[name] = binder

                self.texture_group.add(
                    binder,
                )

                continue

            if binder.texture is not texture or binder.slot != slot:
                binder.sync(
                    texture=texture,
                    slot=slot,
                )

    def clear_texture_binders(
        self,
        *,
        rebuild: bool = True,
    ) -> None:
        _ = rebuild

        if not self.texture_binders:
            return

        self.texture_binders.clear()
        self.texture_group.clear()

    def set_material(
        self,
        material: Material,
    ) -> None:
        self.material = material

        if self._bind_material is not None:
            self._bind_material.set_material(material)
        if self.stage.use_textures:
            self._sync_texture_binders()
        if self._two_sided != self._needs_two_sides():
            self.rebuild()

    # =================================== #
    # Visibility
    # =================================== #

    def show(
        self,
    ) -> None:
        if self.visible:
            return

        self.visible = True
        draw = self.instanced
        if draw is not None and draw.source.lod_level is not None:
            draw.visibility.set_visible(draw.source, True)
        self.rebuild()

    def hide(
        self,
    ) -> None:
        if not self.visible:
            return

        self.visible = False
        draw = self.instanced
        if draw is not None and draw.source.lod_level is not None:
            draw.visibility.set_visible(draw.source, False)
        self.rebuild()

    # =================================== #
    # Delete
    # =================================== #

    def destroy(
        self,
    ) -> None:
        if self.instanced is not None:
            self.instanced.close()
        self.clear_texture_binders(
            rebuild=False,
        )
        self.instructions.clear()
        self.group.clear()

