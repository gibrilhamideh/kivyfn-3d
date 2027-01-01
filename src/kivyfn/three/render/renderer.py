# kivyfn/three/render/renderer.py

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from kivy.clock import Clock
from kivy.event import EventDispatcher
from kivy.graphics import InstructionGroup

from kivyfn.three.assets.instanced_mesh import InstancedMesh3D, InstanceGroup
from kivyfn.three.assets.object3d import Object3D
from kivyfn.three.assets.particles import ParticleEmitter3D
from kivyfn.three.graph.static_batch import StaticBatch3D
from kivyfn.three.lights.limits import LightLimits
from kivyfn.three.lights.manager import LightManager
from kivyfn.three.render.instances import RenderInstanceManager
from kivyfn.three.render.post_processing import post_process_passes
from kivyfn.three.render.registry import (
    RenderMembershipRegistry,
    RenderObjectRegistry,
)
from kivyfn.three.render.skinning import SkinShader
from kivyfn.three.render.stages import RenderStageManager
from kivyfn.three.render.static_batch import StaticBatchManager
from kivyfn.three.skinning.skinned_mesh import SkinnedMesh3D
from kivyfn.three.skinning.skinned_model import SkinnedModel3D
from kivyfn.three.types import LightSource, RenderableObject, SceneObject

if TYPE_CHECKING:
    from kivyfn.three.render.binder import RenderBindingRecord
    from kivyfn.three.render.stage import RenderStage
    from kivyfn.three.scene.scene import Scene


@dataclass(slots=True)
class RenderCommand:
    op: Literal["render", "remove", "retag"]
    node: SceneObject
    old_tags: set[str] | None = None
    new_tags: set[str] | None = None
    removed: tuple[SceneObject, ...] = ()


@dataclass(frozen=True, slots=True)
class RenderStats:
    """Estimated scene workload for one draw of the current stage layout."""

    passes: int
    visible_instances: int
    estimated_draw_calls: int
    triangles: int
    culled_instances: int = 0
    lod_instances: tuple[int, ...] = ()
    lod_triangles: tuple[int, ...] = ()
    lod_transitions: int = 0


class Renderer(EventDispatcher):

    def __init__(
        self,
        scene: Scene,
        canvas: InstructionGroup,
        *,
        max_directional_lights: int,
        max_point_lights: int,
        max_spot_lights: int,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.scene = scene
        self.canvas = canvas

        self.stages = RenderStageManager()
        self.objects = RenderObjectRegistry()
        self.memberships = RenderMembershipRegistry()
        self.instances = RenderInstanceManager()
        self._batches = StaticBatchManager(self.instances)
        self._emitters: dict[int, ParticleEmitter3D] = {}

        self.lights = LightManager(
            renderer=self,
            limits=LightLimits(
                directional=max_directional_lights,
                point=max_point_lights,
                spot=max_spot_lights,
            ),
        )


        self.hidden: set[str] = set()

        self._lifecycle_queue: deque[RenderCommand] = deque()
        self._transform_queue: set[int] = set()
        self._material_queue: set[int] = set()
        self._visibility_queue: set[int] = set()
        self._morph_queue: set[int] = set()
        self._instance_queue: set[int] = set()
        self._skinned_model_queue: set[int] = set()
        self._skinned_mesh_queue: set[int] = set()

        self._flush_scheduled = False
        self._trigger_dirty = Clock.create_trigger(self.flush, -1)


    def __repr__(self) -> str:
        return (
            "Renderer("
            f"stages={len(self.stages)}, "
            f"objects={len(self.objects)}, "
            ")"
        )

    def get_stats(self, stage_name: str | None = None) -> RenderStats:
        """Inspect the last flushed state without scheduling or drawing.

        Count source objects and visible mesh copies per stage, even when
        they share a draw. Count a copy once across cubemap faces, but
        estimate draws and triangles for each face separately. Manually
        hidden copies do not contribute to culled_instances.
        lod_instances counts models once at their dominant level.
        lod_transitions counts models submitted to two levels per stage.
        lod_triangles includes every submitted part on every face.
        Each post-process pass adds one draw and two triangles.
        Particles reflect the latest draw and count two triangles per quad.
        Custom instructions and Kivy UI are excluded.
        This walks the live bindings only when requested.
        """
        registry = self.stages.registry
        if stage_name is None:
            stages = registry.stages.values()
        else:
            stages = (registry.require(stage_name),)

        passes = visible = draws = triangles = culled = transitions = 0
        lod_instances = []
        lod_triangles = []
        seen = set()
        for stage in stages:
            if stage.name in self.hidden:
                continue
            count = stage.target.frame_count
            effects = post_process_passes(stage.post_processing)
            passes += count + effects
            draws += effects
            triangles += effects * 2
            if self._emitters:
                particles = stage.particle_stats
                visible += particles.visible
                triangles += 2 * particles.visible
                draws += particles.draw_calls
                culled += particles.culled
            bindings = self.instances.instances_of(stage_name=stage.name)
            attached = set(stage.target.render_group.children)
            ordinary = (
                (instance, 1)
                for instance in bindings.values()
                if instance.visible and instance.group in attached
            )
            batched = self._batches.draws(stage, attached)
            for instance, sources in chain(ordinary, batched):
                geometry = instance.geometry
                indices = geometry.index_count
                if instance.instanced is not None:
                    draw = instance.instanced
                    shown, skipped, calls, rows = draw.counts()
                    visible += shown
                    culled += skipped
                    draws += calls
                    elements = indices or geometry.vertex_count
                    submitted = rows * (elements // 3)
                    triangles += submitted
                    level = draw.source.lod_level
                    if level is not None:
                        group = draw.source.instance_owner
                        while len(lod_instances) < group.level_count:
                            lod_instances.append(0)
                            lod_triangles.append(0)
                        key = draw.visibility, level
                        if draw.visibility not in seen:
                            transitions += draw.visibility.transitions
                            seen.add(draw.visibility)
                        if shown and key not in seen:
                            lod_instances[level] += shown
                            seen.add(key)
                        lod_triangles[level] += submitted
                    continue
                visible += sources
                if not indices:
                    continue
                draws += count
                if geometry.mode == "triangles":
                    triangles += count * (indices // 3)
                elif geometry.mode in ("triangle_strip", "triangle_fan"):
                    triangles += count * max(0, indices - 2)

        return RenderStats(
            passes,
            visible,
            draws,
            triangles,
            culled,
            tuple(lod_instances),
            tuple(lod_triangles),
            transitions,
        )

    # =================================== #
    # Contexts
    # =================================== #

    def _add_stage(self, build, options) -> RenderStage:
        shader = options["shader"]
        if isinstance(shader, SkinShader) and shader.max_joints:
            shader.require_capacity()
        stage = build(scene=self.scene, **options)
        self.canvas.add(stage.target)
        try:
            self.add_stage_memberships(stage)
        except Exception:
            # A late stage can encounter a larger palette than it supports.
            # Leave the scene usable if the caller chooses a different limit.
            self.remove_stage(stage.name)
            if (camera := options.get("camera")) is not None:
                camera.detach(stage.view)
            if not stage.is_screen and options.get("texture") is None:
                stage.target.texture.delete()
            raise
        return stage

    def create_screen_stage(self, **kwargs) -> RenderStage:
        return self._add_stage(self.stages.create_screen_stage, kwargs)

    def create_texture_2d_stage(self, **kwargs) -> RenderStage:
        return self._add_stage(self.stages.create_texture_2d_stage, kwargs)

    def create_texture_cube_stage(self, **kwargs) -> RenderStage:
        return self._add_stage(self.stages.create_texture_cube_stage, kwargs)

    def attach_output(
        self,
        **kwargs,
    ) -> RenderBindingRecord | list[RenderBindingRecord]:
        return self.stages.attach_output(**kwargs)


    # =================================== #
    # Stage Visibility / Destruction
    # =================================== #

    def hide_stage(
        self,
        stage_name: str,
    ) -> None:
        if stage_name in self.hidden:
            return

        stage = self.stages.registry.require(stage_name)

        if stage.is_screen:
            for effect in (stage.shadow_map, stage.reflection):
                if effect is not None:
                    self.hide_stage(effect.stage.name)
        self.canvas.remove(stage.target)
        self.hidden.add(stage_name)

    def show_stage(
        self,
        stage_name: str,
    ) -> None:
        if stage_name not in self.hidden:
            return

        stage = self.stages.registry.require(stage_name)

        effects = stage.shadow_map, stage.reflection
        if stage.is_texture_2d and any(effects):
            self.canvas.insert(0, stage.target)
        else:
            for effect in effects:
                if effect is not None:
                    self.show_stage(effect.stage.name)
            self.canvas.add(stage.target)
        self.hidden.remove(stage_name)

    def remove_stage(
        self,
        stage_name: str,
    ) -> None:
        stage = self.stages.registry.require(stage_name)

        for effect in (stage.shadow_map, stage.reflection):
            if effect is not None:
                effect.close()
                if stage.is_texture_2d:
                    return

        self.scene.overlays.clear_stage(stage.name)

        self.remove_stage_memberships(stage)

        if stage.name not in self.hidden:
            self.canvas.remove(stage.target)

        self.hidden.discard(stage.name)

        removed = self.stages.remove(stage.name)
        removed.delete()

    # =================================== #
    # Dirty Queue
    # =================================== #

    def queue_particles(self, emitter: ParticleEmitter3D) -> None:
        """Invalidate matching screens without rebuilding mesh bindings."""
        for name in self.memberships.stages_of(emitter):
            self.stages.registry.require(name).ask_update()

    def queue_render(
        self,
        node: SceneObject,
    ) -> None:
        self._lifecycle_queue.append(
            RenderCommand(
                op="render",
                node=node,
            )
        )
        self._wake()

    def queue_remove(
        self,
        node: SceneObject,
    ) -> None:
        self._lifecycle_queue.append(
            RenderCommand(
                op="remove",
                node=node,
                # Detached subtrees can be edited before the next flush.
                removed=tuple(node.walk()),
            )
        )
        self._wake()

    def queue_retag(
        self,
        node: SceneObject,
        old_tags: set[str],
        new_tags: set[str],
    ) -> None:
        self._lifecycle_queue.append(
            RenderCommand(
                op="retag",
                node=node,
                old_tags=set(old_tags),
                new_tags=set(new_tags),
            )
        )
        self._wake()

    def queue_transform(
        self,
        node: SceneObject,
    ) -> None:
        self._transform_queue.add(id(node))
        self._wake()


    def queue_skinned_model(
        self,
        skinned_model: SkinnedModel3D,
    ) -> None:
        self._skinned_model_queue.add(
            id(skinned_model),
        )
        self._wake()

    def queue_skinned_mesh(
        self,
        skinned_mesh: SkinnedMesh3D,
    ) -> None:
        self._skinned_mesh_queue.add(
            id(skinned_mesh),
        )
        self._wake()

    def queue_morph(
        self,
        object3d: Object3D,
    ) -> None:
        if isinstance(object3d.parent, StaticBatch3D):
            self._morph_queue.add(id(object3d))
            self._wake()

    def queue_instances(self, mesh: InstanceGroup) -> None:
        self._instance_queue.add(id(mesh))
        self._wake()

    def queue_static_batch(self, batch: StaticBatch3D) -> None:
        self._batches.pending.add(batch)
        self._wake()

    def queue_material(
        self,
        object3d: Object3D,
    ) -> None:
        self._material_queue.add(id(object3d))
        self._wake()

    def queue_visibility(
        self,
        node: SceneObject,
    ) -> None:
        self._visibility_queue.add(id(node))
        self._wake()

    # =================================== #
    # Flush Queue
    # =================================== #
    def flush(
        self,
        *_,
    ) -> None:

        self._flush_scheduled = False

        self.flush_lifecycle()
        self.flush_transform()
        if self._instance_queue:
            dirty, self._instance_queue = self._instance_queue, set()
            for object_id in dirty:
                group = self.scene.registry.get_by_id(object_id)
                if isinstance(group, InstanceGroup):
                    group._commit_instances()
                    self.scene.overlays.invalidate_bounds(group)
        self.flush_skinned_models()
        self.flush_skinned_meshes()
        if self._morph_queue:
            self.flush_morph()
        if self._batches.pending:
            self._batches.refresh(self.scene.registry)
        self.flush_material()
        self.flush_visibility()
        self._batches.flush()


    def flush_lifecycle(
        self,
    ) -> None:
        dirty = False

        while self._lifecycle_queue:
            command = self._lifecycle_queue.popleft()

            if command.op != "remove" and command.node.scene is not self.scene:
                continue

            if command.op == "render":
                dirty = True
                self.render(command.node)

            elif command.op == "remove":
                dirty = True
                self._remove_nodes(command.removed)

            elif command.op == "retag":
                if command.old_tags is None:
                    raise RuntimeError("Missing old_tags for retag command.")

                if command.new_tags is None:
                    raise RuntimeError("Missing new_tags for retag command.")

                self.retag(
                    command.node,
                    command.old_tags,
                    command.new_tags,
                )

        if dirty:
            self.scene.registry.rebuild_graph()

    def flush_transform(
        self,
    ) -> None:
        dirty_ids = self._transform_queue

        if not dirty_ids:
            return

        self._transform_queue = set()

        affected = self.scene.registry.affected_by(dirty_ids)
        sync_matrix = self.sync_matrix
        get_object = self.objects.get
        overlays = self.scene.overlays
        dirty_objects: list[Object3D] = []
        dirty_lights: list[LightSource] = []
        batches = self._batches if self._batches.slots else None

        # Each node occurs once. Finish all world matrices before updating
        # any bindings that can read other nodes or trigger callbacks.
        for node in affected:
            node._world_matrix_dirty = True
            sync_matrix(node)
            if overlays.has_target(node):
                overlays.mark_target_dirty(node)

            node_id = id(node)
            obj = get_object(node_id)
            if obj is not None:
                dirty_objects.append(obj)
                if batches and node_id in dirty_ids:
                    batches.changed(obj)
            elif isinstance(node, ParticleEmitter3D):
                self.queue_particles(node)
            elif batches and isinstance(node, StaticBatch3D):
                batches.moved(node)
            elif node.is_skinned_model:
                model = cast(SkinnedModel3D, node)
                model.mark_bones_dirty(queue=False)
                self._skinned_model_queue.add(node_id)
            elif node.is_light:
                dirty_lights.append(cast(LightSource, node))

        sync_transform = self.instances.sync_transform
        for obj in dirty_objects:
            sync_transform(obj)
            if obj.is_skinned_mesh:
                self._skinned_mesh_queue.add(id(obj))

        for light in dirty_lights:
            self.lights.on_transform_dirty(light)

    def flush_skinned_models(
        self,
    ) -> None:
        dirty_ids = self._skinned_model_queue

        if not dirty_ids:
            return

        self._skinned_model_queue = set()

        registry = self.scene.registry

        for model_id in dirty_ids:
            node = registry.get_by_id(model_id)

            if node is None:
                continue

            if not node.is_skinned_model:
                continue

            model = cast(SkinnedModel3D, node)
            model.sync_skin()
            for mesh in model.iter_skinned_meshes():
                self._skinned_mesh_queue.add(
                    id(mesh),
                )

    def flush_skinned_meshes(
        self,
    ) -> None:
        dirty_ids = self._skinned_mesh_queue

        if not dirty_ids:
            return

        self._skinned_mesh_queue = set()

        objects = self.objects
        instances = self.instances

        for mesh_id in dirty_ids:
            object3d = objects.get(
                mesh_id,
            )

            if object3d is None:
                continue

            mesh = cast(SkinnedMesh3D, object3d)
            mesh.sync_skin_palette()
            instances.sync_skin(
                mesh,
            )

    def flush_morph(self) -> None:
        dirty, self._morph_queue = self._morph_queue, set()
        for object_id in dirty:
            obj = self.objects.get(object_id)
            if obj is not None:
                self.instances.sync_morph(obj)
                self._batches.changed(obj)

    def flush_material(
        self,
    ) -> None:
        dirty_ids = self._material_queue

        if not dirty_ids:
            return

        self._material_queue = set()

        objects = self.objects
        instances = self.instances

        for object_id in dirty_ids:
            object3d = objects.get(object_id)

            if object3d is None:
                continue

            instances.sync_material(object3d)
            self._batches.material_changed(object3d)

    def flush_visibility(
        self,
    ) -> None:
        dirty_ids = self._visibility_queue

        if not dirty_ids:
            return

        self._visibility_queue = set()

        overlays = self.scene.overlays
        for node in self.scene.registry.affected_by(dirty_ids):
            if overlays.has_target(node):
                overlays.mark_target_dirty(node)

            obj = self.objects.get(id(node))
            if obj is not None:
                self.instances.sync_visibility(obj)
                self._batches.changed(obj)
            elif isinstance(node, ParticleEmitter3D):
                self.queue_particles(node)
            elif node.is_light:
                self.lights.on_visibility_dirty(cast(LightSource, node))

    # =================================== #
    # Lifecycle Sync
    # =================================== #
    def render(
        self,
        node: SceneObject,
    ) -> None:
        registry = self.scene.registry

        # A queued branch will be initialized once its parents are current.
        pending_transform = id(node) in self._transform_queue
        pending_visibility = id(node) in self._visibility_queue

        for child in node.walk():
            child_id = id(child)

            if registry.get_by_id(child_id) is not None:
                continue

            registry.register(child)

            if child.is_light:
                light = cast(LightSource, child)
                self.lights.attach(light)
                continue

            if isinstance(child, ParticleEmitter3D):
                self._emitters[child_id] = child
                for name in self.stages_for_tags(child.tags):
                    stage = self.stages.registry.require(name)
                    self._add_emitter(child, stage)
                continue

            if not child.is_renderable:
                continue

            object3d = cast(RenderableObject, child)

            self.objects.register(object3d)
            if isinstance(object3d, InstancedMesh3D):
                self._instance_queue.add(id(object3d.instance_owner))

            tags = self.objects.tags_of(object3d)
            desired_stages = self.stages_for_tags(tags)
            current_stages = self.memberships.stages_of(object3d)

            for stage_name in current_stages - desired_stages:
                self.remove_membership(
                    object3d,
                    stage_name,
                )

            for stage_name in desired_stages - current_stages:
                self.add_membership(
                    object3d,
                    stage_name,
                )

            if not pending_transform:
                self.instances.sync_transform(object3d)
            self.instances.sync_morph(object3d)
            if not pending_visibility:
                self.instances.sync_visibility(object3d)

            if object3d.is_skinned_mesh:
                self._skinned_mesh_queue.add(
                    child_id,
                )

    def remove(
        self,
        node: SceneObject,
    ) -> None:
        self._remove_nodes(node.walk())

    def _remove_nodes(self, nodes: Iterable[SceneObject]) -> None:
        registry = self.scene.registry

        for child in nodes:
            child_id = id(child)

            if registry.get_by_id(child_id) is None:
                continue

            if child.is_light:
                light = cast(LightSource, child)
                self.lights.detach(light)

            elif isinstance(child, ParticleEmitter3D):
                self._emitters.pop(child_id, None)
                for name in self.memberships.clear(child):
                    self.stages.registry.require(name)._remove_emitter(child)

            elif child.is_renderable:
                object3d = cast(RenderableObject, child)

                active_stages = set(
                    self.memberships.stages_of(object3d)
                )

                for stage_name in active_stages:
                    self.remove_membership(
                        object3d,
                        stage_name,
                    )

                self.objects.unregister(object3d)

            registry.unregister(child)

    def retag(
        self,
        node: SceneObject,
        old_tags: set[str],
        new_tags: set[str],
    ) -> None:
        # Tags belong to the object. Descendants keep their own memberships.
        obj = self.objects.get(id(node))
        if obj is None:
            # A pending attachment reads the latest tags at registration.
            return

        current_tags = self.objects.tags_of(obj)
        if current_tags == new_tags:
            return

        for tag in current_tags - new_tags:
            self.objects.untag(obj, tag)
        for tag in new_tags - current_tags:
            self.objects.tag(obj, tag)

        current = self.memberships.stages_of(obj)
        desired = self.stages_for_tags(new_tags)
        for stage_name in current - desired:
            self.remove_membership(obj, stage_name)

        added = desired - current
        if not added:
            return

        for stage_name in added:
            self.add_membership(obj, stage_name)

        if id(obj) not in self._transform_queue:
            self.instances.sync_transform(obj)
        self.instances.sync_morph(obj)
        if id(obj) not in self._visibility_queue:
            self.instances.sync_visibility(obj)

    def add_membership(
        self,
        object3d: RenderableObject,
        stage_name: str,
    ) -> None:
        stage = self.stages.registry.get(stage_name)
        if stage is None:
            return

        if not self._batches.add(object3d, stage):
            self.instances.create(object3d, stage)
        self.memberships.register(object3d, stage_name)

    def remove_membership(
        self,
        object3d: RenderableObject,
        stage_name: str,
    ) -> None:
        stage = self.stages.registry.get(stage_name)
        if stage is not None and not self._batches.remove(object3d, stage):
            self.instances.remove(object3d, stage)

        self.memberships.unregister(object3d, stage_name)

    # =================================== #
    # Stage Sync
    # =================================== #

    def _add_emitter(
        self, emitter: ParticleEmitter3D, stage: RenderStage
    ) -> None:
        if stage.is_screen and not stage.use_render_id:
            stage._add_emitter(emitter)
            self.memberships.register(emitter, stage.name)

    def add_stage_memberships(
        self,
        stage: RenderStage,
    ) -> None:
        tags = self.stages.registry.tags_of(stage.name)
        for emitter in self._emitters.values():
            if not tags.isdisjoint(emitter.tags):
                self._add_emitter(emitter, stage)

        for tag in tags:
            for object3d in self.objects.objects_of(tag):

                tags = self.objects.tags_of(object3d)

                desired_stages = self.stages_for_tags(tags)
                current_stages = self.memberships.stages_of(object3d)

                for stage_name in current_stages - desired_stages:
                    self.remove_membership(object3d, stage_name)

                for stage_name in desired_stages - current_stages:
                    self.add_membership(object3d, stage_name)

                self.instances.sync_transform(object3d)
                self.instances.sync_morph(object3d)
                self.instances.sync_visibility(object3d)

        self._batches.flush()

    def remove_stage_memberships(
        self,
        stage: RenderStage,
    ) -> None:
        object_ids = self.memberships.memberships_of(stage.name)

        for object_id in object_ids:
            if (emitter := self._emitters.get(object_id)) is not None:
                self.memberships.unregister(emitter, stage.name)
                stage._remove_emitter(emitter)
                continue
            object3d = self.objects.get(object_id)
            if object3d is None:
                continue

            self.remove_membership(object3d, stage.name)


    # =================================== #
    # Matching
    # =================================== #

    def stages_for_tags(
        self,
        object_tags: set[str],
    ) -> set[str]:
        stage_names: set[str] = set()

        for tag in object_tags:
            for stage in self.stages.registry.stages_of(tag):
                stage_names.add(stage.name)

        return stage_names

    # =================================== #
    # Matching
    # =================================== #
    def sync_matrix(
        self,
        node: SceneObject,
    ) -> None:
        if node._local_matrix_dirty:
            origin = node.origin

            if origin.is_zero():
                node._local_matrix.set_from(
                    node.transform.matrix,
                )
            else:
                node.transform.set_matrix(
                    node._local_matrix,
                    origin=origin,
                )

            node._local_matrix_dirty = False

        if not node._world_matrix_dirty:
            return

        parent = node.parent
        if parent is None:
            node._world_matrix.set_from(
                node._local_matrix,
            )
        else:
            np.matmul(
                parent._world_matrix.values,
                node._local_matrix.values,
                out=node._world_matrix.values,
            )

        node._world_matrix_dirty = False

    # =================================== #
    # Helpers
    # =================================== #
    def _wake(self) -> None:
        if self._flush_scheduled:
            return

        self._flush_scheduled = True
        self._trigger_dirty()

