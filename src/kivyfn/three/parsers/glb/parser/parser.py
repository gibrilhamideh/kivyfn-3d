# kivyfn/three/parsers/glb/parser/parser.py

from __future__ import annotations

from pathlib import Path

from kivyfn.three.parsers.glb.blueprint import GlbBlueprint
from kivyfn.three.parsers.glb.parser.accessors import GlbAccessor
from kivyfn.three.parsers.glb.parser.animations import GlbAnimations
from kivyfn.three.parsers.glb.parser.context import GlbOptions
from kivyfn.three.parsers.glb.parser.geometry import GlbGeometry
from kivyfn.three.parsers.glb.parser.loader import GlbLoader
from kivyfn.three.parsers.glb.parser.materials import GlbMaterials
from kivyfn.three.parsers.glb.parser.nodes import GlbNodes
from kivyfn.three.parsers.glb.parser.registry import GlbRegistry
from kivyfn.three.parsers.glb.parser.scenes import GlbScenes
from kivyfn.three.parsers.glb.parser.skins import GlbSkins
from kivyfn.three.parsers.glb.parser.textures import GlbTextures


class GlbParser:
    @classmethod
    def parse(
        cls,
        filename: str | Path,
        *,
        flip_v: bool = False,
        flip_winding: bool = False,
        embedded_only: bool = False,
        reload_textures: bool = False,
    ) -> GlbBlueprint:
        options = GlbOptions(
            flip_v=flip_v,
            flip_winding=flip_winding,
            embedded_only=embedded_only,
            reload_textures=reload_textures,
        )

        context = GlbLoader().load(
            filename=filename,
            options=options,
        )

        accessor = GlbAccessor(
            context,
        )

        registry = GlbRegistry(
            context,
        )

        textures = GlbTextures(
            context=context,
            accessor=accessor,
        )

        materials = GlbMaterials(
            context=context,
            textures=textures,
        )

        geometry = GlbGeometry(
            context=context,
            accessor=accessor,
        )

        nodes = GlbNodes(
            context=context,
            accessor=accessor,
            registry=registry,
            geometry=geometry,
            materials=materials,
        )

        scenes = GlbScenes(
            context=context,
            nodes=nodes,
        )

        skins = GlbSkins(
            context=context,
            accessor=accessor,
        )

        animations = GlbAnimations(
            context=context,
            accessor=accessor,
        )

        try:
            scenes.load()
            scenes.finalize()

            context.blueprint.skins = skins.load()

            for skin in context.blueprint.skins:
                context.blueprint.joint_indices.update(
                    skin.joint_indices,
                )

            skins.validate()

            context.blueprint.animations = animations.load()
        except Exception:
            for texture in context.image_texture_cache.values():
                texture.delete()
            raise

        blueprint = context.blueprint
        blueprint.textures = tuple(context.image_texture_cache.values())
        return blueprint


__all__ = (
    "GlbParser",
)
