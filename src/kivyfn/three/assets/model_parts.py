"""Bake a rigid blueprint into ordered, model-local instanced draws."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from kivyfn.three.assets.bake import BAKE_FIELDS, BATCH_LIMIT, bake_geometry
from kivyfn.three.assets.geometry import Geometry
from kivyfn.three.assets.instanced_mesh import validate_geometry
from kivyfn.three.assets.material import Material
from kivyfn.three.math.transform import Transform

if TYPE_CHECKING:
    from kivyfn.three.parsers.glb import GlbBlueprint, GlbScene
    from kivyfn.three.parsers.obj import ObjBlueprint


@dataclass(frozen=True, slots=True)
class ModelPart:
    """One draw, named after the first primitive in its run."""

    name: str
    geometry: Geometry
    material: Material
    tags: frozenset[str]


def _matrix(
    transform: Transform, parent: np.ndarray | None = None
) -> np.ndarray:
    if not isinstance(transform, Transform):
        raise TypeError("Expected a model node transform.")
    matrix = transform.matrix.values
    if (
        not isinstance(matrix, np.ndarray)
        or matrix.shape != (4, 4)
        or matrix.dtype.kind != "f"
        or not np.isfinite(matrix).all()
        or not np.array_equal(matrix[3], (0, 0, 0, 1))
    ):
        raise ValueError("Expected a finite affine transform.")
    if parent is not None:
        matrix = parent @ matrix
    if not np.linalg.slogdet(matrix[:3, :3])[0]:
        raise ValueError("Cannot bake a singular model transform.")
    return matrix


def _sources(
    blueprint, scene
) -> Iterator[tuple[ModelPart, np.ndarray, int | None]]:
    from kivyfn.three.parsers.obj import ObjAsset, ObjBlueprint

    if isinstance(blueprint, ObjBlueprint):
        if scene is not None:
            raise ValueError("OBJ blueprints have no scene selection.")
        for asset in blueprint.walk():
            if not isinstance(asset, ObjAsset):
                raise TypeError("Expected an OBJ asset.")
            part = ModelPart(
                asset.name,
                asset.geometry,
                asset.material,
                frozenset(asset.tags),
            )
            yield part, _matrix(asset.transform), None
        return

    from kivyfn.three.parsers.glb import GlbBlueprint, GlbNode, GlbPrimitive

    if not isinstance(blueprint, GlbBlueprint):
        raise TypeError("Expected a GlbBlueprint or ObjBlueprint.")
    selected = blueprint._resolve_scene(scene)
    targets = set()
    if blueprint.animations:
        for clip in blueprint.animations.clips.values():
            targets.update(channel.target for channel in clip.channels)

    # Match the parser's depth-first order without creating runtime nodes.
    stack = [(root, None) for root in reversed(selected.roots)]
    seen = set()
    while stack:
        node, parent = stack.pop()
        if not isinstance(node, GlbNode) or node.gltf_index in seen:
            raise ValueError("Invalid or repeated node in GLB scene.")
        seen.add(node.gltf_index)
        if node.is_skinned:
            raise ValueError(f"Cannot instance skinned node {node.name!r}.")
        if node.morph_weights:
            raise ValueError(f"Cannot bake morph weights on {node.name!r}.")
        if node.gltf_index in targets or node.name in targets:
            raise ValueError(f"Cannot instance animated node {node.name!r}.")

        matrix = _matrix(node.transform, parent)
        tags = frozenset(node.tags)
        for p in node.primitives:
            if not isinstance(p, GlbPrimitive):
                raise TypeError("Expected a GLB primitive.")
            part = ModelPart(p.name or node.name, p.geometry, p.material, tags)
            yield part, matrix, p.material_index
        stack.extend((child, matrix) for child in reversed(node.children))


def _same_material(a: Material, b: Material) -> bool:
    """The GLB parser may create separate materials for one glTF index."""
    if a.custom or b.custom or a.uniforms != b.uniforms:
        return False
    textures = b.textures
    return all(value is textures[key] for key, value in a.textures.items())


def _validate(source: ModelPart) -> None:
    g, material = source.geometry, source.material
    if not isinstance(g, Geometry) or not isinstance(material, Material):
        raise TypeError("Each model part needs geometry and a material.")
    if not isinstance(g.vertices, np.ndarray) or not isinstance(
        g.indices, np.ndarray
    ):
        raise TypeError("Model vertices and indices must be arrays.")
    if g.has_skin:
        raise ValueError("Cannot instance skinned geometry.")
    if g.has_morph_targets or g.morph_targets:
        raise ValueError("Cannot instance geometry with morph targets.")
    validate_geometry(g)
    if any(not isinstance(f, tuple) or f not in BAKE_FIELDS for f in g.fmt):
        raise ValueError("Unsupported vertex layout for model baking.")
    if not np.isfinite(g.vertices).all():
        raise ValueError("Model vertices must be finite.")


def _prepare(
    blueprint, scene, new_material: bool
) -> Iterator[tuple[ModelPart, np.ndarray]]:
    copies: dict[int, Material] = {}
    previous = previous_index = None
    for source, matrix, index in _sources(blueprint, scene):
        _validate(source)
        material = source.material
        if new_material:
            key = id(material)
            if key not in copies:
                if (
                    index is not None
                    and index == previous_index
                    and previous is not None
                    and _same_material(material, previous)
                ):
                    copies[key] = previous
                else:
                    copies[key] = material.copy()
            material = copies[key]
            previous, previous_index = material, index

        yield replace(source, material=material), matrix


def _merge(
    sources: Iterator[tuple[ModelPart, np.ndarray]],
) -> Iterator[ModelPart]:
    """Keep draw order by merging only adjacent, compatible primitives."""
    first = previous = None
    rows = count = 0
    run = []
    for part, matrix in sources:
        g = part.geometry
        key = (
            id(part.material),
            part.tags,
            tuple(g.fmt),
            g.has_tangents,
            g.has_colors,
            id(g.texture),
            bool(g.index_count),
        )
        if first is not None and (
            key != previous
            or rows + g.vertex_count > BATCH_LIMIT
            or count + g.index_count > BATCH_LIMIT
        ):
            yield replace(first, geometry=bake_geometry(run))
            run = []
        if not run:
            first, previous = part, key
            rows = count = 0
        run.append((g, matrix))
        rows += g.vertex_count
        count += g.index_count

    if first is None:
        raise ValueError("Cannot instance an empty model.")
    yield replace(first, geometry=bake_geometry(run))


def build_parts(
    blueprint: GlbBlueprint | ObjBlueprint,
    scene: int | GlbScene | None = None,
    *,
    new_material: bool = True,
) -> tuple[ModelPart, ...]:
    """Bake a selected rigid model without mutating the source blueprint."""
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            return tuple(_merge(_prepare(blueprint, scene, new_material)))
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            raise ValueError("Invalid or singular model transform.") from exc
