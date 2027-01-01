"""Bake spatially varying diffuse light into a single linear RGBA8 atlas."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from numbers import Integral

import numpy as np


def _array(data):
    values = np.asarray(data)
    if values.dtype.kind not in "iuf":
        raise TypeError("Expected real numbers.")
    if not np.isfinite(values).all() or np.any(
        np.abs(values) > np.finfo(np.float32).max
    ):
        raise ValueError("Probe and patch data must fit finite floats.")
    return values.astype(np.float64, copy=False)


def _bounds(minimum, maximum):
    low, high = _array(minimum), _array(maximum)
    if low.shape != (3,) or high.shape != (3,) or np.any(low >= high):
        raise ValueError("Expected strictly increasing XYZ bounds.")
    return tuple(map(float, low)), tuple(map(float, high))


def _grid(resolution):
    sizes = tuple(resolution)
    if len(sizes) != 3 or any(
        isinstance(n, bool) or not isinstance(n, Integral) or n < 2
        for n in sizes
    ):
        raise ValueError("Use at least two probes per axis (nx, ny, nz).")
    sizes = tuple(map(int, sizes))
    if prod(sizes) > 1024 * 1024:
        raise ValueError("A volume supports up to 1,048,576 probes.")
    return sizes


def _gather(probes, positions, normals, radiance, areas):
    # Bound the temporary arrays even for large grids and many sources.
    result = np.zeros((len(probes), 6, 3))
    for start in range(0, len(positions), 1024):
        block = slice(start, start + 1024)
        centers, axes = positions[block].T, normals[block].T
        area, rgb = areas[block], radiance[block]
        count = 65536 // len(area)
        for offset in range(0, len(probes), count):
            rows = slice(offset, offset + count)
            delta = centers[:, None, :] - probes[rows].T[:, :, None]
            r2 = np.einsum("ijk,ijk->jk", delta, delta)
            # Each cosine contributes one factor of 1/r. A coincident
            # sample has no preferred direction and contributes zero.
            facing = -np.einsum("ijk,ik->jk", delta, axes)
            weight = np.maximum(facing, 0) * (area / (area + np.pi * r2))
            np.divide(weight, r2, out=weight, where=r2 > 0)
            for i, component in enumerate(delta):
                light = component * weight
                result[rows, 2 * i] += np.maximum(light, 0) @ rgb
                result[rows, 2 * i + 1] -= np.minimum(light, 0) @ rgb
    return result


@dataclass(frozen=True, slots=True, init=False, eq=False)
class IrradianceVolume:
    """Regular world-space grid of diffuse lighting at inclusive XYZ bounds.

    Supply linear RGB irradiance divided by pi, shaped (ny, nz, nx, 6, 3).
    Each probe stores the light received by surfaces facing +X, -X, +Y,
    -Y, +Z and -Z, in that order. Resolution is reported in XYZ order.
    Only the packed atlas is retained. Construction requires no GL context.
    """

    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]
    resolution: tuple[int, int, int]
    _atlas_size: tuple[int, int] = field(repr=False)
    _peak: float = field(repr=False)
    _pixels: bytes = field(repr=False)

    def __init__(self, values, *, minimum, maximum):
        low, high = _bounds(minimum, maximum)
        rgb = _array(values)
        if rgb.ndim != 5 or rgb.shape[-2:] != (6, 3):
            raise ValueError("Expected probe shape (ny, nz, nx, 6, 3).")
        ny, nz, nx = rgb.shape[:3]
        resolution = _grid((nx, ny, nz))
        peak = float(rgb.max()) or 1.0
        if rgb.min() < 0 or peak > 65504:
            raise ValueError("Probe radiance must be in [0, 65504].")
        # Six horizontal tiles, each stacking the Y slices vertically.
        atlas = np.empty((ny, nz, 6, nx, 4), np.uint8)
        atlas[..., :3] = np.rint(rgb.swapaxes(2, 3) / peak * 255)
        atlas[..., 3] = 255
        object.__setattr__(self, "minimum", low)
        object.__setattr__(self, "maximum", high)
        object.__setattr__(self, "resolution", resolution)
        object.__setattr__(self, "_atlas_size", (6 * nx, ny * nz))
        object.__setattr__(self, "_peak", peak)
        object.__setattr__(self, "_pixels", atlas.tobytes())

    @classmethod
    def bake(
        cls,
        positions,
        normals,
        radiance,
        areas,
        *,
        minimum,
        maximum,
        resolution,
    ):
        """Gather one diffuse bounce from oriented, unoccluded patches.

        Pass N x 3 world centers, outward normals and outgoing linear RGB
        radiance, plus N positive areas in squared world units. For diffuse
        reflectors use albedo times incident irradiance divided by pi.
        Each transfer uses the two positive cosines times A / (A + pi r²),
        a finite disk approximation. No visibility rays are traced.
        """
        low, high = _bounds(minimum, maximum)
        nx, ny, nz = _grid(resolution)
        centers, axes = _array(positions), _array(normals)
        rgb, area = _array(radiance), _array(areas)
        if centers.ndim != 2 or centers.shape[1] != 3 or not len(centers):
            raise ValueError("Expected one or more XYZ patch centers.")
        if axes.shape != centers.shape or rgb.shape != centers.shape:
            raise ValueError("Each patch needs an XYZ normal and RGB light.")
        if area.shape != (len(centers),) or np.any(area <= 0):
            raise ValueError("Each patch needs one positive area.")
        if rgb.min() < 0 or rgb.max() > 65504:
            raise ValueError("Patch radiance must be in [0, 65504].")
        lengths = np.linalg.norm(axes, axis=1, keepdims=True)
        if np.any(lengths == 0):
            raise ValueError("Patch normals must be nonzero.")
        x = np.linspace(low[0], high[0], nx)
        y = np.linspace(low[1], high[1], ny)
        z = np.linspace(low[2], high[2], nz)
        probes = np.empty((ny, nz, nx, 3))
        probes[..., 0] = x
        probes[..., 1] = y[:, None, None]
        probes[..., 2] = z[:, None]
        points = probes.reshape(-1, 3)
        values = _gather(points, centers, axes / lengths, rgb, area)
        return cls(values.reshape(ny, nz, nx, 6, 3), minimum=low, maximum=high)
