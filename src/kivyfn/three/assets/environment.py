"""Bake linear environment lighting into one GLES2-compatible RGBA8 atlas."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from kivyfn.three.images import ImageLoader
from PIL import Image as PillowImage


def _resize(rgb, width):
    if rgb.shape[1] == width:
        return rgb
    # Resample in linear space. Pillow's F mode preserves values above one.
    size = width, width // 2
    method = PillowImage.Resampling.BOX
    if width > rgb.shape[1]:
        method = PillowImage.Resampling.BILINEAR
    channels = []
    for plane in rgb.transpose(2, 0, 1):
        image = PillowImage.fromarray(plane)
        channels.append(np.asarray(image.resize(size, method)))
    return np.stack(channels, axis=-1)


def _linear_rgb(data):
    if data.ndim != 3 or data.shape[2] not in (3, 4):
        raise ValueError("Expected an RGB or RGBA panorama.")
    height, width = data.shape[:2]
    if not height or width != 2 * height:
        raise ValueError("Expected a 2:1 equirectangular panorama.")
    data = data[..., :3]
    if data.dtype == np.uint8:
        # Decode via a byte lookup to avoid several large float temporaries.
        c = np.arange(256, dtype=np.float32) / 255
        lut = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        return lut[data]
    if not np.issubdtype(data.dtype, np.floating):
        raise TypeError("Expected uint8 sRGB or floating-point linear RGB.")
    if not np.isfinite(data).all() or data.min() < 0 or data.max() > 65504:
        raise ValueError("Radiance must be finite and in [0, 65504].")
    return data.astype(np.float32, copy=False)


def _filter(rgb, roughness):
    """Convolve latitude rings with the GGX lobe for V = N.

    For a given pair of latitudes the kernel only depends on the longitude
    difference. Circular convolution handles the seam exactly. Weight each
    input ring by its solid angle and normalize to preserve constant light.
    At roughness one the normalized kernel is Lambertian irradiance / pi.
    """
    h, w = rgb.shape[:2]
    lat = (np.arange(h, dtype=np.float32) + 0.5) * (np.pi / h)
    radius = np.sin(lat)
    y = np.cos(lat)
    lon = np.arange(w, dtype=np.float32) * (2 * np.pi / w)
    ring = radius[:, None] * np.cos(lon)
    spectrum = np.fft.rfft(rgb, axis=1)
    result = np.empty_like(rgb)
    a2 = roughness**4
    for start in range(0, h, 8):
        rows = slice(start, start + 8)
        nl = radius[rows, None, None] * ring
        nl += y[rows, None, None] * y[:, None]
        # N.H squared = (1 + N.L) / 2. Constants cancel on normalization.
        denom = 0.5 * ((1 - nl) + a2 * (1 + nl))
        weights = np.maximum(nl, 0) * radius[:, None] / (denom * denom)
        weights /= weights.sum(axis=(1, 2), keepdims=True)
        kernel = np.fft.rfft(weights, axis=2).real
        sums = np.einsum("ijk,jkc->ikc", kernel, spectrum)
        result[rows] = np.fft.irfft(sums, n=w, axis=1)
    return np.maximum(result, 0)


@lru_cache(maxsize=4)
def _brdf(width):
    """Integrate scale and bias of Schlick Fresnel over GGX half vectors."""
    # A golden-angle spiral avoids seams between sample strata.
    samples = np.arange(256, dtype=np.float32) + 0.5
    phi = (np.pi * (3 - np.sqrt(5.0))) * samples
    u = samples / len(samples)
    nv = (np.arange(width, dtype=np.float32)[:, None] + 0.5) / width
    vx = np.sqrt(1 - nv * nv)
    out = np.zeros((width // 2, width, 3), np.uint8)
    for row in range(len(out)):
        a2 = ((row + 0.5) / len(out)) ** 4
        nh = np.sqrt((1 - u) / (1 - u + a2 * u))
        hx = np.sqrt(1 - nh * nh) * np.cos(phi)
        vh = np.maximum(vx * hx + nv * nh, 0)
        nl = np.maximum(2 * nh * vh - nv, 0)
        # Height-correlated Smith visibility, divided by the GGX sample PDF.
        gv = nl * np.sqrt(nv * nv * (1 - a2) + a2)
        gl = nv * np.sqrt(nl * nl * (1 - a2) + a2)
        weight = (2 * nl * vh) / (nh * (gv + gl))
        bias = weight * (1 - vh) ** 5
        terms = np.stack(((weight - bias).mean(1), bias.mean(1)), axis=1)
        out[row, :, :2] = np.rint(255 * np.clip(terms, 0, 1))
    return out


def _atlas(rgb, width):
    # One sharp panorama above five filtered panoramas and a BRDF lookup.
    # Each tile has its own border so linear filtering never reads a neighbor.
    half = width // 2
    tile_w, tile_h = half + 2, half // 2 + 2
    out = np.zeros((half + 2 + 3 * tile_h, 2 * tile_w, 4), np.uint8)
    out[..., 3] = 255
    sharp = _resize(rgb, width)
    peak = max(float(sharp.max()), 1.0)

    def write(image, x, y):
        h, w = image.shape[:2]
        tile = out[y : y + h + 2, x : x + w + 2, :3]
        tile[1:-1, 1:-1] = np.rint(255 * np.sqrt(np.clip(image / peak, 0, 1)))
        tile[:, 0] = tile[:, -2]
        tile[:, -1] = tile[:, 1]
        tile[0], tile[-1] = tile[1], tile[-2]

    write(sharp, 0, 0)
    source = _resize(sharp, half)
    for index in range(5):
        # Broad lobes are band limited. Bound their cost at high resolutions.
        if index == 1 and half > 128:
            source = _resize(sharp, 128)
        layer = _filter(source, (index + 1) / 5)
        x = index % 2 * tile_w
        y = half + 2 + index // 2 * tile_h
        write(_resize(layer, half), x, y)
    lookup = _brdf(min(half, 64))
    if half > 64:
        image = PillowImage.fromarray(lookup)
        lookup = np.asarray(image.resize((half, half // 2)))
    pad = ((1, 1), (1, 1), (0, 0))
    out[-tile_h:, tile_w:, :3] = np.pad(lookup, pad, "edge")
    return out, peak


@dataclass(frozen=True, slots=True, init=False, eq=False)
class EnvironmentMap:
    """Reusable lighting baked from a 2:1 panorama, with north at the top.

    Pass an H x W x 3 or H x W x 4 array. Byte colors are sRGB, floats are
    linear radiance. Alpha is ignored. Preparation uses no OpenGL calls.
    Attach the result to a PBR screen stage with stage.set_environment().
    """

    size: tuple[int, int]
    resolution: int
    _atlas_size: tuple[int, int] = field(repr=False)
    _peak: float = field(repr=False)
    _pixels: bytes = field(repr=False)

    def __init__(self, panorama: np.ndarray, *, resolution: int = 256):
        widths = (32, 64, 128, 256, 512)
        if type(resolution) is not int or resolution not in widths:
            raise ValueError("Use a power-of-two resolution from 32 to 512.")
        rgb = _linear_rgb(np.asarray(panorama))
        atlas, peak = _atlas(rgb, resolution)
        object.__setattr__(self, "size", rgb.shape[1::-1])
        object.__setattr__(self, "resolution", resolution)
        object.__setattr__(self, "_atlas_size", atlas.shape[1::-1])
        object.__setattr__(self, "_peak", peak)
        object.__setattr__(self, "_pixels", atlas.tobytes())

    @classmethod
    def from_source(cls, path: str | Path, *, resolution: int = 256):
        """Load an sRGB panorama using the engine's standard image loader."""
        image = ImageLoader.from_source(path)
        data = np.frombuffer(image.pixels, np.uint8)
        rgba = data.reshape(image.height, image.width, image.channels)
        return cls(rgba, resolution=resolution)
