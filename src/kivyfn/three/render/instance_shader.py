"""Enable ordinary and instanced objects in the same Kivy render context."""

import re

# Three rows preserve affine TRS in 48 bytes. A divisor of one advances
# these attributes once per copy. No gl_InstanceID or GLSL 3 is needed.
_COMMON = """
#ifndef kfn_affine
#define kfn_affine
attribute vec4 kfn_row0;
attribute vec4 kfn_row1;
attribute vec4 kfn_row2;
uniform int kfn_instanced;
mat4 kfn_local() {
    return mat4(
        kfn_row0.x, kfn_row1.x, kfn_row2.x, 0.0,
        kfn_row0.y, kfn_row1.y, kfn_row2.y, 0.0,
        kfn_row0.z, kfn_row1.z, kfn_row2.z, 0.0,
        kfn_row0.w, kfn_row1.w, kfn_row2.w, 1.0
    );
}
#endif
"""

_MODEL = """
mat4 kfn_model() {
    if (kfn_instanced == 0) return model_mat;
    return model_mat * kfn_local();
}
#define model_mat kfn_model()
"""

# For a local rotation times diagonal scale the inverse transpose is
# obtained by dividing each column by its squared length. The group normal
# matrix handles arbitrary parent transforms, including inherited shear.
_NORMAL = """
mat4 kfn_normal() {
    if (kfn_instanced == 0) return normal_mat;
    mat4 m = kfn_local();
    vec3 a = m[0].xyz;
    vec3 b = m[1].xyz;
    vec3 c = m[2].xyz;
    return normal_mat * mat4(
        vec4(a / dot(a, a), 0.0),
        vec4(b / dot(b, b), 0.0),
        vec4(c / dot(c, c), 0.0),
        vec4(0.0, 0.0, 0.0, 1.0)
    );
}
#define normal_mat kfn_normal()
"""

_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_MATRIX = re.compile(
    r"\buniform\s+(?:(?:highp|mediump|lowp)\s+)?mat4\s+"
    r"(model_mat|normal_mat)\s*;"
)


def instanced_vertex_source(source: str) -> str:
    """Extend standard matrix uniforms while keeping the shader body intact."""
    code = _COMMENTS.sub(lambda m: " " * len(m[0]), source)
    if re.search(r"\bkfn_\w+", code):
        raise ValueError("The kfn_ prefix is reserved for instanced draws.")
    declarations = list(_MATRIX.finditer(code))
    names = [match[1] for match in declarations]
    if names.count("model_mat") != 1 or names.count("normal_mat") > 1:
        raise ValueError(
            "Instancing requires a single uniform mat4 model_mat."
        )
    # A helper can use either matrix before the other is declared. Insert
    # each macro at its own declaration. The guard also allows an optional
    # normal matrix inside a preprocessor conditional, in either order.
    for match in reversed(declarations):
        end = match.end()
        variant = _MODEL if match[1] == "model_mat" else _NORMAL
        source = source[:end] + _COMMON + variant + source[end:]
    return source


_ENTRY = re.compile(r"\bvoid\s+(main)\s*\(\s*(?:void\s*)?\)\s*\{")
_COVERAGE = """
#ifdef GL_ES
varying mediump float kfn_cut;
#else
varying float kfn_cut;
#endif
"""
_FADE_VERTEX = """
attribute float kfn_fade;
void main() {
    kfn_lod_main();
    // Flag 0 is an ordinary mesh, 1 a plain instance, 2 a fade stream.
    float t = kfn_instanced == 2 ? kfn_fade : 0.0;
    kfn_cut = sign(t) * (1.0 + floor(abs(t) * 256.0 + 0.5));
}
"""
_FADE_FRAGMENT = """
void main() {
    if (abs(kfn_cut) > 0.5) {
        // A stable, high-frequency screen mask. Transpose the axes to
        // decorrelate from common camera occlusion dither patterns.
        vec2 p = mod(gl_FragCoord.yx, 64.0);
        float n = fract(52.982 * fract(dot(p, vec2(0.06711056, 0.00583715))));
        // Half-integers keep opposite comparisons complementary despite
        // interpolation rounding. Positive selects fine, negative coarse.
        float rank = 1.5 + floor(n * 256.0);
        if ((kfn_cut > 0.0) != (rank < abs(kfn_cut))) discard;
    }
    kfn_lod_main();
}
"""


def fade_source(source: str, *, vertex: bool = False) -> str:
    """Wrap all conditional entry points, including custom PBR fragments."""
    code = _COMMENTS.sub(lambda m: " " * len(m[0]), source)
    entries = list(_ENTRY.finditer(code))
    if not entries or re.search(r"\bkfn_(?:fade|cut|lod_main)\b", code):
        raise ValueError("Shader does not support LOD cross-fading.")
    for entry in reversed(entries):
        start, end = entry.span(1)
        source = source[:start] + "kfn_lod_main" + source[end:]
    return source + _COVERAGE + (_FADE_VERTEX if vertex else _FADE_FRAGMENT)
