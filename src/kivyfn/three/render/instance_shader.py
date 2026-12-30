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
