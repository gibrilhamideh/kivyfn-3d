#ifdef GL_ES
precision highp float;
#ifdef GL_FRAGMENT_PRECISION_HIGH
#define VARYING varying highp
#else
#define VARYING varying mediump
#endif
#else
#define VARYING varying
#endif

attribute vec3 v_pos;
attribute vec3 v_normal;
attribute vec2 v_uv;
attribute vec4 v_tangent;

#ifdef KIVYFN_VERTEX_COLORS
attribute vec3 v_color;
uniform int use_colors;
VARYING vec3 vertexColor;
#endif

uniform mat4 model_mat;
uniform mat4 normal_mat;
uniform mat4 view_mat;
uniform mat4 projection_mat;
uniform int use_tangents;

VARYING vec3 world;
VARYING vec3 normal;
VARYING vec2 uv;
VARYING vec4 tangent;

void main() {
    mat4 model = model_mat;
    vec4 p = model * vec4(v_pos, 1.0);
    world = p.xyz;
    uv = v_uv;
#ifdef KIVYFN_VERTEX_COLORS
    vertexColor = use_colors != 0 ? v_color : vec3(1.0);
#endif
    normal = normalize((normal_mat * vec4(v_normal, 0.0)).xyz);
    tangent = vec4(0.0);
    if (use_tangents != 0) {
        // Mirroring the object also reverses the bitangent.
        vec3 area = cross(model[0].xyz, model[1].xyz);
        float hand = sign(dot(area, model[2].xyz)) * v_tangent.w;
        tangent = vec4((model * vec4(v_tangent.xyz, 0.0)).xyz, hand);
    }
    gl_Position = projection_mat * view_mat * p;
}
