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

#pragma kivyfn wind

#ifdef KIVYFN_VERTEX_COLORS
#ifndef KIVYFN_WIND
attribute vec4 v_color;
#endif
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

#pragma kivyfn skinning

void main() {
    mat4 model = model_mat;
    vec3 n = v_normal;
#ifdef KIVYFN_JOINTS
    if (use_skinning != 0) {
        mat4 blend = jointBlend();
        model = model * blend;
        // Apply the inverse transpose up to a positive scale. A joint
        // blend can introduce shear even when every joint is rigid.
        vec3 a = blend[0].xyz;
        vec3 b = blend[1].xyz;
        vec3 c = blend[2].xyz;
        vec3 area = cross(b, c);
        mat3 cofactors = mat3(area, cross(c, a), cross(a, b));
        vec3 deformed = (cofactors * n) * sign(dot(a, area));
        if (dot(deformed, deformed) > 0.0) n = deformed;
    }
#endif
    vec4 p = model * vec4(v_pos, 1.0);
#ifdef KIVYFN_WIND
    if (wind_response.x + wind_response.y > 0.0) {
        p.xyz += windOffset(p.xyz);
    }
#endif
    world = p.xyz;
    uv = v_uv;
#ifdef KIVYFN_VERTEX_COLORS
    vertexColor = use_colors != 0 ? v_color.rgb : vec3(1.0);
#endif
    normal = normalize((normal_mat * vec4(n, 0.0)).xyz);
    tangent = vec4(0.0);
    if (use_tangents != 0) {
        // Mirroring the object also reverses the bitangent.
        vec3 area = cross(model[0].xyz, model[1].xyz);
        float hand = sign(dot(area, model[2].xyz)) * v_tangent.w;
        tangent = vec4((model * vec4(v_tangent.xyz, 0.0)).xyz, hand);
    }
    gl_Position = projection_mat * view_mat * p;
}
