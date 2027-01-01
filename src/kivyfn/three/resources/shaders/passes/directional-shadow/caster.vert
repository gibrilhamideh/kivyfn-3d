#ifdef GL_ES
precision highp float;
#endif

attribute vec3 v_pos;
attribute vec2 v_uv;
varying vec2 uv;
uniform mat4 model_mat;
uniform mat4 view_mat;
uniform mat4 projection_mat;

#pragma kivyfn skinning
#pragma kivyfn wind

void main() {
    mat4 model = model_mat;
#ifdef KIVYFN_JOINTS
    if (use_skinning != 0) model = model * jointBlend();
#endif
    uv = v_uv;
    vec4 p = model * vec4(v_pos, 1.0);
#ifdef KIVYFN_WIND
    if (wind_response.x + wind_response.y > 0.0) {
        p.xyz += windOffset(p.xyz);
    }
#endif
    gl_Position = projection_mat * view_mat * p;
}
