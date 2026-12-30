#ifdef GL_ES
precision highp float;
#endif

varying vec2 uv;
uniform sampler2D base_color_texture;
// Factor alpha, cutoff and a flag for textured coverage.
uniform vec3 shadow_alpha;

void main() {
    float alpha = shadow_alpha.x;
    if (shadow_alpha.z > 0.5)
        alpha *= texture2D(base_color_texture, uv).a;
    if (alpha < shadow_alpha.y) discard;

    // Store ~16 bits in RG. A white clear decodes beyond the far plane.
    float depth = gl_FragCoord.z * 255.0;
    gl_FragColor = vec4(floor(depth) / 255.0, fract(depth), 0.0, 1.0);
}
