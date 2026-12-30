#define KIVYFN_DIRECTIONAL_SHADOW
#ifdef GL_ES
#define KFN_PRECISION highp
#else
#define KFN_PRECISION
#endif

uniform KFN_PRECISION sampler2D kfn_shadow_texture;
uniform KFN_PRECISION mat4 kfn_shadow_matrix;
uniform KFN_PRECISION vec4 kfn_shadow_center;
uniform KFN_PRECISION vec2 kfn_shadow_params;

KFN_PRECISION float kfn_test(KFN_PRECISION vec2 uv, KFN_PRECISION float z) {
    KFN_PRECISION vec2 depth = texture2D(kfn_shadow_texture, uv).rg;
    return step(dot(depth, vec2(1.0, 1.0 / 255.0)), z);
}

// Return shadow coverage and the weight of the local map. Fade toward
// baked lighting in the outer fifth of the range, including on slopes.
vec2 directionalShadow(KFN_PRECISION vec3 world) {
    KFN_PRECISION vec3 delta = world - kfn_shadow_center.xyz;
    KFN_PRECISION float radius = length(delta) * kfn_shadow_center.w;
    if (radius >= 1.0) return vec2(0.0);
    KFN_PRECISION vec4 clip = kfn_shadow_matrix * vec4(world, 1.0);
    KFN_PRECISION vec3 p = 0.5 * clip.xyz + 0.5;
    KFN_PRECISION float texel = kfn_shadow_params.x;
    KFN_PRECISION float z = p.z - kfn_shadow_params.y;

    // Integrate a two-texel square with fractional weights. Compare
    // before filtering so silhouette boundaries never interpolate depth.
    KFN_PRECISION vec2 grid = p.xy / texel;
    KFN_PRECISION vec2 uv = (floor(grid) + 0.5) * texel;
    KFN_PRECISION vec2 f = fract(grid);
    vec3 wx = vec3(1.0 - f.x, 1.0, f.x);
    vec3 wy = vec3(1.0 - f.y, 1.0, f.y);
    float shade = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            KFN_PRECISION vec2 tap = uv + vec2(i - 1, j - 1) * texel;
            shade += wx[i] * wy[j] * kfn_test(tap, z);
        }
    }
    return vec2(shade * 0.25, 1.0 - smoothstep(0.8, 1.0, radius));
}
#undef KFN_PRECISION
