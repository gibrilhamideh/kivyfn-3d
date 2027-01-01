#define KIVYFN_DECALS
uniform int kfn_decal_count;
uniform vec4 kfn_decals[64];
uniform vec4 kfn_decal_bounds;
uniform vec2 kfn_decal_clock;

#ifdef KIVYFN_CUSTOM_DECAL
float decalMask(vec2 st, float kind);
#else
float decalMask(vec2 st, float kind) {
    vec2 d = st - 0.5;
    return 1.0 - smoothstep(0.08, 0.25, dot(d, d));
}
#endif

float decalCoverage(vec3 point, vec3 face) {
    if (kfn_decal_count == 0 ||
        any(lessThan(point.xz, kfn_decal_bounds.xy)) ||
        any(greaterThan(point.xz, kfn_decal_bounds.zw))) return 0.0;
    float result = 0.0;
    for (int i = 0; i < 16; ++i) {
        if (i >= kfn_decal_count) break;
        vec4 center = kfn_decals[4 * i];
        vec3 d = point - center.xyz;
        if (dot(d, d) > center.w) continue;
        vec4 u = kfn_decals[4 * i + 1];
        vec4 v = kfn_decals[4 * i + 2];
        vec4 plane = kfn_decals[4 * i + 3];
        if (dot(face, plane.xyz) < 0.5 || abs(dot(d, plane.xyz)) > u.w)
            continue;
        vec2 st = vec2(dot(d, u.xyz), dot(d, v.xyz)) + 0.5;
        if (any(greaterThan(abs(st - 0.5), vec2(0.5)))) continue;
        float left = plane.w - kfn_decal_clock.x;
        float fade = kfn_decal_clock.y;
        float alpha = fade > 0.0 ? smoothstep(0.0, fade, left) : 1.0;
        result = max(result, alpha * clamp(decalMask(st, v.w), 0.0, 1.0));
    }
    return result;
}
