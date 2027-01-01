#define KIVYFN_IRRADIANCE
uniform sampler2D kfn_probes;
uniform vec3 kfn_probe_min;
uniform vec3 kfn_probe_scale;
uniform vec4 kfn_probe_grid; // sample counts XYZ, linear intensity

// Six tiles across (+X, -X, +Y, -Y, +Z, -Z), Y slices stacked vertically.
// XZ are bilinear within a slice. Never filter across a tile boundary.
vec3 probeSlice(vec2 uv, vec3 tiles, vec3 weights) {
    vec3 x = texture2D(kfn_probes, uv + vec2(tiles.x, 0.0)).rgb;
    vec3 y = texture2D(kfn_probes, uv + vec2(tiles.y, 0.0)).rgb;
    vec3 z = texture2D(kfn_probes, uv + vec2(tiles.z, 0.0)).rgb;
    return x * weights.x + y * weights.y + z * weights.z;
}

vec3 probeLight(vec3 position, vec3 n) {
    vec3 size = kfn_probe_grid.xyz;
    vec3 p = (position - kfn_probe_min) * kfn_probe_scale;
    vec3 cell = clamp(p, vec3(0.0), size - 1.0);
    vec3 outside = abs(p - cell);
    float edge = max(outside.x, max(outside.y, outside.z));
    if (edge >= 1.0) return vec3(0.0);

    float low = min(floor(cell.y), size.y - 2.0);
    vec2 uv = (cell.xz + 0.5) / size.xz;
    uv = vec2(uv.x / 6.0, (uv.y + low) / size.y);
    vec3 tiles = (vec3(1.0, 3.0, 5.0) - step(vec3(0.0), n)) / 6.0;
    vec3 a = probeSlice(uv, tiles, n * n);
    vec3 b = probeSlice(uv + vec2(0.0, 1.0 / size.y), tiles, n * n);
    return mix(a, b, cell.y - low) * ((1.0 - edge) * kfn_probe_grid.w);
}
