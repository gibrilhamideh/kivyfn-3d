#ifdef GL_ES
precision highp float;
precision highp sampler2D;
#endif

varying vec2 tex_coord0;
uniform sampler2D texture0;
uniform sampler2D scene_depth;
uniform vec2 texel_size;

// Near, far, half extents at distance one (constant for orthographic).
uniform vec4 ao_view;
uniform float ao_perspective;
uniform vec3 ao_settings;  // radius in scene units, intensity, angular bias

vec3 positionAt(vec2 uv, float depth) {
    float nearZ = ao_view.x;
    float farZ = ao_view.y;
    float z = ao_perspective > 0.5
        ? nearZ / mix(1.0, nearZ / farZ, depth)
        : mix(nearZ, farZ, depth);
    vec2 plane = ao_view.zw * mix(1.0, z, ao_perspective);
    return vec3((uv * 2.0 - 1.0) * plane, -z);
}

bool outside(vec2 uv) {
    return min(uv.x, uv.y) < 0.0 || max(uv.x, uv.y) > 1.0;
}

// At silhouettes, use the neighbor closest in depth on each axis.
vec3 tangentAt(vec2 uv, vec3 p, vec2 stepUV, out float link) {
    vec2 lo = uv - stepUV;
    vec2 hi = uv + stepUV;
    float a = texture2D(scene_depth, lo).r;
    float b = texture2D(scene_depth, hi).r;
    bool left = !outside(lo) && a < 1.0;
    bool right = !outside(hi) && b < 1.0;
    link = 0.0;
    if (!left && !right) return vec3(0.0);
    vec3 forward = positionAt(hi, b) - p;
    vec3 back = p - positionAt(lo, a);
#ifdef AO_FILTERED
    // Each link is shared by two pixels. Store the weight toward the
    // lower coordinate. Fade across a few pixel widths in view space.
    float width = length(back.xy);
    float limit = clamp(1.5 * width / ao_settings.x, 0.005, 0.04);
    float gap = abs(back.z) / ao_settings.x;
    if (left) link = 1.0 - smoothstep(limit, 2.0 * limit, gap);
#endif
    return !right || (left && abs(back.z) < abs(forward.z)) ? back : forward;
}

float obscurance(vec2 uv, vec3 p, vec3 n) {
    if (outside(uv)) return 0.0;
    float d = texture2D(scene_depth, uv).r;
    if (d >= 1.0) return 0.0;
    vec3 delta = positionAt(uv, d) - p;
    float dist2 = dot(delta, delta);
    float radius = ao_settings.x;
    float weight = max(0.0, 1.0 - dist2 / (radius * radius));
    // A large view-depth gap often means a leaf or strand in front
    // of an unrelated surface. Keep nearer contacts at full strength.
    float gap = abs(delta.z) / radius;
    weight *= 1.0 - smoothstep(0.35, 0.90, gap);
    float cosine = dot(n, delta) * inversesqrt(max(dist2, 1.0e-12));
    return max(0.0, cosine - ao_settings.z) * weight * weight;
}

void main(void) {
    vec2 uv = tex_coord0;
#ifdef AO_FILTERED
    vec4 color = vec4(0.0);
#else
    vec4 color = texture2D(texture0, uv);
    if (color.a == 0.0) {
        gl_FragColor = color;
        return;
    }
#endif
    float d = texture2D(scene_depth, uv).r;
    if (d >= 1.0 || ao_settings.y == 0.0) {
        gl_FragColor = color;
        return;
    }
    vec3 p = positionAt(uv, d);
    vec2 links;
    vec3 dx = tangentAt(uv, p, vec2(texel_size.x, 0.0), links.x);
    vec3 dy = tangentAt(uv, p, vec2(0.0, texel_size.y), links.y);
    vec3 normal = cross(dx, dy);
    float length2 = dot(normal, normal);
    if (length2 <= 1.0e-24) {
        gl_FragColor = color;
        return;
    }
    normal *= inversesqrt(length2);
    vec2 plane = ao_view.zw * mix(1.0, -p.z, ao_perspective);
    vec2 radiusPx = ao_settings.x / (2.0 * plane * texel_size);

    // Opposite tap pairs on a fixed spiral. Snap offsets to pixel centers
    // so the reconstructed position and nearest depth refer to one texel.
    vec2 direction = vec2(0.9238795, 0.3826834);
#ifdef AO_FILTERED
    // Alternate perpendicular spirals. The 3x3 filter combines both
    // orientations with equal weight on a continuous surface.
    float parity = mod(floor(gl_FragCoord.x) + floor(gl_FragCoord.y), 2.0);
    direction = mix(direction, vec2(-direction.y, direction.x), parity);
#endif
    mat2 turn = mat2(-0.737369, 0.675490, -0.675490, -0.737369);
    float sum = 0.0;
    for (int i = 0; i < AO_PAIRS; ++i) {
        float t = (float(i) + 0.5) / float(AO_PAIRS);
        // Concentrate taps near contact without a changing noise pattern.
        t *= 0.8 + 0.2 * t;
        vec2 offset = floor(direction * radiusPx * t + 0.5) * texel_size;
        sum += obscurance(uv + offset, p, normal);
        sum += obscurance(uv - offset, p, normal);
        direction = turn * direction;
    }
    // A subpixel footprint cannot provide reliable depth differences.
    float coverage = smoothstep(0.5, 2.5, max(radiusPx.x, radiusPx.y));
    float scale = ao_settings.y / float(AO_PAIRS);
    float shade = min(0.55, sum * scale) * coverage;
#ifdef AO_FILTERED
    gl_FragColor = vec4(shade, links, 1.0);
#else
    gl_FragColor = vec4(color.rgb * (1.0 - shade), color.a);
#endif
}
