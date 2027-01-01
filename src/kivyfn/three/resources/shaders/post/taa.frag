#ifdef GL_ES
precision highp float;
precision highp sampler2D;
#endif

varying vec2 tex_coord0;
uniform sampler2D texture0;
uniform sampler2D motion_map;
uniform sampler2D history_color;
uniform vec2 texel_size;
uniform float retention;

// In YCoCg the clip box separates changes in brightness from hue.
vec3 encodeColor(vec3 c) {
    return vec3(dot(c, vec3(0.25, 0.5, 0.25)), c.r - c.b,
                c.g - (c.r + c.b) * 0.5);
}

vec3 decodeColor(vec3 c) {
    float t = c.x - c.z * 0.5;
    return vec3(t + c.y * 0.5, c.x + c.z * 0.5, t - c.y * 0.5);
}

void main() {
    vec2 uv = tex_coord0;
    vec4 color = texture2D(texture0, uv);
    vec4 flow = texture2D(motion_map, uv);
    if (retention == 0.0 || color.a <= 0.0 || flow.a < 0.5) {
        gl_FragColor = color;
        return;
    }
    vec2 v = (flow.rg * 255.0 - 128.0) / 127.0;
    vec2 pixels = v * abs(v) * 128.0;
    vec2 previous = uv + pixels * texel_size;
    vec4 history = texture2D(history_color, previous);
    vec3 center = encodeColor(color.rgb);
    vec3 lo = center;
    vec3 hi = center;
    vec3 sum = center;
    vec3 square = center * center;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
#if TAA_TIER < 2
            if (i != 0 && j != 0) continue;
#endif
            vec2 p = uv + vec2(float(i), float(j)) * texel_size;
            vec3 s = encodeColor(texture2D(texture0, p).rgb);
            lo = min(lo, s);
            hi = max(hi, s);
            sum += s;
            square += s * s;
        }
    }
#if TAA_TIER >= 2
    vec3 mean = sum / 9.0;
    vec3 sigma = sqrt(max(square / 9.0 - mean * mean, 0.0));
    vec3 extent = sigma * 1.5 + vec3(0.002);
    lo = max(lo, mean - extent);
    hi = min(hi, mean + extent);
#endif
    vec3 old = encodeColor(history.rgb);
    vec3 clipped = clamp(old, lo, hi);
    float weight = retention * (1.0 - abs(color.a - history.a));
    float speed = length(pixels);
    weight *= 1.0 - 0.5 * smoothstep(1.0, 25.0, speed);
#if TAA_TIER >= 1
    // Abrupt changes outside the neighborhood indicate new visibility.
    weight *= 1.0 - smoothstep(0.03, 0.28, length(old - clipped));
#endif
#if TAA_TIER >= 3
    // Discount a change of surface velocity at the reprojected sample.
    vec2 diff = texture2D(motion_map, previous).rg - flow.rg;
    weight *= 1.0 - 0.7 * smoothstep(0.04, 0.17, length(diff));
#endif
    // Clipping in YCoCg can push an unchanged RGB channel out of range
    // where a chromatic edge crosses a different high-contrast edge.
    vec3 bounded = clamp(decodeColor(clipped), min(color.rgb, history.rgb),
                         max(color.rgb, history.rgb));
    vec3 filtered = mix(color.rgb, bounded, weight);
    gl_FragColor = vec4(clamp(filtered, vec3(0.0), vec3(color.a)), color.a);
}
