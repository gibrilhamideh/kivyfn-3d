#ifdef GL_ES
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
#endif

varying vec2 tex_coord0;
uniform sampler2D texture0;
uniform vec2 texel_size;

float luma(vec4 pixel) {
    return dot(pixel.rgb, vec3(0.299, 0.587, 0.114));
}

void main(void) {
    vec2 uv = tex_coord0;
    vec4 center = texture2D(texture0, uv);
    float mid = luma(center);
    vec2 d = vec2(texel_size.x, -texel_size.y);
    float nw = luma(texture2D(texture0, uv - d));
    float ne = luma(texture2D(texture0, uv + texel_size));
    float sw = luma(texture2D(texture0, uv - texel_size));
    float se = luma(texture2D(texture0, uv + d));
    float lo = min(mid, min(min(nw, ne), min(sw, se)));
    float hi = max(mid, max(max(nw, ne), max(sw, se)));
    if (hi - lo < max(0.03125, hi * 0.125)) {
        gl_FragColor = center;
        return;
    }

    // Follow the edge tangent. With UVs increasing upward, a bright
    // north side and a bright east side give a negative tangent slope.
    vec2 tangent = vec2(nw + ne - sw - se, nw + sw - ne - se);
    float bias = max((nw + ne + sw + se) / 32.0, 1.0 / 128.0);
    float scale = min(abs(tangent.x), abs(tangent.y)) + bias;
    vec2 span = clamp(tangent / scale, -8.0, 8.0) * texel_size;
    vec4 inner = 0.5 * (texture2D(texture0, uv - span / 6.0)
                      + texture2D(texture0, uv + span / 6.0));
    vec4 wide = 0.5 * inner + 0.25 * (texture2D(texture0, uv - span * 0.5)
                                   + texture2D(texture0, uv + span * 0.5));
    // Avoid pulling unrelated colors across thin detail.
    float value = luma(wide);
    gl_FragColor = (value < lo || value > hi) ? inner : wide;
}
