#ifdef GL_ES
precision highp float;
precision highp sampler2D;
#endif

varying vec2 tex_coord0;
uniform sampler2D texture0;
uniform sampler2D scene_depth;
uniform sampler2D previous_flow;
uniform mat4 reprojection;
uniform vec2 texel_size;
uniform vec3 depth_params;
uniform vec4 jitter;  // Current and previous shifts in pixels.
uniform float ready;

float logDepth(float d) {
    float ratio = depth_params.y / depth_params.x;
    float z = depth_params.z > 0.5
        ? 1.0 / mix(1.0, 1.0 / ratio, d)
        : mix(1.0, ratio, d);
    return log2(z) / log2(ratio);
}

float luma(vec2 p) {
    return dot(texture2D(texture0, p).rgb, vec3(0.25, 0.5, 0.25));
}

float oldLuma(vec4 data) {
    return (data.a - step(0.5, data.a) * 0.55) / 0.45;
}

// A depth-constrained cross patch can follow local motion that differs
// from the camera, including deformation in a custom vertex shader.
float cost(vec2 p, vec3 feature, float z) {
    vec2 dx = vec2(texel_size.x, 0.0);
    vec2 dy = vec2(0.0, texel_size.y);
    vec4 center = texture2D(previous_flow, p);
    vec3 old = vec3(oldLuma(center),
                    oldLuma(texture2D(previous_flow, p + dx)),
                    oldLuma(texture2D(previous_flow, p + dy)));
    float penalty = min(1.0, 20.0 * abs(center.b - z));
    return dot(abs(old - feature), vec3(0.5, 0.25, 0.25)) + penalty;
}

void main() {
    vec2 uv = tex_coord0;
    float d = texture2D(scene_depth, uv).r;
    float depth = logDepth(d);
    float light = luma(uv);
    vec4 packedData = vec4(vec2(128.0 / 255.0), depth, light * 0.45);
    if (ready == 0.0) {
        gl_FragColor = packedData;
        return;
    }
    vec2 stable = uv - jitter.xy * texel_size;
    vec4 old = reprojection * vec4(vec3(stable, d) * 2.0 - 1.0, 1.0);
    if (old.w <= 0.00001) {
        gl_FragColor = packedData;
        return;
    }
    vec3 projected = old.xyz / old.w * 0.5 + 0.5;
    vec2 pixels = (projected.xy - stable) / texel_size;
    // Prior features are nearest-sampled on the pixel lattice. Using the
    // jitter delta here can move a stationary sample to the next texel.
    vec2 lookup = uv + pixels * texel_size;
    float z = logDepth(clamp(projected.z, 0.0, 1.0));
    vec4 prior = texture2D(previous_flow, lookup);
    bool inside = all(greaterThanEqual(projected, vec3(0.0))) &&
                  all(lessThanEqual(projected, vec3(1.0)));
    bool depthMatch = abs(prior.b - z) < 0.008;
    vec2 phase = jitter.xy - jitter.zw;
    bool phased = dot(phase, phase) > 0.0;
    // Subpixel coverage can alternate between adjacent layers or colors.
    // Check the nearest neighborhood first so a newly covered sample is
    // not mistaken for a moving edge on a distant part of the same shape.
    bool changed = abs(oldLuma(prior) - light) > 0.075;
    vec2 dx = vec2(texel_size.x, 0.0);
    vec2 dy = vec2(0.0, texel_size.y);
    if (inside && phased && (!depthMatch || changed)) {
        bool nearby = false;
        vec2 axis = vec2(1.0, 0.0);
        for (int i = 0; i < 4; ++i) {
            vec4 tap = texture2D(previous_flow, lookup + axis * texel_size);
            if (abs(tap.b - z) < 0.008 && abs(oldLuma(tap) - light) < 0.075) {
                nearby = true;
            }
            axis = vec2(-axis.y, axis.x);
        }
        if (nearby) {
            changed = false;
            if (dot(pixels, pixels) < 0.5) depthMatch = true;
        }
    }
    if (inside && changed) {
        vec3 feature = vec3(light, luma(uv + dx), luma(uv + dy));
        float best = cost(lookup, feature, z);
        vec2 shift = vec2(0.0);
        vec2 axis = vec2(1.0, 0.0);
        for (int i = 0; i < 4; ++i) {
            for (int j = 1; j <= FLOW_STEPS; ++j) {
                // Shifts of one texel can come from projection jitter.
                float stepPixels = j == 1 ? (phased ? 2.0 : 1.0) : 4.0;
                vec2 delta = axis * stepPixels;
                vec2 p = lookup + delta * texel_size;
                float score = cost(p, feature, z) + 0.03 * float(j);
                if (score + 0.04 < best) {
                    shift = delta;
                    best = score;
                }
            }
            axis = vec2(-axis.y, axis.x);
        }
        if (best < 0.17 && dot(shift, shift) > 0.0) {
            pixels += shift;
            depthMatch = true;
        }
    }
    // Signed square root retains subpixel precision near rest on RGBA8.
    vec2 speed = min(abs(pixels), vec2(128.0));
    vec2 encoded = sign(pixels) * sqrt(speed / 128.0);
    packedData.rg = (128.0 + 127.0 * encoded) / 255.0;
    vec2 history = uv + pixels * texel_size;
    if (inside && depthMatch && max(speed.x, speed.y) < 128.0 &&
        min(history.x, history.y) > 0.0 && max(history.x, history.y) < 1.0) {
        packedData.a += 0.55;
    }
    gl_FragColor = packedData;
}
