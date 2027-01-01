#ifdef GL_ES
precision highp float;
precision highp sampler2D;
#endif

varying vec2 tex_coord0;
uniform sampler2D texture0;
uniform sampler2D scene_depth;
uniform vec2 texel_size;
uniform vec3 depth_params;  // near, far, perspective flag
uniform vec3 dof_settings;  // focus distance, half-range, radius in pixels

float distanceAt(vec2 uv) {
    float d = texture2D(scene_depth, uv).r;
    float n = depth_params.x;
    float f = depth_params.y;
    return depth_params.z > 0.5 ? n / mix(1.0, n / f, d) : mix(n, f, d);
}

float blurRadius(float z) {
    float outside = abs(z - dof_settings.x) - dof_settings.y;
    float coc = clamp(outside / max(z, 1.0e-5), 0.0, 1.0);
    return dof_settings.z * coc;
}

vec4 gatherTap(vec2 delta, float z, float reach) {
    // Check the outer texel of a bilinear footprint. This keeps a bright
    // background from leaking into the near side of a depth step.
    vec2 edge = tex_coord0 + sign(delta) * ceil(abs(delta)) * texel_size;
    if (min(edge.x, edge.y) < 0.0 || max(edge.x, edge.y) > 1.0) {
        return vec4(0.0);
    }
    float other = distanceAt(edge);
    float gap = abs(other - z) / max(min(other, z), 1.0e-5);
    float link = 1.0 - smoothstep(0.04, 0.25, gap);
    // A tap's own circle must reach the receiving pixel. This also
    // protects focused detail along a continuously sloping surface.
    link *= smoothstep(reach - 1.0, reach, blurRadius(other));
    return texture2D(texture0, tex_coord0 + delta * texel_size) * link;
}

void main() {
    vec4 center = texture2D(texture0, tex_coord0);
    float z = distanceAt(tex_coord0);
    float radius = blurRadius(z);
    if (center.a <= 0.0 || radius <= 0.25) {
        gl_FragColor = center;
        return;
    }

    // Opposite pairs keep the centroid fixed. Equal-area rings with a
    // golden-ratio turn over a half circle give a stable disk in motion.
    vec2 dir = vec2(0.92387953, 0.38268343);
    mat2 turn = mat2(-0.36237489, 0.93203242, -0.93203242, -0.36237489);
    vec4 sum = center;
    for (int i = 0; i < DOF_SAMPLES / 2; ++i) {
        float t = (2.0 * float(i) + 1.0) / float(DOF_SAMPLES);
        float reach = radius * sqrt(t);
        vec2 delta = reach * dir;
        sum += gatherTap(delta, z, reach);
        sum += gatherTap(-delta, z, reach);
        dir = turn * dir;
    }

    // Colors are premultiplied. Normalize by covered area and keep the
    // center coverage so a transparent stage still composites correctly.
    vec3 rgb = sum.rgb * (center.a / sum.a);
    float amount = smoothstep(0.25, 1.25, radius);
    gl_FragColor = vec4(mix(center.rgb, rgb, amount), center.a);
}
