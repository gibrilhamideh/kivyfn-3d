#define KIVYFN_WET
// Film level, pooled water, default retention and inverse ripple lifetime.
uniform vec4 kfn_water;
uniform vec4 kfn_waves[8];
#ifdef KIVYFN_PLANAR
uniform int kfn_reflection_enabled;
uniform float kfn_reflection_height;
uniform mat4 kfn_reflection_matrix;
uniform sampler2D kfn_reflection;
#endif

void wetMaterial(inout vec3 base, inout vec2 rm, float exposure) {
    float film = kfn_water.x * clamp(exposure, 0.0, 1.0);
    // A film reduces diffuse scatter in porous dielectrics. Preserve metals
    // and never increase the roughness of an already polished surface.
    base *= 1.0 - 0.43 * film * (1.0 - clamp(rm.y, 0.0, 1.0));
    rm.x = mix(rm.x, min(rm.x, 0.12 + 0.10 * rm.x), film);
}

float wetCoverage(float retention) {
    float level = smoothstep(0.982, 0.998, normalize(normal).y);
    float threshold = 1.0 - 0.65 * kfn_water.y;
    float edge = smoothstep(threshold - 0.055, threshold + 0.055, retention);
    return level * edge * smoothstep(0.0, 0.08, kfn_water.y);
}

vec2 impactSlope(vec2 p) {
    vec2 slope = vec2(0.0);
    for (int i = 0; i < 8; ++i) {
        vec4 hit = kfn_waves[i];
        vec2 delta = p - hit.xy;
        float d2 = dot(delta, delta);
        if (hit.w > 0.0 && d2 < 0.25) {
            float age = hit.z * kfn_water.w;
            float d = sqrt(d2);
            float front = d - age * 0.38;
            float wave = sin(front * 92.0);
            float envelope = 1.0 - smoothstep(0.01, 0.085, abs(front));
            float fade = (1.0 - age) * smoothstep(0.0, 0.06, age);
            slope += delta / max(0.01, d) * wave * envelope * fade * hit.w;
        }
    }
    return slope * 0.095;
}

vec3 waterSky(vec3 ray) {
    float up = smoothstep(-0.08, 0.68, ray.y);
    vec3 sky = mix(ambient_color * 0.65, sky_specular, up);
#ifdef KIVYFN_ENVIRONMENT
    vec2 uv = panoramaUV(ray);
    vec2 sharp = (1.0 + uv * kfn_env_size.xy) * kfn_env_size.zw;
    sky = mix(sky, radiance(sharp) * kfn_env_params.y, 0.72);
#endif
    return sky;
}

vec3 wetReflection(vec3 bed, float pool, vec3 mapped) {
    vec3 view = normalize(camera_position - world);
    vec2 tilt = mapped.xz * 0.022;
    if (kfn_water.w > 0.0) tilt += impactSlope(world.xz);
    vec3 n = normalize(vec3(tilt.x, 1.0, tilt.y));
    vec3 ray = reflect(-view, n);
    vec3 reflected = waterSky(ray);
#ifdef KIVYFN_PLANAR
    if (kfn_reflection_enabled != 0) {
        // Approximate nearby pools with one plane. Preserve the reflected
        // ray direction on uneven ground and fade away from that plane.
        float dy = world.y - kfn_reflection_height;
        vec3 point = world - vec3(0.0, 2.0 * dy, 0.0);
        vec4 clip = kfn_reflection_matrix * vec4(point, 1.0);
        vec2 st = 0.5 + 0.5 * clip.xy / max(clip.w, 0.001);
        st += vec2(tilt.x, -tilt.y) * 0.34;
        vec2 edges = min(st, 1.0 - st);
        float edge = smoothstep(0.0, 0.07, min(edges.x, edges.y));
        float weight = edge * (1.0 - smoothstep(0.25, 1.45, abs(dy)));
        if (clip.w > 0.0 && weight > 0.0) {
            vec4 local = texture2D(kfn_reflection, st);
            reflected = reflected * (1.0 - weight * local.a)
                      + weight * local.rgb;
        }
    }
#endif
    float facing = clamp(dot(n, view), 0.0, 1.0);
    float f = fresnel(vec3(0.02), facing).x;
    vec3 water = mix(bed * vec3(0.39, 0.44, 0.46), reflected, f);
    return mix(bed, water, pool);
}
