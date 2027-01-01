#ifdef GL_ES
precision highp float;
precision highp sampler2D;
#endif

varying vec2 tex_coord0;
uniform sampler2D texture0;
uniform sampler2D scene_depth;
uniform sampler2D water_field;
uniform sampler2D mirror_map;
uniform sampler2D rain_cells;
uniform vec3 rain_rect; // Grid origin in world XZ and inverse edge length.
uniform mat4 clip_world;
uniform mat4 mirror_matrix;
uniform vec4 field_rect;
uniform vec4 water_params; // Level, speed scale, amplitude and density.
uniform vec3 eye_pos;
uniform vec3 sun_dir;
uniform float perspective;
uniform float water_time;
uniform float foam_scale;
uniform float refraction;
uniform float overcast;
uniform float in_basin;
uniform float has_mirror;
uniform vec4 rings[8];

vec3 unproject(vec2 uv, float d) {
    vec4 p = clip_world * vec4(vec3(uv, d) * 2.0 - 1.0, 1.0);
    return p.xyz / p.w;
}

vec4 basin(vec2 xz) {
    vec2 st = (xz - field_rect.xy) * field_rect.zw;
    if (any(lessThan(st, vec2(0.0))) || any(greaterThan(st, vec2(1.0))))
        return vec4(-1.0, 0.0, 0.0, 0.0);
    vec4 b = texture2D(water_field, st) * 255.0;
    return vec4((b.r - 128.0) / 48.0,
                (b.gb - 128.0) * (water_params.y / 127.0), b.a / 16.0);
}

float hash(vec2 p) {
    vec3 a = fract(p.xyx * vec3(0.1031, 0.11369, 0.13787));
    a += dot(a, a.yzx + 19.19);
    return fract((a.x + a.y) * a.z);
}

float noise2d(vec2 p) {
    vec2 a = floor(p);
    vec2 f = fract(p);
    vec2 s = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(a), hash(a + vec2(1, 0)), s.x),
               mix(hash(a + vec2(0, 1)), hash(a + 1.0), s.x), s.y);
}

// A crest and both horizontal derivatives in world space. Periodically
// blend two advection phases so a sheared current never stretches to infinity.
vec3 wave(vec2 p, vec2 k, float w, float amplitude) {
    float a = dot(p, k) - w * water_time;
    return amplitude * vec3(sin(a), cos(a) * k);
}

vec3 waves(vec2 p, vec4 bed, float dist) {
    vec2 flow = bed.gb;
    float phase = fract(water_time * 0.25);
    float t = (phase - 0.5) * 4.0;
    float other = (fract(phase + 0.5) - 0.5) * 4.0;
    vec2 a = p - t * flow;
    vec2 b = p - other * flow;
    float blend = abs(phase * 2.0 - 1.0);
    vec3 h = wave(p, vec2(1.5, 0.8), 2.8, 0.57);
    h += wave(p, vec2(-0.9, 2.6), 3.4, 0.27);
    float detail = 1.0 - smoothstep(12.0, 65.0, dist);
    vec2 k = vec2(2.9, 5.3);
    float speed = length(flow);
    vec3 current = mix(wave(a, k, 3.1, 0.16), wave(b, k, 3.1, 0.16), blend);
    h += current * (0.6 + speed);
#if WATER_TIER >= 1
    h += detail * wave(p, vec2(-8.8, 4.5), 4.3, 0.062);
#endif
#if WATER_TIER >= 2
    vec2 q = p + 0.18 * sin(p.yx * 2.7 + water_time);
    h += detail * wave(q, vec2(9.1, 14.6), 6.4, 0.046);
    h += detail * wave(q, vec2(-17.9, 12.3), 7.3, 0.028);
#endif
#if WATER_TIER >= 3
    h += detail * wave(p, vec2(29.5, -21.0), 8.2, 0.017);
#endif
    for (int i = 0; i < 8; ++i) {
        vec4 ring = rings[i];
        if (ring.w <= 0.0) continue;
        vec2 delta = p - ring.xy - flow * ring.z;
        float r = length(delta);
        float gap = r - ring.z * 1.64;
        float weight = exp(-22.0 * gap * gap) * (1.0 - ring.z * 0.8);
        float strength = max(0.0, weight) * ring.w * 0.083;
        h.x += sin(24.0 * gap) * strength;
        h.yz += strength * 24.0 * cos(24.0 * gap) * delta / max(r, 0.02);
    }
    return h * water_params.z * smoothstep(0.0, 0.55, bed.r);
}

// One ring occupies less than half a cell, so only four cells can
// affect a point. Return the slope in XY and a thin crest highlight in Z.
vec3 rainRing(vec2 p, vec2 cell, float width) {
    vec2 st = (cell + 0.5) * rain_rect.z;
    if (any(lessThan(st, vec2(0.0))) || any(greaterThan(st, vec2(1.0))))
        return vec3(0.0);
    vec3 hit = texture2D(rain_cells, st).rgb;
    if (hit.b >= 1.0) return vec3(0.0);
    vec2 delta = p - cell - hit.rg;
    float r = length(delta);
    float gap = r - (0.026 + 0.34 * hit.b);
    if (gap > width * 2.0 || gap < -0.13) return vec3(0.0);
    float crest = 1.0 - smoothstep(0.0, width, abs(gap));
    float wake = 1.0 - smoothstep(0.0, width, abs(gap + 0.078));
    float fade = (1.0 - smoothstep(0.12, 1.0, hit.b));
    float slope = sin(gap * 64.0) * (1.0 - smoothstep(0.01, 0.07, abs(gap)));
    return vec3(delta * (0.19 * slope / max(0.01, r)),
                crest + 0.34 * wake) * fade;
}

vec3 rainWaves(vec2 xz, float dist) {
    vec2 p = xz - rain_rect.xy;
    vec2 c = floor(p - 0.5);
    float width = 0.019 + dist * 0.0020;
    vec3 ring = rainRing(p, c, width);
    ring += rainRing(p, c + vec2(1, 0), width);
    ring += rainRing(p, c + vec2(0, 1), width);
    ring += rainRing(p, c + vec2(1.0), width);
    return ring * (1.0 - smoothstep(10.0, 15.0, dist));
}

vec3 scatter(vec3 rgb, float path, float down, float sun) {
    vec3 transmit = exp(-vec3(0.39, 0.145, 0.105) *
                        max(path, 0.0) * water_params.w);
    vec3 haze = vec3(0.036, 0.272, 0.287) + vec3(0.1, 0.16, 0.14) * sun;
    haze *= exp(-0.15 * max(down, 0.0)) * (1.0 - 0.35 * overcast);
    return mix(haze, rgb, transmit);
}

float caustic(vec3 p) {
#if WATER_TIER >= 1
    float t = water_time * 0.85;
    vec2 q = (p.xz + 0.36 * p.y) * 3.1;
    q += 1.1 * sin(q.yx * 1.4 + t) + 0.53 * sin(2.2 * q - t);
    float v = sin(q.x + t) + sin(q.y - t) + 0.57 * sin(q.x + q.y);
    return exp(-15.0 * v * v) * (1.0 - overcast);
#else
    return 0.0;
#endif
}

void main() {
    vec2 uv = tex_coord0;
    vec4 scene = texture2D(texture0, uv);
    gl_FragColor = scene;
    float depth = texture2D(scene_depth, uv).r;
    vec3 end = unproject(uv, depth);
    vec3 eye = eye_pos;
    if (perspective < 0.5) eye = unproject(uv, 0.0);
    vec3 delta = end - eye;
    float lengthRay = max(0.0001, length(delta));
    vec3 dir = delta / lengthRay;
    float level = water_params.x;
    float down = level - eye.y;
    bool below = down > 0.0 && in_basin > 0.5;
    float t = down / (abs(dir.y) > 0.0001 ? dir.y : 0.0001);
    float sun = max(0.0, dot(dir, normalize(sun_dir)));
    float column = max(0.0, level - end.y);
    vec3 rgb = scene.rgb;
    if (below) {
        float light = caustic(end) * exp(-0.34 * column);
        rgb *= 1.0 + light * 0.8;
        rgb = scatter(rgb, lengthRay, down, pow(sun, 6.0));
        gl_FragColor = vec4(rgb, scene.a);
    }
    if (t <= 0.0 || t > lengthRay + 0.3) return;
    vec3 pos = eye + dir * t;
    vec4 bed = basin(pos.xz);
    if (bed.r <= 0.0) return;
    vec3 h = waves(pos.xz, bed, t);
    float offset = h.x * smoothstep(0.0, 0.4, abs(down));
    t += offset * (dir.y < 0.0 ? -1.0 : 1.0) / max(abs(dir.y), 0.12);
    if (t <= 0.0 || t > lengthRay) return;
    float path = lengthRay - t;
    vec3 rain = vec3(0.0);
    if (!below && rain_rect.z > 0.0 && t < 15.0) {
        rain = rainWaves(pos.xz, t);
        h.yz += rain.xy;
    }
    vec3 n = normalize(vec3(-h.y, 1.0, -h.z));
    float facing = clamp(abs(dot(n, dir)), 0.0, 1.0);
    float edge = smoothstep(0.0, 0.14, path) * smoothstep(0.0, 0.10, bed.r);

    // Reject refracted taps in front of the interface, including the actor.
    vec2 bend = vec2(h.y, -h.z) * (0.044 * edge * refraction);
    vec2 st = clamp(uv + bend, 0.001, 0.999);
    vec3 hit = unproject(st, texture2D(scene_depth, st).r);
    if (length(hit - eye) > t && (below || hit.y < level + 0.06))
        rgb = texture2D(texture0, st).rgb;
    else
        rgb = scene.rgb;
    if (below) {
        // Snell's window narrows toward grazing angles.
        float window = smoothstep(0.61, 0.71, facing);
        vec3 underside = mix(vec3(0.025, 0.19, 0.21), rgb, window);
        vec3 outColor = scatter(underside, t, down, 0.23);
        gl_FragColor.rgb = mix(gl_FragColor.rgb, outColor, edge);
        return;
    }

    float light = caustic(end) * exp(-0.47 * column);
    rgb *= 1.0 + light * 0.58;
    vec3 water = scatter(rgb, path, 0.22 * bed.a, 0.13);
    vec3 r = reflect(dir, n);
    float sky = smoothstep(-0.07, 0.72, r.y);
    vec3 env = mix(vec3(0.43, 0.56, 0.58), vec3(0.55, 0.73, 0.86), sky);
    env *= 1.0 - 0.37 * overcast;
    if (has_mirror > 0.5) {
        vec4 clip = mirror_matrix * vec4(pos, 1.0);
        vec2 m = 0.5 + 0.5 * clip.xy / max(clip.w, 0.001);
        m += vec2(h.y, -h.z) * 0.058;
        vec2 margin = min(m, 1.0 - m);
        float fade = smoothstep(0.0, 0.065, min(margin.x, margin.y));
        vec4 sampleColor = texture2D(mirror_map, clamp(m, 0.0, 1.0));
        vec3 linear = sampleColor.rgb / max(0.001, sampleColor.a);
        vec3 reflected = sqrt(max(vec3(0.0), linear / (1.0 + linear)));
        env = mix(env, reflected, fade * sampleColor.a);
    }
    float f = 0.09 + 0.88 * pow(1.0 - facing, 4.5);
    water = mix(water, env, f);
    float shine = max(0.0, dot(r, normalize(sun_dir)));
    water += vec3(1.0, 0.93, 0.78) * (1.0 - overcast)
          * (0.74 * pow(shine, 360.0) + 0.075 * pow(shine, 30.0));
    // Keep foam continuous as each moving noise sample wraps.
    float phase = fract(water_time * 0.125);
    vec2 uvFoam = 5.6 * pos.xz + 0.27 * water_time;
    vec2 shift = 5.6 * 8.0 * bed.gb;
    float a = noise2d(uvFoam - (phase - 0.5) * shift);
    float b = noise2d(uvFoam - (fract(phase + 0.5) - 0.5) * shift);
    float foam = mix(a, b, abs(phase * 2.0 - 1.0));
    float wash = 1.0 - smoothstep(0.02, 0.36, bed.r + 0.06 *
                  sin(water_time * 2.2 + foam * 4.0));
    float rapid = smoothstep(0.46, 1.3, length(bed.gb));
    float lace = smoothstep(0.53, 0.85, foam + 0.14 * h.y);
    float froth = lace * (0.66 * wash + 0.35 * rapid);
    water = mix(water, vec3(0.83, 0.93, 0.9), clamp(foam_scale * froth, 0.0, 1.0));
    water = mix(water, vec3(0.9, 0.97, 1.0), min(0.65, 0.58 * rain.z));
    water = mix(water, env, 0.73 * smoothstep(24.0, 75.0, t));
    gl_FragColor = vec4(mix(scene.rgb, water, edge), mix(scene.a, 1.0, edge));
}
