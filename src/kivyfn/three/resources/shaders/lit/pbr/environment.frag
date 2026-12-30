#define KIVYFN_ENVIRONMENT
uniform sampler2D kfn_environment;
// Panorama dimensions, inverse atlas dimensions.
uniform vec4 kfn_env_size;
// Longitude offset in turns, linear radiance scale.
uniform vec2 kfn_env_params;

vec2 panoramaUV(vec3 d) {
    float longitude = 0.0;
    if (abs(d.x) + abs(d.z) > 0.0001) {
        longitude = atan(d.x, d.z) / (2.0 * PI);
    }
    float u = fract(0.5 + longitude + kfn_env_params.x);
    return vec2(u, acos(clamp(d.y, -1.0, 1.0)) / PI);
}

vec2 tileUV(vec2 uv, float index) {
    vec2 size = kfn_env_size.xy * 0.5;
    vec2 tile = vec2(mod(index, 2.0), floor(index * 0.5));
    vec2 origin = tile * (size + 2.0) + vec2(1.0, kfn_env_size.y + 3.0);
    return (origin + uv * size) * kfn_env_size.zw;
}

vec3 radiance(vec2 uv) {
    vec3 value = texture2D(kfn_environment, uv).rgb;
    return value * value;
}

vec3 environmentLight(vec3 n, vec3 v, vec3 diffuse, vec3 f0, float r) {
    vec2 uv = panoramaUV(reflect(-v, n));
    // The sharp tile corresponds to the shader's roughness floor of 0.1.
    float level = clamp(min(10.0 * (r - 0.1), 5.0 * r), 0.0, 5.0);
    float lower = min(floor(level), 4.0);
    vec2 sharp = (1.0 + uv * kfn_env_size.xy) * kfn_env_size.zw;
    vec2 lo = lower < 1.0 ? sharp : tileUV(uv, lower - 1.0);
    vec3 a = radiance(lo);
    vec3 b = radiance(tileUV(uv, lower));
    vec3 reflection = mix(a, b, level - lower);
    vec3 irradiance = radiance(tileUV(panoramaUV(n), 4.0));

    // Split-sum BRDF. The last atlas tile contains scale and bias.
    vec2 angle = vec2(clamp(dot(n, v), 0.0, 1.0), r);
    vec2 brdf = texture2D(kfn_environment, tileUV(angle, 5.0)).rg;
    vec3 spec = f0 * brdf.x + brdf.y;
    vec3 indirect = (1.0 - spec) * diffuse * irradiance + spec * reflection;
    return indirect * kfn_env_params.y;
}
