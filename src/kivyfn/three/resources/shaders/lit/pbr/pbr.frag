#ifdef GL_ES
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
#endif

varying vec3 world;
varying vec3 normal;
varying vec2 uv;
varying vec4 tangent;
#ifdef KIVYFN_VERTEX_COLORS
varying vec3 vertexColor;
#endif

uniform vec3 camera_position;
uniform vec3 light_direction;
uniform vec3 light_color;
uniform float light_intensity;
uniform vec3 ambient_color;
uniform vec3 sky_specular;

uniform vec4 base_color;
uniform int alpha_mode;
uniform float alpha_cutoff;
uniform int double_sided;
uniform float backlight_factor;
uniform float metallic_factor;
uniform float roughness_factor;
uniform vec3 emissive_factor;

uniform sampler2D base_color_texture;
uniform sampler2D normal_texture;
uniform sampler2D metallic_roughness_texture;
uniform sampler2D emissive_texture;
uniform sampler2D occlusion_texture;
uniform int use_base_color_texture;
uniform int use_normal_texture;
uniform int use_metallic_roughness_texture;
uniform int use_emissive_texture;
uniform int use_occlusion_texture;

#pragma kivyfn directional_shadow

const float PI = 3.14159265;

#pragma kivyfn environment
#pragma kivyfn irradiance

vec3 fromSRGB(vec3 c) {
    vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
    return mix(c / 12.92, hi, step(vec3(0.04045), c));
}

vec3 toSRGB(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(12.92 * c, hi, step(vec3(0.0031308), c));
}

vec3 mappedNormal() {
    vec3 n = normalize(normal);
    if (use_normal_texture == 0 || abs(tangent.w) < 0.5) return n;
    vec3 t = tangent.xyz - n * dot(n, tangent.xyz);
    if (dot(t, t) < 0.000001) return n;
    t = normalize(t);
    vec3 b = cross(n, t) * sign(tangent.w);
    vec3 local = texture2D(normal_texture, uv).xyz * 2.0 - 1.0;
    return normalize(mat3(t, b, n) * local);
}

vec3 surfaceNormal() {
    vec3 n = mappedNormal();
    // Orient the entire mapped result using the unperturbed normal.
    // This also handles reflected transforms and crossed leaf cards.
    if (double_sided != 0 && dot(normal, camera_position - world) < 0.0)
        return -n;
    return n;
}

vec3 fresnel(vec3 f0, float cosine) {
    float x = clamp(1.0 - cosine, 0.0, 1.0);
    return f0 + (1.0 - f0) * (x * x * x * x * x);
}

// GGX distribution with height-correlated Smith visibility.
float specularTerm(float nh, float nv, float nl, float roughness) {
    float alpha = roughness * roughness;
    float a2 = alpha * alpha;
    float d = (1.0 - nh * nh) + nh * nh * a2;
    float q = alpha / d;
    float gv = nl * sqrt(nv * nv * (1.0 - a2) + a2);
    float gl = nv * sqrt(nl * nl * (1.0 - a2) + a2);
    return (q * q / PI) * (0.5 / max(gv + gl, 0.0001));
}

vec3 pbrBaseColor() {
    vec4 texel = vec4(1.0);
    if (use_base_color_texture != 0)
        texel = texture2D(base_color_texture, uv);
    if (alpha_mode != 0 && base_color.a * texel.a < alpha_cutoff)
        discard;
    vec3 base = base_color.rgb;
#ifdef KIVYFN_VERTEX_COLORS
    base *= vertexColor;
#endif
    if (use_base_color_texture != 0)
        base *= fromSRGB(texel.rgb);
    return base;
}

vec2 pbrFactors() {
    vec2 rm = vec2(roughness_factor, metallic_factor);
    if (use_metallic_roughness_texture != 0)
        rm *= texture2D(metallic_roughness_texture, uv).gb;
    return rm;
}

float pbrVisibility() {
#ifdef KIVYFN_DIRECTIONAL_SHADOW
    vec2 shadow = directionalShadow(world);
    return 1.0 - shadow.x * shadow.y;
#else
    return 1.0;
#endif
}

vec3 pbrLighting(vec3 base, vec3 n, vec2 rm, float visibility) {
    float roughness = clamp(rm.x, 0.1, 1.0);
    float metal = clamp(rm.y, 0.0, 1.0);
    vec3 diffuse = base * (1.0 - metal);
    vec3 f0 = mix(vec3(0.04), base, metal);
    vec3 v = normalize(camera_position - world);
    vec3 l = normalize(-light_direction);
    float nv = clamp(dot(n, v), 0.0001, 1.0);
    float nl = clamp(dot(n, l), 0.0, 1.0);
#ifdef KIVYFN_ENVIRONMENT
    vec3 color = environmentLight(n, v, diffuse, f0, roughness);
#else
    vec3 color = diffuse * ambient_color;

    // Optional broad sky lobe for a scene without an environment map.
    float up = reflect(-v, n).y;
    float blur = roughness * roughness;
    float horizon = smoothstep(-0.08 - blur, 0.08 + blur, up);
    float sky = mix(0.045 - 0.12 * up, 0.34 + 0.66 * up, horizon);
    sky = max(sky, 0.0);
    float grazing = max(nv, clamp(abs(dot(normal, v)), 0.0, 1.0));
    color += sky_specular * fresnel(f0, grazing) * sky * (1.0 - 0.7 * blur);
#endif
#ifdef KIVYFN_IRRADIANCE
    color += (1.0 - f0) * diffuse * probeLight(world, n);
#endif
    if (use_occlusion_texture != 0)
        color *= texture2D(occlusion_texture, uv).r;

    if (nl > 0.0) {
        vec3 h = normalize(l + v);
        float nh = clamp(dot(n, h), 0.0, 1.0);
        vec3 f = fresnel(f0, dot(v, h));
        vec3 brdf = (1.0 - f) * diffuse / PI;
        brdf += f * specularTerm(nh, nv, nl, roughness);
        color += brdf * (nl * light_intensity * visibility) * light_color;
    }
    // Broad transmission through a thin, diffusely scattering surface.
    if (backlight_factor > 0.0) {
        float through = max(-dot(n, l), 0.0);
        float forward = max(-dot(v, l), 0.0);
        float wrap = 0.12 + through * (0.55 + 0.65 * forward * forward);
        float light = wrap * backlight_factor * light_intensity * visibility;
        color += diffuse * light_color * (light / PI);
    }
    return color;
}

vec3 pbrEmission() {
    vec3 emission = emissive_factor;
    if (use_emissive_texture != 0)
        emission *= fromSRGB(texture2D(emissive_texture, uv).rgb);
    return emission;
}

#pragma kivyfn wetness

#ifndef KIVYFN_CUSTOM_FRAGMENT
void main() {
    vec3 base = pbrBaseColor();
    vec3 n = surfaceNormal();
    vec2 rm = pbrFactors();
#ifdef KIVYFN_DECALS
    float coverage = decalCoverage(world, normalize(normal));
    base *= 1.0 - coverage * 0.78;
    rm.x = mix(rm.x, 0.85, coverage);
#endif
#ifdef KIVYFN_WET
    float pool = wetCoverage(kfn_water.z);
    wetMaterial(base, rm, 1.0);
#endif
    bool lit = backlight_factor > 0.0 || dot(n, light_direction) < 0.0;
    float light = lit ? pbrVisibility() : 0.0;
    vec3 color = pbrLighting(base, n, rm, light);
#ifdef KIVYFN_WET
    if (pool > 0.0) color = wetReflection(color, pool, n);
#endif
    gl_FragColor = vec4(toSRGB(color + pbrEmission()), 1.0);
}
#endif
