// Capture linear diffuse radiance only. No sampling of the receiver or
// its reflection texture. An alpha of zero leaves the sky visible.
uniform float reflection_height;

void main() {
    if (world.y < reflection_height) discard;
    vec3 base = pbrBaseColor();
    vec3 n = normalize(normal);
    float cosine = dot(n, normalize(-light_direction));
    float diffuse = max(0.0, cosine);
    if (backlight_factor > 0.0) {
        diffuse += max(0.0, -cosine) * 0.5 * backlight_factor;
    }
    vec3 sun = light_color * (light_intensity * diffuse / PI);
    gl_FragColor = vec4(base * (ambient_color + sun) + emissive_factor, 1.0);
}
