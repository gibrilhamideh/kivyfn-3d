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

#ifdef BLOOM_EXTRACT
uniform float threshold;

// Select the four source highlights before averaging. Keeping some peak
// weight lets saturated lamps contribute without turning all foliage white.
vec3 highlight(vec2 uv) {
    vec3 color = texture2D(texture0, uv).rgb;
    float peak = max(color.r, max(color.g, color.b));
    float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
    float value = mix(luma, peak, 0.65);
    return color * smoothstep(0.0, 0.12, value - threshold);
}

void main() {
    vec2 p = tex_coord0;
    vec2 d = texel_size * 0.5;
    vec2 e = vec2(d.x, -d.y);
    vec3 a = highlight(p - d) + highlight(p + d);
    vec3 b = highlight(p - e) + highlight(p + e);
    gl_FragColor = vec4((a + b) * 0.25, 1.0);
}
#elif defined(BLOOM_DOWN)
void main() {
    vec2 p = tex_coord0;
    vec2 d = texel_size;
    vec2 e = vec2(d.x, -d.y);
    vec3 a = texture2D(texture0, p - d).rgb + texture2D(texture0, p + d).rgb;
    vec3 b = texture2D(texture0, p - e).rgb + texture2D(texture0, p + e).rgb;
    gl_FragColor = vec4(texture2D(texture0, p).rgb * 0.5 + (a + b) * 0.125, 1.0);
}
#elif defined(BLOOM_UP)
uniform sampler2D finer;
uniform float spread;

void main() {
    vec2 p = tex_coord0;
    vec2 x = vec2(texel_size.x, 0.0);
    vec2 y = vec2(0.0, texel_size.y);
    // Normalized 3x3 tent on the coarser level. Keep a sharp inner glow.
    vec3 sum = 4.0 * texture2D(texture0, p).rgb;
    sum += 2.0 * (texture2D(texture0, p - x).rgb + texture2D(texture0, p + x).rgb);
    sum += 2.0 * (texture2D(texture0, p - y).rgb + texture2D(texture0, p + y).rgb);
    sum += texture2D(texture0, p - x - y).rgb + texture2D(texture0, p + x + y).rgb;
    sum += texture2D(texture0, p - x + y).rgb + texture2D(texture0, p + x - y).rgb;
    vec3 inner = texture2D(finer, p).rgb;
    gl_FragColor = vec4(mix(inner, sum / 16.0, spread), 1.0);
}
#else
uniform sampler2D glow;
uniform float intensity;
uniform vec2 bloom_step;

void main() {
    vec2 p = tex_coord0;
    vec2 d = bloom_step;
    vec2 e = vec2(d.x, -d.y);
    vec3 a = texture2D(glow, p - d).rgb + texture2D(glow, p + d).rgb;
    vec3 b = texture2D(glow, p - e).rgb + texture2D(glow, p + e).rgb;
    vec3 light = clamp((a + b) * (0.25 * intensity), 0.0, 1.0);
    vec4 scene = texture2D(texture0, p);
    // Screen blend within the premultiplied scene. Leave empty pixels clear.
    scene.rgb += max(vec3(scene.a) - scene.rgb, vec3(0.0)) * light;
    gl_FragColor = scene;
}
#endif
