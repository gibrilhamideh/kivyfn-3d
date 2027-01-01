#ifdef GL_ES
precision highp float;
precision highp sampler2D;
#endif

varying vec2 tex_coord0;
uniform sampler2D texture0;
uniform sampler2D motion_map;
uniform vec2 texel_size;
uniform vec2 blur_settings;

void main() {
    vec2 uv = tex_coord0;
    vec4 color = texture2D(texture0, uv);
    vec4 flow = texture2D(motion_map, uv);
    vec2 v = (flow.rg * 255.0 - 128.0) / 127.0;
    vec2 pixels = v * abs(v) * 128.0;
    float speed = length(pixels);
    float radius = min(blur_settings.y, 0.5 * speed * blur_settings.x);
    if (radius < 0.35 || color.a <= 0.0) {
        gl_FragColor = color;
        return;
    }
    vec2 offset = pixels * (radius / speed) * texel_size;
    vec3 sum = color.rgb;
    float total = color.a;
    for (int i = 1; i <= BLUR_SAMPLES / 2; ++i) {
        float t = float(i) / float(BLUR_SAMPLES / 2);
        for (int j = 0; j < 2; ++j) {
            vec2 p = uv + offset * (j == 0 ? t : -t);
            vec4 neighbor = texture2D(motion_map, p);
            // Reject unrelated layers and slow silhouettes in the streak.
            float dz = abs(neighbor.b - flow.b);
            float weight = 1.0 - smoothstep(0.005, 0.022, dz);
            vec2 d = neighbor.rg - flow.rg;
            weight *= 1.0 - smoothstep(0.002, 0.021, dot(d, d));
            weight *= 1.0 - 0.35 * t;
            vec4 sampleColor = texture2D(texture0, p);
            sum += sampleColor.rgb * weight;
            total += sampleColor.a * weight;
        }
    }
    gl_FragColor = vec4(sum * (color.a / total), color.a);
}
