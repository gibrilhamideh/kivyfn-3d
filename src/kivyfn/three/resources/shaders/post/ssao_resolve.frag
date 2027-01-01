#ifdef GL_ES
precision highp float;
precision highp sampler2D;
#endif

varying vec2 tex_coord0;
uniform sampler2D texture0;
uniform sampler2D ao_mask;
uniform vec2 texel_size;

void main(void) {
    vec2 uv = tex_coord0;
    vec4 color = texture2D(texture0, uv);
    // Mask channels hold occlusion, links to -X and -Y, and validity.
    vec4 c = texture2D(ao_mask, uv);
    if (c.a == 0.0 || color.a == 0.0) {
        gl_FragColor = color;
        return;
    }
    vec2 dx = vec2(texel_size.x, 0.0);
    vec2 dy = vec2(0.0, texel_size.y);
    vec4 l = texture2D(ao_mask, uv - dx);
    vec4 r = texture2D(ao_mask, uv + dx);
    vec4 b = texture2D(ao_mask, uv - dy);
    vec4 t = texture2D(ao_mask, uv + dy);
    vec4 lb = texture2D(ao_mask, uv - dx - dy);
    vec4 rb = texture2D(ao_mask, uv + dx - dy);
    vec4 lt = texture2D(ao_mask, uv - dx + dy);
    vec4 rt = texture2D(ao_mask, uv + dx + dy);

    // Filter only the occlusion. A diagonal must connect to the center
    // through both adjacent edges, including around thin silhouettes.
    vec4 sides = vec4(c.g * l.a, r.g, c.b * b.a, t.b);
    vec4 corners = sides.xyxy * sides.zzww;
    corners *= vec4(l.b, r.b, lt.b, rt.b) * vec4(b.g, rb.g, t.g, rt.g);
    corners *= vec4(lb.a, rb.a, lt.a, rt.a);
    float total = 4.0 + dot(sides, vec4(2.0)) + dot(corners, vec4(1.0));
    float sum = 4.0 * c.r + 2.0 * dot(sides, vec4(l.r, r.r, b.r, t.r));
    sum += dot(corners, vec4(lb.r, rb.r, lt.r, rt.r));
    gl_FragColor = vec4(color.rgb * (1.0 - sum / total), color.a);
}
