#ifdef GL_ES
precision highp float;
#endif

void main() {
    // Store ~16 bits in RG. A white clear decodes beyond the far plane.
    float depth = gl_FragCoord.z * 255.0;
    gl_FragColor = vec4(floor(depth) / 255.0, fract(depth), 0.0, 1.0);
}
