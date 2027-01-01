#ifdef GL_ES
precision highp float;
#endif
varying vec2 tex_coord0;
uniform sampler2D texture0;
void main() {
    gl_FragColor = texture2D(texture0, tex_coord0);
}
