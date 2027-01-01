// Shared by the PBR and depth passes. One prepainted weight per vertex.
// Response is a pair of maximum displacements in world units.
#define KIVYFN_WIND
attribute vec4 v_color;
uniform vec2 wind_response;
uniform vec4 wind_flow;
uniform vec4 wind_contact;
uniform vec4 wind_trail;

vec3 windOffset(vec3 p) {
    vec3 offset = vec3(0.0);
    float sway = wind_response.x * wind_flow.z;
    if (sway > 0.0) {
        // Coordinates come from the undeformed point, independent of camera,
        // batching and LOD. Nearby stems share a gust but flutter separately.
        vec2 dir = wind_flow.xy;
        float phase = wind_flow.w;
        float along = dot(p.xz, dir);
        float across = dot(p.xz, vec2(-dir.y, dir.x));
        float gust = sin(0.72 * along + 0.35 * across - phase);
        float wave = sin(1.49 * along - 0.61 * across - 2.35 * phase);
        float ripple = sin(3.4 * along + 1.3 * p.y - 4.85 * phase);
        float force = 0.22 + 0.43 * gust + 0.23 * wave + 0.12 * ripple;
        offset.xz = dir * (force * sway);
    }
    if (wind_response.y > 0.0 && wind_contact.w > 0.0) {
        // The tail eases pressure behind a moving contact. Soften the axis
        // so a tip directly under the center folds down without flipping.
        vec3 d = p - wind_contact.xyz;
        float t = clamp(dot(d, wind_trail.xyz) * wind_trail.w, 0.0, 1.0);
        d -= wind_trail.xyz * t;
        d *= wind_contact.w;
        float load = 1.0 - smoothstep(0.02, 1.0, dot(d, d));
        vec2 away = d.xz * inversesqrt(0.012 + dot(d.xz, d.xz));
        float trail = length(wind_trail.xyz) * wind_contact.w;
        float fade = min(0.72, 0.73 * trail);
        float bend = load * (1.0 - fade * t) * wind_response.y;
        offset.xz += 0.8 * bend * away;
        offset.y -= 0.6 * bend;
    }
    return offset * clamp(v_color.w, 0.0, 1.0);
}
