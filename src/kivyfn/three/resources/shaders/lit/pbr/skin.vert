attribute vec4 v_joints;
attribute vec4 v_weights;
uniform int use_skinning;
uniform mat4 joint_matrices[KIVYFN_JOINTS];

mat4 jointBlend() {
    float total = dot(v_weights, vec4(1.0));
    if (total <= 0.0) return mat4(1.0);
    vec4 w = v_weights / total;
    return w.x * joint_matrices[int(v_joints.x)]
         + w.y * joint_matrices[int(v_joints.y)]
         + w.z * joint_matrices[int(v_joints.z)]
         + w.w * joint_matrices[int(v_joints.w)];
}
