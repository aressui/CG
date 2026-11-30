#version 450

layout(location = 0) in vec3 inPosition;

// Set 0 holds only the light view-projection matrix (it replaces the scene UBO in the shadow pass).
layout(set = 0, binding = 0) uniform ShadowUBO {
    mat4 lightViewProj;
} shadow;

// Set 1 is the same material set as in the main pass; only the model matrix is needed here.
layout(set = 1, binding = 0) uniform ModelUBO {
    mat4 model;
} obj;

void main() {
    gl_Position = shadow.lightViewProj * obj.model * vec4(inPosition, 1.0);
}
