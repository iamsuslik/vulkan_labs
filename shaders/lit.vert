#version 450
#extension GL_GOOGLE_include_directive : require

#include "common.glsl"

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec3 outWorldNormal;

void main() {
    vec4 world = object.model * vec4(inPosition, 1.0);
    outWorldPos = world.xyz;
    // w = 0: нормаль — направление, перенос на неё не влияет
    outWorldNormal = mat3(object.normalMatrix) * inNormal;
    gl_Position = scene.viewProj * world;
}
