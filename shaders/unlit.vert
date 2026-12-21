#version 450

// Шейдер для визуализации источников света: без освещения,
// постоянный цвет. Данные — через push-константы.
layout(push_constant) uniform Push {
    mat4 mvp;
    vec4 color;
} pc;

layout(location = 0) in vec3 inPosition;

void main() {
    gl_Position = pc.mvp * vec4(inPosition, 1.0);
}
