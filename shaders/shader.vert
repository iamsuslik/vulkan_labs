#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;

layout(location = 0) out vec3 fragColor;


layout(set = 0, binding = 0) uniform ObjectUBO {
    mat4 mvp;        // projection * view * model
    vec4 tintColor;  // rgb — цвет из интерфейса, w — флаг «использовать цвет вершин»
} ubo;

void main() {
    gl_Position = ubo.mvp * vec4(inPosition, 1.0);

    // Доп. задание 5: цвет из UI умножается на процедурный цвет вершины
    vec3 base = mix(vec3(1.0), inColor, ubo.tintColor.w);
    fragColor = base * ubo.tintColor.rgb;
}
