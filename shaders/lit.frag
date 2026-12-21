#version 450
#extension GL_GOOGLE_include_directive : require

#include "common.glsl"

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inWorldNormal;

layout(location = 0) out vec4 outColor;

// Модель Блинна-Фонга для одного источника.
//   N — нормаль, V — направление на камеру, L — направление на источник,
//   radiance — цвет * интенсивность * затухание.
vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 radiance) {
    float NdotL = max(dot(N, L), 0.0);

    // Полувектор: биссектриса между направлением на свет и на наблюдателя.
    // Блик максимален, когда нормаль совпадает с H.
    vec3 H = normalize(L + V);
    float spec = NdotL > 0.0 ? pow(max(dot(N, H), 0.0), object.specular.w) : 0.0;

    vec3 diffuse = object.albedo.rgb * NdotL;
    vec3 specular = object.specular.rgb * spec;
    return (diffuse + specular) * radiance;
}

// Закон обратных квадратов: освещённость падает как 1 / d^2.
float attenuation(float distanceSquared) {
    return 1.0 / max(distanceSquared, 1e-4);
}

void main() {
    // После интерполяции нормаль уже не единичная — нормализуем
    vec3 N = normalize(inWorldNormal);
    vec3 V = normalize(scene.cameraPos.xyz - inWorldPos);

    // Рассеянный (фоновый) свет: грубое приближение переотражённого света
    vec3 color = scene.ambient.rgb * object.albedo.rgb;

    // 1. Направленный источник (солнце): одинаковое направление во всех точках,
    //    затухания нет.
    if (scene.sunDirection.w > 0.5) {
        vec3 L = normalize(-scene.sunDirection.xyz);
        color += blinnPhong(N, V, L, scene.sunColor.rgb * scene.sunColor.w);
    }

    // 2. Точечные источники
    for (uint i = 0u; i < scene.lightCounts.x; ++i) {
        PointLight light = pointLights[i];
        vec3 toLight = light.position.xyz - inWorldPos;
        float d2 = dot(toLight, toLight);
        vec3 L = toLight * inversesqrt(d2);
        vec3 radiance = light.color.rgb * light.color.w * attenuation(d2);
        color += blinnPhong(N, V, L, radiance);
    }

    // 3. Прожекторы: точечный источник, ограниченный конусом
    for (uint i = 0u; i < scene.lightCounts.y; ++i) {
        SpotLight light = spotLights[i];
        vec3 toLight = light.position.xyz - inWorldPos;
        float d2 = dot(toLight, toLight);
        vec3 L = toLight * inversesqrt(d2);

        // cos угла между осью прожектора и направлением на точку
        float theta = dot(-L, normalize(light.direction.xyz));
        float cosInner = light.cutoff.x;
        float cosOuter = light.cutoff.y;

        // Мягкий край: внутри внутреннего конуса 1, вне внешнего 0,
        // между ними — линейный переход. Если углы равны — жёсткая граница.
        float epsilon = cosInner - cosOuter;
        float spot = epsilon > 1e-5
            ? clamp((theta - cosOuter) / epsilon, 0.0, 1.0)
            : step(cosOuter, theta);

        if (spot <= 0.0) continue;

        vec3 radiance = light.color.rgb * light.color.w * attenuation(d2) * spot;
        color += blinnPhong(N, V, L, radiance);
    }

    outColor = vec4(color, 1.0);
}
