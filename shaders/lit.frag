#version 450
#extension GL_GOOGLE_include_directive : require

#include "common.glsl"

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inWorldNormal;
layout(location = 2) in vec2 inUV;

layout(location = 0) out vec4 outColor;

vec3 fancySample(sampler2D tex, vec2 uv) {
    float t = draw.time * draw.speed;

    // бегущая текстура: равномерный сдвиг UV
    vec2 uv1 = uv + vec2(0.10, 0.05) * t;

    // поворот вокруг центра тайла + дыхание масштаба
    vec2 c = fract(uv) - 0.5;
    float a = 0.6 * t;
    mat2 rot = mat2(cos(a), sin(a), -sin(a), cos(a));
    vec2 uv2 = rot * c * (1.0 + 0.25 * sin(1.3 * t)) + 0.5 + floor(uv);

    // волновое искажение (как отражение в воде)
    vec2 uv3 = uv + 0.04 * vec2(sin(uv.y * 18.0 + 3.0 * t), cos(uv.x * 18.0 + 2.0 * t));

    vec3 s1 = texture(tex, uv1).rgb;
    vec3 s2 = texture(tex, uv2).rgb;
    vec3 s3 = texture(tex, uv3).rgb;
    vec3 mixed = 0.4 * s1 + 0.3 * s2 + 0.3 * s3;

    // модуляция цвета: плавный перелив по кругу цветов
    vec3 tint = 0.6 + 0.4 * cos(6.2831853 * (0.15 * t + vec3(0.0, 0.33, 0.67)));

    return mix(texture(tex, uv).rgb, mixed * tint * 1.3, draw.strength);
}

vec3 sampleTex(sampler2D tex, vec2 uv) {
    if ((draw.flags & FLAG_FANCY_SAMPLING) != 0u) {
        return fancySample(tex, uv);
    }
    return texture(tex, uv).rgb;
}


// Освещение
vec3 g_albedo;      // цвет поверхности в текущем фрагменте
vec3 g_specular;    // цвет блика с учётом specular-карты

vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 radiance) {
    float NdotL = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float spec = NdotL > 0.0 ? pow(max(dot(N, H), 0.0), object.specular.w) : 0.0;
    return (g_albedo * NdotL + g_specular * spec) * radiance;
}

float attenuation(float distanceSquared) {
    return 1.0 / max(distanceSquared, 1e-4);
}

void main() {
    // Материал из текстур
    g_albedo = sampleTex(albedoTexture, inUV) * object.albedo.rgb;

    // specular-карта: где тексель чёрный — блика нет
    g_specular = texture(specularTexture, inUV).rgb * object.specular.rgb;
    
    // emissive-карта: собственное свечение, не зависит от освещения
    vec3 emissive = sampleTex(emissiveTexture, inUV) * object.emissive.rgb * object.emissive.w;

    vec3 N = normalize(inWorldNormal);
    vec3 V = normalize(scene.cameraPos.xyz - inWorldPos);

    vec3 color = scene.ambient.rgb * g_albedo;

    if (scene.sunDirection.w > 0.5) {
        vec3 L = normalize(-scene.sunDirection.xyz);
        color += blinnPhong(N, V, L, scene.sunColor.rgb * scene.sunColor.w);
    }

    for (uint i = 0u; i < scene.lightCounts.x; ++i) {
        PointLight light = pointLights[i];
        vec3 toLight = light.position.xyz - inWorldPos;
        float d2 = dot(toLight, toLight);
        vec3 L = toLight * inversesqrt(d2);
        color += blinnPhong(N, V, L, light.color.rgb * light.color.w * attenuation(d2));
    }

    for (uint i = 0u; i < scene.lightCounts.y; ++i) {
        SpotLight light = spotLights[i];
        vec3 toLight = light.position.xyz - inWorldPos;
        float d2 = dot(toLight, toLight);
        vec3 L = toLight * inversesqrt(d2);

        float theta = dot(-L, normalize(light.direction.xyz));
        float epsilon = light.cutoff.x - light.cutoff.y;
        float spot = epsilon > 1e-5
            ? clamp((theta - light.cutoff.y) / epsilon, 0.0, 1.0)
            : step(light.cutoff.y, theta);
        if (spot <= 0.0) continue;

        color += blinnPhong(N, V, L, light.color.rgb * light.color.w * attenuation(d2) * spot);
    }

    // Emissive прибавляется ПОСЛЕ расчёта Блинна-Фонга, минуя его
    outColor = vec4(color + emissive, 1.0);
}
