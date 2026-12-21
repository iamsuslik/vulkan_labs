// Общие для шейдеров структуры. Подключается через #include
// (расширение GL_GOOGLE_include_directive поддерживают glslc и glslangValidator).

// ----- Набор дескрипторов 0: данные сцены (общие для всех объектов) -----

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;      // projection * view
    vec4 cameraPos;     // xyz — позиция камеры в мире
    vec4 ambient;       // rgb — цвет рассеянного света (уже умножен на интенсивность)
    vec4 sunDirection;  // xyz — направление, КУДА светит солнце; w — 1, если включено
    vec4 sunColor;      // rgb — цвет, w — интенсивность
    uvec4 lightCounts;  // x — число точечных, y — число прожекторных источников
} scene;

struct PointLight {
    vec4 position;      // xyz
    vec4 color;         // rgb — цвет, w — интенсивность
};

struct SpotLight {
    vec4 position;      // xyz
    vec4 direction;     // xyz — направление оси конуса (нормализовано)
    vec4 color;         // rgb — цвет, w — интенсивность
    vec4 cutoff;        // x — cos(внутр. угла), y — cos(внешн. угла)
};

// Storage-буферы: массивы неограниченного размера (runtime-sized array).
// Количество элементов не зашито в шейдер — оно приходит в scene.lightCounts.
layout(std430, set = 0, binding = 1) readonly buffer PointLightBuffer {
    PointLight pointLights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLightBuffer {
    SpotLight spotLights[];
};

// ----- Набор дескрипторов 1: материал (текстуры) + свойства моделей -----
//
// binding 0 — ДИНАМИЧЕСКИЙ uniform-буфер: в памяти лежит массив ModelUBO для всех
// объектов, а какой элемент видит шейдер, определяет динамическое смещение,
// переданное в vkCmdBindDescriptorSets. В GLSL объявляется как обычный UBO.

layout(set = 1, binding = 0) uniform ModelUBO {
    mat4 model;         // локальные -> мировые координаты
    mat4 normalMatrix;  // transpose(inverse(model)) для нормалей
    vec4 albedo;        // rgb — множитель цвета текстуры альбедо
    vec4 specular;      // rgb — цвет блика, w — коэффициент блеска (shininess)
    vec4 emissive;      // rgb — множитель свечения, w — сила свечения
    vec4 uvTransform;   // xy — масштаб UV (повторение), zw — сдвиг
} object;

layout(set = 1, binding = 1) uniform sampler2D albedoTexture;
layout(set = 1, binding = 2) uniform sampler2D specularTexture;
layout(set = 1, binding = 3) uniform sampler2D emissiveTexture;

// Push-константы: управление нетривиальным сэмплированием 

const uint FLAG_FANCY_SAMPLING = 1u;

layout(push_constant) uniform DrawPush {
    uint flags;
    float time;
    float speed;
    float strength;
} draw;
