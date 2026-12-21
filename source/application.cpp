#include "application.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <imgui.h>

#include "math.hpp"
#include "mesh.hpp"
#include "vk_utils.hpp"

namespace application {

using math::Mat4;
using math::Vec3;
using graphics::internal::context;

namespace {


struct SceneUBO {
	float view_proj[16];
	float camera_pos[4];
	float ambient[4];
	float sun_direction[4];
	float sun_color[4];
	uint32_t light_counts[4];
};

struct ModelUBO {
	float model[16];
	float normal_matrix[16];
	float albedo[4];
	float specular[4];
	float emissive[4];
	float uv_transform[4];
};

struct GpuPointLight {
	float position[4];
	float color[4];
};

struct GpuSpotLight {
	float position[4];
	float direction[4];
	float color[4];
	float cutoff[4];
};

static_assert(sizeof(SceneUBO) == 64 + 5 * 16, "SceneUBO layout");
static_assert(sizeof(ModelUBO) == 2 * 64 + 4 * 16, "ModelUBO layout");
static_assert(sizeof(GpuPointLight) == 32, "std430 PointLight");
static_assert(sizeof(GpuSpotLight) == 64, "std430 SpotLight");

struct UnlitPush {
	float mvp[16];
	float color[4];
};

// Push-константы освещаемого конвейера (layout(push_constant) DrawPush)
struct DrawPush {
	uint32_t flags;
	float time;
	float speed;
	float strength;
};
constexpr uint32_t flag_fancy_sampling = 1u;

void store(float* dst, const Vec3& v, float w) { dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = w; }
void store(float* dst, const float* rgb, float w) { dst[0] = rgb[0]; dst[1] = rgb[1]; dst[2] = rgb[2]; dst[3] = w; }



// Сцена на стороне CPU

struct GpuMesh {
	vkutil::Buffer vertices;
	vkutil::Buffer indices;
	uint32_t index_count = 0;
};

// Набор текстур (материал). Для каждого — свой набор дескрипторов set = 1
struct TextureSet {
	std::string name;
	vkutil::Texture albedo, specular, emissive;
	VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
};

struct Material {
	float albedo[3] = { 1.0f, 1.0f, 1.0f }; // множитель текстуры
	float specular[3] = { 1.0f, 1.0f, 1.0f };
	float shininess = 32.0f;
	float emissive[3] = { 1.0f, 1.0f, 1.0f };
	float emissive_strength = 1.0f;
	float uv_scale[2] = { 1.0f, 1.0f };
	int texture = 0;
};

struct SceneObject {
	std::string name;
	const GpuMesh* mesh = nullptr;

	Vec3 position;
	Vec3 rotation_deg;
	Vec3 scale{ 1.0f, 1.0f, 1.0f };
	float spin_speed = 0.0f;
	Material material;

	ModelUBO ubo_data{};
};

struct Camera {
	Vec3 position{ 0.0f, 2.2f, 6.5f };
	float yaw_deg = 0.0f;
	float pitch_deg = -15.0f;
	float fov_deg = 60.0f;
	float move_speed = 3.0f;
	float mouse_sensitivity = 0.15f;

	Vec3 forward() const {
		const float yaw = math::radians(yaw_deg), pitch = math::radians(pitch_deg);
		return { std::cos(pitch) * std::sin(yaw), std::sin(pitch), -std::cos(pitch) * std::cos(yaw) };
	}
	Vec3 right() const { return math::normalize(math::cross(forward(), { 0.0f, 1.0f, 0.0f })); }
	Mat4 view() const { return Mat4::lookAt(position, position + forward(), { 0.0f, 1.0f, 0.0f }); }
};

struct DirectionalLight {
	bool enabled = true;
	Vec3 direction{ -0.4f, -1.0f, -0.3f }; // куда светит
	float color[3] = { 1.0f, 0.95f, 0.85f };
	float intensity = 0.35f;
};

struct PointLight {
	Vec3 position;
	float color[3] = { 1.0f, 1.0f, 1.0f };
	float intensity = 4.0f;
	bool orbit = false; // анимация: вращение вокруг оси Y
	float orbit_radius = 2.5f;
	float orbit_speed = 0.8f;
	float orbit_angle = 0.0f;
};

struct SpotLight {
	Vec3 position{ 0.0f, 4.0f, 2.0f };
	Vec3 direction{ 0.0f, -1.0f, -0.5f };
	float color[3] = { 1.0f, 1.0f, 1.0f };
	float intensity = 10.0f;
	float inner_deg = 15.0f;
	float outer_deg = 25.0f;
	bool attach_to_camera = false;  // «фонарик»
};



// Vulkan-объекты
VkDescriptorSetLayout scene_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout material_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkSampler texture_sampler = VK_NULL_HANDLE;
VkDescriptorSet scene_set = VK_NULL_HANDLE;

VkPipelineLayout lit_layout = VK_NULL_HANDLE;
VkPipelineLayout unlit_layout = VK_NULL_HANDLE;
VkPipeline lit_pipeline = VK_NULL_HANDLE;
VkPipeline unlit_mesh_pipeline = VK_NULL_HANDLE;
VkPipeline unlit_line_pipeline = VK_NULL_HANDLE;

vkutil::Buffer scene_ubo;
vkutil::Buffer model_dynamic_ubo;
VkDeviceSize model_ubo_stride = 0;
constexpr uint32_t max_objects = 64;
std::vector<uint8_t> model_ubo_staging;

vkutil::Texture black_texture;
std::vector<TextureSet> texture_sets;
vkutil::Buffer point_light_ssbo;
vkutil::Buffer spot_light_ssbo;
vkutil::Buffer line_vertices;
constexpr uint32_t max_line_vertices = 16384;

GpuMesh cone_mesh, plane_mesh, sphere_mesh;

// Сцена
Camera camera;
float ambient_color[3] = { 0.6f, 0.7f, 1.0f };
float ambient_intensity = 0.08f;
DirectionalLight sun;
std::vector<PointLight> point_lights;
std::vector<SpotLight> spot_lights;
std::vector<SceneObject> objects;

bool animate_lights = true;
bool show_light_gizmos = true;
float gizmo_length = 1.5f;
int selected_object = 0;

int fancy_object = 2;
float fancy_speed = 1.0f;
float fancy_strength = 1.0f;

double last_time = -1.0;
float scene_time = 0.0f;


SceneUBO scene_data{};
std::vector<GpuPointLight> gpu_point_lights;
std::vector<GpuSpotLight> gpu_spot_lights;
std::vector<Vec3> line_data;
struct GizmoDraw { Mat4 mvp; float color[3]; };
std::vector<GizmoDraw> gizmo_spheres;
uint32_t line_outer_count = 0; // сколько вершин линий рисовать белым
Mat4 view_proj_matrix;




bool uploadMesh(const mesh::MeshData& md, GpuMesh& out) {
	out.index_count = uint32_t(md.indices.size());
	return vkutil::createDeviceBuffer(sizeof(mesh::Vertex) * md.vertices.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                                  md.vertices.data(), out.vertices) &&
	       vkutil::createDeviceBuffer(sizeof(uint32_t) * md.indices.size(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
	                                  md.indices.data(), out.indices);
}


bool loadTextureSet(const char* name, const char* base, bool has_specular, bool has_emissive) {
	TextureSet ts;
	ts.name = name;
	const std::string prefix = std::string("assets/textures/") + base;
	if (!vkutil::loadTexture((prefix + "_albedo.png").c_str(), VK_FORMAT_R8G8B8A8_SRGB, ts.albedo)) return false;
	if (has_specular && !vkutil::loadTexture((prefix + "_specular.png").c_str(), VK_FORMAT_R8G8B8A8_UNORM, ts.specular)) return false;
	if (has_emissive && !vkutil::loadTexture((prefix + "_emissive.png").c_str(), VK_FORMAT_R8G8B8A8_SRGB, ts.emissive)) return false;
	texture_sets.push_back(ts);
	return true;
}

void writeImageDescriptor(VkDescriptorSet set, uint32_t binding, const vkutil::Texture& texture) {
	const VkDescriptorImageInfo info = {
		.sampler = texture_sampler,
		.imageView = texture.view,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};
	const VkWriteDescriptorSet write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = set,
		.dstBinding = binding,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.pImageInfo = &info,
	};
	vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
}

void destroyMesh(GpuMesh& m) {
	vkutil::destroy(m.vertices);
	vkutil::destroy(m.indices);
}

void writeBufferDescriptor(VkDescriptorSet set, uint32_t binding, VkDescriptorType type, const vkutil::Buffer& buffer,
                           VkDeviceSize range = VK_WHOLE_SIZE) {
	const VkDescriptorBufferInfo info = { .buffer = buffer.buffer, .offset = 0, .range = range };
	const VkWriteDescriptorSet write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = set,
		.dstBinding = binding,
		.descriptorCount = 1,
		.descriptorType = type,
		.pBufferInfo = &info,
	};
	vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
}



bool ensureStorageCapacity(vkutil::Buffer& buffer, VkDeviceSize needed, uint32_t binding) {
	if (buffer.buffer != VK_NULL_HANDLE && buffer.size >= needed) {
		return true;
	}

	VkDeviceSize capacity = std::max<VkDeviceSize>(buffer.size, 256);
	while (capacity < needed) capacity *= 2;

	vkutil::destroy(buffer);
	if (!vkutil::createHostBuffer(capacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr, buffer)) {
		return false;
	}
	writeBufferDescriptor(scene_set, binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, buffer);
	return true;
}

SceneObject& addObject(const char* name, const GpuMesh& m, Vec3 pos, Vec3 scale, Material mat) {
	SceneObject obj;
	obj.name = name;
	obj.mesh = &m;
	obj.position = pos;
	obj.scale = scale;
	obj.material = mat;
	objects.push_back(obj);
	return objects.back();
}

void buildScene() {
	auto mat = [](int tex, float shininess, float u = 1.0f, float v = 1.0f) {
		Material m;
		m.texture = tex;
		m.shininess = shininess;
		m.uv_scale[0] = u; m.uv_scale[1] = v;
		return m;
	};
	Material lava = mat(2, 32.0f, 3.0f, 1.0f);
	lava.emissive_strength = 2.0f;
	Material scifi = mat(3, 96.0f, 4.0f, 1.0f);
	Material checker = mat(4, 32.0f, 2.0f, 1.0f);
	Material bricks = mat(0, 16.0f, 3.0f, 1.5f);
	Material floor = mat(1, 48.0f, 3.0f, 3.0f);
	Material wall = mat(0, 16.0f, 4.0f, 2.0f);

	addObject("Cone (variant 9)", cone_mesh, { 0.0f, 0.7f * 1.4f, 0.0f }, { 1.4f, 1.4f, 1.4f }, lava).spin_speed = 0.3f;
	addObject("Cone sci-fi", cone_mesh, { -2.6f, 0.7f, -1.2f }, { 1.0f, 1.0f, 1.0f }, scifi);
	addObject("Cone fancy sampling", cone_mesh, { 2.5f, 0.7f * 0.8f, -0.8f }, { 0.8f, 0.8f, 0.8f }, checker);
	addObject("Cone bricks", cone_mesh, { 1.6f, 0.7f * 0.6f, 1.8f }, { 0.6f, 0.6f, 0.6f }, bricks);
	SceneObject& lying = addObject("Cone lying", cone_mesh, { -1.6f, 0.45f, 1.6f }, { 0.7f, 0.7f, 0.7f }, scifi);
	lying.rotation_deg = { 0.0f, 30.0f, 90.0f };
	addObject("Floor", plane_mesh, { 0.0f, 0.0f, 0.0f }, { 1.0f, 1.0f, 1.0f }, floor);
	SceneObject& back = addObject("Back wall", plane_mesh, { 0.0f, 2.5f, -5.0f }, { 1.0f, 1.0f, 0.5f }, wall);
	back.rotation_deg = { 90.0f, 0.0f, 0.0f };
	SceneObject& left = addObject("Left wall", plane_mesh, { -5.0f, 2.5f, 0.0f }, { 0.5f, 1.0f, 1.0f }, wall);
	left.rotation_deg = { 0.0f, 0.0f, -90.0f };

	// Источники
	PointLight p1; p1.position = { 2.0f, 1.5f, 1.0f }; p1.color[0] = 1.0f; p1.color[1] = 0.45f; p1.color[2] = 0.2f;
	p1.orbit = true; p1.orbit_radius = 2.4f; p1.orbit_speed = 0.7f;
	PointLight p2; p2.position = { -2.0f, 2.0f, 0.5f }; p2.color[0] = 0.3f; p2.color[1] = 0.6f; p2.color[2] = 1.0f;
	p2.orbit = true; p2.orbit_radius = 3.0f; p2.orbit_speed = -0.4f; p2.orbit_angle = 2.5f;
	point_lights = { p1, p2 };

	SpotLight s1; s1.position = { 0.0f, 4.5f, 2.5f }; s1.direction = math::normalize({ 0.0f, -1.0f, -0.6f });
	s1.color[0] = 1.0f; s1.color[1] = 0.95f; s1.color[2] = 0.8f;
	SpotLight s2; s2.position = { -3.5f, 3.5f, -3.0f }; s2.direction = math::normalize({ 0.6f, -1.0f, 0.4f });
	s2.color[0] = 0.4f; s2.color[1] = 1.0f; s2.color[2] = 0.5f; s2.inner_deg = 10.0f; s2.outer_deg = 22.0f; s2.intensity = 30.0f;
	spot_lights = { s1, s2 };
}



// Интерфейс

void cameraControls(float dt) {
	const ImGuiIO& io = ImGui::GetIO();

	
	if (!io.WantCaptureMouse && ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
		camera.yaw_deg += io.MouseDelta.x * camera.mouse_sensitivity;
		camera.pitch_deg -= io.MouseDelta.y * camera.mouse_sensitivity;
	}
	camera.pitch_deg = std::clamp(camera.pitch_deg, -89.0f, 89.0f);

	
	if (!io.WantCaptureKeyboard) {
		Vec3 move;
		const Vec3 f = camera.forward(), r = camera.right(), up{ 0.0f, 1.0f, 0.0f };
		if (ImGui::IsKeyDown(ImGuiKey_W)) move = move + f;
		if (ImGui::IsKeyDown(ImGuiKey_S)) move = move - f;
		if (ImGui::IsKeyDown(ImGuiKey_D)) move = move + r;
		if (ImGui::IsKeyDown(ImGuiKey_A)) move = move - r;
		if (ImGui::IsKeyDown(ImGuiKey_E) || ImGui::IsKeyDown(ImGuiKey_Space)) move = move + up;
		if (ImGui::IsKeyDown(ImGuiKey_Q) || ImGui::IsKeyDown(ImGuiKey_LeftCtrl)) move = move - up;
		const float speed = camera.move_speed * (ImGui::IsKeyDown(ImGuiKey_LeftShift) ? 3.0f : 1.0f);
		if (math::length(move) > 0.0f) {
			camera.position = camera.position + math::normalize(move) * (speed * dt);
		}
	}
}

void editDirection(const char* label, Vec3& dir) {
	float v[3] = { dir.x, dir.y, dir.z };
	if (ImGui::DragFloat3(label, v, 0.01f, -1.0f, 1.0f)) {
		const Vec3 n = math::normalize({ v[0], v[1], v[2] });
		if (math::length(n) > 0.0f) dir = n;
	}
}

void editVec3(const char* label, Vec3& p, float speed = 0.05f) {
	float v[3] = { p.x, p.y, p.z };
	if (ImGui::DragFloat3(label, v, speed)) p = { v[0], v[1], v[2] };
}

void drawUI() {
	ImGui::SetNextWindowPos({ 10, 10 }, ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize({ 380, 680 }, ImGuiCond_FirstUseEver);
	ImGui::Begin("Lab 3: Texture mapping");

	ImGui::Text("%.1f FPS", ImGui::GetIO().Framerate);
	ImGui::TextDisabled("RMB + mouse: look, WASD/QE: move, Shift: fast");

	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		editVec3("Position##cam", camera.position);
		ImGui::DragFloat("Yaw", &camera.yaw_deg, 0.5f);
		ImGui::SliderFloat("Pitch", &camera.pitch_deg, -89.0f, 89.0f);
		ImGui::SliderFloat("FOV", &camera.fov_deg, 20.0f, 120.0f);
		ImGui::SliderFloat("Move speed", &camera.move_speed, 0.5f, 15.0f);
	}

	if (ImGui::CollapsingHeader("Ambient & Sun", ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::Button("Night (see emissive)")) {
			sun.enabled = false; ambient_intensity = 0.01f;
			for (PointLight& l : point_lights) l.intensity = 1.0f;
		}
		ImGui::SameLine();
		if (ImGui::Button("Day")) {
			sun.enabled = true; ambient_intensity = 0.08f;
			for (PointLight& l : point_lights) l.intensity = 4.0f;
		}
		ImGui::ColorEdit3("Ambient color", ambient_color);
		ImGui::SliderFloat("Ambient intensity", &ambient_intensity, 0.0f, 1.0f);
		ImGui::Separator();
		ImGui::Checkbox("Sun enabled", &sun.enabled);
		editDirection("Sun direction", sun.direction);
		ImGui::ColorEdit3("Sun color", sun.color);
		ImGui::SliderFloat("Sun intensity", &sun.intensity, 0.0f, 3.0f);
	}

	if (ImGui::CollapsingHeader("Point lights", ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::Button("Add point light")) {
			PointLight p;
			p.position = camera.position + camera.forward() * 2.0f;
			point_lights.push_back(p);
		}
		ImGui::SameLine();
		ImGui::Text("count: %zu", point_lights.size());

		for (size_t i = 0; i < point_lights.size(); ++i) {
			ImGui::PushID(int(i));
			PointLight& l = point_lights[i];
			const bool open = ImGui::TreeNode("light", "Point #%zu", i);
			ImGui::SameLine();
			const bool remove = ImGui::SmallButton("Remove");
			if (open) {
				editVec3("Position", l.position);
				ImGui::ColorEdit3("Color", l.color);
				ImGui::SliderFloat("Intensity", &l.intensity, 0.0f, 30.0f);
				ImGui::Checkbox("Orbit around Y", &l.orbit);
				if (l.orbit) {
					ImGui::SliderFloat("Orbit radius", &l.orbit_radius, 0.5f, 5.0f);
					ImGui::SliderFloat("Orbit speed", &l.orbit_speed, -3.0f, 3.0f);
				}
				ImGui::TreePop();
			}
			ImGui::PopID();
			if (remove) {
				point_lights.erase(point_lights.begin() + std::ptrdiff_t(i));
				--i;
			}
		}
	}

	if (ImGui::CollapsingHeader("Spot lights", ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::Button("Add spot light")) {
			SpotLight s;
			s.position = camera.position;
			s.direction = camera.forward();
			spot_lights.push_back(s);
		}
		ImGui::SameLine();
		ImGui::Text("count: %zu", spot_lights.size());

		for (size_t i = 0; i < spot_lights.size(); ++i) {
			ImGui::PushID(int(1000 + i));
			SpotLight& l = spot_lights[i];
			const bool open = ImGui::TreeNode("spot", "Spot #%zu", i);
			ImGui::SameLine();
			const bool remove = ImGui::SmallButton("Remove");
			if (open) {
				ImGui::Checkbox("Attach to camera (flashlight)", &l.attach_to_camera);
				if (!l.attach_to_camera) {
					editVec3("Position", l.position);
					editDirection("Direction", l.direction);
				}
				ImGui::ColorEdit3("Color", l.color);
				ImGui::SliderFloat("Intensity", &l.intensity, 0.0f, 60.0f);
				ImGui::SliderFloat("Inner angle", &l.inner_deg, 0.0f, 80.0f, "%.1f deg");
				ImGui::SliderFloat("Outer angle", &l.outer_deg, 0.0f, 80.0f, "%.1f deg");
				// внутренний угол не может быть больше внешнего
				if (l.inner_deg > l.outer_deg) l.inner_deg = l.outer_deg;
				ImGui::TreePop();
			}
			ImGui::PopID();
			if (remove) {
				spot_lights.erase(spot_lights.begin() + std::ptrdiff_t(i));
				--i;
			}
		}
	}

	if (ImGui::CollapsingHeader("Objects & materials", ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::BeginCombo("Object", objects[size_t(selected_object)].name.c_str())) {
			for (int i = 0; i < int(objects.size()); ++i) {
				if (ImGui::Selectable(objects[size_t(i)].name.c_str(), i == selected_object)) selected_object = i;
			}
			ImGui::EndCombo();
		}
		SceneObject& o = objects[size_t(selected_object)];
		editVec3("Position##obj", o.position);
		editVec3("Rotation (deg)", o.rotation_deg, 0.5f);
		editVec3("Scale", o.scale, 0.01f);
		ImGui::SliderFloat("Spin speed", &o.spin_speed, -3.0f, 3.0f);
		ImGui::SeparatorText("Material");
		Material& m = o.material;
		if (ImGui::BeginCombo("Texture", texture_sets[size_t(m.texture)].name.c_str())) {
			for (int i = 0; i < int(texture_sets.size()); ++i) {
				if (ImGui::Selectable(texture_sets[size_t(i)].name.c_str(), i == m.texture)) m.texture = i;
			}
			ImGui::EndCombo();
		}
		ImGui::DragFloat2("UV tiling", m.uv_scale, 0.05f, 0.1f, 20.0f);
		ImGui::ColorEdit3("Albedo tint", m.albedo);
		ImGui::ColorEdit3("Specular color", m.specular);
		ImGui::SliderFloat("Shininess", &m.shininess, 1.0f, 512.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
		ImGui::ColorEdit3("Emissive tint", m.emissive);
		ImGui::SliderFloat("Emissive strength", &m.emissive_strength, 0.0f, 5.0f);
		const TextureSet& ts = texture_sets[size_t(m.texture)];
		ImGui::TextDisabled("maps: albedo%s%s", ts.specular.image ? " + specular" : " (specular: black 1x1)",
		                    ts.emissive.image ? " + emissive" : " (emissive: black 1x1)");
	}

	if (ImGui::CollapsingHeader("Non-trivial sampling", ImGuiTreeNodeFlags_DefaultOpen)) {
		const char* preview = fancy_object >= 0 ? objects[size_t(fancy_object)].name.c_str() : "(none)";
		if (ImGui::BeginCombo("Object##fancy", preview)) {
			if (ImGui::Selectable("(none)", fancy_object < 0)) fancy_object = -1;
			for (int i = 0; i < int(objects.size()); ++i) {
				if (ImGui::Selectable(objects[size_t(i)].name.c_str(), i == fancy_object)) fancy_object = i;
			}
			ImGui::EndCombo();
		}
		ImGui::SliderFloat("Effect speed", &fancy_speed, 0.0f, 5.0f);
		ImGui::SliderFloat("Effect strength", &fancy_strength, 0.0f, 1.0f);
		ImGui::TextDisabled("enabled via push constant flag");
	}

	if (ImGui::CollapsingHeader("Animation & gizmos", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::Checkbox("Animate lights", &animate_lights);
		ImGui::Checkbox("Show light sources", &show_light_gizmos);
		ImGui::SliderFloat("Spot cone length", &gizmo_length, 0.3f, 5.0f);
	}

	ImGui::End();
}



// Подготовка данных кадра

// Ортонормированный базис (u, v), перпендикулярный направлению d
void perpendicularBasis(const Vec3& d, Vec3& u, Vec3& v) {
	const Vec3 helper = std::fabs(d.y) < 0.99f ? Vec3{ 0.0f, 1.0f, 0.0f } : Vec3{ 1.0f, 0.0f, 0.0f };
	u = math::normalize(math::cross(d, helper));
	v = math::cross(d, u);
}

void addSpotConeLines(const Vec3& apex, const Vec3& dir, float angle_deg, float length, bool with_rays) {
	Vec3 u, v;
	perpendicularBasis(dir, u, v);
	const float radius = length * std::tan(math::radians(std::min(angle_deg, 89.0f)));
	const Vec3 center = apex + dir * length;
	constexpr int segments = 32;

	for (int i = 0; i < segments; ++i) {
		const float a0 = 2.0f * math::pi * float(i) / segments;
		const float a1 = 2.0f * math::pi * float(i + 1) / segments;
		const Vec3 p0 = center + (u * std::cos(a0) + v * std::sin(a0)) * radius;
		const Vec3 p1 = center + (u * std::cos(a1) + v * std::sin(a1)) * radius;
		line_data.push_back(p0);
		line_data.push_back(p1);
		if (with_rays && i % 4 == 0) { // 8 образующих конуса
			line_data.push_back(apex);
			line_data.push_back(p0);
		}
	}
	if (with_rays) { // ось прожектора
		line_data.push_back(apex);
		line_data.push_back(center);
	}
}

void prepareFrame() {
	const auto& extent = context.swapchain_extent;
	const float aspect = float(extent.width) / float(std::max(extent.height, 1u));
	const Mat4 proj = Mat4::perspective(math::radians(camera.fov_deg), aspect, 0.05f, 100.0f);
	view_proj_matrix = proj * camera.view();

	// Сцена (set 0, binding 0)
	std::memcpy(scene_data.view_proj, view_proj_matrix.m, sizeof(scene_data.view_proj));
	store(scene_data.camera_pos, camera.position, 1.0f);
	const float amb[3] = { ambient_color[0] * ambient_intensity, ambient_color[1] * ambient_intensity,
	                       ambient_color[2] * ambient_intensity };
	store(scene_data.ambient, amb, 0.0f);
	store(scene_data.sun_direction, math::normalize(sun.direction), sun.enabled ? 1.0f : 0.0f);
	store(scene_data.sun_color, sun.color, sun.intensity);
	scene_data.light_counts[0] = uint32_t(point_lights.size());
	scene_data.light_counts[1] = uint32_t(spot_lights.size());

	// Источники (set 0, binding 1 и 2)
	gpu_point_lights.clear();
	for (const PointLight& l : point_lights) {
		GpuPointLight g{};
		store(g.position, l.position, 1.0f);
		store(g.color, l.color, l.intensity);
		gpu_point_lights.push_back(g);
	}

	gpu_spot_lights.clear();
	for (const SpotLight& l : spot_lights) {
		GpuSpotLight g{};
		store(g.position, l.position, 1.0f);
		store(g.direction, math::normalize(l.direction), 0.0f);
		store(g.color, l.color, l.intensity);
		g.cutoff[0] = std::cos(math::radians(l.inner_deg));
		g.cutoff[1] = std::cos(math::radians(l.outer_deg));
		gpu_spot_lights.push_back(g);
	}

	// Модели (set 1)
	for (SceneObject& o : objects) {
		const Mat4 model =
			Mat4::translate(o.position.x, o.position.y, o.position.z) *
			Mat4::rotateY(math::radians(o.rotation_deg.y) + o.spin_speed * scene_time) *
			Mat4::rotateX(math::radians(o.rotation_deg.x)) *
			Mat4::rotateZ(math::radians(o.rotation_deg.z)) *
			Mat4::scale(o.scale.x, o.scale.y, o.scale.z);
		const Mat4 normal = Mat4::normalMatrix(model);

		std::memcpy(o.ubo_data.model, model.m, sizeof(model.m));
		std::memcpy(o.ubo_data.normal_matrix, normal.m, sizeof(normal.m));
		store(o.ubo_data.albedo, o.material.albedo, 1.0f);
		store(o.ubo_data.specular, o.material.specular, o.material.shininess);
		store(o.ubo_data.emissive, o.material.emissive, o.material.emissive_strength);
		o.ubo_data.uv_transform[0] = o.material.uv_scale[0];
		o.ubo_data.uv_transform[1] = o.material.uv_scale[1];
		o.ubo_data.uv_transform[2] = 0.0f;
		o.ubo_data.uv_transform[3] = 0.0f;
	}

	for (size_t i = 0; i < objects.size(); ++i) {
		std::memcpy(model_ubo_staging.data() + i * model_ubo_stride, &objects[i].ubo_data, sizeof(ModelUBO));
	}

	// Визуализация источников
	gizmo_spheres.clear();
	line_data.clear();
	if (show_light_gizmos) {
		auto sphere_at = [&](const Vec3& p, const float* c, float size) {
			GizmoDraw d;
			d.mvp = view_proj_matrix * Mat4::translate(p.x, p.y, p.z) * Mat4::scale(size, size, size);
			d.color[0] = c[0]; d.color[1] = c[1]; d.color[2] = c[2];
			gizmo_spheres.push_back(d);
		};

		for (const PointLight& l : point_lights) sphere_at(l.position, l.color, 0.12f);
		for (const SpotLight& l : spot_lights) {
			if (l.attach_to_camera) continue;
			sphere_at(l.position, l.color, 0.09f);
			addSpotConeLines(l.position, math::normalize(l.direction), l.outer_deg, gizmo_length, true);
		}
		line_outer_count = uint32_t(line_data.size());
		// внутренний конус отдельным (серым) цветом
		for (const SpotLight& l : spot_lights) {
			if (l.attach_to_camera) continue;
			addSpotConeLines(l.position, math::normalize(l.direction), l.inner_deg, gizmo_length, false);
		}
		if (line_data.size() > max_line_vertices) line_data.resize(max_line_vertices);
		line_outer_count = std::min(line_outer_count, uint32_t(line_data.size()));
	}
}

} // namespace



bool initialize() {
	if (!vkutil::initialize()) {
		return false;
	}

	// Геометрия (в VRAM
	if (!uploadMesh(mesh::cone(64, 0.6f, 1.4f), cone_mesh) ||
	    !uploadMesh(mesh::plane(10.0f, 20), plane_mesh) ||
	    !uploadMesh(mesh::sphere(24, 16, 1.0f), sphere_mesh)) {
		return false;
	}

	// Текстур
	const uint8_t black_pixel[4] = { 0, 0, 0, 255 };
	if (!vkutil::createTexture(black_pixel, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, false, black_texture) ||
	    !loadTextureSet("Bricks", "bricks", true, false) ||
	    !loadTextureSet("Wood floor", "wood", true, false) ||
	    !loadTextureSet("Lava (emissive)", "lava", true, true) ||
	    !loadTextureSet("Sci-fi panels (emissive)", "scifi", true, true) ||
	    !loadTextureSet("UV checker (albedo only)", "checker", false, false)) {
		return false;
	}

	// Сэмплер
	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.minLod = 0.0f,
		.maxLod = VK_LOD_CLAMP_NONE,
	};
	if (vkCreateSampler(context.device, &sampler_info, nullptr, &texture_sampler) != VK_SUCCESS) {
		return false;
	}

	buildScene();

	// Раскладки наборов дескрипторов
	const VkDescriptorSetLayoutBinding scene_bindings[] = {
		{ .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
		{ .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
		{ .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
	};
	// set 1 — материал: динамический UBO со свойствами моделей + 3 текстуры
	const VkDescriptorSetLayoutBinding material_bindings[] = {
		{ .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
		{ .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
		{ .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
		{ .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
	};

	const VkDescriptorSetLayoutCreateInfo scene_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 3, .pBindings = scene_bindings,
	};
	const VkDescriptorSetLayoutCreateInfo material_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 4, .pBindings = material_bindings,
	};
	if (vkCreateDescriptorSetLayout(context.device, &scene_layout_info, nullptr, &scene_set_layout) != VK_SUCCESS ||
	    vkCreateDescriptorSetLayout(context.device, &material_layout_info, nullptr, &material_set_layout) != VK_SUCCESS) {
		return false;
	}

	// Пул: 1 набор сцены + по набору на материа
	const uint32_t material_count = uint32_t(texture_sets.size());
	const VkDescriptorPoolSize pool_sizes[] = {
		{ .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1 },
		{ .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 },
		{ .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = material_count },
		{ .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 3 * material_count },
	};
	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1 + material_count,
		.poolSizeCount = 4, .pPoolSizes = pool_sizes,
	};
	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		return false;
	}

	// Набор сцены
	const VkDescriptorSetAllocateInfo scene_alloc = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool, .descriptorSetCount = 1, .pSetLayouts = &scene_set_layout,
	};
	if (vkAllocateDescriptorSets(context.device, &scene_alloc, &scene_set) != VK_SUCCESS ||
	    !vkutil::createHostBuffer(sizeof(SceneUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, nullptr, scene_ubo)) {
		return false;
	}
	writeBufferDescriptor(scene_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, scene_ubo);
	if (!ensureStorageCapacity(point_light_ssbo, sizeof(GpuPointLight) * 8, 1) ||
	    !ensureStorageCapacity(spot_light_ssbo, sizeof(GpuSpotLight) * 8, 2)) {
		return false;
	}

	// Динамический UBO моделей
	VkPhysicalDeviceProperties props{};
	vkGetPhysicalDeviceProperties(context.physical_device, &props);
	const VkDeviceSize align = std::max<VkDeviceSize>(props.limits.minUniformBufferOffsetAlignment, 1);
	model_ubo_stride = (sizeof(ModelUBO) + align - 1) / align * align;
	model_ubo_staging.assign(size_t(model_ubo_stride * max_objects), 0);
	if (objects.size() > max_objects ||
	    !vkutil::createHostBuffer(model_ubo_stride * max_objects, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, nullptr, model_dynamic_ubo)) {
		return false;
	}

	// Наборы материалов: один и тот же динамический UBO + свои текстуры
	for (TextureSet& ts : texture_sets) {
		const VkDescriptorSetAllocateInfo alloc = {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = descriptor_pool, .descriptorSetCount = 1, .pSetLayouts = &material_set_layout,
		};
		if (vkAllocateDescriptorSets(context.device, &alloc, &ts.descriptor_set) != VK_SUCCESS) {
			return false;
		}
		// range - размер 1го элемента: шейдер видит окно [offset; offset + range)
		writeBufferDescriptor(ts.descriptor_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
		                      model_dynamic_ubo, sizeof(ModelUBO));
		writeImageDescriptor(ts.descriptor_set, 1, ts.albedo);
		writeImageDescriptor(ts.descriptor_set, 2, ts.specular.image ? ts.specular : black_texture);
		writeImageDescriptor(ts.descriptor_set, 3, ts.emissive.image ? ts.emissive : black_texture);
	}

	if (!vkutil::createHostBuffer(sizeof(Vec3) * max_line_vertices, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, nullptr, line_vertices)) {
		return false;
	}

	// Раскладки конвейеров
	const VkDescriptorSetLayout lit_sets[] = { scene_set_layout, material_set_layout };
	const VkPushConstantRange lit_push = {
		.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 0, .size = sizeof(DrawPush),
	};
	const VkPipelineLayoutCreateInfo lit_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 2, .pSetLayouts = lit_sets,
		.pushConstantRangeCount = 1, .pPushConstantRanges = &lit_push,
	};
	const VkPushConstantRange unlit_push = {
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		.offset = 0, .size = sizeof(UnlitPush),
	};
	const VkPipelineLayoutCreateInfo unlit_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.pushConstantRangeCount = 1, .pPushConstantRanges = &unlit_push,
	};
	if (vkCreatePipelineLayout(context.device, &lit_layout_info, nullptr, &lit_layout) != VK_SUCCESS ||
	    vkCreatePipelineLayout(context.device, &unlit_layout_info, nullptr, &unlit_layout) != VK_SUCCESS) {
		return false;
	}

	// Конвейеры
	vkutil::PipelineDesc lit;
	lit.vertex_shader = "shaders/lit.vert.spv";
	lit.fragment_shader = "shaders/lit.frag.spv";
	lit.bindings = { { 0, sizeof(mesh::Vertex), VK_VERTEX_INPUT_RATE_VERTEX } };
	lit.attributes = {
		{ 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(mesh::Vertex, position) },
		{ 1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(mesh::Vertex, normal) },
		{ 2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(mesh::Vertex, uv) },
	};
	lit.layout = lit_layout;
	lit.render_pass = context.render_pass;
	lit_pipeline = vkutil::createGraphicsPipeline(lit);

	// Сферы-маркеры источников
	vkutil::PipelineDesc unlit_mesh = lit;
	unlit_mesh.vertex_shader = "shaders/unlit.vert.spv";
	unlit_mesh.fragment_shader = "shaders/unlit.frag.spv";
	unlit_mesh.attributes = { { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(mesh::Vertex, position) } };
	unlit_mesh.layout = unlit_layout;
	unlit_mesh_pipeline = vkutil::createGraphicsPipeline(unlit_mesh);

	// Линии конусов прожекторов: вершины — просто vec3 в мировых координатах
	vkutil::PipelineDesc unlit_line = unlit_mesh;
	unlit_line.bindings = { { 0, sizeof(Vec3), VK_VERTEX_INPUT_RATE_VERTEX } };
	unlit_line.attributes = { { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0 } };
	unlit_line.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
	unlit_line.cull_mode = VK_CULL_MODE_NONE;
	unlit_line_pipeline = vkutil::createGraphicsPipeline(unlit_line);

	return lit_pipeline && unlit_mesh_pipeline && unlit_line_pipeline;
}

void shutdown() {
	vkDeviceWaitIdle(context.device);

	for (VkPipeline* p : { &lit_pipeline, &unlit_mesh_pipeline, &unlit_line_pipeline }) {
		if (*p) vkDestroyPipeline(context.device, *p, nullptr);
		*p = VK_NULL_HANDLE;
	}
	if (lit_layout) vkDestroyPipelineLayout(context.device, lit_layout, nullptr);
	if (unlit_layout) vkDestroyPipelineLayout(context.device, unlit_layout, nullptr);
	if (descriptor_pool) vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	if (scene_set_layout) vkDestroyDescriptorSetLayout(context.device, scene_set_layout, nullptr);
	if (material_set_layout) vkDestroyDescriptorSetLayout(context.device, material_set_layout, nullptr);
	if (texture_sampler) vkDestroySampler(context.device, texture_sampler, nullptr);

	for (TextureSet& ts : texture_sets) {
		vkutil::destroy(ts.albedo);
		vkutil::destroy(ts.specular);
		vkutil::destroy(ts.emissive);
	}
	texture_sets.clear();
	vkutil::destroy(black_texture);
	vkutil::destroy(model_dynamic_ubo);
	objects.clear();
	vkutil::destroy(scene_ubo);
	vkutil::destroy(point_light_ssbo);
	vkutil::destroy(spot_light_ssbo);
	vkutil::destroy(line_vertices);
	destroyMesh(cone_mesh);
	destroyMesh(plane_mesh);
	destroyMesh(sphere_mesh);
	vkutil::shutdown();
}




void update(double time) {
	const float dt = last_time < 0.0 ? 0.0f : float(time - last_time);
	last_time = time;
	scene_time += dt;

	drawUI();
	cameraControls(dt);

	// Анимация источников
	for (PointLight& l : point_lights) {
		if (animate_lights && l.orbit) {
			l.orbit_angle += l.orbit_speed * dt;
			l.position.x = l.orbit_radius * std::cos(l.orbit_angle);
			l.position.z = l.orbit_radius * std::sin(l.orbit_angle);
		}
	}
	for (SpotLight& l : spot_lights) {
		if (l.attach_to_camera) {
			l.position = camera.position + camera.right() * 0.2f - Vec3{ 0.0f, 0.15f, 0.0f };
			l.direction = camera.forward();
		}
	}

	prepareFrame();
}

void render(const graphics::internal::FrameData& fd) {
	VkCommandBuffer cmd = fd.command_buffer;

	// Запись данных кадра в GPU-буферы (GPU уже закончил предыдущий кадр)
	ensureStorageCapacity(point_light_ssbo, sizeof(GpuPointLight) * std::max<size_t>(gpu_point_lights.size(), 1), 1);
	ensureStorageCapacity(spot_light_ssbo, sizeof(GpuSpotLight) * std::max<size_t>(gpu_spot_lights.size(), 1), 2);

	vkutil::upload(scene_ubo, &scene_data, sizeof(scene_data));
	if (!gpu_point_lights.empty()) {
		vkutil::upload(point_light_ssbo, gpu_point_lights.data(), sizeof(GpuPointLight) * gpu_point_lights.size());
	}
	if (!gpu_spot_lights.empty()) {
		vkutil::upload(spot_light_ssbo, gpu_spot_lights.data(), sizeof(GpuSpotLight) * gpu_spot_lights.size());
	}
	vkutil::upload(model_dynamic_ubo, model_ubo_staging.data(), model_ubo_stride * objects.size());
	if (!line_data.empty()) {
		vkutil::upload(line_vertices, line_data.data(), sizeof(Vec3) * line_data.size());
	}

	// Командный буфер
	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(cmd, &begin_info);

	VkClearValue clear_values[2] = {};
	clear_values[0].color = { { 0.01f, 0.01f, 0.015f, 1.0f } };
	clear_values[1].depthStencil = { 1.0f, 0 };

	const VkRenderPassBeginInfo rp_info = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .offset = { 0, 0 }, .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(cmd, &rp_info, VK_SUBPASS_CONTENTS_INLINE);

	const VkViewport viewport = { 0.0f, 0.0f, float(context.swapchain_extent.width),
	                              float(context.swapchain_extent.height), 0.0f, 1.0f };
	const VkRect2D scissor = { { 0, 0 }, context.swapchain_extent };
	vkCmdSetViewport(cmd, 0, 1, &viewport);
	vkCmdSetScissor(cmd, 0, 1, &scissor);

	// Освещаемые объекты
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lit_pipeline);
	
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lit_layout, 0, 1, &scene_set, 0, nullptr);

	const VkDeviceSize zero = 0;
	for (size_t i = 0; i < objects.size(); ++i) {
		const SceneObject& o = objects[i];
		vkCmdBindVertexBuffers(cmd, 0, 1, &o.mesh->vertices.buffer, &zero);
		vkCmdBindIndexBuffer(cmd, o.mesh->indices.buffer, 0, VK_INDEX_TYPE_UINT32);

		
		const VkDescriptorSet material_set = texture_sets[size_t(o.material.texture)].descriptor_set;
		const uint32_t dynamic_offset = uint32_t(i * model_ubo_stride);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lit_layout, 1, 1, &material_set,
		                        1, &dynamic_offset);

		
		const DrawPush push = {
			.flags = int(i) == fancy_object ? flag_fancy_sampling : 0u,
			.time = scene_time,
			.speed = fancy_speed,
			.strength = fancy_strength,
		};
		vkCmdPushConstants(cmd, lit_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);

		vkCmdDrawIndexed(cmd, o.mesh->index_count, 1, 0, 0, 0);
	}

	// Визуализация источников (не освещается)
	if (show_light_gizmos) {
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, unlit_mesh_pipeline);
		vkCmdBindVertexBuffers(cmd, 0, 1, &sphere_mesh.vertices.buffer, &zero);
		vkCmdBindIndexBuffer(cmd, sphere_mesh.indices.buffer, 0, VK_INDEX_TYPE_UINT32);
		for (const GizmoDraw& g : gizmo_spheres) {
			UnlitPush push{};
			std::memcpy(push.mvp, g.mvp.m, sizeof(push.mvp));
			store(push.color, g.color, 1.0f);
			vkCmdPushConstants(cmd, unlit_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
			                   0, sizeof(push), &push);
			vkCmdDrawIndexed(cmd, sphere_mesh.index_count, 1, 0, 0, 0);
		}

		if (!line_data.empty()) {
			vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, unlit_line_pipeline);
			vkCmdBindVertexBuffers(cmd, 0, 1, &line_vertices.buffer, &zero);

			UnlitPush push{};
			std::memcpy(push.mvp, view_proj_matrix.m, sizeof(push.mvp));
			const float white[3] = { 1.0f, 1.0f, 1.0f };
			const float grey[3] = { 0.45f, 0.45f, 0.45f };

			store(push.color, white, 1.0f);
			vkCmdPushConstants(cmd, unlit_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
			                   0, sizeof(push), &push);
			vkCmdDraw(cmd, line_outer_count, 1, 0, 0);

			const uint32_t inner = uint32_t(line_data.size()) - line_outer_count;
			if (inner > 0) {
				store(push.color, grey, 1.0f);
				vkCmdPushConstants(cmd, unlit_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
				                   0, sizeof(push), &push);
				vkCmdDraw(cmd, inner, 1, line_outer_count, 0);
			}
		}
	}

	vkCmdEndRenderPass(cmd);
	vkEndCommandBuffer(cmd);
}

} // namespace application
