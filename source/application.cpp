#include "application.hpp"

#include <array>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include <imgui.h>

#include "math.hpp"

namespace application {

using math::Mat4;

namespace {


struct Vertex {
	float position[3];
	float color[3];
};

struct ObjectUBO {
	float mvp[16];
	float tint_color[4];
};

struct Object {
	VkBuffer ubo_buffer = VK_NULL_HANDLE;
	VmaAllocation ubo_allocation = VK_NULL_HANDLE;
	VkDescriptorSet descriptor_set = VK_NULL_HANDLE;

	bool visible = true;
	ObjectUBO ubo_data{};
};

constexpr uint32_t object_count = 3;


VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_buffer_allocation = VK_NULL_HANDLE;

VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_buffer_allocation = VK_NULL_HANDLE;
uint32_t index_count = 0;

VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

std::array<Object, object_count> objects;




int projection_type = 0; // 0 — перспектива, 1 — ортографическая
float fov_degrees = 70.0f;
float ortho_half_height = 1.5f;

float position[3] = { -0.8f, 0.0f, 0.0f };
float rotation_deg[3] = { 20.0f, 0.0f, 0.0f };
float scale_xyz[3] = { 1.0f, 1.0f, 1.0f };

bool animate = false;
float anim_speed = 1.0f;
float anim_radius = 0.8f;
float anim_height = 0.4f; // амплитуда по Y
float anim_spin = 2.0f; // скорость вращения вокруг собственной оси
double anim_time = 0.0; // накопленное время анимации
double last_time = -1.0;

float tint_color[3] = { 1.0f, 1.0f, 1.0f };
bool use_vertex_colors = true;



VkShaderModule loadShaderModule(const char* path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file.is_open()) {
		std::cerr << "Failed to open shader file " << path << '\n';
		return VK_NULL_HANDLE;
	}

	const size_t size = size_t(file.tellg());
	std::vector<uint32_t> code(size / sizeof(uint32_t));
	file.seekg(0);
	file.read(reinterpret_cast<char*>(code.data()), std::streamsize(size));

	const VkShaderModuleCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = code.data(),
	};

	VkShaderModule module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(graphics::internal::context.device, &info, nullptr, &module) != VK_SUCCESS) {
		return VK_NULL_HANDLE;
	}
	return module;
}


bool createHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data,
                      VkBuffer& buffer, VmaAllocation& allocation) {
	const VkBufferCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo alloc_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	auto& ctx = graphics::internal::context;
	if (vmaCreateBuffer(ctx.allocator, &info, &alloc_info, &buffer, &allocation, nullptr) != VK_SUCCESS) {
		return false;
	}

	if (data != nullptr) {
		vmaCopyMemoryToAllocation(ctx.allocator, data, allocation, 0, size);
	}
	return true;
}

// Процедурная генерация конуса
void buildCone(uint32_t segments, float radius, float height,
               std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
	const float half_h = height * 0.5f;


	auto color_of = [&](float x, float y, float z, float out[3]) {
		out[0] = std::clamp((x + radius) / (2.0f * radius), 0.1f, 1.0f);
		out[1] = std::clamp((y + half_h) / height, 0.1f, 1.0f);
		out[2] = std::clamp((z + radius) / (2.0f * radius), 0.1f, 1.0f);
	};

	auto push = [&](float x, float y, float z) {
		Vertex v{ { x, y, z }, {} };
		color_of(x, y, z, v.color);
		vertices.push_back(v);
		return uint32_t(vertices.size() - 1);
	};

	const uint32_t apex = push(0.0f, half_h, 0.0f);
	const uint32_t base_center = push(0.0f, -half_h, 0.0f);

	const uint32_t ring_start = uint32_t(vertices.size());
	for (uint32_t i = 0; i < segments; ++i) {
		const float a = 2.0f * math::pi * float(i) / float(segments);
		push(radius * std::cos(a), -half_h, radius * std::sin(a));
	}

	for (uint32_t i = 0; i < segments; ++i) {
		const uint32_t curr = ring_start + i;
		const uint32_t next = ring_start + (i + 1) % segments;

		// боковая грань
		indices.insert(indices.end(), { apex, next, curr });
		// треугольник основания
		indices.insert(indices.end(), { base_center, curr, next });
	}
}

Mat4 projectionMatrix() {
	const auto& extent = graphics::internal::context.swapchain_extent;
	const float aspect = float(extent.width) / float(std::max(extent.height, 1u));

	if (projection_type == 0) {
		return Mat4::perspective(math::radians(fov_degrees), aspect, 0.1f, 100.0f);
	}

	const float h = ortho_half_height;
	return Mat4::ortho(-h * aspect, h * aspect, -h, h, 0.1f, 100.0f);
}

} // namespace

bool initialize() {
	auto& ctx = graphics::internal::context;

	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
	buildCone(48, 0.6f, 1.4f, vertices, indices);
	index_count = uint32_t(indices.size());

	if (!createHostBuffer(sizeof(Vertex) * vertices.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                      vertices.data(), vertex_buffer, vertex_buffer_allocation) ||
	    !createHostBuffer(sizeof(uint32_t) * indices.size(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
	                      indices.data(), index_buffer, index_buffer_allocation)) {
		std::cerr << "Failed to create geometry buffers\n";
		return false;
	}

	

	const VkDescriptorSetLayoutBinding ubo_binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
	};

	const VkDescriptorSetLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &ubo_binding,
	};

	if (vkCreateDescriptorSetLayout(ctx.device, &layout_info, nullptr, &descriptor_set_layout) != VK_SUCCESS) {
		return false;
	}

	

	const VkDescriptorPoolSize pool_size = {
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = object_count,
	};

	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = object_count,
		.poolSizeCount = 1,
		.pPoolSizes = &pool_size,
	};

	if (vkCreateDescriptorPool(ctx.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		return false;
	}

	

	std::array<VkDescriptorSetLayout, object_count> layouts;
	layouts.fill(descriptor_set_layout);

	std::array<VkDescriptorSet, object_count> sets{};
	const VkDescriptorSetAllocateInfo set_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = object_count,
		.pSetLayouts = layouts.data(),
	};

	if (vkAllocateDescriptorSets(ctx.device, &set_info, sets.data()) != VK_SUCCESS) {
		return false;
	}

	for (uint32_t i = 0; i < object_count; ++i) {
		Object& obj = objects[i];
		obj.descriptor_set = sets[i];

		if (!createHostBuffer(sizeof(ObjectUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, nullptr,
		                      obj.ubo_buffer, obj.ubo_allocation)) {
			return false;
		}

		const VkDescriptorBufferInfo buffer_info = {
			.buffer = obj.ubo_buffer,
			.offset = 0,
			.range = sizeof(ObjectUBO),
		};

		const VkWriteDescriptorSet write = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = obj.descriptor_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &buffer_info,
		};

		vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);
	}

	

	VkShaderModule vert = loadShaderModule("shaders/shader.vert.spv");
	VkShaderModule frag = loadShaderModule("shaders/shader.frag.spv");
	if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE) {
		if (vert) vkDestroyShaderModule(ctx.device, vert, nullptr);
		if (frag) vkDestroyShaderModule(ctx.device, frag, nullptr);
		return false;
	}

	const VkPipelineShaderStageCreateInfo stages[] = {
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert, .pName = "main" },
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag, .pName = "main" },
	};

	const VkVertexInputBindingDescription binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription attributes[] = {
		{ .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, position) },
		{ .location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, color) },
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 2,
		.pVertexAttributeDescriptions = attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	const VkPipelineRasterizationStateCreateInfo rasterizer = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisampling = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
	};

	const VkPipelineColorBlendAttachmentState blend_attachment = {
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &blend_attachment,
	};

	const VkDynamicState dynamic_states[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};

	const VkPipelineLayoutCreateInfo pipeline_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};

	bool ok = vkCreatePipelineLayout(ctx.device, &pipeline_layout_info, nullptr, &pipeline_layout) == VK_SUCCESS;

	if (ok) {
		const VkGraphicsPipelineCreateInfo pipeline_info = {
			.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
			.stageCount = 2,
			.pStages = stages,
			.pVertexInputState = &vertex_input,
			.pInputAssemblyState = &input_assembly,
			.pViewportState = &viewport_state,
			.pRasterizationState = &rasterizer,
			.pMultisampleState = &multisampling,
			.pDepthStencilState = &depth_stencil,
			.pColorBlendState = &color_blend,
			.pDynamicState = &dynamic_state,
			.layout = pipeline_layout,
			.renderPass = ctx.render_pass,
		};

		ok = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline) == VK_SUCCESS;
	}

	vkDestroyShaderModule(ctx.device, vert, nullptr);
	vkDestroyShaderModule(ctx.device, frag, nullptr);
	return ok;
}

void shutdown() {
	auto& ctx = graphics::internal::context;
	vkDeviceWaitIdle(ctx.device);

	if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
	if (pipeline_layout) vkDestroyPipelineLayout(ctx.device, pipeline_layout, nullptr);
	if (descriptor_pool) vkDestroyDescriptorPool(ctx.device, descriptor_pool, nullptr); // освобождает и наборы
	if (descriptor_set_layout) vkDestroyDescriptorSetLayout(ctx.device, descriptor_set_layout, nullptr);

	for (Object& obj : objects) {
		if (obj.ubo_buffer) vmaDestroyBuffer(ctx.allocator, obj.ubo_buffer, obj.ubo_allocation);
		obj = Object{};
	}

	if (vertex_buffer) vmaDestroyBuffer(ctx.allocator, vertex_buffer, vertex_buffer_allocation);
	if (index_buffer) vmaDestroyBuffer(ctx.allocator, index_buffer, index_buffer_allocation);

	pipeline = VK_NULL_HANDLE; pipeline_layout = VK_NULL_HANDLE;
	descriptor_pool = VK_NULL_HANDLE; descriptor_set_layout = VK_NULL_HANDLE;
	vertex_buffer = index_buffer = VK_NULL_HANDLE;
}


void update(double time) {
	
	const double dt = last_time < 0.0 ? 0.0 : time - last_time;
	last_time = time;
	if (animate) {
		anim_time += dt * anim_speed;
	}

	
	ImGui::Begin("Lab 1: Cone", nullptr, ImGuiWindowFlags_AlwaysAutoResize);

	ImGui::SeparatorText("1. Projection");
	ImGui::RadioButton("Perspective", &projection_type, 0);
	ImGui::SameLine();
	ImGui::RadioButton("Orthographic", &projection_type, 1);
	if (projection_type == 0) {
		ImGui::SliderFloat("FOV (deg)", &fov_degrees, 20.0f, 120.0f);
	} else {
		ImGui::SliderFloat("Ortho half height", &ortho_half_height, 0.5f, 5.0f);
	}

	ImGui::SeparatorText("2. Transform");
	ImGui::DragFloat3("Position", position, 0.02f, -5.0f, 5.0f);
	ImGui::DragFloat3("Rotation (deg)", rotation_deg, 0.5f, -360.0f, 360.0f);
	ImGui::DragFloat3("Scale", scale_xyz, 0.02f, 0.1f, 3.0f);
	if (ImGui::Button("Reset transform")) {
		position[0] = -0.8f; position[1] = position[2] = 0.0f;
		rotation_deg[0] = 20.0f; rotation_deg[1] = rotation_deg[2] = 0.0f;
		scale_xyz[0] = scale_xyz[1] = scale_xyz[2] = 1.0f;
	}

	ImGui::SeparatorText("3. Trajectory animation");
	if (ImGui::Button(animate ? "Pause" : "Play")) {
		animate = !animate;
	}
	ImGui::SameLine();
	if (ImGui::Button("Restart")) {
		anim_time = 0.0;
	}
	ImGui::SliderFloat("Speed", &anim_speed, 0.0f, 5.0f);
	ImGui::SliderFloat("Radius", &anim_radius, 0.0f, 2.0f);
	ImGui::SliderFloat("Height amplitude", &anim_height, 0.0f, 1.5f);
	ImGui::SliderFloat("Spin speed", &anim_spin, -6.0f, 6.0f);

	ImGui::SeparatorText("4-5. Color");
	ImGui::ColorEdit3("Tint", tint_color);
	ImGui::Checkbox("Procedural vertex colors", &use_vertex_colors);

	ImGui::SeparatorText("6. Several objects / descriptor sets");
	for (uint32_t i = 1; i < object_count; ++i) {
		char label[32];
		std::snprintf(label, sizeof(label), "Show object %u", i + 1);
		ImGui::Checkbox(label, &objects[i].visible);
	}
	ImGui::TextDisabled("Each object: own UBO + own VkDescriptorSet");

	ImGui::End();

	
	const Mat4 proj = projectionMatrix();
	const Mat4 view = Mat4::translate(0.0f, 0.0f, -4.5f);
	const Mat4 view_proj = proj * view;

	const float t = float(anim_time);
	const float px = position[0] + anim_radius * (std::cos(t) - 1.0f);
	const float py = position[1] + anim_height * std::sin(2.0f * t);
	const float pz = position[2] + 0.5f * anim_radius * std::sin(t);
	const float spin = anim_spin * t;

	const Mat4 model0 =
		Mat4::translate(px, py, pz) *
		Mat4::rotateZ(math::radians(rotation_deg[2])) *
		Mat4::rotateY(math::radians(rotation_deg[1]) + spin) *
		Mat4::rotateX(math::radians(rotation_deg[0]) + 0.3f * std::sin(t)) *
		Mat4::scale(scale_xyz[0], scale_xyz[1], scale_xyz[2]);


	const Mat4 model1 = Mat4::translate(1.3f, 0.4f, 0.0f) * Mat4::rotateX(0.4f) *
	                    Mat4::rotateY(1.5f * t) * Mat4::scale(0.6f, 0.6f, 0.6f);
	const Mat4 model2 = Mat4::translate(1.4f, -1.0f, -1.0f) * Mat4::rotateZ(math::pi) *
	                    Mat4::rotateY(-t) * Mat4::scale(0.45f, 0.45f, 0.45f);

	const Mat4 models[object_count] = { model0, model1, model2 };
	const float tints[object_count][3] = {
		{ tint_color[0], tint_color[1], tint_color[2] },
		{ 0.3f, 1.0f, 0.5f },
		{ 1.0f, 0.6f, 0.2f },
	};

	for (uint32_t i = 0; i < object_count; ++i) {
		const Mat4 mvp = view_proj * models[i];
		std::memcpy(objects[i].ubo_data.mvp, mvp.m, sizeof(mvp.m));
		objects[i].ubo_data.tint_color[0] = tints[i][0];
		objects[i].ubo_data.tint_color[1] = tints[i][1];
		objects[i].ubo_data.tint_color[2] = tints[i][2];
		
		objects[i].ubo_data.tint_color[3] = use_vertex_colors ? 1.0f : 0.0f;
	}
}

void render(const graphics::internal::FrameData& fd) {
	auto& ctx = graphics::internal::context;

	
	for (const Object& obj : objects) {
		vmaCopyMemoryToAllocation(ctx.allocator, &obj.ubo_data, obj.ubo_allocation, 0, sizeof(ObjectUBO));
	}

	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(fd.command_buffer, &begin_info);

	VkClearValue clear_values[2] = {};
	clear_values[0].color = { { 0.02f, 0.02f, 0.03f, 1.0f } };
	clear_values[1].depthStencil = { 1.0f, 0 };

	const VkRenderPassBeginInfo render_pass_info = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = ctx.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .offset = { 0, 0 }, .extent = ctx.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(fd.command_buffer, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);

	const VkViewport viewport = {
		.x = 0.0f, .y = 0.0f,
		.width = float(ctx.swapchain_extent.width),
		.height = float(ctx.swapchain_extent.height),
		.minDepth = 0.0f, .maxDepth = 1.0f,
	};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);

	const VkRect2D scissor = { .offset = { 0, 0 }, .extent = ctx.swapchain_extent };
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, &offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT32);

	for (const Object& obj : objects) {
		if (!obj.visible) continue;
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                        0, 1, &obj.descriptor_set, 0, nullptr);
		vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);
	}

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
