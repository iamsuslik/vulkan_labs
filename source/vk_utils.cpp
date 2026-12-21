#include "vk_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>

#include <stb_image.h>

#include "graphics_internal.hpp"

namespace vkutil {

using graphics::internal::context;

namespace {
VkCommandPool transfer_pool = VK_NULL_HANDLE;
}

bool initialize() {
	const VkCommandPoolCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};
	return vkCreateCommandPool(context.device, &info, nullptr, &transfer_pool) == VK_SUCCESS;
}

void shutdown() {
	if (transfer_pool) vkDestroyCommandPool(context.device, transfer_pool, nullptr);
	transfer_pool = VK_NULL_HANDLE;
}

VkCommandBuffer beginOneTimeCommands() {
	const VkCommandBufferAllocateInfo alloc = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = transfer_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	VkCommandBuffer cmd = VK_NULL_HANDLE;
	vkAllocateCommandBuffers(context.device, &alloc, &cmd);

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(cmd, &begin);
	return cmd;
}

void endOneTimeCommands(VkCommandBuffer cmd) {
	vkEndCommandBuffer(cmd);
	const VkSubmitInfo submit = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cmd,
	};
	

	vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE);
	vkQueueWaitIdle(context.graphics_queue);
	vkFreeCommandBuffers(context.device, transfer_pool, 1, &cmd);
}

bool createHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data, Buffer& out) {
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

	if (vmaCreateBuffer(context.allocator, &info, &alloc_info, &out.buffer, &out.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create buffer of size " << size << '\n';
		return false;
	}
	out.size = size;

	if (data != nullptr) {
		upload(out, data, size);
	}
	return true;
}

bool createDeviceBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data, Buffer& out) {
	// Staging-буфер в памяти, видимой CPU: источник копирования
	Buffer staging;
	if (!createHostBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, data, staging)) {
		return false;
	}

	// Буфер в видеопамяти
	const VkBufferCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo alloc_info = {
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	};
	if (vmaCreateBuffer(context.allocator, &info, &alloc_info, &out.buffer, &out.allocation, nullptr) != VK_SUCCESS) {
		destroy(staging);
		return false;
	}
	out.size = size;

	// 3. Команда GPU: копирование staging -> VRAM
	VkCommandBuffer cmd = beginOneTimeCommands();
	const VkBufferCopy region = { .srcOffset = 0, .dstOffset = 0, .size = size };
	vkCmdCopyBuffer(cmd, staging.buffer, out.buffer, 1, &region);
	endOneTimeCommands(cmd);

	destroy(staging);
	return true;
}

void upload(Buffer& buffer, const void* data, VkDeviceSize size, VkDeviceSize offset) {
	vmaCopyMemoryToAllocation(context.allocator, data, buffer.allocation, offset, size);
}

void destroy(Buffer& buffer) {
	if (buffer.buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(context.allocator, buffer.buffer, buffer.allocation);
	}
	buffer = Buffer{};
}

namespace {

void imageBarrier(VkCommandBuffer cmd, VkImage image, uint32_t base_mip, uint32_t mip_count,
                  VkImageLayout old_layout, VkImageLayout new_layout,
                  VkAccessFlags src_access, VkAccessFlags dst_access,
                  VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage) {
	const VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = src_access,
		.dstAccessMask = dst_access,
		.oldLayout = old_layout,
		.newLayout = new_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = image,
		.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, base_mip, mip_count, 0, 1 },
	};
	vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

} // namespace

bool createTexture(const void* rgba_pixels, uint32_t width, uint32_t height, VkFormat format,
                   bool generate_mips, Texture& out) {
	out.width = width;
	out.height = height;

	
	VkFormatProperties props{};
	vkGetPhysicalDeviceFormatProperties(context.physical_device, format, &props);
	const bool can_blit = (props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) &&
	                      (props.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) &&
	                      (props.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT);
	out.mip_levels = (generate_mips && can_blit)
		? uint32_t(std::floor(std::log2(double(std::max(width, height))))) + 1
		: 1;

	const VkDeviceSize size = VkDeviceSize(width) * height * 4;
	Buffer staging;
	if (!createHostBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, rgba_pixels, staging)) {
		return false;
	}

	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = format,
		.extent = { width, height, 1 },
		.mipLevels = out.mip_levels,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo alloc_info = { .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE };
	if (vmaCreateImage(context.allocator, &image_info, &alloc_info, &out.image, &out.allocation, nullptr) != VK_SUCCESS) {
		destroy(staging);
		return false;
	}

	VkCommandBuffer cmd = beginOneTimeCommands();

	// UNDEFINED -> TRANSFER_DST для всех уровней
	imageBarrier(cmd, out.image, 0, out.mip_levels,
	             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
	             0, VK_ACCESS_TRANSFER_WRITE_BIT,
	             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

	const VkBufferImageCopy copy = {
		.bufferOffset = 0,
		.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
		.imageExtent = { width, height, 1 },
	};
	vkCmdCopyBufferToImage(cmd, staging.buffer, out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

	// Генерация мип-уровней: уровень i = уменьшенный вдвое уровень i-1
	int32_t mw = int32_t(width), mh = int32_t(height);
	for (uint32_t i = 1; i < out.mip_levels; ++i) {
		imageBarrier(cmd, out.image, i - 1, 1,
		             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		             VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
		             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

		const int32_t nw = std::max(mw / 2, 1), nh = std::max(mh / 2, 1);
		const VkImageBlit blit = {
			.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, i - 1, 0, 1 },
			.srcOffsets = { { 0, 0, 0 }, { mw, mh, 1 } },
			.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, i, 0, 1 },
			.dstOffsets = { { 0, 0, 0 }, { nw, nh, 1 } },
		};
		vkCmdBlitImage(cmd, out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		               out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

		imageBarrier(cmd, out.image, i - 1, 1,
		             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		             VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
		             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
		mw = nw; mh = nh;
	}

	// Последний уровень -> SHADER_READ_ONLY
	imageBarrier(cmd, out.image, out.mip_levels - 1, 1,
	             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	             VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
	             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

	endOneTimeCommands(cmd);
	destroy(staging);

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = out.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = format,
		.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, out.mip_levels, 0, 1 },
	};
	return vkCreateImageView(context.device, &view_info, nullptr, &out.view) == VK_SUCCESS;
}

bool loadTexture(const char* path, VkFormat format, Texture& out) {
	int w = 0, h = 0, channels = 0;
	
	stbi_uc* pixels = stbi_load(path, &w, &h, &channels, STBI_rgb_alpha);
	if (pixels == nullptr) {
		std::cerr << "Failed to load image " << path << ": " << stbi_failure_reason() << '\n';
		return false;
	}
	const bool ok = createTexture(pixels, uint32_t(w), uint32_t(h), format, true, out);
	stbi_image_free(pixels);
	return ok;
}

void destroy(Texture& texture) {
	if (texture.view) vkDestroyImageView(context.device, texture.view, nullptr);
	if (texture.image) vmaDestroyImage(context.allocator, texture.image, texture.allocation);
	texture = Texture{};
}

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
	if (vkCreateShaderModule(context.device, &info, nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module from " << path << '\n';
		return VK_NULL_HANDLE;
	}
	return module;
}

VkPipeline createGraphicsPipeline(const PipelineDesc& desc) {
	VkShaderModule vert = loadShaderModule(desc.vertex_shader);
	VkShaderModule frag = desc.fragment_shader ? loadShaderModule(desc.fragment_shader) : VK_NULL_HANDLE;
	if (vert == VK_NULL_HANDLE || (desc.fragment_shader && frag == VK_NULL_HANDLE)) {
		if (vert) vkDestroyShaderModule(context.device, vert, nullptr);
		if (frag) vkDestroyShaderModule(context.device, frag, nullptr);
		return VK_NULL_HANDLE;
	}

	VkPipelineShaderStageCreateInfo stages[2] = {
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert, .pName = "main" },
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag, .pName = "main" },
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = uint32_t(desc.bindings.size()),
		.pVertexBindingDescriptions = desc.bindings.data(),
		.vertexAttributeDescriptionCount = uint32_t(desc.attributes.size()),
		.pVertexAttributeDescriptions = desc.attributes.data(),
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = desc.topology,
	};

	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	const VkPipelineRasterizationStateCreateInfo rasterizer = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = desc.cull_mode,
		.frontFace = desc.front_face,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisampling = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = desc.depth_test ? VK_TRUE : VK_FALSE,
		.depthWriteEnable = desc.depth_write ? VK_TRUE : VK_FALSE,
		.depthCompareOp = desc.depth_compare,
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

	const VkGraphicsPipelineCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = frag ? 2u : 1u,
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterizer,
		.pMultisampleState = &multisampling,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic_state,
		.layout = desc.layout,
		.renderPass = desc.render_pass,
	};

	VkPipeline pipeline = VK_NULL_HANDLE;
	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create graphics pipeline (" << desc.vertex_shader << ")\n";
	}

	vkDestroyShaderModule(context.device, vert, nullptr);
	if (frag) vkDestroyShaderModule(context.device, frag, nullptr);
	return pipeline;
}

} // namespace vkutil
