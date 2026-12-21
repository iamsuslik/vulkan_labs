#pragma once



#include <cstdint>
#include <vector>

#include <vulkan/vulkan_core.h>
#include <vk_mem_alloc.h>

namespace vkutil {

struct Buffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkDeviceSize size = 0;
};


bool createHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data, Buffer& out);
void upload(Buffer& buffer, const void* data, VkDeviceSize size, VkDeviceSize offset = 0);
void destroy(Buffer& buffer);


bool initialize();
void shutdown();


bool createDeviceBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data, Buffer& out);


VkCommandBuffer beginOneTimeCommands();
void endOneTimeCommands(VkCommandBuffer cmd);

struct Texture {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	uint32_t width = 0, height = 0, mip_levels = 1;
};


bool createTexture(const void* rgba_pixels, uint32_t width, uint32_t height, VkFormat format,
                   bool generate_mips, Texture& out);

bool loadTexture(const char* path, VkFormat format, Texture& out);
void destroy(Texture& texture);

VkShaderModule loadShaderModule(const char* path);

// Описание графического конвейера
struct PipelineDesc {
	const char* vertex_shader = nullptr;
	const char* fragment_shader = nullptr;

	std::vector<VkVertexInputBindingDescription> bindings;
	std::vector<VkVertexInputAttributeDescription> attributes;

	VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	VkCullModeFlags cull_mode = VK_CULL_MODE_BACK_BIT;
	VkFrontFace front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	bool depth_test = true;
	bool depth_write = true;
	VkCompareOp depth_compare = VK_COMPARE_OP_LESS_OR_EQUAL;

	VkPipelineLayout layout = VK_NULL_HANDLE;
	VkRenderPass render_pass = VK_NULL_HANDLE;
};

VkPipeline createGraphicsPipeline(const PipelineDesc& desc);

} // namespace vkutil
