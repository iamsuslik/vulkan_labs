#pragma once

#include <cstdint>
#include <vector>

#include "math.hpp"

namespace mesh {

struct Vertex {
	float position[3];
	float normal[3];
};

struct MeshData {
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
};


MeshData cone(uint32_t segments, float radius, float height);


MeshData plane(float size, uint32_t subdivisions);


MeshData sphere(uint32_t slices, uint32_t stacks, float radius);

} // namespace mesh
