#include "mesh.hpp"

#include <cmath>

namespace mesh {

using math::Vec3;

namespace {

uint32_t addVertex(MeshData& md, const Vec3& p, const Vec3& n) {
	md.vertices.push_back({ { p.x, p.y, p.z }, { n.x, n.y, n.z } });
	return uint32_t(md.vertices.size() - 1);
}

Vec3 positionOf(const MeshData& md, uint32_t i) {
	const auto& v = md.vertices[i].position;
	return { v[0], v[1], v[2] };
}

Vec3 normalOf(const MeshData& md, uint32_t i) {
	const auto& v = md.vertices[i].normal;
	return { v[0], v[1], v[2] };
}

void addTriangle(MeshData& md, uint32_t a, uint32_t b, uint32_t c) {
	const Vec3 pa = positionOf(md, a), pb = positionOf(md, b), pc = positionOf(md, c);
	const Vec3 face = math::cross(pb - pa, pc - pa);
	const Vec3 avg = normalOf(md, a) + normalOf(md, b) + normalOf(md, c);
	if (math::dot(face, avg) < 0.0f) {
		md.indices.insert(md.indices.end(), { a, c, b });
	} else {
		md.indices.insert(md.indices.end(), { a, b, c });
	}
}

} // namespace

MeshData cone(uint32_t segments, float radius, float height) {
	MeshData md;
	const float half_h = height * 0.5f;

	// Нормаль боковой поверхности конуса в точке с углом a
	auto side_normal = [&](float a) {
		return math::normalize(Vec3{ height * std::cos(a), radius, height * std::sin(a) });
	};

	// Боковая поверхность
	for (uint32_t i = 0; i < segments; ++i) {
		const float a0 = 2.0f * math::pi * float(i) / float(segments);
		const float a1 = 2.0f * math::pi * float(i + 1) / float(segments);
		const float am = 0.5f * (a0 + a1);

		const uint32_t apex = addVertex(md, { 0.0f, half_h, 0.0f }, side_normal(am));
		const uint32_t v0 = addVertex(md, { radius * std::cos(a0), -half_h, radius * std::sin(a0) }, side_normal(a0));
		const uint32_t v1 = addVertex(md, { radius * std::cos(a1), -half_h, radius * std::sin(a1) }, side_normal(a1));
		addTriangle(md, apex, v0, v1);
	}

	// Основание
	const Vec3 down{ 0.0f, -1.0f, 0.0f };
	const uint32_t center = addVertex(md, { 0.0f, -half_h, 0.0f }, down);
	const uint32_t ring = uint32_t(md.vertices.size());
	for (uint32_t i = 0; i < segments; ++i) {
		const float a = 2.0f * math::pi * float(i) / float(segments);
		addVertex(md, { radius * std::cos(a), -half_h, radius * std::sin(a) }, down);
	}
	for (uint32_t i = 0; i < segments; ++i) {
		addTriangle(md, center, ring + i, ring + (i + 1) % segments);
	}

	return md;
}

MeshData plane(float size, uint32_t subdivisions) {
	MeshData md;
	const Vec3 up{ 0.0f, 1.0f, 0.0f };
	const uint32_t n = subdivisions + 1;

	for (uint32_t z = 0; z < n; ++z) {
		for (uint32_t x = 0; x < n; ++x) {
			const float fx = (float(x) / float(subdivisions) - 0.5f) * size;
			const float fz = (float(z) / float(subdivisions) - 0.5f) * size;
			addVertex(md, { fx, 0.0f, fz }, up);
		}
	}

	for (uint32_t z = 0; z < subdivisions; ++z) {
		for (uint32_t x = 0; x < subdivisions; ++x) {
			const uint32_t i0 = z * n + x;
			const uint32_t i1 = i0 + 1;
			const uint32_t i2 = i0 + n;
			const uint32_t i3 = i2 + 1;
			addTriangle(md, i0, i2, i1);
			addTriangle(md, i1, i2, i3);
		}
	}

	return md;
}

MeshData sphere(uint32_t slices, uint32_t stacks, float radius) {
	MeshData md;

	for (uint32_t st = 0; st <= stacks; ++st) {
		const float phi = math::pi * float(st) / float(stacks);        // от +Y к -Y
		for (uint32_t sl = 0; sl <= slices; ++sl) {
			const float theta = 2.0f * math::pi * float(sl) / float(slices);
			const Vec3 n{ std::sin(phi) * std::cos(theta), std::cos(phi), std::sin(phi) * std::sin(theta) };
			addVertex(md, n * radius, n);
		}
	}

	const uint32_t row = slices + 1;
	for (uint32_t st = 0; st < stacks; ++st) {
		for (uint32_t sl = 0; sl < slices; ++sl) {
			const uint32_t i0 = st * row + sl;
			const uint32_t i1 = i0 + 1;
			const uint32_t i2 = i0 + row;
			const uint32_t i3 = i2 + 1;
			if (st != 0) addTriangle(md, i0, i2, i1);              // у полюсов треугольники
			if (st != stacks - 1) addTriangle(md, i1, i2, i3);     // вырождаются — пропускаем
		}
	}

	return md;
}

} // namespace mesh
