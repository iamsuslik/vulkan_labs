#pragma once

#include <cmath>
#include <cstring>

namespace math {

constexpr float pi = 3.14159265358979323846f;

inline float radians(float deg) { return deg * pi / 180.0f; }

struct Vec3 {
	float x = 0.0f, y = 0.0f, z = 0.0f;

	Vec3() = default;
	Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

	Vec3 operator+(const Vec3& o) const { return { x + o.x, y + o.y, z + o.z }; }
	Vec3 operator-(const Vec3& o) const { return { x - o.x, y - o.y, z - o.z }; }
	Vec3 operator*(float s) const { return { x * s, y * s, z * s }; }
	Vec3 operator-() const { return { -x, -y, -z }; }
};

inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline Vec3 cross(const Vec3& a, const Vec3& b) {
	return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}

inline float length(const Vec3& v) { return std::sqrt(dot(v, v)); }

inline Vec3 normalize(const Vec3& v) {
	const float len = length(v);
	return len > 0.0f ? v * (1.0f / len) : Vec3{ 0.0f, 0.0f, 0.0f };
}

struct Mat4 {
	float m[16] = {};

	static Mat4 identity() {
		Mat4 r;
		r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
		return r;
	}

	// r = a * b (сначала применяется b, потом a)
	friend Mat4 operator*(const Mat4& a, const Mat4& b) {
		Mat4 r;
		for (int c = 0; c < 4; ++c) {
			for (int row = 0; row < 4; ++row) {
				float sum = 0.0f;
				for (int k = 0; k < 4; ++k) {
					sum += a.m[k * 4 + row] * b.m[c * 4 + k];
				}
				r.m[c * 4 + row] = sum;
			}
		}
		return r;
	}

	static Mat4 translate(float tx, float ty, float tz) {
		Mat4 r = identity();
		r.m[12] = tx; r.m[13] = ty; r.m[14] = tz;
		return r;
	}

	static Mat4 scale(float sx, float sy, float sz) {
		Mat4 r;
		r.m[0] = sx; r.m[5] = sy; r.m[10] = sz; r.m[15] = 1.0f;
		return r;
	}

	// Повороты против часовой стрелки
	static Mat4 rotateX(float rad) {
		Mat4 r = identity();
		const float c = std::cos(rad), s = std::sin(rad);
		r.m[5] = c;  r.m[6] = s;
		r.m[9] = -s; r.m[10] = c;
		return r;
	}

	static Mat4 rotateY(float rad) {
		Mat4 r = identity();
		const float c = std::cos(rad), s = std::sin(rad);
		r.m[0] = c; r.m[2] = -s;
		r.m[8] = s; r.m[10] = c;
		return r;
	}

	static Mat4 rotateZ(float rad) {
		Mat4 r = identity();
		const float c = std::cos(rad), s = std::sin(rad);
		r.m[0] = c;  r.m[1] = s;
		r.m[4] = -s; r.m[5] = c;
		return r;
	}

	// Перспективная проекция
	static Mat4 perspective(float fov_y_rad, float aspect, float z_near, float z_far) {
		Mat4 r;
		const float f = 1.0f / std::tan(fov_y_rad * 0.5f);
		r.m[0] = f / aspect;
		r.m[5] = -f;
		r.m[10] = z_far / (z_near - z_far);
		r.m[11] = -1.0f;
		r.m[14] = (z_near * z_far) / (z_near - z_far);
		return r;
	}

	// Ортографическая проекция
	static Mat4 ortho(float left, float right, float bottom, float top, float z_near, float z_far) {
		Mat4 r;
		r.m[0] = 2.0f / (right - left);
		r.m[5] = -2.0f / (top - bottom);
		r.m[10] = 1.0f / (z_near - z_far);
		r.m[12] = -(right + left) / (right - left);
		r.m[13] = (top + bottom) / (top - bottom);
		r.m[14] = z_near / (z_near - z_far);
		r.m[15] = 1.0f;
		return r;
	}
};

} // namespace math
