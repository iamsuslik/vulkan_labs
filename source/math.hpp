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

	// Повороты против часовой стрелки, если смотреть с конца оси на начало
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

	static Mat4 transpose(const Mat4& a) {
		Mat4 r;
		for (int c = 0; c < 4; ++c)
			for (int row = 0; row < 4; ++row)
				r.m[c * 4 + row] = a.m[row * 4 + c];
		return r;
	}

	// Обратная матрица через алгебраические дополнения (adjugate / det).
	static Mat4 inverse(const Mat4& a) {
		const float* m = a.m;
		float inv[16];

		inv[0]  =  m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
		inv[4]  = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
		inv[8]  =  m[4]*m[9]*m[15]  - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
		inv[12] = -m[4]*m[9]*m[14]  + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
		inv[1]  = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
		inv[5]  =  m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
		inv[9]  = -m[0]*m[9]*m[15]  + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
		inv[13] =  m[0]*m[9]*m[14]  - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
		inv[2]  =  m[1]*m[6]*m[15]  - m[1]*m[7]*m[14]  - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7]  - m[13]*m[3]*m[6];
		inv[6]  = -m[0]*m[6]*m[15]  + m[0]*m[7]*m[14]  + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7]  + m[12]*m[3]*m[6];
		inv[10] =  m[0]*m[5]*m[15]  - m[0]*m[7]*m[13]  - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7]  - m[12]*m[3]*m[5];
		inv[14] = -m[0]*m[5]*m[14]  + m[0]*m[6]*m[13]  + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6]  + m[12]*m[2]*m[5];
		inv[3]  = -m[1]*m[6]*m[11]  + m[1]*m[7]*m[10]  + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7]   + m[9]*m[3]*m[6];
		inv[7]  =  m[0]*m[6]*m[11]  - m[0]*m[7]*m[10]  - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7]   - m[8]*m[3]*m[6];
		inv[11] = -m[0]*m[5]*m[11]  + m[0]*m[7]*m[9]   + m[4]*m[1]*m[11] - m[4]*m[3]*m[9]  - m[8]*m[1]*m[7]   + m[8]*m[3]*m[5];
		inv[15] =  m[0]*m[5]*m[10]  - m[0]*m[6]*m[9]   - m[4]*m[1]*m[10] + m[4]*m[2]*m[9]  + m[8]*m[1]*m[6]   - m[8]*m[2]*m[5];

		const float det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
		Mat4 r;
		if (std::fabs(det) < 1e-12f) return identity();
		const float inv_det = 1.0f / det;
		for (int i = 0; i < 16; ++i) r.m[i] = inv[i] * inv_det;
		return r;
	}

	// Матрица вида «камера в eye смотрит на target».
	// Строки поворотной части — базис камеры (right, up, -forward),
	// перенос — проекция -eye на этот базис.
	static Mat4 lookAt(const Vec3& eye, const Vec3& target, const Vec3& world_up) {
		const Vec3 f = normalize(target - eye);           // вперёд
		Vec3 s = cross(f, world_up);                       // вправо
		if (length(s) < 1e-5f) s = cross(f, Vec3{ 0.0f, 0.0f, 1.0f });
		s = normalize(s);
		const Vec3 u = cross(s, f);                        // вверх

		Mat4 r = identity();
		r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;
		r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;
		r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z;
		r.m[12] = -dot(s, eye);
		r.m[13] = -dot(u, eye);
		r.m[14] = dot(f, eye);
		return r;
	}

	// Матрица для нормалей: (M^-1)^T. Без неё при неравномерном масштабе
	// нормали перестали бы быть перпендикулярны поверхности.
	static Mat4 normalMatrix(const Mat4& model) {
		Mat4 r = transpose(inverse(model));
		r.m[12] = r.m[13] = r.m[14] = 0.0f;
		r.m[3] = r.m[7] = r.m[11] = 0.0f;
		r.m[15] = 1.0f;
		return r;
	}

	Vec3 transformPoint(const Vec3& p) const {
		return { m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
		         m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
		         m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14] };
	}

	// Перспективная проекция (правая СК, глубина [0;1], Y вниз как в Vulkan).
	// Точка (x, y, z) в пространстве камеры (z < 0 перед камерой) переходит в
	//   x_clip = f/aspect * x,   y_clip = -f * y,
	//   z_clip = far/(near-far) * z + near*far/(near-far),   w_clip = -z
	// После деления на w: z_ndc = 0 на near и 1 на far.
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

	// Ортографическая проекция: параллелепипед [l;r]x[b;t]x[-near;-far]
	// линейно отображается в NDC [-1;1]x[1;-1]x[0;1]. w остаётся равным 1.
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
