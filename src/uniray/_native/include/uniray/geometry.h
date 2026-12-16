// Copyright (c) 2025 Yufei Jia, MIT License. See NOTICE.
// Backend-neutral scalar/vector types and narrow-phase intersections shared by
// Metal today and native CUDA/HIP backends. Keep this file free of runtime APIs.
#pragma once

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#define UNIRAY_INLINE inline
#elif defined(__HIPCC_RTC__)
#define UNIRAY_INLINE __device__ inline
#elif defined(__CUDACC__)
#include <cmath>
#define UNIRAY_INLINE __host__ __device__ inline
#else
#include <cmath>
#define UNIRAY_INLINE inline
#endif

namespace uniray {

enum : int {
  kPlane = 0,
  kSphere = 2,
  kCapsule = 3,
  kEllipsoid = 4,
  kCylinder = 5,
  kBox = 6,
  kMesh = 7,
  kMaxBvhDepth = 64,
};
#if defined(__METAL_VERSION__)
constant float kNoHit = -1.0f;
constant float kInfinity = 1.0e20f;
#define UNIRAY_THREAD thread
#else
constexpr float kNoHit = -1.0f;
constexpr float kInfinity = 1.0e20f;
#define UNIRAY_THREAD
#endif

UNIRAY_INLINE float abs(float value) {
#if defined(__METAL_VERSION__)
  return metal::fabs(value);
#else
  return ::fabsf(value);
#endif
}

UNIRAY_INLINE float sqrt(float value) {
#if defined(__METAL_VERSION__)
  return metal::sqrt(value);
#else
  return ::sqrtf(value);
#endif
}

UNIRAY_INLINE float min(float left, float right) {
#if defined(__METAL_VERSION__)
  return metal::fmin(left, right);
#else
  return ::fminf(left, right);
#endif
}

UNIRAY_INLINE float max(float left, float right) {
#if defined(__METAL_VERSION__)
  return metal::fmax(left, right);
#else
  return ::fmaxf(left, right);
#endif
}

struct Vec3 {
  float x;
  float y;
  float z;
};

UNIRAY_INLINE Vec3 vec3(float x, float y, float z) { return {x, y, z}; }
UNIRAY_INLINE Vec3 vec3(float value) { return {value, value, value}; }
UNIRAY_INLINE Vec3 operator+(Vec3 a, Vec3 b) { return vec3(a.x + b.x, a.y + b.y, a.z + b.z); }
UNIRAY_INLINE Vec3 operator-(Vec3 a, Vec3 b) { return vec3(a.x - b.x, a.y - b.y, a.z - b.z); }
UNIRAY_INLINE Vec3 operator-(Vec3 a) { return vec3(-a.x, -a.y, -a.z); }
UNIRAY_INLINE Vec3 operator*(Vec3 a, float scale) {
  return vec3(a.x * scale, a.y * scale, a.z * scale);
}
UNIRAY_INLINE Vec3 operator*(float scale, Vec3 a) { return a * scale; }
UNIRAY_INLINE Vec3 operator/(Vec3 a, float scale) {
  return vec3(a.x / scale, a.y / scale, a.z / scale);
}
UNIRAY_INLINE Vec3 operator*(Vec3 a, Vec3 b) {
  return vec3(a.x * b.x, a.y * b.y, a.z * b.z);
}
UNIRAY_INLINE float component(Vec3 value, int axis) {
  return axis == 0 ? value.x : (axis == 1 ? value.y : value.z);
}
UNIRAY_INLINE float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
UNIRAY_INLINE Vec3 cross(Vec3 a, Vec3 b) {
  return vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
              a.x * b.y - a.y * b.x);
}
UNIRAY_INLINE float length(Vec3 value) { return uniray::sqrt(dot(value, value)); }
UNIRAY_INLINE Vec3 normalize(Vec3 value) {
  float magnitude = length(value);
  return magnitude > 1.0e-20f ? value / magnitude : vec3(0.0f);
}

struct Mat3 {
  Vec3 row0;
  Vec3 row1;
  Vec3 row2;
};

UNIRAY_INLINE Vec3 transform(Mat3 matrix, Vec3 value) {
  return vec3(dot(matrix.row0, value), dot(matrix.row1, value), dot(matrix.row2, value));
}
UNIRAY_INLINE Vec3 transform_transpose(Mat3 matrix, Vec3 value) {
  return vec3(matrix.row0.x * value.x + matrix.row1.x * value.y + matrix.row2.x * value.z,
              matrix.row0.y * value.x + matrix.row1.y * value.y + matrix.row2.y * value.z,
              matrix.row0.z * value.x + matrix.row1.z * value.y + matrix.row2.z * value.z);
}
UNIRAY_INLINE Mat3 multiply(Mat3 a, Mat3 b) {
  Vec3 c0 = vec3(b.row0.x, b.row1.x, b.row2.x);
  Vec3 c1 = vec3(b.row0.y, b.row1.y, b.row2.y);
  Vec3 c2 = vec3(b.row0.z, b.row1.z, b.row2.z);
  Mat3 result;
  result.row0 = vec3(dot(a.row0, c0), dot(a.row0, c1), dot(a.row0, c2));
  result.row1 = vec3(dot(a.row1, c0), dot(a.row1, c1), dot(a.row1, c2));
  result.row2 = vec3(dot(a.row2, c0), dot(a.row2, c1), dot(a.row2, c2));
  return result;
}
UNIRAY_INLINE Mat3 quaternion_matrix(float w, float x, float y, float z) {
  float norm = uniray::sqrt(w * w + x * x + y * y + z * z);
  float scale = norm > 1.0e-20f ? 2.0f / (norm * norm) : 0.0f;
  float xx = x * x * scale;
  float yy = y * y * scale;
  float zz = z * z * scale;
  float xy = x * y * scale;
  float xz = x * z * scale;
  float yz = y * z * scale;
  float wx = w * x * scale;
  float wy = w * y * scale;
  float wz = w * z * scale;
  Mat3 result;
  result.row0 = vec3(1.0f - yy - zz, xy - wz, xz + wy);
  result.row1 = vec3(xy + wz, 1.0f - xx - zz, yz - wx);
  result.row2 = vec3(xz - wy, yz + wx, 1.0f - xx - yy);
  return result;
}
UNIRAY_INLINE Vec3 quaternion_rotate(float w, float x, float y, float z, Vec3 value) {
  return transform(quaternion_matrix(w, x, y, z), value);
}

struct NodeLinks {
  int left;
  int right;
  int parent;
  int primitive;
};

struct Hit {
  float distance;
  Vec3 normal;
};

UNIRAY_INLINE bool ray_aabb(Vec3 origin, Vec3 direction, Vec3 lower, Vec3 upper,
                            float max_distance, UNIRAY_THREAD float* enter_distance = nullptr) {
  if (lower.x > upper.x || lower.y > upper.y || lower.z > upper.z) return false;
  float enter = 0.0f;
  float leave = max_distance;
  for (int axis = 0; axis < 3; ++axis) {
    float o = component(origin, axis);
    float d = component(direction, axis);
    float lo = component(lower, axis);
    float hi = component(upper, axis);
    if (uniray::abs(d) < 1.0e-20f) {
      if (o < lo || o > hi) return false;
      continue;
    }
    float inverse = 1.0f / d;
    float near = (lo - o) * inverse;
    float far = (hi - o) * inverse;
    if (near > far) {
      float temporary = near;
      near = far;
      far = temporary;
    }
    enter = uniray::max(enter, near);
    leave = uniray::min(leave, far);
    if (enter > leave) return false;
  }
  if (enter_distance != nullptr) *enter_distance = enter;
  return leave >= 0.0f;
}

UNIRAY_INLINE float sphere_distance(Vec3 origin, Vec3 direction, float radius) {
  float b = dot(origin, direction);
  float c = dot(origin, origin) - radius * radius;
  float discriminant = b * b - c;
  if (discriminant < 0.0f) return kNoHit;
  float root = uniray::sqrt(discriminant);
  float near = -b - root;
  float far = -b + root;
  return near >= 0.0f ? near : (far >= 0.0f ? far : kNoHit);
}

UNIRAY_INLINE float plane_distance(Vec3 origin, Vec3 direction) {
  if (uniray::abs(direction.z) <= 1.0e-6f) return kNoHit;
  float distance = -origin.z / direction.z;
  return distance >= 0.0f ? distance : kNoHit;
}

UNIRAY_INLINE float box_distance(Vec3 origin, Vec3 direction, Vec3 size) {
  float enter = -kInfinity;
  float leave = kInfinity;
  for (int axis = 0; axis < 3; ++axis) {
    float o = component(origin, axis);
    float d = component(direction, axis);
    float extent = component(size, axis);
    if (uniray::abs(d) < 1.0e-8f) {
      if (o < -extent || o > extent) return kNoHit;
      continue;
    }
    float inverse = 1.0f / d;
    float near = (-extent - o) * inverse;
    float far = (extent - o) * inverse;
    if (near > far) {
      float temporary = near;
      near = far;
      far = temporary;
    }
    enter = uniray::max(enter, near);
    leave = uniray::min(leave, far);
  }
  if (enter > leave || leave < 0.0f) return kNoHit;
  return enter >= 0.0f ? enter : leave;
}

UNIRAY_INLINE float cylinder_distance(Vec3 origin, Vec3 direction, float radius,
                                      float half_height) {
  float best = kInfinity;
  float a = direction.x * direction.x + direction.y * direction.y;
  float b = 2.0f * (origin.x * direction.x + origin.y * direction.y);
  float c = origin.x * origin.x + origin.y * origin.y - radius * radius;
  float discriminant = b * b - 4.0f * a * c;
  if (a > 1.0e-8f && discriminant >= 0.0f) {
    float root = uniray::sqrt(discriminant);
    for (int sign = 0; sign < 2; ++sign) {
      float distance = (-b + (sign == 0 ? -root : root)) / (2.0f * a);
      float z = origin.z + distance * direction.z;
      if (distance >= 0.0f && uniray::abs(z) <= half_height && distance < best)
        best = distance;
    }
  }
  if (uniray::abs(direction.z) > 1.0e-8f) {
    for (int cap = 0; cap < 2; ++cap) {
      float z = cap == 0 ? -half_height : half_height;
      float distance = (z - origin.z) / direction.z;
      Vec3 point = origin + distance * direction;
      float radial = point.x * point.x + point.y * point.y;
      if (distance >= 0.0f && radial <= radius * radius && distance < best)
        best = distance;
    }
  }
  return best == kInfinity ? kNoHit : best;
}

UNIRAY_INLINE float ellipsoid_distance(Vec3 origin, Vec3 direction, Vec3 size) {
  Vec3 inverse_squared = vec3(1.0f / (size.x * size.x), 1.0f / (size.y * size.y),
                              1.0f / (size.z * size.z));
  float a = dot(direction * direction, inverse_squared);
  float b = 2.0f * dot(origin * direction, inverse_squared);
  float c = dot(origin * origin, inverse_squared) - 1.0f;
  float discriminant = b * b - 4.0f * a * c;
  if (discriminant < 0.0f || a <= 1.0e-8f) return kNoHit;
  float root = uniray::sqrt(discriminant);
  float near = (-b - root) / (2.0f * a);
  float far = (-b + root) / (2.0f * a);
  return near >= 0.0f ? near : (far >= 0.0f ? far : kNoHit);
}

UNIRAY_INLINE float capsule_distance(Vec3 origin, Vec3 direction, float radius,
                                     float half_height) {
  float best = kInfinity;
  float a = direction.x * direction.x + direction.y * direction.y;
  if (a > 1.0e-8f) {
    float b = 2.0f * (origin.x * direction.x + origin.y * direction.y);
    float c = origin.x * origin.x + origin.y * origin.y - radius * radius;
    float discriminant = b * b - 4.0f * a * c;
    if (discriminant >= 0.0f) {
      float root = uniray::sqrt(discriminant);
      for (int sign = 0; sign < 2; ++sign) {
        float distance = (-b + (sign == 0 ? -root : root)) / (2.0f * a);
        float z = origin.z + distance * direction.z;
        if (distance >= 0.0f && uniray::abs(z) <= half_height && distance < best)
          best = distance;
      }
    }
  }
  for (int cap = 0; cap < 2; ++cap) {
    float cap_z = cap == 0 ? -half_height : half_height;
    Vec3 relative = vec3(origin.x, origin.y, origin.z - cap_z);
    float b = dot(relative, direction);
    float c = dot(relative, relative) - radius * radius;
    float discriminant = b * b - c;
    if (discriminant >= 0.0f) {
      float root = uniray::sqrt(discriminant);
      for (int sign = 0; sign < 2; ++sign) {
        float distance = -b + (sign == 0 ? -root : root);
        float z = origin.z + distance * direction.z;
        bool exposed = cap == 0 ? z <= -half_height : z >= half_height;
        if (distance >= 0.0f && exposed && distance < best) best = distance;
      }
    }
  }
  return best == kInfinity ? kNoHit : best;
}

UNIRAY_INLINE float primitive_distance(int type, Vec3 origin, Vec3 direction,
                                       Vec3 center, Vec3 size, Mat3 rotation) {
  Vec3 local_origin = transform_transpose(rotation, origin - center);
  Vec3 local_direction = transform_transpose(rotation, direction);
  switch (type) {
    case kPlane:
      return plane_distance(local_origin, local_direction);
    case kSphere:
      return sphere_distance(origin - center, direction, size.x);
    case kCapsule:
      return capsule_distance(local_origin, local_direction, size.x, size.y);
    case kEllipsoid:
      return ellipsoid_distance(local_origin, local_direction, size);
    case kCylinder:
      return cylinder_distance(local_origin, local_direction, size.x, size.y);
    case kBox:
      return box_distance(local_origin, local_direction, size);
    default:
      return kNoHit;
  }
}

UNIRAY_INLINE Vec3 primitive_normal(int type, Vec3 origin, Vec3 direction,
                                    Vec3 center, Vec3 size, Mat3 rotation,
                                    float distance) {
  Vec3 local_origin = transform_transpose(rotation, origin - center);
  Vec3 local_direction = transform_transpose(rotation, direction);
  Vec3 point = local_origin + distance * local_direction;
  Vec3 normal = vec3(0.0f, 0.0f, 1.0f);
  if (type == kSphere) {
    normal = point / size.x;
  } else if (type == kBox) {
    int axis = 0;
    float best = -1.0f;
    for (int candidate = 0; candidate < 3; ++candidate) {
      float ratio = uniray::abs(component(point, candidate)) / component(size, candidate);
      if (ratio > best) {
        best = ratio;
        axis = candidate;
      }
    }
    float value = component(point, axis) >= 0.0f ? 1.0f : -1.0f;
    normal = axis == 0 ? vec3(value, 0.0f, 0.0f)
                       : (axis == 1 ? vec3(0.0f, value, 0.0f) : vec3(0.0f, 0.0f, value));
  } else if (type == kCylinder) {
    float radius = uniray::sqrt(point.x * point.x + point.y * point.y);
    float side_error = uniray::abs(radius - size.x);
    float cap_error = uniray::abs(uniray::abs(point.z) - size.y);
    if (cap_error <= side_error) {
      normal = vec3(0.0f, 0.0f, point.z >= 0.0f ? 1.0f : -1.0f);
    } else {
      normal = vec3(point.x, point.y, 0.0f) / size.x;
    }
  } else if (type == kCapsule) {
    if (uniray::abs(point.z) < size.y) {
      normal = vec3(point.x, point.y, 0.0f) / size.x;
    } else {
      Vec3 cap_center = vec3(0.0f, 0.0f, point.z >= 0.0f ? size.y : -size.y);
      normal = (point - cap_center) / size.x;
    }
  } else if (type == kEllipsoid) {
    Vec3 gradient = vec3(point.x / (size.x * size.x), point.y / (size.y * size.y),
                         point.z / (size.z * size.z));
    normal = normalize(gradient);
  }
  Vec3 world = transform(rotation, normal);
  return dot(world, direction) > 0.0f ? -world : world;
}

UNIRAY_INLINE Hit triangle_hit(Vec3 origin, Vec3 direction, Vec3 a, Vec3 b, Vec3 c) {
  Vec3 edge1 = b - a;
  Vec3 edge2 = c - a;
  Vec3 p = cross(direction, edge2);
  float determinant = dot(edge1, p);
  Hit miss = {kNoHit, vec3(0.0f)};
  if (uniray::abs(determinant) < 1.0e-9f) return miss;
  float inverse = 1.0f / determinant;
  Vec3 relative = origin - a;
  float u = dot(relative, p) * inverse;
  if (u < 0.0f || u > 1.0f) return miss;
  Vec3 q = cross(relative, edge1);
  float v = dot(direction, q) * inverse;
  if (v < 0.0f || u + v > 1.0f) return miss;
  float distance = dot(edge2, q) * inverse;
  if (distance < 0.0f) return miss;
  Vec3 normal = normalize(cross(edge1, edge2));
  if (dot(normal, direction) > 0.0f) normal = -normal;
  return {distance, normal};
}

}  // namespace uniray

#undef UNIRAY_THREAD
#undef UNIRAY_INLINE
