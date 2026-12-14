#include <optix_device.h>

#include "params.h"
#include "uniray/geometry.h"

extern "C" __global__ void __raygen__trace();

extern "C" {
__constant__ UnirayOptixParams params;
}

namespace {

__device__ __forceinline__ uniray::Vec3 load3(const float* values) {
  return uniray::vec3(values[0], values[1], values[2]);
}

__device__ __forceinline__ uniray::Vec3 load3(float3 value) {
  return uniray::vec3(value.x, value.y, value.z);
}

__device__ __forceinline__ uniray::Mat3 identity_matrix() {
  return {uniray::vec3(1.0f, 0.0f, 0.0f), uniray::vec3(0.0f, 1.0f, 0.0f),
          uniray::vec3(0.0f, 0.0f, 1.0f)};
}

__device__ __forceinline__ uniray::Mat3 load_matrix(unsigned int index) {
  const float* value = params.geom_mat + index * 9;
  return {load3(value), load3(value + 3), load3(value + 6)};
}

__device__ __forceinline__ void store_payload(float distance, int geom_id,
                                               uniray::Vec3 normal, unsigned int env_id) {
  optixSetPayload_0(__float_as_uint(distance));
  optixSetPayload_1(static_cast<unsigned int>(geom_id));
  optixSetPayload_2(__float_as_uint(normal.x));
  optixSetPayload_3(__float_as_uint(normal.y));
  optixSetPayload_4(__float_as_uint(normal.z));
  optixSetPayload_5(env_id);
}

__device__ __forceinline__ unsigned int current_geom() {
  return optixGetInstanceId();
}

__device__ __forceinline__ bool candidate_allowed(unsigned int geom_id) {
  unsigned int env_id = optixGetPayload_5();
  unsigned int flat = env_id * params.num_geoms + geom_id;
  return params.geom_allowed[geom_id] != 0 && params.geom_enabled[flat] != 0;
}

__device__ __forceinline__ void accept_hit(float distance, unsigned int geom_id,
                                            uniray::Vec3 normal) {
  float best = __uint_as_float(optixGetPayload_0());
  int best_geom = static_cast<int>(optixGetPayload_1());
  if (distance < best ||
      (distance == best && (best_geom < 0 || static_cast<int>(geom_id) <= best_geom))) {
    store_payload(distance, static_cast<int>(geom_id), normal, optixGetPayload_5());
  }
}

}  // namespace

extern "C" __global__ void __raygen__trace() {
  const unsigned int row = optixGetLaunchIndex().x;
  const unsigned int ray = optixGetLaunchIndex().y;
  const unsigned int output = row * params.num_rays + ray;
  const int env_value = params.env_map[row];
  const unsigned int env_id = env_value >= 0 ? static_cast<unsigned int>(env_value) : 0;
  const unsigned int ray_offset = params.shared_rays ? ray : output;
  const uniray::Vec3 origin = load3(params.origins + ray_offset * 3);
  const uniray::Vec3 direction = load3(params.directions + ray_offset * 3);
  float best = params.max_distance;
  int best_geom = -1;
  uniray::Vec3 best_normal = uniray::vec3(0.0f);

  if (env_value >= 0) {
    for (unsigned int geom = 0; geom < params.num_geoms; ++geom) {
      const unsigned int flat = env_id * params.num_geoms + geom;
      if (params.geom_types[geom] != uniray::kPlane || !params.geom_allowed[geom] ||
          !params.geom_enabled[flat])
        continue;
      const uniray::Mat3 rotation = load_matrix(flat);
      const uniray::Vec3 center = load3(params.geom_pos + flat * 3);
      float candidate = uniray::primitive_distance(
          uniray::kPlane, origin, direction, center, uniray::vec3(0.0f), rotation);
      if (candidate >= params.min_distance &&
          (candidate < best || (candidate == best && best_geom >= 0 &&
                                static_cast<int>(geom) < best_geom))) {
        best = candidate;
        best_geom = static_cast<int>(geom);
        best_normal = uniray::primitive_normal(uniray::kPlane, origin, direction, center,
                                               uniray::vec3(0.0f), rotation, candidate);
      }
    }
  }
  OptixTraversableHandle handle = env_value >= 0 ? params.handles[env_id] : 0;
  if (handle != 0) {
    unsigned int p0 = __float_as_uint(best);
    unsigned int p1 = static_cast<unsigned int>(best_geom);
    unsigned int p2 = __float_as_uint(best_normal.x);
    unsigned int p3 = __float_as_uint(best_normal.y);
    unsigned int p4 = __float_as_uint(best_normal.z);
    unsigned int p5 = env_id;
    const float ray_tmin =
        params.min_distance > 0.0f ? nextafterf(params.min_distance, 0.0f) : 0.0f;
    optixTrace(handle, *reinterpret_cast<const float3*>(&origin),
               *reinterpret_cast<const float3*>(&direction), ray_tmin, params.max_distance, 0.0f,
               OptixVisibilityMask(255), OPTIX_RAY_FLAG_NONE, 0, 2, 0, p0, p1, p2, p3, p4, p5);
    best = __uint_as_float(p0);
    best_geom = static_cast<int>(p1);
    best_normal = uniray::vec3(__uint_as_float(p2), __uint_as_float(p3), __uint_as_float(p4));
  }

  const bool hit = best_geom >= 0 && best < params.max_distance;
  const float distance = hit ? best : params.max_distance;
  params.distances[output] = distance;
  params.hits[output] = hit ? 1 : 0;
  params.hit_geoms[output] = hit ? best_geom : -1;
  if (params.write_hit_point) {
    const uniray::Vec3 output_origin = load3(params.origins + ray_offset * 3);
    const uniray::Vec3 output_direction = load3(params.directions + ray_offset * 3);
    const uniray::Vec3 point = output_origin + distance * output_direction;
    float* output_point = params.hit_points + output * 3;
    output_point[0] = point.x;
    output_point[1] = point.y;
    output_point[2] = point.z;
  }
  if (params.write_normal) {
    uniray::Vec3 normal = hit ? best_normal : uniray::vec3(0.0f);
    float* output_normal = params.normals + output * 3;
    output_normal[0] = normal.x;
    output_normal[1] = normal.y;
    output_normal[2] = normal.z;
  }
  if (params.write_body_id)
    params.body_ids[output] = hit ? params.geom_body_ids[best_geom] : -1;
}

extern "C" __global__ void __miss__empty() {}

extern "C" __global__ void __anyhit__filter() {
  const unsigned int geom = current_geom();
  const float distance = optixGetRayTmax();
  if (!candidate_allowed(geom) || distance < params.min_distance ||
      distance >= params.max_distance) {
    optixIgnoreIntersection();
    return;
  }
  const float best = __uint_as_float(optixGetPayload_0());
  const int best_geom = static_cast<int>(optixGetPayload_1());
  if (distance > best || (distance == best && best_geom >= 0 &&
                          static_cast<int>(geom) > best_geom)) {
    optixIgnoreIntersection();
    return;
  }
  optixSetPayload_0(__float_as_uint(distance));
  optixSetPayload_1(geom);
}

extern "C" __global__ void __intersection__primitive() {
  const unsigned int geom = current_geom();
  const unsigned int env = optixGetPayload_5();
  const unsigned int flat = env * params.num_geoms + geom;
  const uniray::Vec3 origin = load3(optixGetObjectRayOrigin());
  const uniray::Vec3 direction = load3(optixGetObjectRayDirection());
  const uniray::Vec3 size = load3(params.geom_sizes + flat * 3);
  const float distance = uniray::primitive_distance(
      params.geom_types[geom], origin, direction, uniray::vec3(0.0f), size, identity_matrix());
  if (distance >= params.min_distance && distance < params.max_distance)
    optixReportIntersection(distance, 0);
}

extern "C" __global__ void __closesthit__primitive() {
  const unsigned int geom = current_geom();
  const unsigned int env = optixGetPayload_5();
  const unsigned int flat = env * params.num_geoms + geom;
  const uniray::Vec3 object_origin = load3(
      optixTransformPointFromWorldToObjectSpace(optixGetWorldRayOrigin()));
  const uniray::Vec3 object_direction = load3(
      optixTransformVectorFromWorldToObjectSpace(optixGetWorldRayDirection()));
  const uniray::Vec3 size = load3(params.geom_sizes + flat * 3);
  const float distance = optixGetRayTmax();
  if (distance >= params.max_distance) return;
  uniray::Vec3 normal = uniray::primitive_normal(
      params.geom_types[geom], object_origin, object_direction, uniray::vec3(0.0f), size,
      identity_matrix(), distance);
  const float3 transformed = optixTransformNormalFromObjectToWorldSpace(
      *reinterpret_cast<const float3*>(&normal));
  normal = uniray::normalize(load3(transformed));
  const uniray::Vec3 world_direction = load3(optixGetWorldRayDirection());
  if (uniray::dot(normal, world_direction) > 0.0f) normal = -normal;
  accept_hit(distance, geom, normal);
}

extern "C" __global__ void __closesthit__triangle() {
  const unsigned int geom = current_geom();
  const unsigned int env = optixGetPayload_5();
  const unsigned int flat = env * params.num_geoms + geom;
  const int mesh = params.geom_mesh_ids[flat];
  if (mesh < 0) return;
  const int triangle = (params.mesh_triangle_offsets[mesh] + optixGetPrimitiveIndex()) * 3;
  const uniray::Vec3 a = load3(params.mesh_points + params.mesh_triangles[triangle] * 3);
  const uniray::Vec3 b = load3(params.mesh_points + params.mesh_triangles[triangle + 1] * 3);
  const uniray::Vec3 c = load3(params.mesh_points + params.mesh_triangles[triangle + 2] * 3);
  uniray::Vec3 normal = uniray::normalize(uniray::cross(b - a, c - a));
  const float3 transformed = optixTransformNormalFromObjectToWorldSpace(
      *reinterpret_cast<const float3*>(&normal));
  normal = uniray::normalize(load3(transformed));
  const uniray::Vec3 world_direction = load3(optixGetWorldRayDirection());
  if (uniray::dot(normal, world_direction) > 0.0f) normal = -normal;
  const float distance = optixGetRayTmax();
  if (distance < params.max_distance) accept_hit(distance, geom, normal);
}
