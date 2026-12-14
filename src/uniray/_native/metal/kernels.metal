#include <metal_stdlib>
#include "uniray/geometry.h"

using namespace metal;
using namespace uniray;

struct TensorLayout3 {
  ulong stride0;
  ulong stride1;
  // The innermost stride is validated as one by the public caster.
};

struct TraceParams {
  float min_distance;
  float max_distance;
  uint num_rays;
  uint num_geoms;
  uint num_nodes;
  uint shared_rays;
  uint write_hit_point;
  uint write_normal;
  uint write_body_id;
};

static inline Vec3 load_vec3(device const float* values, ulong offset) {
  return vec3(values[offset], values[offset + 1], values[offset + 2]);
}

static inline Vec3 load_vec4_xyz(device const float* values, ulong offset) {
  return vec3(values[offset], values[offset + 1], values[offset + 2]);
}

kernel void zero_int(device int* values [[buffer(0)]],
                     uint index [[thread_position_in_grid]]) {
  values[index] = 0;
}

kernel void zero_uint(device atomic_uint* values [[buffer(0)]],
                      uint index [[thread_position_in_grid]]) {
  atomic_store_explicit(values + index, 0u, memory_order_relaxed);
}

kernel void validate_environment_ids(device const long* env_ids [[buffer(0)]],
                                     device atomic_int* seen [[buffer(1)]],
                                     device int* env_map [[buffer(2)]],
                                     device atomic_int* error [[buffer(3)]],
                                     constant uint& num_envs [[buffer(4)]],
                                     uint row [[thread_position_in_grid]]) {
  long value = env_ids[row];
  if (value < 0 || value >= long(num_envs)) {
    atomic_store_explicit(error, 1, memory_order_relaxed);
    return;
  }
  int env_id = int(value);
  if (atomic_fetch_add_explicit(seen + env_id, 1, memory_order_relaxed) != 0) {
    atomic_store_explicit(error, 1, memory_order_relaxed);
    return;
  }
  env_map[row] = env_id;
}

kernel void write_body_poses(device Vec3* body_pos [[buffer(0)]],
                             device float* body_quat [[buffer(1)]],
                             device const float* source_pos [[buffer(2)]],
                             device const float* source_quat [[buffer(3)]],
                             constant TensorLayout3& pos_layout [[buffer(4)]],
                             constant TensorLayout3& quat_layout [[buffer(5)]],
                             constant uint& num_bodies [[buffer(6)]],
                             uint index [[thread_position_in_grid]]) {
  uint env_id = index / num_bodies;
  uint body_id = index - env_id * num_bodies;
  ulong pos_offset = ulong(env_id) * pos_layout.stride0 +
                     ulong(body_id) * pos_layout.stride1;
  ulong quat_offset = ulong(env_id) * quat_layout.stride0 +
                      ulong(body_id) * quat_layout.stride1;
  body_pos[index] = load_vec3(source_pos, pos_offset);
  body_quat[index * 4 + 0] = source_quat[quat_offset + 0];
  body_quat[index * 4 + 1] = source_quat[quat_offset + 1];
  body_quat[index * 4 + 2] = source_quat[quat_offset + 2];
  body_quat[index * 4 + 3] = source_quat[quat_offset + 3];
}

kernel void write_geometry(device Vec3* sizes [[buffer(0)]],
                           device Vec3* local_pos [[buffer(1)]],
                           device float* local_quat [[buffer(2)]],
                           device uchar* enabled [[buffer(3)]],
                           device int* mesh_ids [[buffer(4)]],
                           device const float* source_sizes [[buffer(5)]],
                           device const float* source_pos [[buffer(6)]],
                           device const float* source_quat [[buffer(7)]],
                           device const uchar* source_enabled [[buffer(8)]],
                           device const int* source_mesh_ids [[buffer(9)]],
                           constant TensorLayout3& sizes_layout [[buffer(10)]],
                           constant TensorLayout3& pos_layout [[buffer(11)]],
                           constant TensorLayout3& quat_layout [[buffer(12)]],
                           constant uint& num_geoms [[buffer(13)]],
                           uint index [[thread_position_in_grid]]) {
  uint env_id = index / num_geoms;
  uint geom_id = index - env_id * num_geoms;
  ulong sizes_offset = ulong(env_id) * sizes_layout.stride0 +
                       ulong(geom_id) * sizes_layout.stride1;
  ulong pos_offset = ulong(env_id) * pos_layout.stride0 +
                     ulong(geom_id) * pos_layout.stride1;
  ulong quat_offset = ulong(env_id) * quat_layout.stride0 +
                      ulong(geom_id) * quat_layout.stride1;
  sizes[index] = load_vec3(source_sizes, sizes_offset);
  local_pos[index] = load_vec3(source_pos, pos_offset);
  for (uint component = 0; component < 4; ++component)
    local_quat[index * 4 + component] = source_quat[quat_offset + component];
  enabled[index] = source_enabled[index];
  mesh_ids[index] = source_mesh_ids[index];
}

// The body-count aware pose kernel is deliberately explicit so its indexing
// can be shared directly with CUDA/HIP.
kernel void compute_geom_poses_full(device const int* geom_body_ids [[buffer(0)]],
                                    device const Vec3* local_pos [[buffer(1)]],
                                    device const float* local_quat [[buffer(2)]],
                                    device const Vec3* body_pos [[buffer(3)]],
                                    device const float* body_quat [[buffer(4)]],
                                    device Vec3* geom_pos [[buffer(5)]],
                                    device Mat3* geom_mat [[buffer(6)]],
                                    constant uint& num_geoms [[buffer(7)]],
                                    constant uint& num_bodies [[buffer(8)]],
                                    uint index [[thread_position_in_grid]]) {
  uint env_id = index / num_geoms;
  uint geom_id = index - env_id * num_geoms;
  uint body_id = geom_body_ids[geom_id];
  uint body_index = env_id * num_bodies + body_id;
  float w = body_quat[body_index * 4 + 0];
  float x = body_quat[body_index * 4 + 1];
  float y = body_quat[body_index * 4 + 2];
  float z = body_quat[body_index * 4 + 3];
  Mat3 body_rotation = quaternion_matrix(w, x, y, z);
  Mat3 local_rotation = quaternion_matrix(local_quat[index * 4 + 0],
                                          local_quat[index * 4 + 1],
                                          local_quat[index * 4 + 2],
                                          local_quat[index * 4 + 3]);
  geom_pos[index] = body_pos[body_index] + transform(body_rotation, local_pos[index]);
  geom_mat[index] = multiply(body_rotation, local_rotation);
}

template <typename LowerPointer, typename UpperPointer>
static inline void oriented_bounds(Vec3 center, Vec3 half_size, Mat3 rotation,
                                   LowerPointer lower, UpperPointer upper) {
  Vec3 extent = vec3(uniray::abs(rotation.row0.x) * half_size.x +
                         uniray::abs(rotation.row0.y) * half_size.y +
                         uniray::abs(rotation.row0.z) * half_size.z,
                     uniray::abs(rotation.row1.x) * half_size.x +
                         uniray::abs(rotation.row1.y) * half_size.y +
                         uniray::abs(rotation.row1.z) * half_size.z,
                     uniray::abs(rotation.row2.x) * half_size.x +
                         uniray::abs(rotation.row2.y) * half_size.y +
                         uniray::abs(rotation.row2.z) * half_size.z);
  *lower = center - extent;
  *upper = center + extent;
}

static inline Vec3 empty_lower() { return vec3(kInfinity); }
static inline Vec3 empty_upper() { return vec3(-kInfinity); }

template <typename LowerPointer, typename UpperPointer>
static inline void geom_bounds(uint flat_index, uint geom_id,
                               device const int* types,
                               device const Vec3* sizes,
                               device const int* mesh_ids,
                               device const Vec3* mesh_centers,
                               device const Vec3* mesh_sizes,
                               device const uchar* enabled,
                               device const Vec3* geom_pos,
                               device const Mat3* geom_mat,
                               LowerPointer lower, UpperPointer upper) {
  int type = types[geom_id];
  if (type < 0 || !enabled[flat_index]) {
    *lower = empty_lower();
    *upper = empty_upper();
    return;
  }
  Vec3 center = geom_pos[flat_index];
  Mat3 rotation = geom_mat[flat_index];
  Vec3 size = sizes[flat_index];
  if (type == kPlane) {
    oriented_bounds(center, vec3(1000.0f, 1000.0f, 1.0e-3f), rotation, lower, upper);
  } else if (type == kMesh) {
    int mesh_id = mesh_ids[flat_index];
    if (mesh_id < 0) {
      *lower = empty_lower();
      *upper = empty_upper();
      return;
    }
    Vec3 mesh_center = center + transform(rotation, mesh_centers[mesh_id]);
    oriented_bounds(mesh_center, mesh_sizes[mesh_id], rotation, lower, upper);
  } else if (type == kSphere) {
    oriented_bounds(center, vec3(size.x), rotation, lower, upper);
  } else if (type == kBox || type == kEllipsoid) {
    oriented_bounds(center, size, rotation, lower, upper);
  } else if (type == kCylinder) {
    oriented_bounds(center, vec3(size.x, size.x, size.y), rotation, lower, upper);
  } else if (type == kCapsule) {
    oriented_bounds(center, vec3(size.x, size.x, size.y + size.x), rotation, lower, upper);
  } else {
    *lower = empty_lower();
    *upper = empty_upper();
    return;
  }
  *lower = *lower - vec3(1.0e-4f);
  *upper = *upper + vec3(1.0e-4f);
}

static inline void refit_memory_fence() {
#if defined(__HAVE_PARTIAL_ORDER_ATOMIC__)
  atomic_thread_fence(mem_flags::mem_device, memory_order_acq_rel);
#elif defined(__HAVE_ATOMIC_FENCE__)
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
#else
  // Legacy ordered fences are implicitly sequentially consistent.
  atomic_thread_fence(mem_flags::mem_device);
#endif
}

kernel void refit_bvh(device const int* types [[buffer(0)]],
                      device const Vec3* sizes [[buffer(1)]],
                      device const int* mesh_ids [[buffer(2)]],
                      device const Vec3* mesh_centers [[buffer(3)]],
                      device const Vec3* mesh_sizes [[buffer(4)]],
                      device const uchar* enabled [[buffer(5)]],
                      device const Vec3* geom_pos [[buffer(6)]],
                      device const Mat3* geom_mat [[buffer(7)]],
                      device const NodeLinks* links [[buffer(8)]],
                      device const int* leaf_nodes [[buffer(9)]],
                      device Vec3* lowers [[buffer(10)]],
                      device Vec3* uppers [[buffer(11)]],
                      device atomic_uint* arrivals [[buffer(12)]],
                      constant uint& num_geoms [[buffer(13)]],
                      constant uint& num_nodes [[buffer(14)]],
                      uint index [[thread_position_in_grid]]) {
  uint env_id = index / num_geoms;
  uint geom_id = index - env_id * num_geoms;
  uint node = leaf_nodes[geom_id];
  uint bounds_index = env_id * num_nodes + node;
  geom_bounds(index, geom_id, types, sizes, mesh_ids, mesh_centers, mesh_sizes,
              enabled, geom_pos, geom_mat, lowers + bounds_index, uppers + bounds_index);
  int parent = links[node].parent;
  while (parent >= 0) {
    uint arrival_index = env_id * num_nodes + uint(parent);
    refit_memory_fence();
    uint previous = atomic_fetch_add_explicit(arrivals + arrival_index, 1u,
                                               memory_order_relaxed);
    if (previous == 0u) return;
    refit_memory_fence();
    uint parent_index = env_id * num_nodes + uint(parent);
    NodeLinks parent_links = links[parent];
    uint left_index = env_id * num_nodes + uint(parent_links.left);
    uint right_index = env_id * num_nodes + uint(parent_links.right);
    Vec3 left_lower = lowers[left_index];
    Vec3 left_upper = uppers[left_index];
    Vec3 right_lower = lowers[right_index];
    Vec3 right_upper = uppers[right_index];
    lowers[parent_index] = vec3(uniray::min(left_lower.x, right_lower.x),
                                uniray::min(left_lower.y, right_lower.y),
                                uniray::min(left_lower.z, right_lower.z));
    uppers[parent_index] = vec3(uniray::max(left_upper.x, right_upper.x),
                                uniray::max(left_upper.y, right_upper.y),
                                uniray::max(left_upper.z, right_upper.z));
    node = parent;
    parent = links[node].parent;
  }
}

static inline Hit mesh_hit(uint root, Vec3 origin, Vec3 direction,
                           float min_distance, float max_distance,
                           device const Vec3* points,
                           device const int* triangles,
                           device const Vec3* lowers,
                           device const Vec3* uppers,
                           device const NodeLinks* links) {
  int stack[kMaxBvhDepth];
  uint stack_size = 0;
  int node = int(root);
  Hit best = {max_distance, vec3(0.0f)};
  while (node >= 0) {
    float enter = 0.0f;
    if (ray_aabb(origin, direction, lowers[node], uppers[node], best.distance, &enter)) {
      NodeLinks current = links[node];
      if (current.primitive >= 0) {
        int triangle = current.primitive * 3;
        Hit candidate = triangle_hit(origin, direction,
                                     points[triangles[triangle + 0]],
                                     points[triangles[triangle + 1]],
                                     points[triangles[triangle + 2]]);
        if (candidate.distance >= min_distance && candidate.distance < best.distance)
          best = candidate;
      } else {
        if (current.right >= 0 && stack_size < kMaxBvhDepth) stack[stack_size++] = current.right;
        node = current.left;
        continue;
      }
    }
    node = stack_size > 0 ? stack[--stack_size] : -1;
  }
  // A miss must not inherit the caller's closest distance. Otherwise the
  // top-level tie-breaker can replace the real hit geom with this non-hit geom.
  if (best.distance == max_distance) best.distance = kNoHit;
  return best;
}

static inline Vec3 ray_value(device const Vec3* values, uint row, uint ray,
                             uint num_rays, bool shared) {
  return values[shared ? ray : row * num_rays + ray];
}

static inline void write_result(uint output_index, Vec3 origin, Vec3 direction,
                                float distance, bool hit, int geom_id, Vec3 normal,
                                int body_id, constant TraceParams& params,
                                device float* distances, device uchar* hits,
                                device int* hit_geoms, device Vec3* hit_points,
                                device Vec3* normals, device int* body_ids) {
  distances[output_index] = distance;
  hits[output_index] = hit ? uchar(1) : uchar(0);
  hit_geoms[output_index] = geom_id;
  if (params.write_hit_point) hit_points[output_index] = origin + distance * direction;
  if (params.write_normal) normals[output_index] = normal;
  if (params.write_body_id) body_ids[output_index] = body_id;
}

kernel void fill_misses(constant TraceParams& params [[buffer(0)]],
                        device const Vec3* origins [[buffer(1)]],
                        device const Vec3* directions [[buffer(2)]],
                        device float* distances [[buffer(3)]],
                        device uchar* hits [[buffer(4)]],
                        device int* hit_geoms [[buffer(5)]],
                        device Vec3* hit_points [[buffer(6)]],
                        device Vec3* normals [[buffer(7)]],
                        device int* body_ids [[buffer(8)]],
                        uint2 gid [[thread_position_in_grid]]) {
  uint row = gid.x;
  uint ray = gid.y;
  uint output = row * params.num_rays + ray;
  Vec3 origin = ray_value(origins, row, ray, params.num_rays, params.shared_rays != 0);
  Vec3 direction = ray_value(directions, row, ray, params.num_rays, params.shared_rays != 0);
  write_result(output, origin, direction, params.max_distance, false, -1,
               vec3(0.0f), -1, params, distances, hits, hit_geoms, hit_points,
               normals, body_ids);
}

kernel void trace_rays(constant TraceParams& params [[buffer(0)]],
                       device const Vec3* origins [[buffer(1)]],
                       device const Vec3* directions [[buffer(2)]],
                       device const int* env_map [[buffer(3)]],
                       device const int* types [[buffer(4)]],
                       device const Vec3* sizes [[buffer(5)]],
                       device const int* mesh_ids [[buffer(6)]],
                       device const uchar* enabled [[buffer(7)]],
                       device const Vec3* geom_pos [[buffer(8)]],
                       device const Mat3* geom_mat [[buffer(9)]],
                       device const int* geom_allowed [[buffer(10)]],
                       device const int* geom_body_ids [[buffer(11)]],
                       device const NodeLinks* top_links [[buffer(12)]],
                       device const Vec3* top_lowers [[buffer(13)]],
                       device const Vec3* top_uppers [[buffer(14)]],
                       device const int* mesh_roots [[buffer(15)]],
                       device const Vec3* mesh_points [[buffer(16)]],
                       device const int* mesh_triangles [[buffer(17)]],
                       device const Vec3* mesh_lowers [[buffer(18)]],
                       device const Vec3* mesh_uppers [[buffer(19)]],
                       device const NodeLinks* mesh_links [[buffer(20)]],
                       device float* distances [[buffer(21)]],
                       device uchar* hits [[buffer(22)]],
                       device int* hit_geoms [[buffer(23)]],
                       device Vec3* hit_points [[buffer(24)]],
                       device Vec3* normals [[buffer(25)]],
                       device int* body_ids [[buffer(26)]],
                       uint2 gid [[thread_position_in_grid]]) {
  uint row = gid.x;
  uint ray = gid.y;
  uint output = row * params.num_rays + ray;
  int env_id = env_map[row];
  Vec3 origin = ray_value(origins, row, ray, params.num_rays, params.shared_rays != 0);
  Vec3 direction = ray_value(directions, row, ray, params.num_rays, params.shared_rays != 0);
  float best = params.max_distance;
  int best_geom = -1;
  Vec3 best_normal = vec3(0.0f);
  int stack[kMaxBvhDepth];
  uint stack_size = 0;
  int node = 0;
  while (node >= 0) {
    uint bounds_index = uint(env_id) * params.num_nodes + uint(node);
    float enter = 0.0f;
    if (ray_aabb(origin, direction, top_lowers[bounds_index], top_uppers[bounds_index],
                 best, &enter)) {
      NodeLinks current = top_links[node];
      if (current.primitive >= 0) {
        uint geom_id = uint(current.primitive);
        uint flat_index = uint(env_id) * params.num_geoms + geom_id;
        if (geom_allowed[geom_id] && enabled[flat_index]) {
          int type = types[geom_id];
          float candidate = kNoHit;
          Vec3 normal = vec3(0.0f);
          if (type == kMesh) {
            int mesh_id = mesh_ids[flat_index];
            if (mesh_id >= 0) {
              Mat3 rotation = geom_mat[flat_index];
              Vec3 local_origin = transform_transpose(rotation, origin - geom_pos[flat_index]);
              Vec3 local_direction = transform_transpose(rotation, direction);
              Hit hit = mesh_hit(uint(mesh_roots[mesh_id]), local_origin, local_direction,
                                 params.min_distance, best, mesh_points, mesh_triangles,
                                 mesh_lowers, mesh_uppers, mesh_links);
              candidate = hit.distance;
              normal = transform(rotation, hit.normal);
              if (dot(normal, direction) > 0.0f) normal = -normal;
            }
          } else {
            candidate = primitive_distance(type, origin, direction, geom_pos[flat_index],
                                           sizes[flat_index], geom_mat[flat_index]);
            if (params.write_normal && candidate >= params.min_distance && candidate < best)
              normal = primitive_normal(type, origin, direction, geom_pos[flat_index],
                                        sizes[flat_index], geom_mat[flat_index], candidate);
          }
          if ((candidate >= params.min_distance && candidate < best) ||
              (candidate == best && best_geom >= 0 && int(geom_id) < best_geom)) {
            best = candidate;
            best_geom = int(geom_id);
            best_normal = normal;
          }
        }
      } else {
        if (current.right >= 0 && stack_size < kMaxBvhDepth) stack[stack_size++] = current.right;
        node = current.left;
        continue;
      }
    }
    node = stack_size > 0 ? stack[--stack_size] : -1;
  }
  bool hit = best_geom >= 0;
  int body_id = hit ? geom_body_ids[best_geom] : -1;
  write_result(output, origin, direction, hit ? best : params.max_distance, hit,
               best_geom, best_normal, body_id, params, distances, hits, hit_geoms,
               hit_points, normals, body_ids);
}
