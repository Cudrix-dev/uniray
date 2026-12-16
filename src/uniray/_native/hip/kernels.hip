// HIPRTC compiles this translation unit with uniray/geometry.h.
#include "uniray/geometry.h"
using namespace uniray;
using uchar = unsigned char;
using uint = unsigned int;
using Stride = unsigned long long;

static_assert(sizeof(Vec3) == 12 && sizeof(Mat3) == 36 &&
                  sizeof(NodeLinks) == 16,
              "Tensor layout mismatch");

struct TensorLayout3 {
  Stride stride0;
  Stride stride1;
  // The innermost stride is validated as one by the public caster.
};

struct TraceParams {
  float min_distance;
  float max_distance;
  uint num_rays;
  uint num_geoms;
  uint num_nodes;
  uint num_meshes;
  uint shared_rays;
  uint write_hit_point;
  uint write_normal;
  uint write_body_id;
};

static __device__ inline Vec3 load_vec3(const float* values, Stride offset) {
  return vec3(values[offset], values[offset + 1], values[offset + 2]);
}

extern "C" __global__ void validate_ids(const long long* ids, int* seen,
                                        int* env_map, int* error, uint num_envs,
                                        uint count) {
  uint row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= count) return;
  long long id = ids[row];
  if (id < 0 || id >= num_envs || atomicExch(seen + id, 1)) {
    atomicExch(error, 1);
    env_map[row] = 0;
  } else {
    env_map[row] = int(id);
  }
}

extern "C" __global__ void write_body_poses(Vec3* body_pos, float* body_quat,
                                            const float* source_pos,
                                            const float* source_quat,
                                            TensorLayout3 pos_layout,
                                            TensorLayout3 quat_layout,
                                            uint num_bodies, uint count) {
  uint index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  uint env_id = index / num_bodies;
  uint body_id = index - env_id * num_bodies;
  Stride pos_offset = Stride(env_id) * pos_layout.stride0 +
                      Stride(body_id) * pos_layout.stride1;
  Stride quat_offset = Stride(env_id) * quat_layout.stride0 +
                       Stride(body_id) * quat_layout.stride1;
  body_pos[index] = load_vec3(source_pos, pos_offset);
  body_quat[index * 4 + 0] = source_quat[quat_offset + 0];
  body_quat[index * 4 + 1] = source_quat[quat_offset + 1];
  body_quat[index * 4 + 2] = source_quat[quat_offset + 2];
  body_quat[index * 4 + 3] = source_quat[quat_offset + 3];
}

extern "C" __global__ void write_geometry(
    Vec3* sizes, Vec3* local_pos, float* local_quat, uchar* enabled,
    int* mesh_ids, const float* source_sizes, const float* source_pos,
    const float* source_quat, const uchar* source_enabled,
    const int* source_mesh_ids, TensorLayout3 sizes_layout,
    TensorLayout3 pos_layout, TensorLayout3 quat_layout, uint num_geoms,
    uint count) {
  uint index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  uint env_id = index / num_geoms;
  uint geom_id = index - env_id * num_geoms;
  Stride sizes_offset = Stride(env_id) * sizes_layout.stride0 +
                        Stride(geom_id) * sizes_layout.stride1;
  Stride pos_offset = Stride(env_id) * pos_layout.stride0 +
                      Stride(geom_id) * pos_layout.stride1;
  Stride quat_offset = Stride(env_id) * quat_layout.stride0 +
                       Stride(geom_id) * quat_layout.stride1;
  sizes[index] = load_vec3(source_sizes, sizes_offset);
  local_pos[index] = load_vec3(source_pos, pos_offset);
  for (uint component = 0; component < 4; ++component)
    local_quat[index * 4 + component] = source_quat[quat_offset + component];
  enabled[index] = source_enabled[index];
  mesh_ids[index] = source_mesh_ids[index];
}

template <typename LowerPointer, typename UpperPointer>
static __device__ inline void oriented_bounds(Vec3 center, Vec3 half_size,
                                              Mat3 rotation, LowerPointer lower,
                                              UpperPointer upper) {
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

static __device__ inline Vec3 empty_lower() { return vec3(kInfinity); }
static __device__ inline Vec3 empty_upper() { return vec3(-kInfinity); }

template <typename LowerPointer, typename UpperPointer>
static __device__ inline void geom_bounds(
    uint flat_index, uint geom_id, const int* types, const Vec3* sizes,
    const int* mesh_ids, const Vec3* mesh_centers, const Vec3* mesh_sizes,
    const uchar* enabled, const Vec3* geom_pos, const Mat3* geom_mat,
    uint num_meshes, LowerPointer lower, UpperPointer upper) {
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
    *lower = vec3(-kInfinity);
    *upper = vec3(kInfinity);
  } else if (type == kMesh) {
    int mesh_id = mesh_ids[flat_index];
    if (uint(mesh_id) >= num_meshes) {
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
    oriented_bounds(center, vec3(size.x, size.x, size.y), rotation, lower,
                    upper);
  } else if (type == kCapsule) {
    oriented_bounds(center, vec3(size.x, size.x, size.y + size.x), rotation,
                    lower, upper);
  } else {
    *lower = empty_lower();
    *upper = empty_upper();
    return;
  }
  *lower = *lower - vec3(1.0e-4f);
  *upper = *upper + vec3(1.0e-4f);
}

extern "C" __global__ void refit_bvh(
    const int* types, const Vec3* sizes, const int* mesh_ids,
    const Vec3* mesh_centers, const Vec3* mesh_sizes, const uchar* enabled,
    Vec3* geom_pos, Mat3* geom_mat, const NodeLinks* links,
    const int* leaf_nodes, Vec3* lowers, Vec3* uppers, uint* arrivals,
    const int* geom_body_ids, const Vec3* local_pos, const float* local_quat,
    const Vec3* body_pos, const float* body_quat, uint num_bodies,
    uint num_geoms, uint num_nodes, uint num_meshes, uint count) {
  uint index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  uint env_id = index / num_geoms;
  uint geom_id = index - env_id * num_geoms;
  uint body_id = geom_body_ids[geom_id];
  uint body_index = env_id * num_bodies + body_id;
  float w = body_quat[body_index * 4 + 0];
  float x = body_quat[body_index * 4 + 1];
  float y = body_quat[body_index * 4 + 2];
  float z = body_quat[body_index * 4 + 3];
  Mat3 body_rotation = quaternion_matrix(w, x, y, z);
  Mat3 local_rotation =
      quaternion_matrix(local_quat[index * 4 + 0], local_quat[index * 4 + 1],
                        local_quat[index * 4 + 2], local_quat[index * 4 + 3]);
  geom_pos[index] =
      body_pos[body_index] + transform(body_rotation, local_pos[index]);
  geom_mat[index] = multiply(body_rotation, local_rotation);

  uint node = leaf_nodes[geom_id];
  uint bounds_index = env_id * num_nodes + node;
  geom_bounds(index, geom_id, types, sizes, mesh_ids, mesh_centers, mesh_sizes,
              enabled, geom_pos, geom_mat, num_meshes, lowers + bounds_index,
              uppers + bounds_index);
  int parent = links[node].parent;
  while (parent >= 0) {
    uint arrival_index = env_id * num_nodes + uint(parent);
    // Publish the child bounds. Only the second arrival climbs to the parent.
    __threadfence();
    uint previous = atomicAdd(arrivals + arrival_index, 1u);
    if (previous == 0u) return;
    __threadfence();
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

// Mesh bounds are nonempty. Hoist reciprocals out of the traversal loop.
// Keep the shared parallel-slab semantics for axis-aligned sensor rays.
static __device__ inline bool mesh_bounds(Vec3 o, Vec3 d, Vec3 inv, Vec3 lo,
                                          Vec3 hi, float limit, bool parallel) {
  if (parallel) return ray_aabb(o, d, lo, hi, limit);
  Vec3 a = (lo - o) * inv;
  Vec3 b = (hi - o) * inv;
  float enter = fmaxf(fmaxf(fminf(a.x, b.x), fminf(a.y, b.y)),
                      fmaxf(0.f, fminf(a.z, b.z)));
  float leave = fminf(fminf(fmaxf(a.x, b.x), fmaxf(a.y, b.y)),
                      fminf(limit, fmaxf(a.z, b.z)));
  return enter <= leave;
}

struct alignas(16) MeshNode {
  Vec3 lower;
  int primitive;
  Vec3 upper;
  int escape;
};
static_assert(sizeof(MeshNode) == 32, "MeshNode layout mismatch");

static __device__ inline Hit mesh_hit(uint root, Vec3 origin, Vec3 direction,
                                      float min_distance, float max_distance,
                                      const Vec3* triangles,
                                      const MeshNode* nodes) {
  int node = int(root);
  bool parallel = fabsf(direction.x) < 1.e-20f ||
                  fabsf(direction.y) < 1.e-20f || fabsf(direction.z) < 1.e-20f;
  Vec3 inverse =
      parallel ? vec3(0.f)
               : vec3(1.f / direction.x, 1.f / direction.y, 1.f / direction.z);
  Hit best = {max_distance, vec3(0.0f)};
  while (node >= 0) {
    MeshNode current = nodes[node];
    if (mesh_bounds(origin, direction, inverse, current.lower, current.upper,
                    best.distance, parallel)) {
      if (current.primitive >= 0) {
        int triangle = current.primitive * 3;
        Hit candidate = triangle_hit(
            origin, direction, triangles[triangle], triangles[triangle + 1],
            triangles[triangle + 2]);
        if (candidate.distance >= min_distance &&
            candidate.distance < best.distance)
          best = candidate;
      } else {
        ++node;  // Preorder layout places the left child immediately after its parent.
        continue;
      }
    }
    node = current.escape;
  }
  // A miss must not inherit the caller's closest distance. Otherwise the
  // top-level tie-breaker can replace the real hit geom with this non-hit geom.
  if (best.distance == max_distance) best.distance = kNoHit;
  return best;
}

static __device__ inline Vec3 ray_value(const Vec3* values, uint row, uint ray,
                                        uint num_rays, bool shared) {
  return values[shared ? ray : row * num_rays + ray];
}

static __device__ inline void write_result(uint output_index, Vec3 origin,
                                           Vec3 direction, float distance,
                                           bool hit, int geom_id, Vec3 normal,
                                           int body_id, TraceParams params,
                                           float* distances, uchar* hits,
                                           int* hit_geoms, Vec3* hit_points,
                                           Vec3* normals, int* body_ids) {
  distances[output_index] = distance;
  hits[output_index] = hit ? uchar(1) : uchar(0);
  hit_geoms[output_index] = geom_id;
  if (params.write_hit_point)
    hit_points[output_index] = origin + distance * direction;
  if (params.write_normal) normals[output_index] = normal;
  if (params.write_body_id) body_ids[output_index] = body_id;
}

extern "C" __global__ void trace_rays(
    TraceParams params, const Vec3* origins, const Vec3* directions,
    const int* env_map, const int* types, const Vec3* sizes,
    const int* mesh_ids, const uchar* enabled, const Vec3* geom_pos,
    const Mat3* geom_mat, const int* geom_allowed, const int* geom_body_ids,
    const NodeLinks* top_links, const Vec3* top_lowers, const Vec3* top_uppers,
    const int* mesh_roots, const Vec3* mesh_triangles,
    const MeshNode* mesh_nodes, const int* skip,
    float* distances, uchar* hits, int* hit_geoms, Vec3* hit_points,
    Vec3* normals, int* body_ids, uint count) {
  uint output = blockIdx.x * blockDim.x + threadIdx.x;
  if (output >= count) return;
  uint row = output / params.num_rays;
  uint ray = output % params.num_rays;
  // A full wave follows the same shared ray across adjacent environments.
  // Leave partial batches in row-major order.
  if (params.shared_rays && (count / params.num_rays) % 32 == 0 && params.num_meshes) {
    uint group = output / 32;
    row = (group / params.num_rays) * 32 + output % 32;
    ray = group % params.num_rays;
    output = row * params.num_rays + ray;
  }
  int env_id = env_map[row];
  Vec3 origin =
      ray_value(origins, row, ray, params.num_rays, params.shared_rays != 0);
  Vec3 direction =
      ray_value(directions, row, ray, params.num_rays, params.shared_rays != 0);
  float best = params.max_distance;
  int best_geom = -1;
  Vec3 best_normal = vec3(0.0f);
  int node = params.num_nodes ? 0 : -1;
  while (node >= 0) {
    uint bounds_index = uint(env_id) * params.num_nodes + uint(node);
    float enter = 0.0f;
    if (ray_aabb(origin, direction, top_lowers[bounds_index],
                 top_uppers[bounds_index], best, &enter)) {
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
            if (uint(mesh_id) < params.num_meshes) {
              Mat3 rotation = geom_mat[flat_index];
              Vec3 local_origin =
                  transform_transpose(rotation, origin - geom_pos[flat_index]);
              Vec3 local_direction = transform_transpose(rotation, direction);
              Hit hit =
                  mesh_hit(uint(mesh_roots[mesh_id]), local_origin,
                           local_direction, params.min_distance,
                           params.max_distance, mesh_triangles,
                           mesh_nodes);
              candidate = hit.distance;
              normal = transform(rotation, hit.normal);
              if (dot(normal, direction) > 0.0f) normal = -normal;
            }
          } else {
            candidate = primitive_distance(
                type, origin, direction, geom_pos[flat_index],
                sizes[flat_index], geom_mat[flat_index]);
            if (params.write_normal && candidate >= params.min_distance &&
                candidate <= best)
              normal = primitive_normal(type, origin, direction,
                                        geom_pos[flat_index], sizes[flat_index],
                                        geom_mat[flat_index], candidate);
          }
          if ((candidate >= params.min_distance && candidate < best) ||
              (candidate == best && best_geom >= 0 &&
               int(geom_id) < best_geom)) {
            best = candidate;
            best_geom = int(geom_id);
            best_normal = normal;
          }
        }
      } else {
        node = current.left;
        continue;
      }
    }
    node = skip[node];
  }
  bool hit = best_geom >= 0;
  int body_id = hit ? geom_body_ids[best_geom] : -1;
  write_result(output, origin, direction, hit ? best : params.max_distance, hit,
               best_geom, best_normal, body_id, params, distances, hits,
               hit_geoms, hit_points, normals, body_ids);
}

// Same launch ABI as trace_rays. Scan in ID order to preserve ties.
extern "C" __global__ void trace_linear(
    TraceParams params, const Vec3* origins, const Vec3* directions,
    const int* env_map, const int* types, const Vec3* sizes,
    const int* mesh_ids, const uchar* enabled, const Vec3* geom_pos,
    const Mat3* geom_mat, const int* geom_allowed, const int* geom_body_ids,
    const NodeLinks* top_links, const Vec3* top_lowers, const Vec3* top_uppers,
    const int* mesh_roots, const Vec3* mesh_triangles,
    const MeshNode* mesh_nodes, const int* skip,
    float* distances, uchar* hits, int* hit_geoms, Vec3* hit_points,
    Vec3* normals, int* body_ids, uint count) {
  uint output = blockIdx.x * blockDim.x + threadIdx.x;
  if (output >= count) return;
  uint row = output / params.num_rays;
  uint ray = output % params.num_rays;
  int env_id = env_map[row];
  Vec3 origin =
      ray_value(origins, row, ray, params.num_rays, params.shared_rays != 0);
  Vec3 direction =
      ray_value(directions, row, ray, params.num_rays, params.shared_rays != 0);
  float best = params.max_distance;
  int best_geom = -1;
  Vec3 best_normal = vec3(0.0f);
  for (uint geom = 0; geom < params.num_geoms; ++geom) {
    uint index = uint(env_id) * params.num_geoms + geom;
    if (!geom_allowed[geom] || !enabled[index]) continue;
    float t = primitive_distance(types[geom], origin, direction, geom_pos[index],
                                 sizes[index], geom_mat[index]);
    if (t >= params.min_distance && t < best) {
      best = t;
      best_geom = int(geom);
    }
  }
  if (params.write_normal && best_geom >= 0) {
    uint index = uint(env_id) * params.num_geoms + uint(best_geom);
    best_normal = primitive_normal(types[best_geom], origin, direction,
                                   geom_pos[index], sizes[index], geom_mat[index], best);
  }
  bool hit = best_geom >= 0;
  int body_id = hit ? geom_body_ids[best_geom] : -1;
  write_result(output, origin, direction, hit ? best : params.max_distance, hit,
               best_geom, best_normal, body_id, params, distances, hits,
               hit_geoms, hit_points, normals, body_ids);
}
