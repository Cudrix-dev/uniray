// Stable C ABI between framework adapters and the native Metal ray caster.
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(__APPLE__)
#define UNIRAY_METAL_API __attribute__((visibility("default")))
#else
#define UNIRAY_METAL_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UnirayMetalContext UnirayMetalContext;

typedef struct UnirayMetalBytes {
  const void* data;
  size_t size;
} UnirayMetalBytes;

typedef struct UnirayMetalBuffer {
  void* buffer;  // id<MTLBuffer>, retained by the caller-owned Torch tensor.
  uint64_t offset;
} UnirayMetalBuffer;

typedef struct UnirayMetalStrides2 {
  uint64_t stride0;
  uint64_t stride1;
} UnirayMetalStrides2;

typedef struct UnirayMetalScene {
  UnirayMetalBytes geom_types;
  UnirayMetalBytes geom_sizes;
  UnirayMetalBytes geom_mesh_ids;
  UnirayMetalBytes mesh_centers;
  UnirayMetalBytes mesh_sizes;
  UnirayMetalBytes geom_body_ids;
  UnirayMetalBytes geom_local_pos;
  UnirayMetalBytes geom_local_quat;
  UnirayMetalBytes mesh_roots;
  UnirayMetalBytes mesh_points;
  UnirayMetalBytes mesh_triangles;
  UnirayMetalBytes mesh_lowers;
  UnirayMetalBytes mesh_uppers;
  UnirayMetalBytes mesh_links;
  UnirayMetalBytes top_links;
  UnirayMetalBytes leaf_nodes;
  uint32_t num_bodies;
  uint32_t num_geoms;
  uint32_t num_nodes;
} UnirayMetalScene;

typedef struct UnirayMetalPoseUpdate {
  UnirayMetalBuffer pos;
  UnirayMetalBuffer quat;
  UnirayMetalStrides2 pos_strides;
  UnirayMetalStrides2 quat_strides;
} UnirayMetalPoseUpdate;

typedef struct UnirayMetalGeometryUpdate {
  UnirayMetalBuffer sizes;
  UnirayMetalBuffer local_pos;
  UnirayMetalBuffer local_quat;
  UnirayMetalBuffer enabled;
  UnirayMetalBuffer mesh_ids;
  UnirayMetalStrides2 sizes_strides;
  UnirayMetalStrides2 pos_strides;
  UnirayMetalStrides2 quat_strides;
} UnirayMetalGeometryUpdate;

typedef struct UnirayMetalTraceRequest {
  UnirayMetalBuffer origins;
  UnirayMetalBuffer directions;
  UnirayMetalBuffer env_ids;
  UnirayMetalBuffer distances;
  UnirayMetalBuffer hits;
  UnirayMetalBuffer hit_geoms;
  UnirayMetalBuffer hit_points;
  UnirayMetalBuffer normals;
  UnirayMetalBuffer body_ids;
  uint64_t filter_index;
  uint32_t rows;
  float min_distance;
  float max_distance;
  uint32_t shared_rays;
  uint32_t write_hit_point;
  uint32_t write_normal;
  uint32_t write_body_id;
} UnirayMetalTraceRequest;

UNIRAY_METAL_API uint32_t uniray_metal_abi_version(void);
UNIRAY_METAL_API UnirayMetalContext* uniray_metal_create(
    uint32_t num_envs, uint32_t num_rays, const char* shader_source);
UNIRAY_METAL_API void uniray_metal_destroy(UnirayMetalContext* context);
UNIRAY_METAL_API const char* uniray_metal_last_error(UnirayMetalContext* context);
UNIRAY_METAL_API int uniray_metal_materialize(
    UnirayMetalContext* context, const UnirayMetalScene* scene);
UNIRAY_METAL_API int64_t uniray_metal_upload_filter(
    UnirayMetalContext* context, const void* data, size_t size);
// All encoder arguments are id<MTLComputeCommandEncoder> borrowed from the caller.
UNIRAY_METAL_API int uniray_metal_refresh(UnirayMetalContext* context, void* encoder);
UNIRAY_METAL_API int uniray_metal_update_pose(
    UnirayMetalContext* context, void* encoder, const UnirayMetalPoseUpdate* update);
UNIRAY_METAL_API int uniray_metal_update_geometry(
    UnirayMetalContext* context, void* encoder, const UnirayMetalGeometryUpdate* update);
UNIRAY_METAL_API int uniray_metal_trace(
    UnirayMetalContext* context, void* encoder, const UnirayMetalTraceRequest* request);
// The adapter must synchronize the MPS stream before reading and clearing the marker.
UNIRAY_METAL_API int uniray_metal_take_validation_error(
    UnirayMetalContext* context, uint32_t* present);

#ifdef __cplusplus
}  // extern "C"
#endif
