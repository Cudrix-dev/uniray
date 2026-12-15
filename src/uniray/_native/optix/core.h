#pragma once

#include <stddef.h>
#include <stdint.h>

#define UNIRAY_OPTIX_API __attribute__((visibility("default")))

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UnirayOptixContext UnirayOptixContext;

typedef struct UnirayOptixBytes {
  const void* data;
  size_t size;
} UnirayOptixBytes;

typedef struct UnirayOptixScene {
  UnirayOptixBytes geom_types;
  UnirayOptixBytes geom_sizes;
  UnirayOptixBytes geom_mesh_ids;
  UnirayOptixBytes geom_body_ids;
  UnirayOptixBytes geom_local_pos;
  UnirayOptixBytes geom_local_quat;
  UnirayOptixBytes mesh_points;
  UnirayOptixBytes mesh_triangles;
  UnirayOptixBytes mesh_triangle_offsets;
  UnirayOptixBytes mesh_triangle_counts;
  uint32_t num_bodies;
  uint32_t num_geoms;
  uint32_t num_meshes;
} UnirayOptixScene;

typedef struct UnirayOptixPoseUpdate {
  const void* pos;
  const void* quat;
  uint64_t pos_stride0;
  uint64_t pos_stride1;
  uint64_t quat_stride0;
  uint64_t quat_stride1;
} UnirayOptixPoseUpdate;

typedef struct UnirayOptixGeometryUpdate {
  const void* sizes;
  const void* local_pos;
  const void* local_quat;
  const void* enabled;
  const void* mesh_ids;
  uint64_t sizes_stride0;
  uint64_t sizes_stride1;
  uint64_t pos_stride0;
  uint64_t pos_stride1;
  uint64_t quat_stride0;
  uint64_t quat_stride1;
} UnirayOptixGeometryUpdate;

typedef struct UnirayOptixTraceRequest {
  const void* origins;
  const void* directions;
  const void* env_ids;
  void* distances;
  void* hits;
  void* hit_geoms;
  void* hit_points;
  void* normals;
  void* body_ids;
  uint64_t filter_index;
  uint32_t rows;
  float min_distance;
  float max_distance;
  uint32_t shared_rays;
  uint32_t write_hit_point;
  uint32_t write_normal;
  uint32_t write_body_id;
  uint32_t all_envs;
} UnirayOptixTraceRequest;

UNIRAY_OPTIX_API uint32_t uniray_optix_abi_version(void);
UNIRAY_OPTIX_API UnirayOptixContext* uniray_optix_create(uint32_t num_envs, uint32_t num_rays,
                                                          int device, const char* ptx);
UNIRAY_OPTIX_API void uniray_optix_destroy(UnirayOptixContext* context);
UNIRAY_OPTIX_API const char* uniray_optix_last_error(UnirayOptixContext* context);
UNIRAY_OPTIX_API int uniray_optix_materialize(UnirayOptixContext* context,
                                               const UnirayOptixScene* scene, void* stream);
UNIRAY_OPTIX_API int64_t uniray_optix_upload_filter(UnirayOptixContext* context, const void* data,
                                                     size_t size, void* stream);
UNIRAY_OPTIX_API int uniray_optix_update_pose(UnirayOptixContext* context,
                                               const UnirayOptixPoseUpdate* update, void* stream);
UNIRAY_OPTIX_API int uniray_optix_update_geometry(UnirayOptixContext* context,
                                                   const UnirayOptixGeometryUpdate* update,
                                                   void* stream);
UNIRAY_OPTIX_API int uniray_optix_trace(UnirayOptixContext* context,
                                        const UnirayOptixTraceRequest* request, void* stream);
UNIRAY_OPTIX_API int uniray_optix_synchronize(UnirayOptixContext* context, void* stream);
UNIRAY_OPTIX_API int uniray_optix_take_validation_error(UnirayOptixContext* context, void* stream,
                                                         uint32_t* present);

#ifdef __cplusplus
}
#endif
