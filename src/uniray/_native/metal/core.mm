#include "core.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct TraceParams {
  float min_distance;
  float max_distance;
  uint32_t num_rays;
  uint32_t num_geoms;
  uint32_t num_nodes;
  uint32_t shared_rays;
  uint32_t write_hit_point;
  uint32_t write_normal;
  uint32_t write_body_id;
};

thread_local std::string create_error;

id<MTLComputeCommandEncoder> metal_encoder(void* encoder) {
  return (__bridge id<MTLComputeCommandEncoder>)encoder;
}

id<MTLBuffer> metal_buffer(const UnirayMetalBuffer& buffer) {
  return (__bridge id<MTLBuffer>)buffer.buffer;
}

}  // namespace

struct UnirayMetalContext {
  UnirayMetalContext(uint32_t num_envs, uint32_t num_rays, const std::string& shader_source)
      : num_envs_(num_envs), num_rays_(num_rays) {
    device_ = MTLCreateSystemDefaultDevice();
    if (device_ == nil) throw std::runtime_error("uniray Metal requires an Apple GPU device");
    NSError* error = nil;
    MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
    options.fastMathEnabled = YES;
    // MSL 4.0 provides the ordered device-scope atomics used by BVH refit.
    options.languageVersion = MTLLanguageVersion4_0;
    NSString* source = [NSString stringWithUTF8String:shader_source.c_str()];
    library_ = [device_ newLibraryWithSource:source options:options error:&error];
    if (library_ == nil) {
      std::string message = error == nil ? "unknown Metal compiler error"
                                         : std::string([[error localizedDescription] UTF8String]);
      throw std::runtime_error("uniray Metal shader compilation failed: " + message);
    }
    pose_pipeline_ = pipeline("write_body_poses");
    geometry_pipeline_ = pipeline("write_geometry");
    geom_pose_pipeline_ = pipeline("compute_geom_poses_full");
    refit_pipeline_ = pipeline("refit_bvh");
    zero_int_pipeline_ = pipeline("zero_int");
    zero_uint_pipeline_ = pipeline("zero_uint");
    validate_env_pipeline_ = pipeline("validate_environment_ids");
    trace_pipeline_ = pipeline("trace_rays");
    fill_pipeline_ = pipeline("fill_misses");
  }

  void materialize(const UnirayMetalScene& scene) {
    num_bodies_ = scene.num_bodies;
    num_geoms_ = scene.num_geoms;
    num_nodes_ = scene.num_nodes;
    geom_types_ = upload(scene.geom_types);
    geom_sizes_ = upload(scene.geom_sizes);
    geom_mesh_ids_ = upload(scene.geom_mesh_ids);
    mesh_centers_ = upload(scene.mesh_centers);
    mesh_sizes_ = upload(scene.mesh_sizes);
    geom_body_ids_ = upload(scene.geom_body_ids);
    geom_local_pos_ = upload(scene.geom_local_pos);
    geom_local_quat_ = upload(scene.geom_local_quat);
    mesh_roots_ = upload(scene.mesh_roots);
    mesh_points_ = upload(scene.mesh_points);
    mesh_triangles_ = upload(scene.mesh_triangles);
    mesh_lowers_ = upload(scene.mesh_lowers);
    mesh_uppers_ = upload(scene.mesh_uppers);
    mesh_links_ = upload(scene.mesh_links);
    top_links_ = upload(scene.top_links);
    leaf_nodes_ = upload(scene.leaf_nodes);

    size_t geom_count = static_cast<size_t>(num_envs_) * num_geoms_;
    geom_enabled_ = owned_buffer(std::max<size_t>(geom_count, 1));
    std::memset([geom_enabled_ contents], 1, geom_count);
    body_pos_ = owned_buffer(std::max<size_t>(static_cast<size_t>(num_envs_) * num_bodies_, 1) *
                             sizeof(float) * 3);
    body_quat_ = owned_buffer(std::max<size_t>(static_cast<size_t>(num_envs_) * num_bodies_, 1) *
                              sizeof(float) * 4);
    auto* quaternions = static_cast<float*>([body_quat_ contents]);
    for (size_t index = 0; index < static_cast<size_t>(num_envs_) * num_bodies_; ++index) {
      quaternions[index * 4 + 0] = 1.0f;
      quaternions[index * 4 + 1] = 0.0f;
      quaternions[index * 4 + 2] = 0.0f;
      quaternions[index * 4 + 3] = 0.0f;
    }
    geom_pos_ = owned_buffer(std::max<size_t>(geom_count, 1) * sizeof(float) * 3);
    geom_mat_ = owned_buffer(std::max<size_t>(geom_count, 1) * sizeof(float) * 9);
    top_lowers_ = owned_buffer(std::max<size_t>(static_cast<size_t>(num_envs_) * num_nodes_, 1) *
                               sizeof(float) * 3);
    top_uppers_ = owned_buffer(std::max<size_t>(static_cast<size_t>(num_envs_) * num_nodes_, 1) *
                               sizeof(float) * 3);
    arrivals_ = owned_buffer(std::max<size_t>(static_cast<size_t>(num_envs_) * num_nodes_, 1) *
                             sizeof(uint32_t));
    seen_ = owned_buffer(std::max<size_t>(num_envs_, 1) * sizeof(int32_t));
    env_map_ = owned_buffer(std::max<size_t>(num_envs_, 1) * sizeof(int32_t));
    validation_error_ = owned_buffer(sizeof(int32_t));
    std::memset([seen_ contents], 0, static_cast<size_t>(num_envs_) * sizeof(int32_t));
    std::memset([env_map_ contents], 0, static_cast<size_t>(num_envs_) * sizeof(int32_t));
    std::memset([validation_error_ contents], 0, sizeof(int32_t));

    filters_.clear();
    std::vector<int32_t> all_allowed(std::max<uint32_t>(num_geoms_, 1), 1);
    filters_.push_back(upload({all_allowed.data(), all_allowed.size() * sizeof(int32_t)}));
  }

  size_t upload_filter(const void* data, size_t size) {
    filters_.push_back(upload({data, size}));
    return filters_.size() - 1;
  }

  void refresh(void* encoder) { encode_refresh(metal_encoder(encoder)); }

  void update_pose(void* raw_encoder, const UnirayMetalPoseUpdate& update) {
    id<MTLComputeCommandEncoder> encoder = metal_encoder(raw_encoder);
    [encoder setComputePipelineState:pose_pipeline_];
    [encoder setBuffer:body_pos_ offset:0 atIndex:0];
    [encoder setBuffer:body_quat_ offset:0 atIndex:1];
    set_tensor(encoder, 2, update.pos);
    set_tensor(encoder, 3, update.quat);
    [encoder setBytes:&update.pos_strides length:sizeof(update.pos_strides) atIndex:4];
    [encoder setBytes:&update.quat_strides length:sizeof(update.quat_strides) atIndex:5];
    [encoder setBytes:&num_bodies_ length:sizeof(num_bodies_) atIndex:6];
    dispatch_1d(encoder, pose_pipeline_, num_envs_ * num_bodies_);
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_refresh(encoder);
  }

  void update_geometry(void* raw_encoder, const UnirayMetalGeometryUpdate& update) {
    id<MTLComputeCommandEncoder> encoder = metal_encoder(raw_encoder);
    [encoder setComputePipelineState:geometry_pipeline_];
    [encoder setBuffer:geom_sizes_ offset:0 atIndex:0];
    [encoder setBuffer:geom_local_pos_ offset:0 atIndex:1];
    [encoder setBuffer:geom_local_quat_ offset:0 atIndex:2];
    [encoder setBuffer:geom_enabled_ offset:0 atIndex:3];
    [encoder setBuffer:geom_mesh_ids_ offset:0 atIndex:4];
    set_tensor(encoder, 5, update.sizes);
    set_tensor(encoder, 6, update.local_pos);
    set_tensor(encoder, 7, update.local_quat);
    set_tensor(encoder, 8, update.enabled);
    set_tensor(encoder, 9, update.mesh_ids);
    [encoder setBytes:&update.sizes_strides length:sizeof(update.sizes_strides) atIndex:10];
    [encoder setBytes:&update.pos_strides length:sizeof(update.pos_strides) atIndex:11];
    [encoder setBytes:&update.quat_strides length:sizeof(update.quat_strides) atIndex:12];
    [encoder setBytes:&num_geoms_ length:sizeof(num_geoms_) atIndex:13];
    dispatch_1d(encoder, geometry_pipeline_, num_envs_ * num_geoms_);
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_refresh(encoder);
  }

  void trace(void* raw_encoder, const UnirayMetalTraceRequest& request) {
    if (request.filter_index >= filters_.size())
      throw std::runtime_error("uniray Metal filter buffer is invalid");
    TraceParams params{request.min_distance,
                       request.max_distance,
                       num_rays_,
                       num_geoms_,
                       num_nodes_,
                       request.shared_rays,
                       request.write_hit_point,
                       request.write_normal,
                       request.write_body_id};
    id<MTLComputeCommandEncoder> encoder = metal_encoder(raw_encoder);
    [encoder setComputePipelineState:zero_int_pipeline_];
    [encoder setBuffer:seen_ offset:0 atIndex:0];
    dispatch_1d(encoder, zero_int_pipeline_, num_envs_);
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [encoder setComputePipelineState:validate_env_pipeline_];
    set_tensor(encoder, 0, request.env_ids);
    [encoder setBuffer:seen_ offset:0 atIndex:1];
    [encoder setBuffer:env_map_ offset:0 atIndex:2];
    [encoder setBuffer:validation_error_ offset:0 atIndex:3];
    [encoder setBytes:&num_envs_ length:sizeof(num_envs_) atIndex:4];
    dispatch_1d(encoder, validate_env_pipeline_, request.rows);
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    id<MTLComputePipelineState> pipeline = num_geoms_ == 0 ? fill_pipeline_ : trace_pipeline_;
    [encoder setComputePipelineState:pipeline];
    [encoder setBytes:&params length:sizeof(params) atIndex:0];
    set_tensor(encoder, 1, request.origins);
    set_tensor(encoder, 2, request.directions);
    NSUInteger output_base = 3;
    if (num_geoms_ != 0) {
      [encoder setBuffer:env_map_ offset:0 atIndex:3];
      [encoder setBuffer:geom_types_ offset:0 atIndex:4];
      [encoder setBuffer:geom_sizes_ offset:0 atIndex:5];
      [encoder setBuffer:geom_mesh_ids_ offset:0 atIndex:6];
      [encoder setBuffer:geom_enabled_ offset:0 atIndex:7];
      [encoder setBuffer:geom_pos_ offset:0 atIndex:8];
      [encoder setBuffer:geom_mat_ offset:0 atIndex:9];
      [encoder setBuffer:filters_[request.filter_index] offset:0 atIndex:10];
      [encoder setBuffer:geom_body_ids_ offset:0 atIndex:11];
      [encoder setBuffer:top_links_ offset:0 atIndex:12];
      [encoder setBuffer:top_lowers_ offset:0 atIndex:13];
      [encoder setBuffer:top_uppers_ offset:0 atIndex:14];
      [encoder setBuffer:mesh_roots_ offset:0 atIndex:15];
      [encoder setBuffer:mesh_points_ offset:0 atIndex:16];
      [encoder setBuffer:mesh_triangles_ offset:0 atIndex:17];
      [encoder setBuffer:mesh_lowers_ offset:0 atIndex:18];
      [encoder setBuffer:mesh_uppers_ offset:0 atIndex:19];
      [encoder setBuffer:mesh_links_ offset:0 atIndex:20];
      output_base = 21;
    }
    set_tensor(encoder, output_base + 0, request.distances);
    set_tensor(encoder, output_base + 1, request.hits);
    set_tensor(encoder, output_base + 2, request.hit_geoms);
    set_tensor(encoder, output_base + 3, request.hit_points);
    set_tensor(encoder, output_base + 4, request.normals);
    set_tensor(encoder, output_base + 5, request.body_ids);
    dispatch_2d(encoder, pipeline, request.rows, num_rays_);
  }

  bool take_validation_error() {
    auto* marker = static_cast<int32_t*>([validation_error_ contents]);
    bool result = *marker != 0;
    *marker = 0;
    return result;
  }

  id<MTLComputePipelineState> pipeline(const char* name) {
    NSString* function_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> function = [library_ newFunctionWithName:function_name];
    if (function == nil)
      throw std::runtime_error(std::string("uniray Metal kernel is missing: ") + name);
    NSError* error = nil;
    id<MTLComputePipelineState> result = [device_ newComputePipelineStateWithFunction:function
                                                                                error:&error];
    if (result == nil) {
      std::string message = error == nil ? "unknown pipeline error"
                                         : std::string([[error localizedDescription] UTF8String]);
      throw std::runtime_error("uniray Metal pipeline creation failed: " + message);
    }
    return result;
  }

  id<MTLBuffer> upload(const UnirayMetalBytes& values) {
    if (values.size == 0) return owned_buffer(4);
    return [device_ newBufferWithBytes:values.data
                                length:std::max<size_t>(values.size, 4)
                               options:MTLResourceStorageModeShared];
  }

  id<MTLBuffer> owned_buffer(size_t length) {
    id<MTLBuffer> result = [device_ newBufferWithLength:std::max<size_t>(length, 4)
                                                options:MTLResourceStorageModeShared];
    if (result == nil) throw std::runtime_error("uniray Metal buffer allocation failed");
    return result;
  }

  static void set_tensor(id<MTLComputeCommandEncoder> encoder, NSUInteger index,
                         const UnirayMetalBuffer& tensor) {
    [encoder setBuffer:metal_buffer(tensor) offset:tensor.offset atIndex:index];
  }

  static void dispatch_1d(id<MTLComputeCommandEncoder> encoder,
                          id<MTLComputePipelineState> pipeline, uint32_t count) {
    if (count == 0) return;
    NSUInteger width = std::min<NSUInteger>(pipeline.threadExecutionWidth, 64);
    [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
  }

  static void dispatch_2d(id<MTLComputeCommandEncoder> encoder,
                          id<MTLComputePipelineState> pipeline, uint32_t rows,
                          uint32_t rays) {
    if (rows == 0 || rays == 0) return;
    [encoder dispatchThreads:MTLSizeMake(rows, rays, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];
  }

  void encode_refresh(id<MTLComputeCommandEncoder> encoder) {
    [encoder setComputePipelineState:geom_pose_pipeline_];
    [encoder setBuffer:geom_body_ids_ offset:0 atIndex:0];
    [encoder setBuffer:geom_local_pos_ offset:0 atIndex:1];
    [encoder setBuffer:geom_local_quat_ offset:0 atIndex:2];
    [encoder setBuffer:body_pos_ offset:0 atIndex:3];
    [encoder setBuffer:body_quat_ offset:0 atIndex:4];
    [encoder setBuffer:geom_pos_ offset:0 atIndex:5];
    [encoder setBuffer:geom_mat_ offset:0 atIndex:6];
    [encoder setBytes:&num_geoms_ length:sizeof(num_geoms_) atIndex:7];
    [encoder setBytes:&num_bodies_ length:sizeof(num_bodies_) atIndex:8];
    dispatch_1d(encoder, geom_pose_pipeline_, num_envs_ * num_geoms_);
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [encoder setComputePipelineState:zero_uint_pipeline_];
    [encoder setBuffer:arrivals_ offset:0 atIndex:0];
    dispatch_1d(encoder, zero_uint_pipeline_, num_envs_ * num_nodes_);
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [encoder setComputePipelineState:refit_pipeline_];
    [encoder setBuffer:geom_types_ offset:0 atIndex:0];
    [encoder setBuffer:geom_sizes_ offset:0 atIndex:1];
    [encoder setBuffer:geom_mesh_ids_ offset:0 atIndex:2];
    [encoder setBuffer:mesh_centers_ offset:0 atIndex:3];
    [encoder setBuffer:mesh_sizes_ offset:0 atIndex:4];
    [encoder setBuffer:geom_enabled_ offset:0 atIndex:5];
    [encoder setBuffer:geom_pos_ offset:0 atIndex:6];
    [encoder setBuffer:geom_mat_ offset:0 atIndex:7];
    [encoder setBuffer:top_links_ offset:0 atIndex:8];
    [encoder setBuffer:leaf_nodes_ offset:0 atIndex:9];
    [encoder setBuffer:top_lowers_ offset:0 atIndex:10];
    [encoder setBuffer:top_uppers_ offset:0 atIndex:11];
    [encoder setBuffer:arrivals_ offset:0 atIndex:12];
    [encoder setBytes:&num_geoms_ length:sizeof(num_geoms_) atIndex:13];
    [encoder setBytes:&num_nodes_ length:sizeof(num_nodes_) atIndex:14];
    dispatch_1d(encoder, refit_pipeline_, num_envs_ * num_geoms_);
  }

  std::string last_error;
  uint32_t num_envs_;
  uint32_t num_rays_;
  uint32_t num_bodies_ = 0;
  uint32_t num_geoms_ = 0;
  uint32_t num_nodes_ = 0;
  id<MTLDevice> device_;
  id<MTLLibrary> library_;
  id<MTLComputePipelineState> pose_pipeline_;
  id<MTLComputePipelineState> geometry_pipeline_;
  id<MTLComputePipelineState> geom_pose_pipeline_;
  id<MTLComputePipelineState> refit_pipeline_;
  id<MTLComputePipelineState> zero_int_pipeline_;
  id<MTLComputePipelineState> zero_uint_pipeline_;
  id<MTLComputePipelineState> validate_env_pipeline_;
  id<MTLComputePipelineState> trace_pipeline_;
  id<MTLComputePipelineState> fill_pipeline_;
  id<MTLBuffer> geom_types_;
  id<MTLBuffer> geom_sizes_;
  id<MTLBuffer> geom_mesh_ids_;
  id<MTLBuffer> mesh_centers_;
  id<MTLBuffer> mesh_sizes_;
  id<MTLBuffer> geom_body_ids_;
  id<MTLBuffer> geom_local_pos_;
  id<MTLBuffer> geom_local_quat_;
  id<MTLBuffer> body_pos_;
  id<MTLBuffer> body_quat_;
  id<MTLBuffer> geom_pos_;
  id<MTLBuffer> geom_mat_;
  id<MTLBuffer> geom_enabled_;
  id<MTLBuffer> mesh_roots_;
  id<MTLBuffer> mesh_points_;
  id<MTLBuffer> mesh_triangles_;
  id<MTLBuffer> mesh_lowers_;
  id<MTLBuffer> mesh_uppers_;
  id<MTLBuffer> mesh_links_;
  id<MTLBuffer> top_links_;
  id<MTLBuffer> leaf_nodes_;
  id<MTLBuffer> top_lowers_;
  id<MTLBuffer> top_uppers_;
  id<MTLBuffer> arrivals_;
  id<MTLBuffer> seen_;
  id<MTLBuffer> env_map_;
  id<MTLBuffer> validation_error_;
  std::vector<id<MTLBuffer>> filters_;
};

namespace {

int set_error(UnirayMetalContext* context, const std::string& message) {
  if (context)
    context->last_error = message;
  else
    create_error = message;
  return -1;
}

template <typename Work>
int guard(UnirayMetalContext* context, Work&& work) noexcept {
  if (!context) return set_error(context, "uniray Metal context is null");
  try {
    work();
    context->last_error.clear();
    return 0;
  } catch (const std::exception& error) {
    return set_error(context, error.what());
  } catch (...) {
    return set_error(context, "unknown native Metal error");
  }
}

}  // namespace

uint32_t uniray_metal_abi_version(void) { return 0x000100; }

UnirayMetalContext* uniray_metal_create(uint32_t num_envs, uint32_t num_rays,
                                        const char* shader_source) {
  try {
    if (!shader_source) throw std::runtime_error("uniray Metal shader source is null");
    return new UnirayMetalContext(num_envs, num_rays, shader_source);
  } catch (const std::exception& error) {
    create_error = error.what();
    return nullptr;
  } catch (...) {
    create_error = "unknown native Metal initialization error";
    return nullptr;
  }
}

void uniray_metal_destroy(UnirayMetalContext* context) { delete context; }

const char* uniray_metal_last_error(UnirayMetalContext* context) {
  if (context) return context->last_error.c_str();
  return create_error.c_str();
}

int uniray_metal_materialize(UnirayMetalContext* context, const UnirayMetalScene* scene) {
  if (!scene) return set_error(context, "uniray Metal scene is null");
  return guard(context, [&] { context->materialize(*scene); });
}

int64_t uniray_metal_upload_filter(UnirayMetalContext* context, const void* data, size_t size) {
  if (!context) {
    set_error(context, "uniray Metal context is null");
    return -1;
  }
  try {
    return static_cast<int64_t>(context->upload_filter(data, size));
  } catch (const std::exception& error) {
    set_error(context, error.what());
    return -1;
  } catch (...) {
    set_error(context, "unknown native Metal filter upload error");
    return -1;
  }
}

int uniray_metal_refresh(UnirayMetalContext* context, void* encoder) {
  return guard(context, [&] { context->refresh(encoder); });
}

int uniray_metal_update_pose(UnirayMetalContext* context, void* encoder,
                             const UnirayMetalPoseUpdate* update) {
  if (!update) return set_error(context, "uniray Metal pose update is null");
  return guard(context, [&] { context->update_pose(encoder, *update); });
}

int uniray_metal_update_geometry(UnirayMetalContext* context, void* encoder,
                                 const UnirayMetalGeometryUpdate* update) {
  if (!update) return set_error(context, "uniray Metal geometry update is null");
  return guard(context, [&] { context->update_geometry(encoder, *update); });
}

int uniray_metal_trace(UnirayMetalContext* context, void* encoder,
                       const UnirayMetalTraceRequest* request) {
  if (!request) return set_error(context, "uniray Metal trace request is null");
  return guard(context, [&] { context->trace(encoder, *request); });
}

int uniray_metal_take_validation_error(UnirayMetalContext* context, uint32_t* present) {
  if (!present) return set_error(context, "uniray Metal validation result is null");
  return guard(context, [&] { *present = context->take_validation_error() ? 1u : 0u; });
}
