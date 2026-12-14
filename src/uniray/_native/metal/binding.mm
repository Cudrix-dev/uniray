#include <torch/extension.h>
#include <ATen/mps/MPSStream.h>
#include <pybind11/numpy.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

struct TensorLayout3 {
  uint64_t stride0;
  uint64_t stride1;
};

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

id<MTLBuffer> tensor_buffer(const at::Tensor& tensor) {
  TORCH_CHECK(tensor.is_mps(), "uniray Metal tensors must live on MPS");
  return __builtin_bit_cast(id<MTLBuffer>, tensor.storage().data());
}

void set_tensor(id<MTLComputeCommandEncoder> encoder, NSUInteger index,
                const at::Tensor& tensor) {
  [encoder setBuffer:tensor_buffer(tensor)
              offset:static_cast<NSUInteger>(tensor.storage_offset() * tensor.element_size())
             atIndex:index];
}

class MetalContext {
 public:
  MetalContext(uint32_t num_envs, uint32_t num_rays, const std::string& shader_source)
      : num_envs_(num_envs), num_rays_(num_rays) {
    device_ = MTLCreateSystemDefaultDevice();
    if (device_ == nil) throw std::runtime_error("uniray Metal requires an Apple GPU device");
    NSError* error = nil;
    MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
    options.fastMathEnabled = YES;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
    // The macOS 27 SDK requires an explicit memory order for ordered fences,
    // including when compiling older Metal language versions.
    options.preprocessorMacros = @{@"UNIRAY_METAL_FENCE_EXPLICIT_ORDER" : @1};
#endif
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

  void materialize(py::array geom_types, py::array geom_sizes, py::array geom_mesh_ids,
                   py::array mesh_centers, py::array mesh_sizes, py::array geom_body_ids,
                   py::array geom_local_pos, py::array geom_local_quat, py::array mesh_roots,
                   py::array mesh_points, py::array mesh_triangles, py::array mesh_lowers,
                   py::array mesh_uppers, py::array mesh_links, py::array top_links,
                   py::array leaf_nodes, uint32_t num_bodies, uint32_t num_geoms,
                   uint32_t num_nodes) {
    num_bodies_ = num_bodies;
    num_geoms_ = num_geoms;
    num_nodes_ = num_nodes;
    geom_types_ = upload(geom_types);
    geom_sizes_ = upload(geom_sizes);
    geom_mesh_ids_ = upload(geom_mesh_ids);
    mesh_centers_ = upload(mesh_centers);
    mesh_sizes_ = upload(mesh_sizes);
    geom_body_ids_ = upload(geom_body_ids);
    geom_local_pos_ = upload(geom_local_pos);
    geom_local_quat_ = upload(geom_local_quat);
    mesh_roots_ = upload(mesh_roots);
    mesh_points_ = upload(mesh_points);
    mesh_triangles_ = upload(mesh_triangles);
    mesh_lowers_ = upload(mesh_lowers);
    mesh_uppers_ = upload(mesh_uppers);
    mesh_links_ = upload(mesh_links);
    top_links_ = upload(top_links);
    leaf_nodes_ = upload(leaf_nodes);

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
    py::array_t<int32_t> all_allowed(static_cast<py::ssize_t>(std::max<uint32_t>(num_geoms_, 1)));
    std::fill_n(static_cast<int32_t*>(all_allowed.request().ptr), std::max<uint32_t>(num_geoms_, 1), 1);
    filters_.push_back(upload(all_allowed));
    if (num_geoms_ > 0) refresh_scene();
  }

  size_t upload_filter(py::array values) {
    filters_.push_back(upload(values));
    return filters_.size() - 1;
  }

  void update_pose(const at::Tensor& pos, const at::Tensor& quat, uint64_t pos_stride0,
                   uint64_t pos_stride1, uint64_t quat_stride0, uint64_t quat_stride1) {
    TORCH_CHECK(pos.scalar_type() == at::kFloat && quat.scalar_type() == at::kFloat,
                "uniray Metal pose tensors must be float32");
    TensorLayout3 pos_layout{pos_stride0, pos_stride1};
    TensorLayout3 quat_layout{quat_stride0, quat_stride1};
    encode(^(id<MTLComputeCommandEncoder> encoder) {
      [encoder setComputePipelineState:pose_pipeline_];
      [encoder setBuffer:body_pos_ offset:0 atIndex:0];
      [encoder setBuffer:body_quat_ offset:0 atIndex:1];
      set_tensor(encoder, 2, pos);
      set_tensor(encoder, 3, quat);
      [encoder setBytes:&pos_layout length:sizeof(pos_layout) atIndex:4];
      [encoder setBytes:&quat_layout length:sizeof(quat_layout) atIndex:5];
      [encoder setBytes:&num_bodies_ length:sizeof(num_bodies_) atIndex:6];
      dispatch_1d(encoder, pose_pipeline_, num_envs_ * num_bodies_);
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      encode_refresh(encoder);
    });
  }

  void update_geometry(const at::Tensor& sizes, const at::Tensor& local_pos,
                       const at::Tensor& local_quat, const at::Tensor& enabled,
                       const at::Tensor& mesh_ids, uint64_t sizes_stride0,
                       uint64_t sizes_stride1, uint64_t pos_stride0, uint64_t pos_stride1,
                       uint64_t quat_stride0, uint64_t quat_stride1) {
    TensorLayout3 sizes_layout{sizes_stride0, sizes_stride1};
    TensorLayout3 pos_layout{pos_stride0, pos_stride1};
    TensorLayout3 quat_layout{quat_stride0, quat_stride1};
    encode(^(id<MTLComputeCommandEncoder> encoder) {
      [encoder setComputePipelineState:geometry_pipeline_];
      [encoder setBuffer:geom_sizes_ offset:0 atIndex:0];
      [encoder setBuffer:geom_local_pos_ offset:0 atIndex:1];
      [encoder setBuffer:geom_local_quat_ offset:0 atIndex:2];
      [encoder setBuffer:geom_enabled_ offset:0 atIndex:3];
      [encoder setBuffer:geom_mesh_ids_ offset:0 atIndex:4];
      set_tensor(encoder, 5, sizes);
      set_tensor(encoder, 6, local_pos);
      set_tensor(encoder, 7, local_quat);
      set_tensor(encoder, 8, enabled);
      set_tensor(encoder, 9, mesh_ids);
      [encoder setBytes:&sizes_layout length:sizeof(sizes_layout) atIndex:10];
      [encoder setBytes:&pos_layout length:sizeof(pos_layout) atIndex:11];
      [encoder setBytes:&quat_layout length:sizeof(quat_layout) atIndex:12];
      [encoder setBytes:&num_geoms_ length:sizeof(num_geoms_) atIndex:13];
      dispatch_1d(encoder, geometry_pipeline_, num_envs_ * num_geoms_);
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      encode_refresh(encoder);
    });
  }

  void trace(const at::Tensor& origins, const at::Tensor& directions,
             const at::Tensor& env_ids, const at::Tensor& distances, const at::Tensor& hits,
             const at::Tensor& hit_geoms, const at::Tensor& hit_points,
             const at::Tensor& normals, const at::Tensor& body_ids, uint32_t rows,
             float min_distance, float max_distance, bool shared_rays, bool write_hit_point,
             bool write_normal, bool write_body_id, size_t filter_index) {
    TORCH_CHECK(filter_index < filters_.size(), "uniray Metal filter buffer is invalid");
    TraceParams params{min_distance,
                       max_distance,
                       num_rays_,
                       num_geoms_,
                       num_nodes_,
                       shared_rays ? 1u : 0u,
                       write_hit_point ? 1u : 0u,
                       write_normal ? 1u : 0u,
                       write_body_id ? 1u : 0u};
    encode(^(id<MTLComputeCommandEncoder> encoder) {
      [encoder setComputePipelineState:zero_int_pipeline_];
      [encoder setBuffer:seen_ offset:0 atIndex:0];
      dispatch_1d(encoder, zero_int_pipeline_, num_envs_);
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      [encoder setComputePipelineState:validate_env_pipeline_];
      set_tensor(encoder, 0, env_ids);
      [encoder setBuffer:seen_ offset:0 atIndex:1];
      [encoder setBuffer:env_map_ offset:0 atIndex:2];
      [encoder setBuffer:validation_error_ offset:0 atIndex:3];
      [encoder setBytes:&num_envs_ length:sizeof(num_envs_) atIndex:4];
      dispatch_1d(encoder, validate_env_pipeline_, rows);
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

      id<MTLComputePipelineState> pipeline = num_geoms_ == 0 ? fill_pipeline_ : trace_pipeline_;
      [encoder setComputePipelineState:pipeline];
      [encoder setBytes:&params length:sizeof(params) atIndex:0];
      set_tensor(encoder, 1, origins);
      set_tensor(encoder, 2, directions);
      NSUInteger output_base = 3;
      if (num_geoms_ != 0) {
        [encoder setBuffer:env_map_ offset:0 atIndex:3];
        [encoder setBuffer:geom_types_ offset:0 atIndex:4];
        [encoder setBuffer:geom_sizes_ offset:0 atIndex:5];
        [encoder setBuffer:geom_mesh_ids_ offset:0 atIndex:6];
        [encoder setBuffer:geom_enabled_ offset:0 atIndex:7];
        [encoder setBuffer:geom_pos_ offset:0 atIndex:8];
        [encoder setBuffer:geom_mat_ offset:0 atIndex:9];
        [encoder setBuffer:filters_[filter_index] offset:0 atIndex:10];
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
      set_tensor(encoder, output_base + 0, distances);
      set_tensor(encoder, output_base + 1, hits);
      set_tensor(encoder, output_base + 2, hit_geoms);
      set_tensor(encoder, output_base + 3, hit_points);
      set_tensor(encoder, output_base + 4, normals);
      set_tensor(encoder, output_base + 5, body_ids);
      dispatch_2d(encoder, pipeline, rows, num_rays_);
    });
  }

  void synchronize() {
    at::mps::getCurrentMPSStream()->synchronize(at::mps::SyncType::COMMIT_AND_WAIT);
  }

  bool take_validation_error() {
    synchronize();
    auto* marker = static_cast<int32_t*>([validation_error_ contents]);
    bool result = *marker != 0;
    *marker = 0;
    return result;
  }

 private:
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

  id<MTLBuffer> upload(const py::array& values) {
    py::buffer_info info = values.request();
    size_t byte_count = static_cast<size_t>(info.size * info.itemsize);
    if (byte_count == 0) return owned_buffer(4);
    return [device_ newBufferWithBytes:info.ptr
                                length:std::max<size_t>(byte_count, 4)
                               options:MTLResourceStorageModeShared];
  }

  id<MTLBuffer> owned_buffer(size_t length) {
    id<MTLBuffer> result = [device_ newBufferWithLength:std::max<size_t>(length, 4)
                                                options:MTLResourceStorageModeShared];
    if (result == nil) throw std::runtime_error("uniray Metal buffer allocation failed");
    return result;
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

  void encode(void (^work)(id<MTLComputeCommandEncoder>)) {
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      work(encoder);
      stream->endKernelCoalescing();
    });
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

  void refresh_scene() {
    encode(^(id<MTLComputeCommandEncoder> encoder) { encode_refresh(encoder); });
    synchronize();
  }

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

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  py::class_<MetalContext>(module, "MetalContext")
      .def(py::init<uint32_t, uint32_t, const std::string&>())
      .def("materialize", &MetalContext::materialize)
      .def("upload_filter", &MetalContext::upload_filter)
      .def("update_pose", &MetalContext::update_pose)
      .def("update_geometry", &MetalContext::update_geometry)
      .def("trace", &MetalContext::trace)
      .def("synchronize", &MetalContext::synchronize)
      .def("take_validation_error", &MetalContext::take_validation_error);
}
