// Thin PyTorch MPS adapter. The ray caster itself lives behind core.h's C ABI.
#include <torch/extension.h>
#include <ATen/mps/MPSStream.h>
#include <pybind11/numpy.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "core.h"

namespace py = pybind11;

namespace {

UnirayMetalBuffer tensor_buffer(const at::Tensor& tensor) {
  TORCH_CHECK(tensor.is_mps(), "uniray Metal tensors must live on MPS");
  id<MTLBuffer> buffer = __builtin_bit_cast(id<MTLBuffer>, tensor.storage().data());
  return {(__bridge void*)buffer,
          static_cast<uint64_t>(tensor.storage_offset() * tensor.element_size())};
}

UnirayMetalBytes byte_view(const py::array& values) {
  py::buffer_info info = values.request();
  return {info.ptr, static_cast<size_t>(info.size * info.itemsize)};
}

class MetalContext {
 public:
  MetalContext(uint32_t num_envs, uint32_t num_rays, const std::string& shader_source)
      : core_(uniray_metal_create(num_envs, num_rays, shader_source.c_str())) {
    if (!core_) throw std::runtime_error(uniray_metal_last_error(nullptr));
  }

  ~MetalContext() { uniray_metal_destroy(core_); }

  void materialize(py::array geom_types, py::array geom_sizes, py::array geom_mesh_ids,
                   py::array mesh_centers, py::array mesh_sizes, py::array geom_body_ids,
                   py::array geom_local_pos, py::array geom_local_quat, py::array mesh_roots,
                   py::array mesh_points, py::array mesh_triangles, py::array mesh_lowers,
                   py::array mesh_uppers, py::array mesh_links, py::array top_links,
                   py::array leaf_nodes, uint32_t num_bodies, uint32_t num_geoms,
                   uint32_t num_nodes) {
    UnirayMetalScene scene{
        .geom_types = byte_view(geom_types),
        .geom_sizes = byte_view(geom_sizes),
        .geom_mesh_ids = byte_view(geom_mesh_ids),
        .mesh_centers = byte_view(mesh_centers),
        .mesh_sizes = byte_view(mesh_sizes),
        .geom_body_ids = byte_view(geom_body_ids),
        .geom_local_pos = byte_view(geom_local_pos),
        .geom_local_quat = byte_view(geom_local_quat),
        .mesh_roots = byte_view(mesh_roots),
        .mesh_points = byte_view(mesh_points),
        .mesh_triangles = byte_view(mesh_triangles),
        .mesh_lowers = byte_view(mesh_lowers),
        .mesh_uppers = byte_view(mesh_uppers),
        .mesh_links = byte_view(mesh_links),
        .top_links = byte_view(top_links),
        .leaf_nodes = byte_view(leaf_nodes),
        .num_bodies = num_bodies,
        .num_geoms = num_geoms,
        .num_nodes = num_nodes,
    };
    check(uniray_metal_materialize(core_, &scene));
    if (num_geoms > 0) {
      encode([&](void* encoder) { check(uniray_metal_refresh(core_, encoder)); });
    }
    synchronize();
  }

  size_t upload_filter(py::array values) {
    py::buffer_info info = values.request();
    int64_t result = uniray_metal_upload_filter(
        core_, info.ptr, static_cast<size_t>(info.size * info.itemsize));
    if (result < 0) throw std::runtime_error(uniray_metal_last_error(core_));
    return static_cast<size_t>(result);
  }

  void update_pose(const at::Tensor& pos, const at::Tensor& quat, uint64_t pos_stride0,
                   uint64_t pos_stride1, uint64_t quat_stride0, uint64_t quat_stride1) {
    TORCH_CHECK(pos.scalar_type() == at::kFloat && quat.scalar_type() == at::kFloat,
                "uniray Metal pose tensors must be float32");
    UnirayMetalPoseUpdate update{
        .pos = tensor_buffer(pos),
        .quat = tensor_buffer(quat),
        .pos_strides = {pos_stride0, pos_stride1},
        .quat_strides = {quat_stride0, quat_stride1},
    };
    encode([&](void* encoder) { check(uniray_metal_update_pose(core_, encoder, &update)); });
  }

  void update_geometry(const at::Tensor& sizes, const at::Tensor& local_pos,
                       const at::Tensor& local_quat, const at::Tensor& enabled,
                       const at::Tensor& mesh_ids, uint64_t sizes_stride0,
                       uint64_t sizes_stride1, uint64_t pos_stride0, uint64_t pos_stride1,
                       uint64_t quat_stride0, uint64_t quat_stride1) {
    UnirayMetalGeometryUpdate update{
        .sizes = tensor_buffer(sizes),
        .local_pos = tensor_buffer(local_pos),
        .local_quat = tensor_buffer(local_quat),
        .enabled = tensor_buffer(enabled),
        .mesh_ids = tensor_buffer(mesh_ids),
        .sizes_strides = {sizes_stride0, sizes_stride1},
        .pos_strides = {pos_stride0, pos_stride1},
        .quat_strides = {quat_stride0, quat_stride1},
    };
    encode(
        [&](void* encoder) { check(uniray_metal_update_geometry(core_, encoder, &update)); });
  }

  void trace(const at::Tensor& origins, const at::Tensor& directions,
             const at::Tensor& env_ids, const at::Tensor& distances, const at::Tensor& hits,
             const at::Tensor& hit_geoms, const at::Tensor& hit_points,
             const at::Tensor& normals, const at::Tensor& body_ids, uint32_t rows,
             float min_distance, float max_distance, bool shared_rays, bool write_hit_point,
             bool write_normal, bool write_body_id, size_t filter_index) {
    UnirayMetalTraceRequest request{
        .origins = tensor_buffer(origins),
        .directions = tensor_buffer(directions),
        .env_ids = tensor_buffer(env_ids),
        .distances = tensor_buffer(distances),
        .hits = tensor_buffer(hits),
        .hit_geoms = tensor_buffer(hit_geoms),
        .hit_points = tensor_buffer(hit_points),
        .normals = tensor_buffer(normals),
        .body_ids = tensor_buffer(body_ids),
        .filter_index = filter_index,
        .rows = rows,
        .min_distance = min_distance,
        .max_distance = max_distance,
        .shared_rays = shared_rays ? 1u : 0u,
        .write_hit_point = write_hit_point ? 1u : 0u,
        .write_normal = write_normal ? 1u : 0u,
        .write_body_id = write_body_id ? 1u : 0u,
    };
    encode([&](void* encoder) { check(uniray_metal_trace(core_, encoder, &request)); });
  }

  void synchronize() {
    at::mps::getCurrentMPSStream()->synchronize(at::mps::SyncType::COMMIT_AND_WAIT);
  }

  bool take_validation_error() {
    synchronize();
    uint32_t present = 0;
    check(uniray_metal_take_validation_error(core_, &present));
    return present != 0;
  }

 private:
  void check(int status) {
    if (status != 0) throw std::runtime_error(uniray_metal_last_error(core_));
  }

  template <typename Work>
  void encode(Work&& work) {
    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
    at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      work((__bridge void*)encoder);
      stream->endKernelCoalescing();
    });
  }

  UnirayMetalContext* core_;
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
