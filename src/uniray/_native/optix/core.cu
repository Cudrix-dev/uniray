#include <cuda_runtime.h>

#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <algorithm>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "core.h"
#include "params.h"
#include "uniray/geometry.h"

namespace {

std::string creation_error;

using uniray::Mat3;
using uniray::Vec3;

struct DeviceBuffer {
  CUdeviceptr ptr = 0;
  size_t size = 0;
};

struct Gas {
  DeviceBuffer output;
  DeviceBuffer temp;
  size_t temp_size = 0;
  OptixTraversableHandle handle = 0;
};

__device__ __forceinline__ Vec3 load3(const float* values) {
  return uniray::vec3(values[0], values[1], values[2]);
}

__global__ void update_geometry_kernel(float* sizes, float* local_pos, float* local_quat,
                                       unsigned char* enabled, int* mesh_ids,
                                       const float* source_sizes, const float* source_pos,
                                       const float* source_quat,
                                       const unsigned char* source_enabled,
                                       const int* source_mesh_ids, size_t sizes_stride0,
                                       size_t sizes_stride1, size_t pos_stride0,
                                       size_t pos_stride1, size_t quat_stride0,
                                       size_t quat_stride1, unsigned int num_geoms) {
  unsigned int env = blockIdx.y;
  unsigned int geom = blockIdx.x * blockDim.x + threadIdx.x;
  if (geom >= num_geoms) return;
  unsigned int index = env * num_geoms + geom;
  size_t size_offset = env * sizes_stride0 + geom * sizes_stride1;
  size_t pos_offset = env * pos_stride0 + geom * pos_stride1;
  size_t quat_offset = env * quat_stride0 + geom * quat_stride1;
  for (int component = 0; component < 3; ++component) {
    sizes[index * 3 + component] = source_sizes[size_offset + component];
    local_pos[index * 3 + component] = source_pos[pos_offset + component];
  }
  for (int component = 0; component < 4; ++component)
    local_quat[index * 4 + component] = source_quat[quat_offset + component];
  enabled[index] = source_enabled[index];
  mesh_ids[index] = source_mesh_ids[index];
}

__global__ void update_aabbs_kernel(const int* types, const float* sizes,
                                    const int* instance_slots, float* aabbs,
                                    unsigned int num_envs, unsigned int num_geoms) {
  unsigned int geom = blockIdx.x * blockDim.x + threadIdx.x;
  if (geom >= num_geoms || instance_slots[geom] < 0 || types[geom] == uniray::kMesh) return;
  Vec3 upper = uniray::vec3(0.0f);
  for (unsigned int env = 0; env < num_envs; ++env) {
    const Vec3 size = load3(sizes + (env * num_geoms + geom) * 3);
    Vec3 candidate = size;
    if (types[geom] == uniray::kSphere)
      candidate = uniray::vec3(size.x);
    else if (types[geom] == uniray::kCylinder)
      candidate = uniray::vec3(size.x, size.x, size.y);
    else if (types[geom] == uniray::kCapsule)
      candidate = uniray::vec3(size.x, size.x, size.y + size.x);
    upper = uniray::vec3(uniray::max(upper.x, candidate.x),
                         uniray::max(upper.y, candidate.y),
                         uniray::max(upper.z, candidate.z));
  }
  upper = upper + uniray::vec3(1.0e-4f);
  float* output = aabbs + instance_slots[geom] * 6;
  output[0] = -upper.x;
  output[1] = -upper.y;
  output[2] = -upper.z;
  output[3] = upper.x;
  output[4] = upper.y;
  output[5] = upper.z;
}

__global__ void update_instances_kernel(
    OptixInstance* instances, float* geom_pos, float* geom_mat, const int* types,
    const int* geom_body_ids, const float* local_pos, const float* local_quat,
    const unsigned char* enabled, const int* mesh_ids, const int* instance_slots,
    const int* primitive_slots, const OptixTraversableHandle* primitive_handles,
    const OptixTraversableHandle* mesh_handles, const float* source_pos,
    const float* source_quat, size_t pos_stride0, size_t pos_stride1, size_t quat_stride0,
    size_t quat_stride1, unsigned int num_bodies, unsigned int num_geoms,
    unsigned int instances_per_env, int identity) {
  unsigned int geom = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int env = blockIdx.y;
  if (geom >= num_geoms) return;
  const unsigned int flat = env * num_geoms + geom;
  const unsigned int body = geom_body_ids[geom];
  Vec3 body_pos = uniray::vec3(0.0f);
  float w = 1.0f;
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  if (!identity) {
    body_pos = load3(source_pos + env * pos_stride0 + body * pos_stride1);
    const float* quat = source_quat + env * quat_stride0 + body * quat_stride1;
    w = quat[0];
    x = quat[1];
    y = quat[2];
    z = quat[3];
  }
  const Mat3 body_rotation = uniray::quaternion_matrix(w, x, y, z);
  const float* local_rotation_values = local_quat + flat * 4;
  const Mat3 local_rotation = uniray::quaternion_matrix(
      local_rotation_values[0], local_rotation_values[1], local_rotation_values[2],
      local_rotation_values[3]);
  const Mat3 rotation = uniray::multiply(body_rotation, local_rotation);
  const Vec3 position =
      body_pos + uniray::transform(body_rotation, load3(local_pos + flat * 3));
  float* output_pos = geom_pos + flat * 3;
  output_pos[0] = position.x;
  output_pos[1] = position.y;
  output_pos[2] = position.z;
  float* output_mat = geom_mat + flat * 9;
  output_mat[0] = rotation.row0.x;
  output_mat[1] = rotation.row0.y;
  output_mat[2] = rotation.row0.z;
  output_mat[3] = rotation.row1.x;
  output_mat[4] = rotation.row1.y;
  output_mat[5] = rotation.row1.z;
  output_mat[6] = rotation.row2.x;
  output_mat[7] = rotation.row2.y;
  output_mat[8] = rotation.row2.z;

  const int slot = instance_slots[geom];
  if (slot < 0) return;
  OptixInstance instance = {};
  instance.transform[0] = rotation.row0.x;
  instance.transform[1] = rotation.row0.y;
  instance.transform[2] = rotation.row0.z;
  instance.transform[3] = position.x;
  instance.transform[4] = rotation.row1.x;
  instance.transform[5] = rotation.row1.y;
  instance.transform[6] = rotation.row1.z;
  instance.transform[7] = position.y;
  instance.transform[8] = rotation.row2.x;
  instance.transform[9] = rotation.row2.y;
  instance.transform[10] = rotation.row2.z;
  instance.transform[11] = position.z;
  instance.instanceId = geom;
  instance.flags = OPTIX_INSTANCE_FLAG_DISABLE_TRIANGLE_FACE_CULLING;
  const int mesh = mesh_ids[flat];
  if (types[geom] == uniray::kMesh) {
    if (mesh >= 0) instance.traversableHandle = mesh_handles[mesh];
    instance.sbtOffset = 0;
  } else {
    instance.traversableHandle = primitive_handles[primitive_slots[geom]];
    instance.sbtOffset = 1;
  }
  instance.visibilityMask =
      enabled[flat] && instance.traversableHandle != 0 ? OptixVisibilityMask(255) : 0;
  instances[env * instances_per_env + slot] = instance;
}

__global__ void validate_env_ids_kernel(const int64_t* env_ids, int* seen, int* env_map,
                                        int* error, unsigned int num_envs,
                                        unsigned int rows) {
  unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  int64_t value = env_ids[row];
  if (value < 0 || value >= num_envs) {
    env_map[row] = -1;
    atomicExch(error, 1);
    return;
  }
  int env = static_cast<int>(value);
  if (atomicAdd(seen + env, 1) != 0) {
    env_map[row] = -1;
    atomicExch(error, 1);
    return;
  }
  env_map[row] = env;
}

void free_buffer(DeviceBuffer& buffer) {
  if (buffer.ptr) cudaFree(reinterpret_cast<void*>(buffer.ptr));
  buffer = {};
}

void free_gases(std::vector<Gas>& gases) {
  for (Gas& gas : gases) {
    free_buffer(gas.output);
    free_buffer(gas.temp);
  }
  gases.clear();
}

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord {
  char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

struct UnirayOptixContextImpl {
  int device = 0;
  unsigned int num_envs;
  unsigned int num_rays;
  OptixDeviceContext optix = nullptr;
  OptixModule module = nullptr;
  OptixPipeline pipeline = nullptr;
  std::vector<OptixProgramGroup> groups;
  DeviceBuffer raygen_record;
  DeviceBuffer miss_record;
  DeviceBuffer hit_records;
  OptixShaderBindingTable sbt = {};
  DeviceBuffer launch_params;
  DeviceBuffer all_env_map;
  DeviceBuffer selected_env_map;
  DeviceBuffer env_seen;
  DeviceBuffer validation_error;
  std::string ptx;
  std::string error;

  bool materialized = false;
  unsigned int num_bodies = 0;
  unsigned int num_geoms = 0;
  unsigned int num_meshes = 0;
  unsigned int instances_per_env = 0;
  DeviceBuffer geom_types;
  DeviceBuffer geom_sizes;
  DeviceBuffer geom_mesh_ids;
  DeviceBuffer geom_body_ids;
  DeviceBuffer geom_local_pos;
  DeviceBuffer geom_local_quat;
  DeviceBuffer geom_enabled;
  DeviceBuffer geom_pos;
  DeviceBuffer geom_mat;
  DeviceBuffer mesh_points;
  DeviceBuffer mesh_triangles;
  DeviceBuffer mesh_triangle_offsets;
  DeviceBuffer instance_slots;
  DeviceBuffer primitive_slots;
  DeviceBuffer primitive_handles;
  DeviceBuffer mesh_handles;
  DeviceBuffer primitive_aabbs;
  DeviceBuffer instances;
  DeviceBuffer tlas_handles;
  DeviceBuffer tlas_temp;
  size_t tlas_temp_size = 0;
  std::vector<Gas> primitive_gases;
  std::vector<Gas> mesh_gases;
  std::vector<Gas> tlas;
  std::vector<DeviceBuffer> filters;
  std::vector<OptixTraversableHandle> tlas_handles_host;
  UnirayOptixPoseUpdate last_pose = {};
  bool has_pose = false;
};

void check_cuda(UnirayOptixContextImpl* context, cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check_optix(UnirayOptixContextImpl* context, OptixResult status, const char* operation,
                 const char* log = nullptr) {
  if (status == OPTIX_SUCCESS) return;
  std::string message = std::string(operation) + ": " + optixGetErrorName(status);
  if (log && *log) message += std::string(": ") + log;
  throw std::runtime_error(message);
}

DeviceBuffer allocate(UnirayOptixContextImpl* context, size_t size) {
  DeviceBuffer result;
  if (!size) return result;
  check_cuda(context, cudaMalloc(reinterpret_cast<void**>(&result.ptr), size), "cudaMalloc");
  result.size = size;
  return result;
}

DeviceBuffer upload(UnirayOptixContextImpl* context, const void* data, size_t size) {
  DeviceBuffer result = allocate(context, size);
  if (size)
    check_cuda(context, cudaMemcpy(reinterpret_cast<void*>(result.ptr), data, size,
                                   cudaMemcpyHostToDevice),
               "cudaMemcpy host-to-device");
  return result;
}

DeviceBuffer upload(UnirayOptixContextImpl* context, UnirayOptixBytes bytes) {
  return upload(context, bytes.data, bytes.size);
}

void copy_device(UnirayOptixContextImpl* context, const DeviceBuffer& destination,
                 const void* source, size_t size, CUstream stream) {
  if (size)
    check_cuda(context,
               cudaMemcpyAsync(reinterpret_cast<void*>(destination.ptr), source, size,
                               cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream)),
               "cudaMemcpyAsync host-to-device");
}

OptixProgramGroup create_group(UnirayOptixContextImpl* context,
                               const OptixProgramGroupDesc& description) {
  OptixProgramGroupOptions options = {};
  OptixProgramGroup group = nullptr;
  char log[2048] = {};
  size_t log_size = sizeof(log);
  check_optix(context,
              optixProgramGroupCreate(context->optix, &description, 1, &options, log, &log_size,
                                      &group),
              "optixProgramGroupCreate", log);
  return group;
}

void initialize_pipeline(UnirayOptixContextImpl* context) {
  check_optix(context, optixInit(), "optixInit");
  OptixDeviceContextOptions options = {};
  check_optix(context, optixDeviceContextCreate(nullptr, &options, &context->optix),
              "optixDeviceContextCreate");
  OptixModuleCompileOptions module_options = {};
  module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
  OptixPipelineCompileOptions pipeline_options = {};
  pipeline_options.usesMotionBlur = false;
  pipeline_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
  pipeline_options.numPayloadValues = 6;
  pipeline_options.numAttributeValues = 2;
  pipeline_options.pipelineLaunchParamsVariableName = "params";
  pipeline_options.usesPrimitiveTypeFlags =
      OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM | OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
  char log[4096] = {};
  size_t log_size = sizeof(log);
  check_optix(context,
              optixModuleCreate(context->optix, &module_options, &pipeline_options,
                                context->ptx.data(), context->ptx.size(), log, &log_size,
                                &context->module),
              "optixModuleCreate", log);

  OptixProgramGroupDesc raygen = {};
  raygen.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
  raygen.raygen.module = context->module;
  raygen.raygen.entryFunctionName = "__raygen__trace";
  OptixProgramGroupDesc miss = {};
  miss.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
  miss.miss.module = context->module;
  miss.miss.entryFunctionName = "__miss__empty";
  OptixProgramGroupDesc triangle = {};
  triangle.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
  triangle.hitgroup.moduleCH = context->module;
  triangle.hitgroup.entryFunctionNameCH = "__closesthit__triangle";
  triangle.hitgroup.moduleAH = context->module;
  triangle.hitgroup.entryFunctionNameAH = "__anyhit__filter";
  OptixProgramGroupDesc primitive = {};
  primitive.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
  primitive.hitgroup.moduleCH = context->module;
  primitive.hitgroup.entryFunctionNameCH = "__closesthit__primitive";
  primitive.hitgroup.moduleAH = context->module;
  primitive.hitgroup.entryFunctionNameAH = "__anyhit__filter";
  primitive.hitgroup.moduleIS = context->module;
  primitive.hitgroup.entryFunctionNameIS = "__intersection__primitive";
  for (const OptixProgramGroupDesc* description : {&raygen, &miss, &triangle, &primitive})
    context->groups.push_back(create_group(context, *description));

  OptixPipelineLinkOptions link_options = {};
  link_options.maxTraceDepth = 1;
  log_size = sizeof(log);
  check_optix(context,
              optixPipelineCreate(context->optix, &pipeline_options, &link_options,
                                  context->groups.data(), context->groups.size(), log, &log_size,
                                  &context->pipeline),
              "optixPipelineCreate", log);
  check_optix(context, optixPipelineSetStackSize(context->pipeline, 0, 0, 0, 2),
              "optixPipelineSetStackSize");

  SbtRecord raygen_record = {};
  SbtRecord miss_record = {};
  SbtRecord hit_records[2] = {};
  check_optix(context, optixSbtRecordPackHeader(context->groups[0], &raygen_record),
              "optixSbtRecordPackHeader raygen");
  check_optix(context, optixSbtRecordPackHeader(context->groups[1], &miss_record),
              "optixSbtRecordPackHeader miss");
  check_optix(context, optixSbtRecordPackHeader(context->groups[2], &hit_records[0]),
              "optixSbtRecordPackHeader triangle");
  check_optix(context, optixSbtRecordPackHeader(context->groups[3], &hit_records[1]),
              "optixSbtRecordPackHeader primitive");
  context->raygen_record = upload(context, &raygen_record, sizeof(raygen_record));
  context->miss_record = upload(context, &miss_record, sizeof(miss_record));
  context->hit_records = upload(context, hit_records, sizeof(hit_records));
  context->sbt.raygenRecord = context->raygen_record.ptr;
  context->sbt.missRecordBase = context->miss_record.ptr;
  context->sbt.missRecordStrideInBytes = sizeof(SbtRecord);
  context->sbt.missRecordCount = 1;
  context->sbt.hitgroupRecordBase = context->hit_records.ptr;
  context->sbt.hitgroupRecordStrideInBytes = sizeof(SbtRecord);
  context->sbt.hitgroupRecordCount = 2;
}

void clear_scene(UnirayOptixContextImpl* context) {
  free_gases(context->primitive_gases);
  free_gases(context->mesh_gases);
  free_gases(context->tlas);
  for (DeviceBuffer& filter : context->filters) free_buffer(filter);
  context->filters.clear();
  for (DeviceBuffer* buffer :
       {&context->geom_types, &context->geom_sizes, &context->geom_mesh_ids,
        &context->geom_body_ids, &context->geom_local_pos, &context->geom_local_quat,
        &context->geom_enabled, &context->geom_pos, &context->geom_mat,
        &context->mesh_points, &context->mesh_triangles, &context->mesh_triangle_offsets,
        &context->instance_slots, &context->primitive_slots, &context->primitive_handles,
        &context->mesh_handles,
        &context->primitive_aabbs, &context->instances, &context->tlas_handles,
        &context->tlas_temp})
    free_buffer(*buffer);
  context->materialized = false;
  context->num_geoms = 0;
  context->num_meshes = 0;
  context->instances_per_env = 0;
  context->tlas_temp_size = 0;
}

OptixAccelBuildOptions build_options(OptixBuildOperation operation) {
  OptixAccelBuildOptions options = {};
  options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_UPDATE | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
  options.operation = operation;
  return options;
}

void build_gas(UnirayOptixContextImpl* context, Gas& gas, OptixBuildInput& input,
               CUstream stream, OptixBuildOperation operation) {
  OptixAccelBuildOptions options = build_options(operation);
  if (!gas.output.ptr) {
    OptixAccelBufferSizes sizes = {};
    check_optix(context,
                optixAccelComputeMemoryUsage(context->optix, &options, &input, 1, &sizes),
                "optixAccelComputeMemoryUsage");
    gas.output = allocate(context, sizes.outputSizeInBytes);
    gas.temp_size = std::max(sizes.tempSizeInBytes, sizes.tempUpdateSizeInBytes);
    gas.temp = allocate(context, gas.temp_size);
  }
  check_optix(context,
              optixAccelBuild(context->optix, stream, &options, &input, 1, gas.temp.ptr,
                              gas.temp_size, gas.output.ptr, gas.output.size, &gas.handle, nullptr,
                              0),
              "optixAccelBuild GAS");
}

void build_primitive_gases(UnirayOptixContextImpl* context, CUstream stream,
                           OptixBuildOperation operation) {
  if (context->num_geoms) {
    update_aabbs_kernel<<<(context->num_geoms + 127) / 128, 128, 0, stream>>>(
        reinterpret_cast<const int*>(context->geom_types.ptr),
        reinterpret_cast<const float*>(context->geom_sizes.ptr),
        reinterpret_cast<const int*>(context->primitive_slots.ptr),
        reinterpret_cast<float*>(context->primitive_aabbs.ptr), context->num_envs,
        context->num_geoms);
    check_cuda(context, cudaGetLastError(), "update_aabbs_kernel");
  }
  for (size_t index = 0; index < context->primitive_gases.size(); ++index) {
    CUdeviceptr aabb = context->primitive_aabbs.ptr + index * sizeof(OptixAabb);
    OptixBuildInput input = {};
    input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    input.customPrimitiveArray.aabbBuffers = &aabb;
    input.customPrimitiveArray.numPrimitives = 1;
    input.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
    unsigned int flags = OPTIX_GEOMETRY_FLAG_NONE;
    input.customPrimitiveArray.flags = &flags;
    input.customPrimitiveArray.numSbtRecords = 1;
    build_gas(context, context->primitive_gases[index], input, stream, operation);
  }
}

void build_mesh_gases(UnirayOptixContextImpl* context, const UnirayOptixScene* scene,
                      CUstream stream) {
  const int* offsets = static_cast<const int*>(scene->mesh_triangle_offsets.data);
  const int* counts = static_cast<const int*>(scene->mesh_triangle_counts.data);
  const unsigned int total_points = scene->mesh_points.size / (3 * sizeof(float));
  context->mesh_gases.resize(context->num_meshes);
  for (unsigned int mesh = 0; mesh < context->num_meshes; ++mesh) {
    OptixBuildInput input = {};
    input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    CUdeviceptr vertices = context->mesh_points.ptr;
    input.triangleArray.vertexBuffers = &vertices;
    input.triangleArray.numVertices = total_points;
    input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    input.triangleArray.vertexStrideInBytes = 3 * sizeof(float);
    input.triangleArray.indexBuffer =
        context->mesh_triangles.ptr + static_cast<size_t>(offsets[mesh]) * 3 * sizeof(int);
    input.triangleArray.numIndexTriplets = counts[mesh];
    input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    input.triangleArray.indexStrideInBytes = 3 * sizeof(int);
    unsigned int flags = OPTIX_GEOMETRY_FLAG_NONE;
    input.triangleArray.flags = &flags;
    input.triangleArray.numSbtRecords = 1;
    build_gas(context, context->mesh_gases[mesh], input, stream, OPTIX_BUILD_OPERATION_BUILD);
    free_buffer(context->mesh_gases[mesh].temp);
    context->mesh_gases[mesh].temp_size = 0;
  }
}

void build_tlas(UnirayOptixContextImpl* context, CUstream stream,
                OptixBuildOperation operation) {
  if (!context->instances_per_env) return;
  for (unsigned int env = 0; env < context->num_envs; ++env) {
    OptixBuildInput input = {};
    input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    input.instanceArray.instances =
        context->instances.ptr + static_cast<size_t>(env) * context->instances_per_env *
                                     sizeof(OptixInstance);
    input.instanceArray.numInstances = context->instances_per_env;
    OptixAccelBuildOptions options = build_options(operation);
    Gas& gas = context->tlas[env];
    if (!gas.output.ptr) {
      OptixAccelBufferSizes sizes = {};
      check_optix(context,
                  optixAccelComputeMemoryUsage(context->optix, &options, &input, 1, &sizes),
                  "optixAccelComputeMemoryUsage TLAS");
      gas.output = allocate(context, sizes.outputSizeInBytes);
      gas.temp_size = std::max(sizes.tempSizeInBytes, sizes.tempUpdateSizeInBytes);
      context->tlas_temp_size = std::max(context->tlas_temp_size, gas.temp_size);
    }
  }
  if (!context->tlas_temp.ptr)
    context->tlas_temp = allocate(context, context->tlas_temp_size);
  for (unsigned int env = 0; env < context->num_envs; ++env) {
    OptixBuildInput input = {};
    input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    input.instanceArray.instances =
        context->instances.ptr + static_cast<size_t>(env) * context->instances_per_env *
                                     sizeof(OptixInstance);
    input.instanceArray.numInstances = context->instances_per_env;
    OptixAccelBuildOptions options = build_options(operation);
    Gas& gas = context->tlas[env];
    check_optix(context,
                optixAccelBuild(context->optix, stream, &options, &input, 1,
                                context->tlas_temp.ptr, context->tlas_temp_size, gas.output.ptr,
                                gas.output.size, &gas.handle, nullptr, 0),
                "optixAccelBuild TLAS");
  }
  for (unsigned int env = 0; env < context->num_envs; ++env)
    context->tlas_handles_host[env] = context->tlas[env].handle;
  copy_device(context, context->tlas_handles, context->tlas_handles_host.data(),
              context->num_envs * sizeof(OptixTraversableHandle), stream);
}

void launch_instances(UnirayOptixContextImpl* context, CUstream stream,
                      const UnirayOptixPoseUpdate* update, bool identity) {
  if (!context->num_geoms) return;
  dim3 grid((context->num_geoms + 127) / 128, context->num_envs);
  update_instances_kernel<<<grid, 128, 0, stream>>>(
      reinterpret_cast<OptixInstance*>(context->instances.ptr),
      reinterpret_cast<float*>(context->geom_pos.ptr),
      reinterpret_cast<float*>(context->geom_mat.ptr),
      reinterpret_cast<const int*>(context->geom_types.ptr),
      reinterpret_cast<const int*>(context->geom_body_ids.ptr),
      reinterpret_cast<const float*>(context->geom_local_pos.ptr),
      reinterpret_cast<const float*>(context->geom_local_quat.ptr),
      reinterpret_cast<const unsigned char*>(context->geom_enabled.ptr),
      reinterpret_cast<const int*>(context->geom_mesh_ids.ptr),
      reinterpret_cast<const int*>(context->instance_slots.ptr),
      reinterpret_cast<const int*>(context->primitive_slots.ptr),
      reinterpret_cast<const OptixTraversableHandle*>(context->primitive_handles.ptr),
      reinterpret_cast<const OptixTraversableHandle*>(context->mesh_handles.ptr),
      static_cast<const float*>(identity ? nullptr : update->pos),
      static_cast<const float*>(identity ? nullptr : update->quat), update->pos_stride0,
      update->pos_stride1, update->quat_stride0, update->quat_stride1, context->num_bodies,
      context->num_geoms, context->instances_per_env, identity ? 1 : 0);
  check_cuda(context, cudaGetLastError(), "update_instances_kernel");
}

int materialize(UnirayOptixContextImpl* context, const UnirayOptixScene* scene, CUstream stream) {
  if (!scene) throw std::runtime_error("scene is null");
  clear_scene(context);
  context->num_bodies = scene->num_bodies;
  context->num_geoms = scene->num_geoms;
  context->num_meshes = scene->num_meshes;
  context->geom_types = upload(context, scene->geom_types);
  context->geom_sizes = upload(context, scene->geom_sizes);
  context->geom_mesh_ids = upload(context, scene->geom_mesh_ids);
  context->geom_body_ids = upload(context, scene->geom_body_ids);
  context->geom_local_pos = upload(context, scene->geom_local_pos);
  context->geom_local_quat = upload(context, scene->geom_local_quat);
  context->mesh_points = upload(context, scene->mesh_points);
  context->mesh_triangles = upload(context, scene->mesh_triangles);
  context->mesh_triangle_offsets = upload(context, scene->mesh_triangle_offsets);
  context->geom_enabled = allocate(context, static_cast<size_t>(context->num_envs) *
                                                context->num_geoms * sizeof(unsigned char));
  if (context->geom_enabled.ptr)
    check_cuda(context,
               cudaMemset(reinterpret_cast<void*>(context->geom_enabled.ptr), 1,
                          context->geom_enabled.size),
               "cudaMemset enabled");
  context->geom_pos = allocate(context, static_cast<size_t>(context->num_envs) *
                                            context->num_geoms * 3 * sizeof(float));
  context->geom_mat = allocate(context, static_cast<size_t>(context->num_envs) *
                                            context->num_geoms * 9 * sizeof(float));

  const int* types = static_cast<const int*>(scene->geom_types.data);
  std::vector<int> slots(context->num_geoms, -1);
  for (unsigned int geom = 0; geom < context->num_geoms; ++geom) {
    if (types[geom] != uniray::kPlane)
      slots[geom] = static_cast<int>(context->instances_per_env++);
  }
  context->instance_slots = upload(context, slots.data(), slots.size() * sizeof(int));
  unsigned int primitive_count = 0;
  std::vector<int> gas_slots(context->num_geoms, -1);
  for (unsigned int geom = 0; geom < context->num_geoms; ++geom) {
    if (types[geom] != uniray::kPlane && types[geom] != uniray::kMesh)
      gas_slots[geom] = static_cast<int>(primitive_count++);
  }
  context->primitive_gases.resize(primitive_count);
  context->primitive_slots = upload(context, gas_slots.data(), gas_slots.size() * sizeof(int));
  context->primitive_aabbs = allocate(context, primitive_count * sizeof(OptixAabb));
  context->instances = allocate(context, static_cast<size_t>(context->num_envs) *
                                             context->instances_per_env * sizeof(OptixInstance));
  context->tlas_handles = allocate(context, context->num_envs * sizeof(OptixTraversableHandle));
  check_cuda(context,
             cudaMemset(reinterpret_cast<void*>(context->tlas_handles.ptr), 0,
                        context->tlas_handles.size),
             "cudaMemset TLAS handles");
  context->tlas.resize(context->num_envs);

  build_mesh_gases(context, scene, stream);
  std::vector<OptixTraversableHandle> mesh_handles(context->num_meshes);
  for (unsigned int mesh = 0; mesh < context->num_meshes; ++mesh)
    mesh_handles[mesh] = context->mesh_gases[mesh].handle;
  context->mesh_handles = upload(context, mesh_handles.data(),
                                 mesh_handles.size() * sizeof(OptixTraversableHandle));
  build_primitive_gases(context, stream, OPTIX_BUILD_OPERATION_BUILD);
  std::vector<OptixTraversableHandle> primitive_handles(primitive_count);
  for (size_t index = 0; index < primitive_count; ++index)
    primitive_handles[index] = context->primitive_gases[index].handle;
  context->primitive_handles = upload(context, primitive_handles.data(),
                                      primitive_handles.size() * sizeof(OptixTraversableHandle));
  std::vector<int32_t> allowed(context->num_geoms, 1);
  context->filters.push_back(upload(context, allowed.data(), allowed.size() * sizeof(int32_t)));
  UnirayOptixPoseUpdate identity = {};
  launch_instances(context, stream, &identity, true);
  context->tlas_handles_host.resize(context->num_envs);
  context->has_pose = false;
  build_tlas(context, stream, OPTIX_BUILD_OPERATION_BUILD);
  context->materialized = true;
  check_cuda(context, cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)),
             "materialize stream synchronization");
  return 0;
}

}  // namespace

struct UnirayOptixContext : UnirayOptixContextImpl {};

extern "C" uint32_t uniray_optix_abi_version(void) { return 0x000100; }

extern "C" const char* uniray_optix_last_error(UnirayOptixContext* context) {
  return context ? context->error.c_str() : creation_error.c_str();
}

extern "C" UnirayOptixContext* uniray_optix_create(uint32_t num_envs, uint32_t num_rays,
                                                    int device, const char* ptx) {
  UnirayOptixContext* context = nullptr;
  try {
    if (!ptx || !*ptx) throw std::runtime_error("OptiX PTX source is empty");
    context = new UnirayOptixContext();
    context->device = device;
    context->num_envs = num_envs;
    context->num_rays = num_rays;
    context->ptx = ptx;
    check_cuda(context, cudaSetDevice(device), "cudaSetDevice");
    initialize_pipeline(context);
    context->launch_params = allocate(context, sizeof(UnirayOptixParams));
    context->all_env_map = allocate(context, num_envs * sizeof(int));
    context->selected_env_map = allocate(context, num_envs * sizeof(int));
    context->env_seen = allocate(context, num_envs * sizeof(int));
    context->validation_error = allocate(context, sizeof(int));
    std::vector<int> identities(num_envs);
    for (uint32_t env = 0; env < num_envs; ++env) identities[env] = static_cast<int>(env);
    copy_device(context, context->all_env_map, identities.data(), identities.size() * sizeof(int),
                nullptr);
    check_cuda(context, cudaMemset(reinterpret_cast<void*>(context->env_seen.ptr), 0,
                                   context->env_seen.size),
               "cudaMemset environment seen");
    check_cuda(context, cudaMemset(reinterpret_cast<void*>(context->validation_error.ptr), 0,
                                   sizeof(int)),
               "cudaMemset validation error");
    return context;
  } catch (const std::exception& exception) {
    creation_error = exception.what();
    uniray_optix_destroy(context);
    return nullptr;
  }
}

extern "C" void uniray_optix_destroy(UnirayOptixContext* context) {
  if (!context) return;
  cudaSetDevice(context->device);
  clear_scene(context);
  for (DeviceBuffer* buffer :
       {&context->raygen_record, &context->miss_record, &context->hit_records,
        &context->launch_params, &context->all_env_map, &context->selected_env_map,
        &context->env_seen, &context->validation_error})
    free_buffer(*buffer);
  if (context->pipeline) optixPipelineDestroy(context->pipeline);
  for (OptixProgramGroup group : context->groups) optixProgramGroupDestroy(group);
  if (context->module) optixModuleDestroy(context->module);
  if (context->optix) optixDeviceContextDestroy(context->optix);
  delete context;
}

extern "C" int uniray_optix_materialize(UnirayOptixContext* context,
                                         const UnirayOptixScene* scene, void* stream) {
  try {
    if (!context) throw std::runtime_error("OptiX context is null");
    check_cuda(context, cudaSetDevice(context->device), "cudaSetDevice");
    return materialize(context, scene, reinterpret_cast<CUstream>(stream));
  } catch (const std::exception& exception) {
    if (context) context->error = exception.what();
    return -1;
  }
}

extern "C" int64_t uniray_optix_upload_filter(UnirayOptixContext* context, const void* data,
                                               size_t size, void* stream) {
  try {
    if (!context || !context->materialized) throw std::runtime_error("caster is not materialized");
    context->filters.push_back(upload(context, data, size));
    return static_cast<int64_t>(context->filters.size() - 1);
  } catch (const std::exception& exception) {
    if (context) context->error = exception.what();
    return -1;
  }
}

extern "C" int uniray_optix_update_pose(UnirayOptixContext* context,
                                         const UnirayOptixPoseUpdate* update, void* stream_value) {
  try {
    if (!context || !context->materialized || !update)
      throw std::runtime_error("caster is not materialized");
    CUstream stream = reinterpret_cast<CUstream>(stream_value);
    launch_instances(context, stream, update, false);
    context->last_pose = *update;
    context->has_pose = true;
    build_tlas(context, stream, OPTIX_BUILD_OPERATION_UPDATE);
    return 0;
  } catch (const std::exception& exception) {
    if (context) context->error = exception.what();
    return -1;
  }
}

extern "C" int uniray_optix_update_geometry(UnirayOptixContext* context,
                                             const UnirayOptixGeometryUpdate* update,
                                             void* stream_value) {
  try {
    if (!context || !context->materialized || !update)
      throw std::runtime_error("caster is not materialized");
    CUstream stream = reinterpret_cast<CUstream>(stream_value);
    if (context->num_geoms) {
      dim3 grid((context->num_geoms + 127) / 128, context->num_envs);
      update_geometry_kernel<<<grid, 128, 0, stream>>>(
          reinterpret_cast<float*>(context->geom_sizes.ptr),
          reinterpret_cast<float*>(context->geom_local_pos.ptr),
          reinterpret_cast<float*>(context->geom_local_quat.ptr),
          reinterpret_cast<unsigned char*>(context->geom_enabled.ptr),
          reinterpret_cast<int*>(context->geom_mesh_ids.ptr),
          static_cast<const float*>(update->sizes), static_cast<const float*>(update->local_pos),
          static_cast<const float*>(update->local_quat),
          static_cast<const unsigned char*>(update->enabled),
          static_cast<const int*>(update->mesh_ids), update->sizes_stride0, update->sizes_stride1,
          update->pos_stride0, update->pos_stride1, update->quat_stride0, update->quat_stride1,
          context->num_geoms);
      check_cuda(context, cudaGetLastError(), "update_geometry_kernel");
    }
    build_primitive_gases(context, stream, OPTIX_BUILD_OPERATION_UPDATE);
    UnirayOptixPoseUpdate identity = {};
    launch_instances(context, stream, context->has_pose ? &context->last_pose : &identity,
                     !context->has_pose);
    build_tlas(context, stream, OPTIX_BUILD_OPERATION_BUILD);
    return 0;
  } catch (const std::exception& exception) {
    if (context) context->error = exception.what();
    return -1;
  }
}

extern "C" int uniray_optix_trace(UnirayOptixContext* context,
                                   const UnirayOptixTraceRequest* request, void* stream_value) {
  try {
    if (!context || !context->materialized || !request)
      throw std::runtime_error("caster is not materialized");
    if (!request->rows) return 0;
    if (request->filter_index >= context->filters.size())
      throw std::runtime_error("invalid filter index");
    CUstream stream = reinterpret_cast<CUstream>(stream_value);
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const int* env_map = reinterpret_cast<const int*>(context->all_env_map.ptr);
    if (!request->all_envs) {
      check_cuda(context,
                 cudaMemsetAsync(reinterpret_cast<void*>(context->env_seen.ptr), 0,
                                 context->env_seen.size, cuda_stream),
                 "cudaMemsetAsync environment seen");
      validate_env_ids_kernel<<<(request->rows + 127) / 128, 128, 0, cuda_stream>>>(
          static_cast<const int64_t*>(request->env_ids),
          reinterpret_cast<int*>(context->env_seen.ptr),
          reinterpret_cast<int*>(context->selected_env_map.ptr),
          reinterpret_cast<int*>(context->validation_error.ptr), context->num_envs, request->rows);
      check_cuda(context, cudaGetLastError(), "validate_env_ids_kernel");
      env_map = reinterpret_cast<const int*>(context->selected_env_map.ptr);
    }
    UnirayOptixParams params = {};
    params.handles = reinterpret_cast<const OptixTraversableHandle*>(context->tlas_handles.ptr);
    params.env_map = env_map;
    params.geom_types = reinterpret_cast<const int*>(context->geom_types.ptr);
    params.geom_sizes = reinterpret_cast<const float*>(context->geom_sizes.ptr);
    params.geom_mesh_ids = reinterpret_cast<const int*>(context->geom_mesh_ids.ptr);
    params.geom_enabled = reinterpret_cast<const unsigned char*>(context->geom_enabled.ptr);
    params.geom_body_ids = reinterpret_cast<const int*>(context->geom_body_ids.ptr);
    params.geom_pos = reinterpret_cast<const float*>(context->geom_pos.ptr);
    params.geom_mat = reinterpret_cast<const float*>(context->geom_mat.ptr);
    params.geom_allowed =
        reinterpret_cast<const int*>(context->filters[request->filter_index].ptr);
    params.mesh_points = reinterpret_cast<const float*>(context->mesh_points.ptr);
    params.mesh_triangles = reinterpret_cast<const int*>(context->mesh_triangles.ptr);
    params.mesh_triangle_offsets =
        reinterpret_cast<const int*>(context->mesh_triangle_offsets.ptr);
    params.origins = static_cast<const float*>(request->origins);
    params.directions = static_cast<const float*>(request->directions);
    params.distances = static_cast<float*>(request->distances);
    params.hits = static_cast<unsigned char*>(request->hits);
    params.hit_geoms = static_cast<int*>(request->hit_geoms);
    params.hit_points = static_cast<float*>(request->hit_points);
    params.normals = static_cast<float*>(request->normals);
    params.body_ids = static_cast<int*>(request->body_ids);
    params.min_distance = request->min_distance;
    params.max_distance = request->max_distance;
    params.num_geoms = context->num_geoms;
    params.num_rays = context->num_rays;
    params.shared_rays = request->shared_rays;
    params.write_hit_point = request->write_hit_point;
    params.write_normal = request->write_normal;
    params.write_body_id = request->write_body_id;
    check_cuda(context,
               cudaMemcpyAsync(reinterpret_cast<void*>(context->launch_params.ptr), &params,
                               sizeof(params), cudaMemcpyHostToDevice, cuda_stream),
               "upload OptiX launch parameters");
    check_optix(context,
                optixLaunch(context->pipeline, stream, context->launch_params.ptr, sizeof(params),
                            &context->sbt, request->rows, context->num_rays, 1),
                "optixLaunch");
    return 0;
  } catch (const std::exception& exception) {
    if (context) context->error = exception.what();
    return -1;
  }
}

extern "C" int uniray_optix_synchronize(UnirayOptixContext* context, void* stream) {
  try {
    check_cuda(context,
               cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)),
               "cudaStreamSynchronize");
    return 0;
  } catch (const std::exception& exception) {
    if (context) context->error = exception.what();
    return -1;
  }
}

extern "C" int uniray_optix_take_validation_error(UnirayOptixContext* context, void* stream,
                                                   uint32_t* present) {
  try {
    if (!context || !present) throw std::runtime_error("invalid validation query");
    check_cuda(context,
               cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)),
               "validation stream synchronization");
    int marker = 0;
    check_cuda(context,
               cudaMemcpy(&marker, reinterpret_cast<void*>(context->validation_error.ptr),
                          sizeof(marker), cudaMemcpyDeviceToHost),
               "read validation marker");
    check_cuda(context,
               cudaMemset(reinterpret_cast<void*>(context->validation_error.ptr), 0,
                          sizeof(marker)),
               "clear validation marker");
    *present = marker != 0;
    return 0;
  } catch (const std::exception& exception) {
    if (context) context->error = exception.what();
    return -1;
  }
}
