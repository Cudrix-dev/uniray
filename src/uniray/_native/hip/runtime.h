#pragma once

// HIPRTC argument and storage layouts shared with backends/hip/native.py.
#include "uniray/geometry.h"

namespace uniray {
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

static_assert(sizeof(TensorLayout3) == 16 && sizeof(TraceParams) == 40,
              "HIP launch parameter layout mismatch");

struct alignas(16) MeshNode {
  Vec3 lower;
  int primitive;
  Vec3 upper;
  int escape;
};
static_assert(sizeof(MeshNode) == 32, "MeshNode layout mismatch");

}  // namespace uniray
