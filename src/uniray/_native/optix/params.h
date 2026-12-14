#pragma once

#include <optix.h>

struct UnirayOptixParams {
  const OptixTraversableHandle* handles;
  const int* env_map;
  const int* geom_types;
  const float* geom_sizes;
  const int* geom_mesh_ids;
  const unsigned char* geom_enabled;
  const int* geom_body_ids;
  const float* geom_pos;
  const float* geom_mat;
  const int* geom_allowed;
  const float* mesh_points;
  const int* mesh_triangles;
  const int* mesh_triangle_offsets;
  const float* origins;
  const float* directions;
  float* distances;
  unsigned char* hits;
  int* hit_geoms;
  float* hit_points;
  float* normals;
  int* body_ids;
  float min_distance;
  float max_distance;
  unsigned int num_geoms;
  unsigned int num_rays;
  unsigned int shared_rays;
  unsigned int write_hit_point;
  unsigned int write_normal;
  unsigned int write_body_id;
};
