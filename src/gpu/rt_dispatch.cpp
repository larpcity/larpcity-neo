// larp-gpu rt.rs: the dispatches of the position passes (see rt_dispatch.h).
#include "larp/gpu/rt_dispatch.h"

#include <algorithm>

namespace larp::gpu::rt {
namespace {

u32 groups_of(u64 items) noexcept {
  return static_cast<u32>(std::clamp<u64>((items + 63) / 64, 1, kMostGroups));
}

// The triangles of a geometry as the host builds it.
u32 geometry_triangles(const D3D12_RAYTRACING_GEOMETRY_DESC& d) noexcept {
  const auto& t = d.Triangles;
  if (t.VertexCount == 0 || t.VertexBuffer.StartAddress == 0) return 0;
  return t.IndexFormat == DXGI_FORMAT_UNKNOWN ? t.VertexCount / 3 : t.IndexCount / 3;
}

}  // namespace

std::vector<TrianglesDispatch> copy_dispatches(std::span<const D3D12_RAYTRACING_GEOMETRY_DESC> geometries,
                                               u64 pool_gpu, u64 range_at, u64& triangles) {
  std::vector<TrianglesDispatch> out;
  const u32 count = static_cast<u32>(geometries.size());
  u32 first = 0;
  for (u32 g = 0; g < count; ++g) {
    const auto& t = geometries[g].Triangles;
    const u32 n = geometry_triangles(geometries[g]);
    const u32 index_size = t.IndexFormat == DXGI_FORMAT_R16_UINT ? 2 : t.IndexFormat == DXGI_FORMAT_R32_UINT ? 4 : 0;
    // (a view nothing reads, where a geometry has no such buffer)
    const u64 any = t.VertexBuffer.StartAddress != 0 ? t.VertexBuffer.StartAddress : pool_gpu;
    TrianglesDispatch d;
    d.vb = aligned(any);
    d.ib = aligned(index_size != 0 && t.IndexBuffer != 0 ? t.IndexBuffer : any);
    d.tf = aligned(t.Transform3x4 != 0 ? t.Transform3x4 : any);
    d.groups = groups_of(n);
    d.constants = {n,
                   first,
                   g,
                   count,
                   static_cast<u32>(t.VertexFormat),
                   static_cast<u32>(t.VertexBuffer.StrideInBytes),
                   t.VertexCount,
                   d.vb.bias,
                   index_size,
                   d.ib.bias,
                   t.Transform3x4 != 0 ? 1u : 0u,
                   d.tf.bias,
                   d.groups * 64,
                   0,
                   0,
                   0};
    d.out = pool_gpu + range_at;
    out.push_back(d);
    first += n;
  }
  triangles = first;
  return out;
}

InstancesDispatch instance_dispatch(u32 count, usize entries, u64 source, u32 bias) noexcept {
  InstancesDispatch d;
  d.constants = {count, static_cast<u32>(entries), bias, 0};
  d.source = source - bias;
  d.groups = (count + 63) / 64;
  return d;
}

PoolCopyDispatch pool_copy_dispatch(u32 from, u32 to, u64 len) noexcept {
  PoolCopyDispatch d;
  const u32 quads = static_cast<u32>(len / 16);
  d.groups = groups_of(quads);
  d.constants = {from, to, quads, d.groups * 64};
  return d;
}

}  // namespace larp::gpu::rt
