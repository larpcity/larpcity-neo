// Host ray tracing (part of the port of larp-gpu rt.rs): the dispatches of
// the layer's position passes, as the recording sets them.
//
// - `copy_dispatches`: a bottom level's copy of its triangles' positions
//   (kTriangles), one dispatch a geometry, from the geometry descriptions as
//   the build takes them, into its range of the pool. A buffer a geometry has
//   not is bound as a view nothing reads (its vertices', or the pool's).
// - `instance_dispatch`: a top level's instances with host addresses
//   (kInstances), the table of (title, host) pairs and the copies' offsets
//   beside it.
// - `pool_copy_dispatch`: a range of the pool copied to another (kCopy), for
//   a structure copy.
//
// Groups are at most kMostGroups; the threads step by those dispatched.
//
// Not here: recording them, and the rest of rt.rs.
#pragma once

#include <d3d12.h>

#include <array>
#include <span>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::rt {

inline constexpr u32 kMostGroups = 65535;

// A root view's address on 16 bytes, and its bias.
struct Aligned {
  u64 at = 0;
  u32 bias = 0;
};
[[nodiscard]] constexpr Aligned aligned(u64 a) noexcept { return {a & ~u64{15}, static_cast<u32>(a & 15)}; }

struct TrianglesDispatch {
  std::array<u32, 16> constants{};
  Aligned vb, ib, tf;
  u64 out = 0;
  u32 groups = 0;
};
// The dispatches of a copy of `geometries` into the pool range at
// `pool_gpu + range_at`; `triangles` the copy's total.
[[nodiscard]] std::vector<TrianglesDispatch> copy_dispatches(std::span<const D3D12_RAYTRACING_GEOMETRY_DESC> geometries,
                                                             u64 pool_gpu, u64 range_at, u64& triangles);

struct InstancesDispatch {
  std::array<u32, 4> constants{};
  // The instance descriptions' view (on 16, the bias in the constants).
  u64 source = 0;
  u32 groups = 0;
};
// A top level of `count` instances at `source` (its host address on 16 and
// bias), reading a table of `entries` (title, host) pairs.
[[nodiscard]] InstancesDispatch instance_dispatch(u32 count, usize entries, u64 source, u32 bias) noexcept;

struct PoolCopyDispatch {
  std::array<u32, 4> constants{};
  u32 groups = 0;
};
// `len` bytes of the pool from offset `from` to `to`.
[[nodiscard]] PoolCopyDispatch pool_copy_dispatch(u32 from, u32 to, u64 len) noexcept;

}  // namespace larp::gpu::rt
