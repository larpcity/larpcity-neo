// Host ray tracing (part of the port of larp-gpu rt.rs): the first steps of
// recording a call's jobs, before the builds.
//
// - `place_transforms`: the jobs' transforms go in the list's upload memory,
//   48 bytes each (on 16, as D3D12 asks), and their geometries'
//   Transform3x4 point there. Without upload memory the jobs that have
//   transforms are taken out and their structures lose any host structure.
// - `plan_decodes`: the decoded indices (rt_describe's decoded_indices a
//   buffer) and positions (12 bytes a vertex, on 256) of the call share one
//   buffer: each decode's dispatch (its constants, source, destination and
//   groups), and the geometries' index and vertex buffers pointed at their
//   decoded bytes. Without that buffer the jobs that need a decode are taken
//   out and lose their structures.
//
// Not here: the instance pass, the builds, compaction and the rest of rt.rs.
#pragma once

#include <array>
#include <optional>
#include <vector>

#include "larp/gpu/rt_jobs.h"

namespace larp::gpu::rt {

// Upload memory of a list: its host address and its mapping.
struct Upload {
  u64 gpu = 0;
  u8* data = nullptr;
};

// The structure at `dest` loses its host structure.
using Lost = void (*)(u64 dest);

// Puts the jobs' transforms in `upload` (48 bytes each; none: the jobs with
// transforms are taken out, `lost`). The bytes of upload memory it takes.
[[nodiscard]] u64 transform_bytes(const std::vector<Job>& jobs) noexcept;
void place_transforms(std::vector<Job>& jobs, std::optional<Upload> upload, Lost lost);

// One dispatch of a decode pass.
struct DecodeDispatch {
  bool positions = false;  // kPositions, else kDecode
  std::array<u32, 4> constants{};
  u64 source = 0;
  u64 dest = 0;
  u32 groups = 0;
};
// The bytes of the call's decoded buffer.
[[nodiscard]] u64 decoded_bytes(const std::vector<Job>& jobs) noexcept;
// The dispatches for a decoded buffer at `base` (none: the jobs that need a
// decode are taken out, `lost`), the geometries pointed at their bytes;
// packed indices first, then positions.
[[nodiscard]] std::vector<DecodeDispatch> plan_decodes(std::vector<Job>& jobs, std::optional<u64> base, Lost lost);

struct PlanCounts {
  u64 transforms = 0, decoded = 0, positions = 0, position_vertices = 0, no_memory = 0;
};
[[nodiscard]] PlanCounts plan_counts();

namespace detail {
void reset_plan_for_test();
}  // namespace detail

}  // namespace larp::gpu::rt
