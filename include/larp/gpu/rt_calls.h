// Host ray tracing (part of the port of larp-gpu rt.rs): the jobs of the
// title's build and rehydrate calls, read from their descriptions.
//
// - A build call (`BuildRaytracingAccelerationStructureBatched2X(list,
//   count, descs)`): descriptions of 80 bytes (the destination at +0, the
//   inputs at +8, the scratch at +0x28, the post-build asks at +0x30). Each
//   structure is built at its destination, in the block of the title's
//   structure memory it lies in, when its host size fits the range the title
//   gave it (an update where an updatable structure of its level stands needs
//   that one's bytes, else a full build's), with the scratch the title gave
//   it: each build's range ends where the next of the call begins.
// - A rehydrate call: descriptions of 48 bytes (the destination at +0, the
//   inputs at +8), never an update; rehydrates at an address where a
//   structure stands are counted.
//
// At most 4096 descriptions a call; one with no destination is skipped.
//
// Not here: recording the jobs, and the rest of rt.rs.
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/rt_jobs.h"

namespace larp::gpu::rt {

inline constexpr u32 kMostDescs = 4096;
inline constexpr u64 kBuildDesc = 80;
inline constexpr u64 kRehydrateDesc = 48;

// Where a build is made (rt_blocks' placed): its block, and in a reserved
// block the span of its destination's bytes.
struct Placement {
  std::shared_ptr<void> block;
  std::shared_ptr<void> span;
};

struct BuildCall {
  ReadTitle read;
  PrebuildInfo info;
  u64 stand_in = 0;
  // The size of the updatable structure of that level standing at `dest`.
  std::function<std::optional<u64>(u64 dest, bool top)> standing;
  // rt_blocks' placed(dest, need, what); none: refused.
  std::function<std::optional<Placement>(u64 dest, u64 need, std::string_view what)> placed;
  // rt_scratch's title_scratch(dest, at, all): (host address, bytes); none: refused.
  std::function<std::optional<std::pair<u64, u64>>(u64 dest, u64 at, std::span<const u64> all)> title_scratch;
};

struct CallJob {
  Job job;
  Placement placement;
  // The bytes the span was taken for.
  u64 need = 0;
  std::pair<u64, u64> scratch;
};

// The jobs of a build call of `count` descriptions at `descs`; the host
// copies they use into `copies`.
[[nodiscard]] std::vector<CallJob> build_call(const BuildCall& call, u32 count, u64 descs,
                                              std::vector<CopyUse>& copies);

struct RehydrateCall {
  ReadTitle read;
  PrebuildInfo info;
  u64 stand_in = 0;
  // A structure stands at `dest`.
  std::function<bool(u64 dest)> stands;
};

// The jobs of a rehydrate call of `count` descriptions at `descs`.
[[nodiscard]] std::vector<Job> rehydrate_call(const RehydrateCall& call, u32 count, u64 descs,
                                              std::vector<CopyUse>& copies);

struct CallCounts {
  u64 builds = 0;
  u64 rehydrates = 0;
  u64 rehydrate_over = 0;
};
[[nodiscard]] CallCounts call_counts();

namespace detail {
void reset_calls_for_test();
}  // namespace detail

}  // namespace larp::gpu::rt
