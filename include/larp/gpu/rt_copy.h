// Host ray tracing (part of the port of larp-gpu rt.rs): the title's
// structure copies (CopyRaytracingAccelerationStructure).
//
// A copy in the compacting mode of a source built with ALLOW_COMPACTION whose
// compacted size the card has written compacts the host structure to that
// size; any other copy is a clone, counted by why. The copy is made at its
// destination, in its block, when its size fits the range the title gave it.
// A compacted structure takes updates as its source did and is not compacted
// again; a clone keeps the source's flags and compacted sizes. The source's
// positions (a bottom level's copy, a top level's instance array) are copied
// to the destination's own range where it holds them, else a new one; a top
// level with no room for its array gets no host structure.
//
// Not here: the recording itself (on the title list's host list: the copy,
// the positions' copy pass, the barriers), which goes through CopyHooks.
#pragma once

#include <memory>
#include <optional>
#include <string_view>

#include "larp/core/base.h"
#include "larp/gpu/rt_map.h"

namespace larp::gpu::rt {

// D3D12's copy modes the title uses.
inline constexpr u32 kCopyClone = 0;
inline constexpr u32 kCopyCompact = 1;

// A range of the positions' pool (rt_pool's allocate), type-erased.
struct PoolRange {
  std::shared_ptr<void> keep;
  u32 at = 0;
  u64 len = 0;
};

// What a copy records on the host list.
struct CopyRecording {
  u64 dest_gpu = 0;
  std::shared_ptr<void> dest_resource;
  u64 source_gpu = 0;
  std::shared_ptr<void> source_resource;
  bool compact = false;
  // The positions copied (pool offsets, the source's bytes), if any.
  std::optional<std::pair<u32, u32>> positions;
  u64 positions_len = 0;
  // Kept by the list.
  std::shared_ptr<void> source_span, dest_span;
};

struct CopyHooks {
  // Host ray tracing is ready.
  bool (*ready)() = nullptr;
  // rt_blocks' placed(dest, need, what): the block's buffer and the span.
  struct Placed {
    std::shared_ptr<void> resource;
    std::shared_ptr<void> span;
  };
  std::optional<Placed> (*placed)(u64 dest, u64 need, std::string_view what) = nullptr;
  // rt_pool's allocate(len, triangles, array).
  std::optional<PoolRange> (*allocate)(u64 len, u64 triangles, bool array) = nullptr;
  // Records the copy on the host list of the title's list `list`: false when
  // it is not recording (counted).
  bool (*record)(usize list, const CopyRecording& recording) = nullptr;
};
void set_copy_hooks(const CopyHooks& hooks) noexcept;

// What a copy of `from` makes: whether it compacts (the compacted size), and
// its size. Counts a compaction of an unflagged or unwritten source.
struct CopySize {
  std::optional<u64> compact;
  u64 size = 0;
};
[[nodiscard]] CopySize copy_size(const Structure& from, u32 mode);

// The record of the destination of a copy of `from`.
[[nodiscard]] Structure copied_record(const Structure& from, const CopySize& sized, std::shared_ptr<void> resource,
                                      u64 gpu, std::shared_ptr<void> span);

// In place of the DLL's CopyRaytracingAccelerationStructure(list, dest,
// source, mode).
void copied(usize list, u64 dest, u64 source, u32 mode);

struct CopyCounts {
  u64 calls = 0, copies = 0, other_mode = 0, without = 0, no_list = 0;
  u64 compacted = 0, compacted_from = 0, compacted_to = 0, unflagged = 0, unread = 0;
  u64 positions_copied = 0;
};
[[nodiscard]] CopyCounts copy_counts();

namespace detail {
void reset_copy_for_test();
}  // namespace detail

}  // namespace larp::gpu::rt
