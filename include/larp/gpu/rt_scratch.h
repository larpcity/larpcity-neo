// Host ray tracing (part of the port of larp-gpu rt.rs): what a build takes
// besides its destination: the scratch the title gave it, and a top level's
// instance array.
//
// - `title_scratch`: the title's builder hands each build of a batch the next
//   range of its scratch buffer, on 256 bytes, of the size its prebuild
//   returned (the host's). The build's scratch is that range's host copy:
//   the title's buffer is memory the card owns, whose copy nothing copies in
//   or out; its bytes run to the next build's range in the same call or to
//   the buffer's end. Refused (counted; the record at the destination ends)
//   when the description names no scratch, the address is in no memory the
//   card owns, or its host address is not on 256 bytes.
// - `instance_array`: one for the structure's name, at one place from its
//   first build on: a list recorded before a build and run after it traces
//   the new structure, so the array it bound must be the one that build
//   writes. It is made for the most instances the title asked a top-level
//   size for that fits the range it gave the structure (its capacity), and
//   no fewer than this build's; a build of more gets a new one (counted as
//   moved: must be 0). None when the pool has no room: the top level gets no
//   host structure.
//
// Not here: the recording of builds, and the rest of rt.rs.
#pragma once

#include <memory>
#include <optional>
#include <span>
#include <utility>

#include "larp/core/base.h"

namespace larp::gpu::rt {

struct ScratchHooks {
  // shadow::find(at, 1): its host address of `at`, the bytes left in it, and
  // whether the card owns the memory; none when no copy holds `at`.
  struct Found {
    std::shared_ptr<void> copy;
    u64 gpu = 0;
    u64 left = 0;
    bool owned = false;
  };
  std::optional<Found> (*find)(u64 at) = nullptr;
  // rt_blocks' range_at(dest): the range the title gave the structure.
  u64 (*given)(u64 dest) = nullptr;
  // rt_describe's top_asks: the most instances asked for a top-level size of
  // at most `given` bytes.
  u32 (*most_asked)(u64 given) = nullptr;
  // rt_pool's allocate(len, 0, true): an instance array (kept, its pool offset).
  std::optional<std::pair<std::shared_ptr<void>, u32>> (*allocate)(u64 len) = nullptr;
};
void set_scratch_hooks(const ScratchHooks& hooks) noexcept;

// The scratch the title gave the build of the structure at `dest`: its
// address `at`, with `all` the call's scratch addresses. The host address and
// bytes; the copy (to bring up to date on the list) in `copy`.
struct Scratch {
  u64 gpu = 0;
  u64 len = 0;
  std::shared_ptr<void> copy;
};
[[nodiscard]] std::optional<Scratch> title_scratch(u64 dest, u64 at, std::span<const u64> all);

// The instance array of the top level at `dest` built with `count`
// instances: its pool range (kept) and offset; none when the pool has no
// room (the structure there is lost).
[[nodiscard]] std::optional<std::pair<std::shared_ptr<void>, u32>> instance_array(u64 dest, u32 count);

struct ScratchCounts {
  u64 none = 0, not_owned = 0, unaligned = 0;
};
[[nodiscard]] ScratchCounts scratch_counts();

namespace detail {
void reset_scratch_for_test();
}  // namespace detail

}  // namespace larp::gpu::rt
