// Host ray tracing (part of the port of larp-gpu rt.rs): the title's
// structure memory.
//
// A block of structure memory the title asks for (xmem_alloc_wc_256_or_break)
// is a host buffer in the structures' state, named by its card address from
// then on. It is a reserved buffer (chunks of kBlockChunk) mapped where
// structures lie (`placed`): the title sizes the arena's block for all it may
// hold and a top level's for its capacity, not its instance count. Where a
// reserved buffer cannot be made the block is made whole; where no buffer can
// be made the title's own function makes it in title memory, in which no
// structure is built.
//
// A structure buffer's card range never meets streamed memory's address range
// (pager::meets_window): one that does is kept aside until another is made,
// then released, so the next is not the same range again (at most
// kAsideMost). So no name is both a structure's and a prebuilt one's.
//
// Not here: the map of structures (whose records end through the hooks), the
// builds, and the rest of rt.rs (see rt_describe.h).
#pragma once

#include <memory>
#include <optional>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::rt {

inline constexpr usize kAsideMost = 16;

// A buffer made for structures: the resource (a reserved buffer's, or a whole
// one), the reserved buffer (null for a whole one), its card address and bytes.
struct StructureBuffer {
  std::shared_ptr<void> resource;
  std::shared_ptr<void> sparse;
  u64 gpu = 0;
  u64 width = 0;
};

struct BlocksHooks {
  // Host ray tracing is ready (ready()) / was made at all (made()).
  bool (*ready)() = nullptr;
  bool (*made)() = nullptr;
  // A buffer of `size` bytes in the structures' state: reserved where
  // `reserved` and one can be made, else whole; none when none can be made.
  std::optional<StructureBuffer> (*make)(u64 size, bool reserved) = nullptr;
  // pager::meets_window.
  bool (*meets_window)(u64 gpu, u64 width) = nullptr;
  // bvh: the arena holds `at`; the arena's size entry for `at`.
  bool (*in_arena)(u64 at) = nullptr;
  u64 (*handed_out)(u64 at) = nullptr;
  // The map: the record at `at` ends; the records named in [at, at + len)
  // end; the instance arrays in [at, at + len) end.
  void (*end_at)(u64 at) = nullptr;
  void (*end_in)(u64 at, u64 len) = nullptr;
  void (*arrays_end)(u64 at, u64 len) = nullptr;
  // sparse's span(at, len) of a reserved buffer (null: no memory).
  std::shared_ptr<void> (*span)(const std::shared_ptr<void>& sparse, u64 at, u64 len) = nullptr;
  // host::retire of a block's buffer and reserved buffer.
  void (*retire)(std::shared_ptr<void> resource, std::shared_ptr<void> sparse) = nullptr;
};
void set_blocks_hooks(const BlocksHooks& hooks) noexcept;

// A buffer whose card range does not meet streamed memory's; none when none
// could be made, or every one tried met it. `what`: for the line.
[[nodiscard]] std::optional<StructureBuffer> structure_buffer(u64 size, std::string_view what, bool reserved);

// In place of xmem_alloc_wc_256_or_break(size): the card address of a block
// of ours; the title's function (`title`) where host ray tracing is not ready
// or no buffer could be made.
using TitleAlloc = u64 (*)(void* ctx, u64 size);
[[nodiscard]] u64 block(u64 size, TitleAlloc title, void* ctx);

// In place of xmem_free_bvh(at): true when the title's own function runs
// after (a range of its arena, a block it made, anything else); false for a
// block of ours, whose records end and whose buffer is retired.
[[nodiscard]] bool freed(u64 at);

// Where a build or copy at `dest` goes: its block's buffer when the host's
// size `need` fits the range the title gave it, with the span of its `need`
// bytes in a reserved block. Else refused, counted, and the record at `dest`
// ends. `what`: the kind of call, for the line.
struct Placed {
  std::shared_ptr<void> resource;
  std::shared_ptr<void> span;
};
[[nodiscard]] std::optional<Placed> placed(u64 dest, u64 need, std::string_view what);

// Streamed memory's range was reserved: blocks made before it that meet it
// (counted and said; none is expected).
u64 window_opened(u64 base, u64 len);

struct BlockCounts {
  u64 arena_blocks = 0, arena_bytes = 0, other_blocks = 0, other_bytes = 0;
  u64 made = 0, released = 0, title = 0;
  u64 larger = 0, unplaced = 0, freed_neither = 0, aside = 0, met_at_open = 0;
};
[[nodiscard]] BlockCounts block_counts();

namespace detail {
void reset_for_test();
}  // namespace detail

}  // namespace larp::gpu::rt
