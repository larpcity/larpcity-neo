// Host ray tracing (part of the port of larp-gpu rt.rs): the map of host
// structures.
//
// The host structures by name, in address order: a card address in a block
// for one the title allocates, a title address of streamed memory for a
// prebuilt one (the two never meet). A range of streamed memory taken back
// ends the prebuilt structures named in it (`released`); a block released,
// the structures in it.
//
// A top level's instance pass reads the bottom levels alive (`live`): the
// table of (name, card address) in name order, each entry's position copy
// offset, and what a top level built from the table holds (`Holds`: their
// buffers once each, their slab ranges and spans), so that nothing a top
// level's instances may name is released while it stands. The table is made
// again only after a bottom level changed.
//
// The buffers, slab leases, spans and pool ranges a record keeps are held
// type-erased (they are rt_blocks, rt_pool and sparse's).
//
// Not here: the builds that put records, and the rest of rt.rs.
#pragma once

#include <atomic>
#include <map>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::rt {

// A layer buffer the host builds of one call write their compacted sizes
// into, a qword a structure: mapped, 0 until the card has written it.
struct PostBuild {
  std::shared_ptr<void> resource;
  volatile u64* data = nullptr;
};
using PostSlot = std::pair<std::shared_ptr<PostBuild>, u32>;
// The qword of `slot` as the card wrote it; 0 until then.
[[nodiscard]] u64 qword(const PostSlot& slot) noexcept;

// What a top level holds of the bottom levels alive when it was built.
struct Holds {
  std::vector<std::shared_ptr<void>> buffers;
  std::vector<std::shared_ptr<void>> leases;
  std::vector<std::shared_ptr<void>> spans;
};

// The layer's record of a host structure.
struct Structure {
  // The buffer it lies in, and its address in it (or as a key: the buffer's
  // identity, for the holds).
  std::shared_ptr<void> resource;
  u64 gpu = 0;
  // The host's size of it.
  u64 size = 0;
  // Its range of a slab (a prebuilt structure); null for one the title
  // allocates.
  std::shared_ptr<void> lease;
  // One the title allocates in a reserved block: the span of its bytes, and
  // its chunks (first, count, of).
  std::shared_ptr<void> span;
  std::optional<std::tuple<u64, u32, u32>> chunks;
  bool top = false;
  bool updatable = false;
  // A top level: the bottom levels alive when it was built.
  std::shared_ptr<const Holds> holds;
  // A bottom level's copy of its positions, a top level's instance array,
  // and its pool offset (kNoCopy: none).
  std::shared_ptr<void> range;
  u32 range_at = kNoCopy;
  // A top level: the copies of the bottom levels alive when it was built.
  std::shared_ptr<const std::vector<std::shared_ptr<void>>> ranges;
  bool compactable = false;
  // Where the card writes the compacted size of the full build it stands on,
  // and of its newest update.
  std::optional<PostSlot> compacted;
  std::optional<PostSlot> updated;

  static constexpr u32 kNoCopy = 0xFFFF'FFFF;

  // The size a compaction copy recorded now compacts it to, if the card has
  // written it: its newest update's, else its full build's; not 0 and no more
  // than the structure.
  [[nodiscard]] std::optional<u64> compacted_size() const noexcept;
  // Its newest update's compacted size, written, is not its full build's.
  [[nodiscard]] bool resized() const noexcept;
};

// The bottom levels alive, as a top level's instance pass reads them.
struct Live {
  // (name, card address) pairs in name order.
  std::vector<u64> table;
  // Beside each entry, the pool offset of its copy (Structure::kNoCopy).
  std::vector<u32> offsets;
  std::shared_ptr<const Holds> holds;
  std::shared_ptr<const std::vector<std::shared_ptr<void>>> ranges;
};

struct MapHooks {
  // Host ray tracing was made.
  bool (*made)() = nullptr;
  // A structure ended: the heap slots that show it stop (and the reports'
  // records of it).
  void (*ended)(u64 at) = nullptr;
};
void set_map_hooks(const MapHooks& hooks) noexcept;

// Maps `s` at `at`.
void put(u64 at, Structure s);
// Takes the structure mapped at `at` out.
std::optional<Structure> gone(u64 at);
// The structures named in [at, at + len) taken out.
std::vector<std::pair<u64, Structure>> gone_in(u64 at, u64 len);
// Reads the structure at `at` under the map's lock.
template <typename F>
auto with_structure(u64 at, F&& f) -> decltype(f(static_cast<const Structure*>(nullptr)));
// The record at `at` ends, as the title gives the memory there back.
void end_at(u64 at);
// The structures named in [at, at + len) end (a block the title freed).
void end_in(u64 at, u64 len);
// The streaming allocator takes back [at, at + len): the prebuilt
// structures named in it end.
void released(u64 at, u64 len);
// The bottom levels alive now: the table made last while none changed since,
// else made here.
[[nodiscard]] std::shared_ptr<const Live> live();

// The post-build slots of the title's staging buffer: the last answer of each
// (the layer buffer holding the compacted size and its qword).
void answer_slot(u64 title_slot, PostSlot slot);
// The title copies 8 bytes from `from`: the answer, when `from` is a slot the
// host answered (the caller stores its qword at the copy's destination once
// the list has run, in place of the copy).
[[nodiscard]] std::optional<PostSlot> size_copied(u64 from, u64 len);

// The top levels' instance arrays by the structure's name (with their bytes),
// from their first build until the title gives the memory back.
void array_put(u64 name, std::shared_ptr<void> range, u64 len, u32 at = 0);
// The array for `name` holding at least `len` bytes, with its pool offset.
[[nodiscard]] std::optional<std::pair<std::shared_ptr<void>, u32>> array_with_offset(u64 name, u64 len);
// The array for `name` holding at least `len` bytes.
[[nodiscard]] std::shared_ptr<void> array_at(u64 name, u64 len);
// The title gives `len` bytes at `at` back: the arrays named there go.
void arrays_end(u64 at, u64 len);

struct MapCounts {
  usize structures = 0, tops = 0;
  u64 freed = 0, freed_other = 0, ended_with_memory = 0, ended_unleased = 0;
  u64 tables = 0, arrays_moved = 0, post_given = 0;
};
[[nodiscard]] MapCounts map_counts();

namespace detail {
std::shared_mutex& map_lock();
const std::map<u64, Structure>& map_for_read();
void reset_for_test();
}  // namespace detail

template <typename F>
auto with_structure(u64 at, F&& f) -> decltype(f(static_cast<const Structure*>(nullptr))) {
  std::shared_lock held(detail::map_lock());
  const auto& m = detail::map_for_read();
  const auto it = m.find(at);
  return f(it == m.end() ? nullptr : &it->second);
}

}  // namespace larp::gpu::rt
