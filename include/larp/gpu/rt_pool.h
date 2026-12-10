// Host ray tracing (part of the port of larp-gpu rt.rs): the memory the
// layer keeps for its structures.
//
// - Free runs of a range of bytes, taken first fit (`Runs`): the positions'
//   pool and each slab of prebuilt structures are one.
// - The positions' pool: a buffer (`LARP_RT_POSITIONS_MB`, 1 to 4095 MiB,
//   default 512) of ranges (`allocate`): a bottom level's copy of its
//   triangles' positions, or a top level's instance array. A range's bytes go
//   back to the pool when its last holder lets it go. In a reserved pool
//   (chunks of kPoolChunk) a range holds the span of its bytes: they are
//   mapped while it lives.
//   A copy: dword 0 the geometries G, dwords 1 to G the first triangle of
//   each geometry, dword G + 1 the triangles; from byte 4 (G + 2) 36 bytes a
//   triangle. An array: one dword an instance, the pool offset of the copy of
//   the bottom level it names, or kNone.
// - The prebuilt structures' slabs (`Lease`): buffers of kSlab bytes in the
//   structures' state, structures ranges of them on 256 bytes; a structure
//   over kSlabOwn gets a slab of its own. A slab whose last range is given
//   back is let go once the submissions in flight have run (retire).
//
// Not here: the rest of rt.rs (see rt_describe.h).
#pragma once

#include <d3d12.h>

#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string_view>

#include "larp/core/base.h"
#include "larp/shader/emit/sites.h"

namespace larp::gpu::rt {

inline constexpr u64 kPoolMb = 512;
inline constexpr u64 kPoolChunk = u64{1} << 20;
inline constexpr u64 kBlockChunk = u64{64} << 10;
inline constexpr u64 kSlab = u64{4} << 20;
inline constexpr u64 kSlabOwn = kSlab / 2;
// An instance array's dword for an instance whose bottom level has no copy.
inline constexpr u32 kNone = 0xFFFF'FFFF;
// The root UAV u<kSlotPool> space1 of a replacement that declares positions:
// the pool, read only.
inline constexpr u8 kSlotPool = 254;
// The root UAV u<kSlotInstances + k> space1: the instance array of the top
// level bound at t<kSlotRtas + k>.
inline constexpr u8 kSlotInstances = shader::emit::sites::kSlotRtas;

// The structure view whose instance array root UAV `slot` is.
[[nodiscard]] constexpr std::optional<usize> instances_view(u8 slot) noexcept {
  if (slot < kSlotInstances) return std::nullopt;
  const u8 k = static_cast<u8>(slot - kSlotInstances);
  return k < shader::emit::sites::kRtasViews ? std::optional<usize>(k) : std::nullopt;
}
// Whether root UAV `slot` is one of the positions'.
[[nodiscard]] constexpr bool is_positions_slot(u8 slot) noexcept {
  return slot == kSlotPool || instances_view(slot).has_value();
}
// The pool's bytes for LARP_RT_POSITIONS_MB's value (none: unset).
[[nodiscard]] u64 pool_bytes_from(std::optional<std::string_view> value);

// The triangles of a geometry as the host builds it.
[[nodiscard]] u32 triangles_of(const D3D12_RAYTRACING_GEOMETRY_DESC& d) noexcept;
// The bytes of a copy of `geometries`, and their triangles.
[[nodiscard]] std::pair<u64, u64> copy_len(std::span<const D3D12_RAYTRACING_GEOMETRY_DESC> geometries) noexcept;

// Free runs of a range of bytes, taken first fit: offset to length.
class Runs {
 public:
  explicit Runs(u64 len) { free_.emplace(0, len); }
  // The first free run of `len` bytes.
  [[nodiscard]] std::optional<u64> take(u64 len);
  // `len` bytes at `at` free again, joined with the free runs beside them.
  void give(u64 at, u64 len);
  [[nodiscard]] const std::map<u64, u64>& runs() const noexcept { return free_; }

 private:
  std::map<u64, u64> free_;
};

// A buffer of the layer's.
struct Buffer {
  std::shared_ptr<void> resource;
  u64 gpu = 0;
};

// What the pool and the slabs take from the host and the reserved buffers.
struct PoolHooks {
  // sparse's span(at, len) of the reserved pool (null result: no memory).
  std::shared_ptr<void> (*span)(const std::shared_ptr<void>& sparse, u64 at, u64 len) = nullptr;
  // A structure buffer of `size` bytes, whole (structure_buffer(.., false)).
  std::optional<Buffer> (*slab_buffer)(u64 size) = nullptr;
  // host::retire: let go once the submissions in flight have run.
  void (*retire)(std::shared_ptr<void> resource) = nullptr;
};
void set_pool_hooks(const PoolHooks& hooks) noexcept;

// A range of the pool.
struct Range {
  u64 at = 0;
  u64 len = 0;
  // A copy's triangles; 0 for an array.
  u64 triangles = 0;
  bool array = false;
  // Its bytes' memory in a reserved pool.
  std::shared_ptr<void> span;
};
using RangeRef = std::shared_ptr<const Range>;

// The pool made: `size` bytes, reserved (`sparse`) or whole (null).
void open_pool(u64 size, std::shared_ptr<void> sparse);
// A range of `len` bytes (on 16), none when the pool has no room (or, in a
// reserved pool, no memory for its chunks).
[[nodiscard]] RangeRef allocate(u64 len, u64 triangles, bool array);

struct PoolCounts {
  u64 size = 0, used = 0, most = 0;
  u64 copies = 0, copy_bytes = 0, triangles = 0;
  u64 arrays = 0, array_bytes = 0;
  u64 refused = 0, arrays_refused = 0;
};
[[nodiscard]] PoolCounts pool_counts();

// A structure's range of a slab: its bytes are free again when it is dropped.
class Lease {
 public:
  // A range for a structure of `size` bytes: in the first slab with room,
  // else a new one; over kSlabOwn bytes, a slab of its own. None when no
  // buffer could be made.
  [[nodiscard]] static std::unique_ptr<Lease> take(u64 size);
  ~Lease();
  Lease(const Lease&) = delete;
  Lease& operator=(const Lease&) = delete;

  [[nodiscard]] u64 gpu() const noexcept { return gpu_; }
  [[nodiscard]] u64 len() const noexcept { return len_; }
  [[nodiscard]] const std::shared_ptr<void>& resource() const noexcept { return resource_; }

 private:
  Lease(u64 slab, u64 at, u64 len, std::shared_ptr<void> resource, u64 gpu)
      : slab_(slab), at_(at), len_(len), resource_(std::move(resource)), gpu_(gpu) {}
  u64 slab_, at_, len_;
  std::shared_ptr<void> resource_;
  u64 gpu_;
};

struct SlabCounts {
  u64 leases = 0, leased = 0;
  usize slabs = 0;
  u64 bytes = 0;
  usize own = 0;
  u64 made = 0, released = 0;
};
[[nodiscard]] SlabCounts slab_counts();

namespace detail {
void reset_for_test();
}  // namespace detail

}  // namespace larp::gpu::rt
