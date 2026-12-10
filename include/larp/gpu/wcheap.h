// The title's write-combined heap (port of larp-gpu wcheap.rs): a buffer
// there is final from the end of a write of the title's to the next one. The
// mechanism is finals (Class::WcHeap); this module holds what the title's
// calls say.
//
// What the title says. A buffer lies in the heap when its creator's cpu_kind
// (mem_flags & 3) is 0 or 1 and gbuf_create_resource allocated its memory
// (mem_flags bit 2 says so). Every CPU write to such a buffer is inside a
// window that ends at tex_unlock: a gbuf_ring_lock_write or tex_lock window,
// or the initial-data copy inside gbuf_create_resource. The unlock carries the
// whole locked range. A buffer's memory goes back to the heap through
// gbuf_release_parts, which names it.
//
// What is done with it. The front end detours those functions. A write lock
// opened over the heap ends what is final there and is noted open (locked);
// its unlock (unlocking) makes the locked part of the buffer final with a new
// generation, if the lock was seen open, it was a write lock (mode 2) and this
// was its last opener. A creation with initial data makes the buffer final
// (created); one without, and a release (released), end what is final there.
//
// Buffers the GPU writes. A buffer gbuf_create_resource allocates in the heap
// with the unordered-access bind (0x80) or a copy-destination bind (0x104,
// 0x108), that is not a readback ring and not a ring member (made inside
// gbuf_ring_fill), is the GPU's from its creation to its release
// (regions::take): its host copy is a buffer in the card's memory that
// nothing refreshes, snapshots, compares or writes back. So are the members
// with that bind of the rings made inside taken_rings_making's functions. The
// members of the rings made inside object_rings_making's functions are buffer
// objects of bufobj's class, their copy-destination bind notwithstanding. A
// buffer is taken where the layer registers its resource, inside the title's
// creation (creating at its entry, registering from the shadow table), so no
// copy or view of it is made before. Readback objects (the readback mark and a
// GPU-write bind, in either heap) are taken the same way and handed to
// copyback's readbacks.
//
// Not ported: the diagnostics (the registry of the heap's buffers, the
// counts, the refresh classes, the final check and the frame lines; the ring
// watch is a no-op without them).
#pragma once

#include <array>

#include "larp/core/base.h"
#include "larp/gpu/shadow_table.h"

namespace larp::gpu::wcheap {

// copyback's readbacks, until it is in (null: none).
struct WcHeapHooks {
  // readbacks::created(start, len, coherent).
  void (*readback_created)(usize start, usize len, bool coherent) = nullptr;
  // The readback object at `memory`, if any, is locked (readbacks::locked):
  // whether there was one.
  bool (*readback_locked)(usize memory, bool read) = nullptr;
  // The readback object at `memory`, if any, closes a lock
  // (readbacks::closing): whether there was one.
  bool (*readback_closing)(usize memory) = nullptr;
  // readbacks::released(start): whether it was one.
  bool (*readback_released)(usize start) = nullptr;
};
void set_wc_heap_hooks(const WcHeapHooks& hooks) noexcept;

// A buffer resource as the title's calls describe it.
struct Resource {
  u16 mem_flags = 0;
  u16 bind = 0;
  usize memory = 0;
  usize len = 0;

  // A texture's resource (mem_flags & 0x1F80 == 0x980).
  [[nodiscard]] constexpr bool texture() const noexcept { return (mem_flags & 0x1F80) == 0x980; }
  // Its memory allocated by its creation, in the write-combined heap
  // (cpu_kind 0 or 1).
  [[nodiscard]] constexpr bool owned_here() const noexcept { return (mem_flags & 4) != 0 && (mem_flags & 3) <= 1; }
};

// A lock of the title's: its pointer, size and mode (1 read, 2 write, ...),
// and the resource it locks, if known.
struct Lock {
  usize ptr = 0;
  usize size = 0;
  u8 mode = 0;
  std::optional<Resource> resource;
};

// gbuf_ring_fill is entered or left on this thread.
void ring_filling(bool entering);
// One of the functions whose rings' GPU-write members are taken is entered or
// left on this thread.
void taken_rings_making(bool entering);
// One of the functions whose rings' members are buffer objects is entered or
// left on this thread.
void object_rings_making(bool entering);
// gbuf_create_resource begins: its bind, mem_flags, whether it allocates its
// memory and whether it has initial data.
void creating(u16 bind, u16 mem_flags, bool allocates, bool initial_data);
// The shadow table registers a buffer at [start, start + len) inside a
// creation: how (ShadowHooks::registering).
[[nodiscard]] shadow::Registered registering(usize start, usize len);
// gbuf_create_resource returns; `ok`: it made the resource.
void create_ended(bool ok);
// The creation inside it made `resource` on memory it did not allocate.
void created_borrowed(const Resource& resource);
// The title's releases of borrowed buffers are seen from now on (the front
// end hooks them): borrowed buffer objects may be made.
void borrowed_releases_seen();
// The title releases the buffer `resource` (borrowed memory).
void buffer_releasing(const Resource& resource);

// The ring watch (diagnostics only; here a no-op).
struct RingWatch {
  std::optional<u32> tls_index;
  usize flags_at = 0;
  u8 flags_mask = 0;
  usize live_counter = 0;
  usize snapshot_counter = 0;
};
void watch_rings(const RingWatch& watch);
void watched_ring_locked(usize name, usize ring, std::optional<u8> member, std::array<usize, 3> members, u8 count,
                         u64 counter);

// A taken buffer replaced another buffer's entry (ShadowHooks::stale_entry).
void stale_entry(bool had_copy);

// The title opened a lock.
void locked(const Lock& lock);
// The title is unlocking (tex_unlock).
void unlocking(const Lock& lock);
// gbuf_create_resource made `resource`; `initial_data`: with initial data.
void created(const Resource& resource, bool initial_data);
// gbuf_release_parts gives the buffer at `memory` back, its creator's
// cpu_kind `cpu_kind`.
void released(usize memory, u8 cpu_kind);

// Counts since the start: read locks of taken buffers, buffers created over a
// taken buffer whose release was not seen.
[[nodiscard]] std::array<u64, 2> counts() noexcept;

namespace detail {
// Whether `bind` makes a buffer the GPU's (0x80, 0x104, 0x108).
[[nodiscard]] constexpr bool take_bind(u16 bind) noexcept { return (bind & 0x80) != 0 || bind == 0x104 || bind == 0x108; }
// Forgets the open locks and this thread's creation (tests).
void reset_for_test();
}  // namespace detail

}  // namespace larp::gpu::wcheap
