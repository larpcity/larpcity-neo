// The table of title buffers of shadow.rs (port of larp-gpu shadow.rs at
// 06c7b857, in parts; `gpu/shadow.h` has the arithmetic).
//
// Title buffers by (start address, resource), each with its host copy once
// one is made. A buffer is registered at its creation as the write-combined
// heap classes it (`ShadowHooks::registering`): mirrored as any title memory,
// taken (a buffer of the write-combined heap the GPU owns, whose copy is made
// in the card's memory), or a buffer object of `gpu/bufobj.h`. Every change
// of what answers for a range of addresses is told to the staged views
// (`descriptor::stage::changed`) under the table's lock, and counted
// (`detail::opened`) so that an answer a thread kept (`detail::Kept`) is
// given no more.
//
// Here: registering and letting go (`register_buffer`, `register_object`,
// `unregister`, `let_go_object`, `let_go_taken`), the CPU's writes that go up
// to a copy in the card's memory or wait for it (`object_written`,
// `taken_written`, `readback_written`), and the table's questions
// (`meets_registered`, `view_extent`, `detail::holding`, `holding_span`,
// `heap_buffer`, the kept answers).
//
// The copies themselves are `gpu/shadow_copy.h`'s `Shadow`. Not here yet:
// the lookup that makes copies (`find`, `found`, the windows outside
// buffers) and the uploads, which wait for host.rs. Until
// then the upload of a copy and the count of windows over a taken buffer go
// through `ShadowHooks` with what host and the write-combined heap give. The
// lookup's `Found` (a kept answer's copy counted on its thread alone) comes
// with the lookup; `detail::Kept` holds the copy by its shared count.
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <utility>

#include "larp/core/base.h"
#include "larp/gpu/bufobj.h"
#include "larp/gpu/shadow_copy.h"

namespace larp::gpu::shadow {

// Why a taken buffer's or a buffer object's bytes go up from title memory.
enum class Upload : u8 {
  First = 0,     // its initial data, or a write lock closed before its copy was made (a buffer object: its first use)
  Written = 1,   // a write lock closed
  Readback = 2,  // a readback object's CPU write, found at a lock's close
};

// How the layer registers a title buffer.
struct Registered {
  enum class Kind : u8 { Mirrored, Taken, Uploaded };
  Kind kind = Kind::Mirrored;
  // Taken: whether it has bytes the CPU wrote (initial data).
  bool data = false;
  // Uploaded: the buffer object.
  bufobj::ObjectRef object;
};

// What the table takes from the write-combined heap, from host and, until
// they are ported, from the copies' own code.
struct ShadowHooks {
  // The class of the buffer being created at `[start, start + len)` (wcheap).
  Registered (*registering)(usize start, usize len) = nullptr;
  // A taken buffer replaced another buffer's entry; whether that had a copy (wcheap).
  void (*stale_entry)(bool had_copy) = nullptr;
  // A copy the table let go: it is released once the lists that use it ran (host).
  void (*retire)(ShadowRef copy) = nullptr;
  // The whole of `copy`'s buffer goes up from title memory ahead of the next submission.
  void (*owned_upload)(const ShadowRef& copy, Upload why) = nullptr;
  // The windows outside buffers that share a byte with `[start, end)`.
  usize (*windows_over)(u64 start, u64 end) = nullptr;
};
void set_shadow_hooks(const ShadowHooks& hooks) noexcept;
// The hooks as set (one module's install fills its own and keeps the rest).
[[nodiscard]] ShadowHooks shadow_hooks() noexcept;

// A title buffer exists at `start` (`len` bytes). Inside the title's creation
// of a buffer the write-combined heap gives to the GPU it is taken here,
// before anything can ask for its copy: a copy of another title buffer still
// registered over its bytes is let go first, and windows outside buffers
// already over it are counted (`regions::Refused::WindowBefore`). Inside the
// creation of a buffer object this registration is the object's, and other
// title buffers still registered over its bytes are let go the same way.
void register_buffer(usize resource, u64 start, u64 len);
// The buffer object `object`, which no resource of the API registered inside
// its creation, at the creation's return: under no resource (key 0).
void register_object(const bufobj::ObjectRef& object);
// Whether a registered title buffer shares a byte with `[start, start + len)`.
[[nodiscard]] bool meets_registered(usize start, usize len);
// The buffer object `object` is released, or another creation took its
// memory: its entries go, however they were registered, with their copies.
void let_go_object(const bufobj::ObjectRef& object);
// A write lock on the buffer object `object` closed: the whole object goes
// up to its copy; before its first use nothing does.
bufobj::Closed object_written(const bufobj::ObjectRef& object);
// The taken buffer at `start` closed a write lock: true if the whole buffer
// went up now, false if it waits for the copy, none if no taken buffer is
// registered there.
std::optional<bool> taken_written(u64 start);
// The readback object at `start` holds a CPU write found at a lock's close:
// true if the whole object went up now (else when its copy is made).
bool readback_written(u64 start);
// The taken buffer at `start` is released: out of the table with its copy.
// Whether one was there.
bool let_go_taken(u64 start);
// The title released the buffer; lists that still hold its copy keep it.
void unregister(usize resource, u64 start);

// The first 64 KiB, where nothing is mapped.
inline constexpr u64 kNullPage = 0x1'0000;
[[nodiscard]] constexpr bool in_null_page(u64 address) noexcept { return address < kNullPage; }

// The bytes from `base` a buffer view described as `[base, base + width)` is
// found by, the view's elements ending at `read_end`: `width`, or the size of
// the buffer registered at `base` where the description pads it to 16 B (no
// registered buffer holds `[base, base + width)`, `width` is the longest
// buffer at `base` rounded up to 16 B, and the elements end inside it).
[[nodiscard]] u64 view_extent(u64 base, u64 width, u64 read_end);

namespace detail {

struct Entry {
  u64 end = 0;
  ShadowRef shadow;
  // A buffer of the write-combined heap the GPU owns: its copy is made in
  // the card's memory, never from title memory.
  bool taken = false;
  // Of such a buffer: title memory holds bytes the CPU wrote that go up to
  // the copy once it is made.
  bool upload = false;
  // A buffer object, in its class or not.
  bufobj::ObjectRef object;
};
using Key = std::pair<u64, usize>;
using Buffers = std::map<Key, Entry>;

// The table for reading, and for a change (counted before anything changes:
// `opened`).
struct Reading {
  std::shared_lock<std::shared_mutex> guard;
  const Buffers& map;
};
struct Writing {
  std::unique_lock<std::shared_mutex> guard;
  Buffers& map;
};
[[nodiscard]] Reading buffers();
[[nodiscard]] Writing buffers_mut();
// How often the table was opened for a change.
[[nodiscard]] u64 opened() noexcept;

// The innermost title buffer holding `[address, end)`, among the 64 that
// start at or below `address`.
[[nodiscard]] std::optional<Key> holding(const Buffers& map, u64 address, u64 end);
// The outermost registered title buffer of the graphics heap that holds the
// buffer `key`, as `[start, end)`; none if `key` is not in the graphics heap.
[[nodiscard]] std::optional<std::pair<u64, u64>> heap_buffer(const Buffers& map, Key key);
// `holding`, with the span of addresses `[from, until)` whose asks ending at
// or below the holder's end find the same holder while the table is as it
// is: from the start of the first buffer at or below `address`, or the
// furthest end of the buffers passed over if that is higher, up to the start
// of the next buffer above `address`.
struct Span {
  Key key;
  u64 from = 0;
  u64 until = 0;
};
[[nodiscard]] std::optional<Span> holding_span(const Buffers& map, u64 address, u64 end);

// An answer of the lookup a thread keeps: while the table is as it was
// (`opened`), every ask `[address, end)` with `from <= address < until` and
// `end <= this->end` finds the same buffer, whose copy is `copy`.
struct Kept {
  u64 opened = 0;
  u64 from = 0;
  u64 until = 0;
  u64 end = 0;
  ShadowRef copy;
};
// Answers a thread keeps at a time.
inline constexpr usize kKept = 4;
// The copy a kept answer of the calling thread gives for `[address, end)`,
// if one does.
[[nodiscard]] ShadowRef kept(u64 address, u64 end);
// The calling thread keeps `answer`, and lets go the answers the table's
// change has ended; with none ended and no place free, in the place of the
// oldest.
void keep(Kept answer);
// The calling thread lets go the answers the table's change has ended (an ask no kept answer gave).
void let_go_ended();

// Tests: the table empty, the calling thread's kept answers gone, no hooks.
void reset();

}  // namespace detail

}  // namespace larp::gpu::shadow
