// Buffers of streamed memory on the card (port of larp-gpu pieces.rs):
// pieces of the layer's own buffers, named by addresses of the layer's.
//
// A buffer object whose memory lies in the streaming allocator's arena gets a
// piece here (`make`): its CPU memory stays the system copy, and the address
// the GPU reads is the piece's. The address is in a range the front end
// reserves at start-up and never backs with memory (`open`): a number under
// the title's 40 bits that a range test tells apart (`holds`). Each kLarge
// bytes of the range is a slot: a large buffer's, or one of an own buffer's.
//
// - Large buffers: buffers on the card of kLarge bytes (one raw-view section
//   of `memory`), made as they are needed; pieces take their first
//   kLarge - kTail bytes, so a read rounded up past a piece at the end stays
//   inside the buffer. A piece over half of one gets a committed buffer of
//   its own, of its size and the tail.
// - A large buffer's memory is reserved (sparse, class Geometry), mapped in
//   chunks of kChunk: a piece holds the chunks it lies on (a span) from its
//   making until its space is free again. Where the host cannot reserve, the
//   buffer is committed whole.
// - A piece is a range of one on 256 bytes, its length rounded up to 256,
//   placed first fit (a free list per large buffer in 256-byte units).
// - Bytes up: at the making the system copy's bytes are read into upload
//   memory on the making thread; a vertex copy's go up again at each fill
//   (`filled`). The copies go to the copy queue ahead of the next host
//   submission (`take`). Upload bytes waiting are bounded (kMost): a making
//   past the bound waits for a submission to take them, at most a second.
// - A piece lives as long as its buffer object: released where the title
//   ends it (`ended`), when it makes the object again, or with the system
//   copy (`released`). A released piece's space, and an own buffer's slots,
//   are free again once the host submissions started before the release have
//   finished.
// - Several buffer objects over the same bytes each get a piece of their own.
// - Found by address (a bind: `answer`; the layer's reads: `system`,
//   `readable`), by system range (the release, the fills) and by buffer object
//   (`alias_source`).
//
// Where the layer itself reads memory at an address it was given, a piece's
// address is not memory: a read goes to the piece's system copy
// (`readable`); a write is refused (`refused`).
//
// Not ported: the diagnostics (the counts, the frame lines, the bind and
// arena-asker notes, `ours`, `header`, `arena_asked`).
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/shadow_copy.h"

namespace larp::gpu::pieces {

// A large buffer's bytes, and a slot of the address range.
inline constexpr u64 kLarge = u64{256} << 20;
// The bytes at the end of every buffer no piece takes.
inline constexpr u64 kTail = u64{1} << 20;
// A piece's alignment and unit.
inline constexpr u64 kUnit = 256;
inline constexpr u32 kUnits = static_cast<u32>((kLarge - kTail) / kUnit);
// A piece over this gets a buffer of its own.
inline constexpr u64 kOwn = kLarge / 2;
// A large buffer's memory is mapped in chunks of this.
inline constexpr u64 kChunk = u64{4} << 20;
// The upload memory's blocks, and a piece's bytes past which it gets its own.
inline constexpr u64 kUpload = u64{32} << 20;
inline constexpr u64 kOwnUpload = u64{8} << 20;
// Upload bytes waiting for a submission at most.
inline constexpr u64 kMost = u64{256} << 20;

// A buffer on the card, and its GPU address.
struct CardBuffer {
  shadow::HostRef resource;
  u64 gpu = 0;
};
// A reserved buffer: its resource, and the reservation spans are taken of.
struct Reserved {
  shadow::HostRef resource;
  u64 gpu = 0;
  std::shared_ptr<void> sparse;
};
// Upload memory, mapped.
struct UploadBuffer {
  shadow::HostRef resource;
  u8* data = nullptr;
};
// A copy of `len` bytes from `from` at `offset` to `to` at `at`, sent ahead of
// the next host submission (host's CopyUp of class Pieces).
struct CopyUp {
  shadow::HostRef to;
  shadow::HostRef from;
  u64 offset = 0;
  u64 at = 0;
  u64 len = 0;
};

// What pieces takes from the host and the reserved buffers until they are
// ported (null: none, or as said).
struct PiecesHooks {
  // sparse::Sparse::new(size, chunk, COMMON, Class::Geometry) (none: the host
  // cannot reserve).
  std::optional<Reserved> (*reserved_buffer)(u64 size, u64 chunk) = nullptr;
  // sparse::whole(Class::Geometry): a large buffer is committed whole.
  void (*reserved_whole)() = nullptr;
  // sparse.span(offset, len): the chunks a piece lies on, mapped (null: no
  // memory for them).
  std::shared_ptr<void> (*span)(const std::shared_ptr<void>& sparse, u64 offset, u64 len) = nullptr;
  // host.uav_buffer(Pool::Geometry, size).
  std::optional<CardBuffer> (*uav_buffer)(u64 size) = nullptr;
  // host.upload_buffer(Pool::Upload, len).
  std::optional<UploadBuffer> (*upload_buffer)(u64 len) = nullptr;
  // host::submissions(): (started, finished).
  std::pair<u64, u64> (*submissions)() = nullptr;
  // host::reap_now(0, ...): what a settled release lets go (null: dropped).
  void (*reap_now)(std::vector<std::shared_ptr<void>> dropped) = nullptr;
  // host::read_title(from, into) (null: a plain copy).
  bool (*read_title)(usize from, u8* into, usize len) = nullptr;
  // pager::in_arena (null: the pager's).
  bool (*in_arena)(usize at, usize len) = nullptr;
  // descriptor::stage::changed / left (null: the stage's).
  void (*stage_changed)(u64 start, u64 end) = nullptr;
  void (*stage_left)(u64 start, u64 end) = nullptr;
};
void set_pieces_hooks(const PiecesHooks& hooks) noexcept;

// The pieces' address range, reserved by the front end.
void open(usize base, usize len);
// Their address range could not be reserved.
void not_reserved(usize len);
// Whether `at` is a piece's address.
[[nodiscard]] bool holds(u64 at, u64 len) noexcept;
// The vtables of the placed buffer class and the vertex copy class.
void classes(usize placed, usize vertex) noexcept;

// A piece for buffer object `object` over its system copy [system,
// system + len) in the arena: its address (none: the buffer is served from
// title memory).
[[nodiscard]] std::optional<u64> make(usize object, usize vtable, usize system, usize len, u16 bind);
// The piece at `address` released (its making was undone).
void unmade(u64 address);
// The title ended buffer object `object` (gbuf_release).
void ended(usize object, usize system);
// The copies up waiting, taken for the next host submission.
[[nodiscard]] std::vector<CopyUp> take();
// A vertex copy's bytes [system, system + len) were filled: up again.
void filled(usize system, usize len);
// The streaming allocator took back [system, system + len).
void released(usize system, usize len);
// The copy of the buffer of pieces `address` lies in (none: not a piece's).
[[nodiscard]] shadow::ShadowRef answer(u64 address);
// The system copy's address of a piece's `address`.
[[nodiscard]] std::optional<u64> system(u64 address);

enum class Reader : u8 { Fill, Constants, Rects, Header, PackedIndices, Map };
// Where the layer reads `[at, at + len)`: the system copy's address of a
// piece's, else `at`.
[[nodiscard]] u64 readable(u64 at, u64 len, Reader reader);
// As `readable`, none for a piece a program was declared to write.
[[nodiscard]] std::optional<u64> readable_unwritten(u64 at, u64 len, Reader reader);
// A program was declared to write the piece at `address`.
void gpu_written(u64 address, u64 len);

enum class Refused : u8 { PostBuild, ListWrite, TitleCopy };
// A write of the layer's own at a piece's address, refused.
void refused(Refused what, u64 at, u64 len);
// The piece of buffer object `object`, as the source of an alias of `size`
// bytes.
[[nodiscard]] std::optional<u64> alias_source(usize object, u64 size);

namespace detail {
// First fit of `n` units in a free list (first unit -> length).
[[nodiscard]] std::optional<u32> take_units(std::map<u32, u32>& free, u32 n);
// `n` units from `first` back to a free list, joined with its neighbours.
void give(std::map<u32, u32>& free, u32 first, u32 n);
// Upload bytes waiting.
[[nodiscard]] u64 waiting();
// Forgets every piece and buffer and the range (tests).
void reset_for_test();
}  // namespace detail

}  // namespace larp::gpu::pieces
