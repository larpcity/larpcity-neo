// Textures and buffers the GPU writes and the title's CPU reads (port of
// larp-gpu copyback.rs, copyback/buffers.rs and copyback/readbacks.rs).
//
// Readback buffers: one per texture the card writes and the title's CPU
// reads, a readback buffer of the layer's that the title's readers read
// directly, filled by a copy behind each submission that wrote the texture.
// The host keeps what it writes into a texture on the host, so the texture's
// title memory holds what it held before; nothing is landed there. The title
// reaches a buffer two ways:
// - by address: the water's targets and the readback items over a texture
//   the card writes (the front end replaces those functions and asks here,
//   texture_buffer, item_block);
// - by a read Map (mapped): the textures the title Maps with a read lock (the
//   exposure value targets, the trail map's byte grids, the 1k block), whose
//   Map is answered with the buffer's address in place of the texture's
//   memory.
//
// The buffer: one per texture, in the readback heap, mapped for its life and
// zeros until its first copy; its rows whole (a reader of the last row at the
// row pitch stays inside it). Filled behind each submission whose lists moved
// the texture into a write state, and once behind the next submission for a
// texture whose host copy existed before its buffer was asked for. A read
// never waits: the title's own rule keeps a reader off a buffer whose copy has
// not run. Released with its texture (forget) or its item (item_free), once
// no submission in flight copies into it (the host's retire).
//
// Readback objects (readbacks): the buffers the title creates with the
// readback mark and a GPU-write bind (the readback rings of
// gbuf_readback_create). Each is taken as the GPU's at its creation: one card
// buffer, never refreshed, asked about, snapshotted or compared. The ranges a
// list declares written in it are copied behind the submission, in the same
// list as the textures', and land at the title's address once it has run. The
// title's read lock waits for nothing: it finds the newest copy landed. A
// lock's close compares title memory with what the layer last left there: a
// CPU write goes up whole to the card.
//
// Not ported: the diagnostics (the read checks, judge_read, the verifying
// copies, and the frame lines).
#pragma once

#include <d3d12.h>

#include <array>
#include <deque>
#include <functional>
#include <atomic>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/object.h"
#include "larp/gpu/resource.h"
// rpcndr.h (through d3d12.h) defines `small`, a field name of shadow_copy.h.
#pragma push_macro("small")
#undef small
#include "larp/gpu/shadow.h"
#include "larp/gpu/shadow_copy.h"
#pragma pop_macro("small")

namespace larp::gpu::copyback {

// Whether host state `state` writes the texture: render target, unordered
// access, depth write, copy or resolve destination.
[[nodiscard]] constexpr bool writes(u32 state) noexcept {
  constexpr u32 kWriteStates = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;
  return (state & kWriteStates) != 0;
}

struct CopybackHooks {
  // host::host()'s device (null: no host).
  ID3D12Device* (*device)() = nullptr;
  // host::retire: takes the one reference given, released once no
  // submission in flight uses it (null: released now).
  void (*retire)(ID3D12Resource* resource) = nullptr;
  // host::read_title (false: not there).
  bool (*read_title)(usize from, std::span<u8> into) = nullptr;
  // list::copy_into_block: a copy of `resource`'s `subresource` into
  // `buffer` at `footprint`, recorded in the title's list `list`.
  bool (*copy_into_block)(object::This list, object::This resource, u32 subresource, ID3D12Resource* buffer,
                          const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint) = nullptr;
  // host::finished: the newest submission number the card has finished
  // (null: 0).
  u64 (*finished)() = nullptr;
  // host's read_back_buffer of the read-back pool: a new reference to a
  // buffer of `bytes` in the readback heap (null: a committed one of the
  // device's).
  ID3D12Resource* (*read_back_buffer)(u64 bytes) = nullptr;
  // host::write_mapped: our write of `len` bytes into title memory at `to`
  // (null: copied).
  void (*write_mapped)(usize to, const u8* from, usize len) = nullptr;
  // watch::our_write: `write(context)` with the guards of [at, at + len)
  // opened and held (null: written as it is).
  void (*our_write)(usize at, usize len, void (*write)(void* context), void* context) = nullptr;
  // The card buffer of a copy's host buffer (null: the HostRef holds the
  // ID3D12Resource itself).
  ID3D12Resource* (*card_buffer)(const shadow::HostRef& buffer) = nullptr;
  // shadow::readback_written (null: false).
  bool (*readback_written)(u64 start) = nullptr;
};
void set_copyback_hooks(const CopybackHooks& hooks) noexcept;

// A Map of texture `resource` with read range `read` (a D3D12_RANGE in title
// memory, or 0) and out pointer `out` (resource's map): the address to hand
// the title in place of the texture's memory, if any. A read lock of a
// texture the host writes or wrote is answered with its readback buffer;
// any other Map with the texture's memory (none).
[[nodiscard]] std::optional<usize> mapped(object::This resource, usize read, usize out);

namespace buffers {

// What the title reads a buffer for: counts only, the mechanism is one.
enum class Case : u8 { RegionMap = 0, QueryTarget = 1, WaterTarget = 2, Item = 3, ReadMap = 4 };
inline constexpr usize kCases = 5;

// A texture's buffer.
struct Kept {
  Case kase;
  // A reference of this one's.
  ID3D12Resource* buffer;
  // Where it is mapped.
  usize data;
  u64 size;
  // The host texture's subresource 0 in the buffer, at offset 0.
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint;
  // The frames the copies in the air were sent in, oldest first.
  std::vector<u64> in_air;
  std::mutex air;
  // The frame the last copy that has run was sent in, plus one (0: none).
  std::atomic<u64> ran_sent{0};

  Kept(Case c, ID3D12Resource* b, usize d, u64 s, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& f) noexcept
      : kase(c), buffer(b), data(d), size(s), footprint(f) {}
  Kept(const Kept&) = delete;
  Kept& operator=(const Kept&) = delete;
  ~Kept();
};

// The texture a copy reads: its host copy, held, and its host texture.
struct Source {
  std::shared_ptr<const void> hold;
  ID3D12Resource* texture = nullptr;
  // The host copy, for its layouts (barriers::bracket; null: left as it is).
  const resource::HostTexture* host = nullptr;
};
// A copy into a texture's buffer to record.
struct Work {
  std::shared_ptr<Kept> kept;
  Source source;
};

// The texture `resource` (its resource object, ours) is read by the title's
// CPU for `kase`: the address of its buffer, made at the first ask. An error
// says why there is none.
[[nodiscard]] std::expected<usize, std::string_view> texture_buffer(usize resource, Case kase);
// The title released resource `resource`: its buffer goes, if it has one.
void forget(usize resource);
// The copies behind a submission: the buffers of the textures its lists
// wrote (each list's (resource, host copy) pairs, `wrote`), and those owed a
// first copy.
[[nodiscard]] std::vector<Work> written(std::span<const std::pair<usize, Source>> wrote);
// The copies of `work` into `list`, open.
void record(ID3D12GraphicsCommandList* list, std::span<const Work> work);
// The copies of `work` were sent in frame `frame`.
void sent(std::span<const Work> work, u64 frame);
// The copies of `work` were not recorded (no list behind): each is owed a
// first copy behind the next submission.
void not_recorded(std::span<const Work> work);
// A copy into `kept` sent in frame `frame` has run.
void ran(Kept& kept, u64 frame);

// Whether texture `resource` is one the card writes, for an item over it.
[[nodiscard]] bool card_written(usize resource);
// A readback item over texture `resource`, of `level` and `slice`, rows at
// `pitch` and `size` bytes: its block's address.
[[nodiscard]] std::expected<usize, std::string_view> item_block(usize resource, u32 level, u32 slice, u32 pitch,
                                                                u32 size);
// The title's copy into an item's block at `block` in its list `list`
// (gctx_copy_from_texture_memory_q): recorded there. Whether `block` is one.
bool item_copy(usize list, usize block);
// The title frees the item whose block is at `block`: whether it was one.
bool item_free(usize block);

// Counts since the start.
enum Count : usize {
  kAsked = 0,  // + Case
  kAgain = kAsked + kCases,
  kMadeBy,  // + Case
  kMadeBytesBy = kMadeBy + kCases,  // + Case
  kMade = kMadeBytesBy + kCases,
  kMadeBytes,
  kReleased,
  kReleasedBytes,
  kRefused,
  kPitchDiffers,  // + Case
  kMoreParts = kPitchDiffers + kCases,  // + Case
  kItemPitch = kMoreParts + kCases,
  kCopiesBy,  // + Case
  kCopyBytesBy = kCopiesBy + kCases,  // + Case
  kFirstCopies = kCopyBytesBy + kCases,
  kRan,
  kLatencyFrames,
  kLatencyMost,
  kNotRecorded,
  kItems,
  kItemCopies,
  kItemNotCopied,
  kItemsFreed,
  kCounts,
};
[[nodiscard]] u64 ever(Count which) noexcept;

namespace detail {
// texture_buffer's making, with the host copy's texture `texture` (made
// before the ask if `before`) and the console's level-0 layout (plain, row
// pitch in bytes), if known.
[[nodiscard]] std::expected<usize, std::string_view> make_for(usize resource, Case kase, const Source& source,
                                                              bool before,
                                                              std::optional<std::pair<bool, u64>> console);
// An item block for `source`'s subresource, as item_block makes it.
[[nodiscard]] std::expected<usize, std::string_view> item_block_for(usize resource, const Source& source, u32 level,
                                                                    u32 slice, u32 pitch, u32 size);
// The buffer kept for `resource` (tests).
[[nodiscard]] std::shared_ptr<Kept> kept_for(usize resource);
// Forgets every buffer and item (tests): released as forget does.
void reset_for_test();
}  // namespace detail

}  // namespace buffers

namespace readbacks {

struct Readback;

// What a seqlocked compare of title memory with the hash the layer last left
// there found.
struct Compared {
  enum Kind : u8 { NotJudged, Equal, Different } kind = NotJudged;
  std::array<u8, 32> now{};
  u64 seq = 0;
  bool had_hash = false;
  friend bool operator==(const Compared&, const Compared&) = default;
};

// A readback object: the title's buffer at [start, start + len), the GPU's.
struct Readback {
  usize start = 0;
  usize len = 0;
  // Released (or let go under a creation over it): its copies land nowhere.
  std::mutex alive_lock;
  bool alive = true;
  // Read-back buffers of ours (a reference each), and the submission that
  // last copied into each.
  std::mutex buffers_lock;
  std::vector<std::pair<ID3D12Resource*, u64>> buffers;
  // The frames the copies in the air were sent in, oldest first.
  std::mutex air;
  std::deque<u64> in_air;
  // The frame the last landed copy was sent in, plus one (0: none).
  std::atomic<u64> landed_sent{0};
  // Copies sent since its making.
  std::atomic<u64> sent{0};
  // Odd while a landing is under way; 2 more at each upload.
  std::atomic<u64> seq{0};
  // The hash of what the layer last left in title memory (none: not known).
  std::mutex hash_lock;
  std::optional<std::array<u8, 32>> hash;

  Readback(usize s, usize l) : start(s), len(l) {}
  Readback(const Readback&) = delete;
  Readback& operator=(const Readback&) = delete;
  ~Readback();

  // A read-back buffer for a copy of submission `number`: one of ours no
  // submission still uses, else a new one (kept, up to four).
  [[nodiscard]] ID3D12Resource* buffer(u64 number);
  void begin_land();
  void finish_land(std::optional<std::array<u8, 32>> hash);
  void finish_upload(const std::array<u8, 32>& hash);
  [[nodiscard]] Compared compare_seqlocked(const std::function<std::optional<std::array<u8, 32>>()>& sample);
};
using ReadbackRef = std::shared_ptr<Readback>;

// The title created a readback object at [start, start + len), in the
// coherent heap or the write-combined one. One it lies over is let go.
void created(usize start, usize len, bool coherent);
// The readback object at `start`; with `len`, only of that length.
[[nodiscard]] ReadbackRef at(usize start);
[[nodiscard]] ReadbackRef of(usize start, usize len);
// The title released the buffer at `start`: whether it was a readback object.
bool released(usize start);

// The ranges (title addresses) a list declared written in a readback object's
// copy, kept sorted and joined.
struct Writes {
  shadow::ShadowRef copy;
  std::vector<shadow::Range> ranges;
  void insert(usize from, usize to);
};

// A copy of a readback object's ranges (offsets in it) into a read-back buffer.
struct Copy {
  ReadbackRef rb;
  shadow::ShadowRef copy;
  // A reference of this one's.
  ID3D12Resource* buffer = nullptr;
  std::vector<shadow::Range> ranges;
  Copy() = default;
  Copy(Copy&& o) noexcept;
  Copy& operator=(Copy&& o) noexcept;
  Copy(const Copy&) = delete;
  ~Copy();
  [[nodiscard]] u64 bytes() const noexcept;
};
// A copy sent in frame `frame`, to land once its submission has run.
struct Back {
  Copy copy;
  u64 frame = 0;
};

// The copies behind submission `number` of the readback objects its runs'
// lists wrote (each list's readback_writes, in order).
[[nodiscard]] std::vector<Copy> copies(std::span<const Writes> writes, u64 number);
// The copies into `list`, open, after a UAV barrier.
void record(ID3D12GraphicsCommandList* list, std::span<const Copy> copies);
// The copies were not recorded (no list behind).
void not_recorded(std::span<const Copy> copies);
// The copies were recorded in frame `frame`: what lands once they have run.
[[nodiscard]] std::vector<Back> recorded(std::vector<Copy> copies, u64 frame);
// The submissions of `backs` have run: their bytes land at the title's
// addresses, each object's hash noted.
void land(std::vector<Back> backs);
// Object `rb` went up whole with `bytes` (a CPU write found at a close).
void sent_up(Readback& rb, std::span<const u8> bytes);
// The title locks `rb`: to read (counted by what it finds) or to write.
void locked(Readback& rb, bool read);
// The title closes a lock of `rb`: a CPU write found goes up.
void closing(Readback& rb);

// Counts since the start.
enum Count : usize {
  kMade = 0,  // + heap (0 write-combined, 1 coherent)
  kMadeBytes = 2,  // + heap
  kReleased = 4,
  kOver,
  kWriterSubmissions,
  kCopies,
  kCopyBytes,
  kNoBuffer,
  kNoList,
  kBuffers,
  kBufferBytes,
  kLanded,
  kLandedBytes,
  kLatencyFrames,
  kLatencyMost,
  kGone,
  kNotMapped,
  kReadCurrent,
  kReadInAir,  // + 0..3
  kReadNothing = kReadInAir + 3,
  kReadNever,
  kWriteLocks,
  kCloses,
  kCloseUnchanged,
  kCpuWrites,
  kCpuWriteBytes,
  kCpuWritesInAir,
  kCpuWritesNoCopy,
  kCloseNotJudged,
  kCounts,
};
[[nodiscard]] u64 ever(Count which) noexcept;

namespace detail {
// The hash of `rb`'s title memory now (none: not readable).
[[nodiscard]] std::optional<std::array<u8, 32>> title_hash(const Readback& rb);
// Forgets every object (tests).
void reset_for_test();
}  // namespace detail

}  // namespace readbacks

// What the list behind a submission holds, to be deferred to it.
struct Behind {
  // The list (null: none was recorded).
  ID3D12CommandList* list = nullptr;
  // The textures' copies, counted once the submission has run (buffers::ran
  // with `frame`).
  std::vector<buffers::Work> texture_backs;
  // The readback objects' copies, landed once it has run (readbacks::land).
  std::vector<readbacks::Back> readback_backs;
  u64 frame = 0;
};
// The list behind submission `number`: the copies of the textures its runs'
// lists wrote (`wrote`, each list's in order) into their buffers, each
// texture taken to the copy layout and back (barriers::bracket; the ones taken
// go into `moved`), and the readback objects' ranges they wrote (`writes`).
// `record_behind` records into the list behind the last run and gives it
// (null: none could be). Nothing (no list) when there is nothing to copy.
[[nodiscard]] Behind behind(
    std::span<const std::pair<usize, buffers::Source>> wrote, std::span<const readbacks::Writes> writes, u64 number,
    std::vector<usize>& moved,
    const std::function<ID3D12CommandList*(const std::function<void(ID3D12GraphicsCommandList*)>&)>& record_behind);
// The textures' copies of a submission that has run: counted.
void ran(std::span<buffers::Work> backs, u64 frame);

namespace detail {
// The mode of the title's lock this Map of `resource` serves, if `out` is
// that lock (tex_lock's rage_tex_lock: +0x30 the title's texture, whose +0x20
// is the resource; +0x3C the mode, 1 read .. 5 no-overwrite).
[[nodiscard]] std::optional<u8> lock_mode(object::This resource, usize out);
// Whether `items[index]` is the first with its pointer.
template <typename T, typename F>
[[nodiscard]] bool first_pointer(std::span<const T> items, usize index, F&& pointer) {
  const usize current = pointer(items[index]);
  for (usize i = 0; i < index; ++i)
    if (pointer(items[i]) == current) return false;
  return true;
}
// Read Maps seen, by what came of them.
enum Map : usize { kMapRead, kMapReadTitle, kMapWrite, kMapNoLock, kMapBuffer, kMapRefused, kMapOffset, kMaps };
[[nodiscard]] u64 map_count(Map which) noexcept;
}  // namespace detail

}  // namespace larp::gpu::copyback
